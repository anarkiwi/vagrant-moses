//! The disk mechanism: a spindle turning the tracks under the head, the stepper, the GCR
//! read and write shift registers, SYNC and BYTE READY.
//!
//! Cell `j` of an `n`-cell track passes the head at turn `j / n` (the index at cell 0),
//! the turn at media time `t` (microseconds) being `rpm * t / 60e6` plus the wander's
//! sinusoid; the arithmetic is nybulah's `simdisk.Media` in f64, step for step, so the
//! cells a cycle reaches agree with it. A [`Clock`] maps drive cycles to media time across
//! the CPU's clock changes, so the disk turns at the same real rate at 1 and 2 MHz.
//! Reading follows the track's own cell rate and writing the density VIA2 PB5-6 selects.
//! Ten ones in a row hold the bit counter in SYNC; otherwise each eighth cell latches a
//! byte and pulses BYTE READY. Work happens only when asked, up to the cycle asked for.

use std::collections::BTreeMap;

use crate::wire::Wire;

use super::via::NEVER;
pub use super::wd1772::INDEX_FRACTION;

pub const CPU_HZ: f64 = 1_000_000.0;
/// Media time units (half microseconds) per second.
pub const UNIT_HZ: u64 = 2_000_000;
pub const WANDER_NEWTON: usize = 4;
pub const CELL_EPS: f64 = 1e-6;
pub const SYNC_ONES: u32 = 10;
pub const HT_STOP: i32 = 0;
pub const HT_MAX: i32 = 84;
pub const PHASE_OFFSET: u8 = 2;
pub const PB_PHASE: u8 = 0x03;
pub const PB_MOTOR: u8 = 0x04;
pub const PB_WPS: u8 = 0x10;
pub const PB_SYNC: u8 = 0x80;
/// The 1571 track 0 sensor's default edge: it covers halftracks up to this one.
pub const SENSOR_EDGE: i8 = 5;
/// A sensor edge that covers every halftrack, and one that covers none.
pub const SENSOR_STUCK_ON: i8 = HT_MAX as i8;
pub const SENSOR_STUCK_OFF: i8 = HT_STOP as i8 - 1;
/// The spindle speeds a disk may turn at, which keep every revolution's cells few.
pub const RPM_MIN: f64 = 30.0;
pub const RPM_MAX: f64 = 3000.0;
/// The shortest period of the speed's wander, in seconds.
pub const WANDER_PERIOD_MIN: f64 = 1e-6;
const CLOCK_HZ: f64 = 16_000_000.0;
const ZONE_BOUNDARIES: [u8; 3] = [18, 25, 31];
const EXTRA_LEN: usize = 16 + Clock::SAVE_LEN + 8 + 2 + 8 + 8;

/// The density zone DOS formats whole track `track` at (3 is the fastest).
pub fn speed_zone(track: u8) -> u8 {
    3 - ZONE_BOUNDARIES.iter().filter(|&&b| b <= track).count() as u8
}

/// Cells per second at density `zone`.
pub fn bit_rate(zone: u8) -> f64 {
    CLOCK_HZ / (4 * (16 - zone as u32)) as f64
}

/// The cells of one revolution of a halftrack never written: its zone's density.
pub fn noise_cells(halftrack: u8, rpm: f64) -> usize {
    let zone = speed_zone((halftrack / 2).max(1));
    (bit_rate(zone) * 60.0 / rpm).round_ties_even() as usize
}

/// Why a spindle cannot turn at `rpm` with `wander` (amplitude rpm, period s), if it
/// cannot: the speed in [`RPM_MIN`, `RPM_MAX`] and always positive.
pub fn check_speed(rpm: f64, wander: (f64, f64)) -> Result<(), String> {
    if !(RPM_MIN..=RPM_MAX).contains(&rpm) {
        return Err(format!("{rpm} rpm is not {RPM_MIN} to {RPM_MAX}"));
    }
    let (amp, period) = wander;
    if !(amp.is_finite() && amp.abs() < rpm) {
        return Err(format!("a wander of {amp} rpm at {rpm} rpm"));
    }
    if !(period.is_finite() && period >= WANDER_PERIOD_MIN) {
        return Err(format!("a wander period of {period} s"));
    }
    Ok(())
}

/// Why `fraction` cannot be the index pulse's share of a turn, if it cannot.
pub fn check_index(fraction: f64) -> Result<(), String> {
    if (0.0..1.0).contains(&fraction) {
        Ok(())
    } else {
        Err(format!("an index fraction of {fraction}"))
    }
}

/// A splitmix64 step.
pub fn mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One side's halftrack: its cells, the weak ones, and whether it is part of the disk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Surface {
    pub cells: Vec<u8>,
    pub weak: Vec<u8>,
    /// Given with the disk or written since; a noise track is neither.
    pub real: bool,
}

/// Drive cycles against media time in [`UNIT_HZ`] units: the run of cycles at the current
/// clock from cycle `c0` (unit `u0`, `k` units a cycle) and the run before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub c0: u64,
    pub u0: u64,
    pub k: u64,
    pub prev: (u64, u64, u64),
}

impl Clock {
    /// A clock of `hz` from cycle 0.
    pub fn new(hz: u64) -> Self {
        let k = UNIT_HZ / hz;
        Clock {
            c0: 0,
            u0: 0,
            k,
            prev: (0, 0, k),
        }
    }

    /// The unit cycle `c` starts on.
    pub fn unit(&self, c: u64) -> u64 {
        if c >= self.c0 {
            self.u0 + (c - self.c0) * self.k
        } else {
            let (c0, u0, k) = self.prev;
            u0 + c.saturating_sub(c0) * k
        }
    }

    /// The clock in Hz from cycle `c` on.
    pub fn hz(&self, c: u64) -> u64 {
        UNIT_HZ / if c >= self.c0 { self.k } else { self.prev.2 }
    }

    /// The first cycle starting on or after unit `x`.
    pub fn cycle_at(&self, x: f64) -> u64 {
        let (c0, u0, k) = if x > self.u0 as f64 {
            (self.c0, self.u0, self.k)
        } else {
            self.prev
        };
        let mut c = c0 + ((x - u0 as f64) / k as f64).ceil().max(0.0) as u64;
        while (self.unit(c) as f64) < x {
            c += 1;
        }
        while c > 0 && self.unit(c - 1) as f64 >= x {
            c -= 1;
        }
        c
    }

    /// Run at `hz` from cycle `c` on.
    pub fn set(&mut self, c: u64, hz: u64) {
        let k = UNIT_HZ / hz;
        if c == self.c0 {
            self.k = k;
        } else if k != self.k {
            let u = self.unit(c);
            self.prev = (self.c0, self.u0, self.k);
            (self.c0, self.u0, self.k) = (c, u, k);
        }
    }

    pub const SAVE_LEN: usize = 6 * 8;

    pub fn save(&self, out: &mut Vec<u8>) {
        [
            self.c0,
            self.u0,
            self.k,
            self.prev.0,
            self.prev.1,
            self.prev.2,
        ]
        .put(out);
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        let [c0, u0, k, p0, p1, p2]: [u64; 6] = Wire::take(r);
        *self = Clock {
            c0,
            u0,
            k,
            prev: (p0, p1, p2),
        };
    }
}

/// Kinds of [`Mech::log`] records.
pub const LOG_BYTE: u8 = 0;
pub const LOG_SYNC: u8 = 1;
/// Bytes of one log record: kind, start and end media times (f64 microseconds), value.
pub const LOG_BYTES: usize = 1 + 8 + 8 + 4;

/// What a processed byte boundary does: the cell index past it, the latched byte, and the
/// cycle its BYTE READY reaches the CPU's SO pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Byte {
    pub end: u64,
    pub value: u8,
    pub so: u64,
}

/// The mechanism and its media.
#[derive(Clone, Debug)]
pub struct Mech {
    pub tracks: BTreeMap<(u8, u8), Surface>,
    pub rpm: f64,
    /// Sinusoidal speed variation: amplitude (rpm) and period (s).
    pub wander: (f64, f64),
    /// The part of a revolution the index hole covers its sensor for.
    pub index_fraction: f64,
    pub clock: Clock,
    pub seed: u64,
    pub write_protect: bool,
    pub halftrack: u8,
    pub side: u8,
    /// The 1571 track 0 sensor covers the head at halftracks up to this one.
    pub sensor_edge: i8,
    /// VIA2 port B's output pins as last applied.
    pub pins: u8,
    pub writing: bool,
    /// The byte the write shift register loads at the next boundary.
    pub wbyte: u8,
    active: bool,
    key: (u8, u8),
    n: u64,
    /// The next cell to pass the head, counted from cycle 0.
    k: u64,
    pos: u64,
    ones: u32,
    count: u32,
    shreg: u8,
    pub latch: u8,
    /// BYTE READY held until a disk port access on the 1571.
    pub ready: bool,
    /// The cycle the next byte boundary is due.
    pub due: u64,
    rng: u64,
    pub bumps: u32,
    pub inner_stops: u32,
    pub underruns: u32,
    /// An ORA write since write mode began, and since the last byte boundary.
    pub armed: bool,
    pub written: bool,
    /// Media time the current SYNC began, NaN outside one.
    sync_start: f64,
    /// Byte and SYNC records ([`LOG_BYTES`] each) while logging.
    pub log: Option<Vec<u8>>,
    /// Changes to the tracks so far: a write, a resample and a swap each move it on.
    pub media: u64,
}

impl Mech {
    pub fn new(
        tracks: BTreeMap<(u8, u8), Surface>,
        rpm: f64,
        seed: u64,
        write_protect: bool,
    ) -> Self {
        Mech {
            tracks,
            rpm,
            wander: (0.0, 1.0),
            index_fraction: INDEX_FRACTION,
            clock: Clock::new(CPU_HZ as u64),
            seed,
            write_protect,
            halftrack: 36,
            side: 0,
            sensor_edge: SENSOR_EDGE,
            pins: 0,
            writing: false,
            wbyte: 0xFF,
            active: false,
            key: (0, 0),
            n: 1,
            k: 0,
            pos: 0,
            ones: 0,
            count: 0,
            shreg: 0,
            latch: 0,
            ready: false,
            due: NEVER,
            rng: seed ^ 0x5745_414B,
            bumps: 0,
            inner_stops: 0,
            underruns: 0,
            armed: false,
            written: false,
            sync_start: f64::NAN,
            log: None,
            media: 0,
        }
    }

    pub fn motor(&self) -> bool {
        self.pins & PB_MOTOR != 0
    }

    /// The density PB5-6 select.
    pub fn zone(&self) -> u8 {
        self.pins >> 5 & 3
    }

    /// SYNC as the hardware raises it: read mode only.
    pub fn sync(&self) -> bool {
        !self.writing && self.ones >= SYNC_ONES
    }

    /// Port B's input pins: write protect sense (low when protected) and /SYNC.
    pub fn pb_pins(&self) -> u8 {
        let mut v = !(PB_WPS | PB_SYNC);
        if !self.write_protect {
            v |= PB_WPS;
        }
        if !self.sync() {
            v |= PB_SYNC;
        }
        v
    }

    /// Media time in microseconds at drive cycle `t`.
    pub fn now(&self, t: u64) -> f64 {
        self.clock.unit(t) as f64 * 0.5
    }

    /// Revolutions by media time `now`.
    pub fn turns_at(&self, now: f64) -> f64 {
        let (amp, period) = self.wander;
        let w = 2.0 * std::f64::consts::PI / (period * CPU_HZ);
        (self.rpm * now + amp * (1.0 - (w * now).cos()) / w) / (60.0 * CPU_HZ)
    }

    /// Media time by which the spindle has made `turns` revolutions.
    pub fn time_at(&self, turns: f64) -> f64 {
        let (amp, period) = self.wander;
        let w = 2.0 * std::f64::consts::PI / (period * CPU_HZ);
        let mut t = turns * 60.0 * CPU_HZ / self.rpm;
        for _ in 0..if amp != 0.0 { WANDER_NEWTON } else { 0 } {
            let rate = (self.rpm + amp * (w * t).sin()) / (60.0 * CPU_HZ);
            t -= (self.turns_at(t) - turns) / rate;
        }
        t
    }

    /// Revolutions since cycle 0, at drive cycle `t`.
    pub fn turns(&self, t: u64) -> f64 {
        self.turns_at(self.now(t))
    }

    fn cell_at(&self, t: u64) -> u64 {
        (self.turns(t) * self.n as f64 + CELL_EPS).floor() as u64
    }

    fn time_of(&self, cell: u64) -> f64 {
        self.time_at(cell as f64 / self.n as f64)
    }

    /// The first cycle starting at or after media time `time`.
    fn cycle_of(&self, time: f64) -> u64 {
        self.clock.cycle_at(time * 2.0)
    }

    fn record(&mut self, kind: u8, t0: f64, t1: f64, value: u32) {
        if let Some(log) = self.log.as_mut() {
            log.push(kind);
            log.extend(t0.to_le_bytes());
            log.extend(t1.to_le_bytes());
            log.extend(value.to_le_bytes());
        }
    }

    /// The surface at `key`, made from seeded noise when it has none.
    fn surface(&mut self, key: (u8, u8)) -> &mut Surface {
        let (rpm, seed) = (self.rpm, self.seed);
        self.tracks.entry(key).or_insert_with(|| {
            let n = noise_cells(key.1, rpm);
            let mut s = seed ^ (key.0 as u64) << 40 ^ (key.1 as u64) << 32;
            let mut cells = Vec::with_capacity(n);
            while cells.len() < n {
                let r = mix(&mut s);
                cells.extend((0..64).map(|i| (r >> i & 1) as u8).take(n - cells.len()));
            }
            Surface {
                cells,
                weak: Vec::new(),
                real: false,
            }
        })
    }

    fn retrack(&mut self, t: u64) {
        self.key = (self.side, self.halftrack);
        let key = self.key;
        let n = self.surface(key).cells.len().max(1) as u64;
        self.n = n;
        self.k = self.cell_at(t);
        self.pos = self.k % n;
        self.active = true;
    }

    /// Process every cell that has passed the head by cycle `t`, calling `on_byte` at each
    /// byte boundary.
    pub fn update(&mut self, t: u64, mut on_byte: impl FnMut(Byte)) {
        if !self.motor() {
            self.active = false;
            self.due = NEVER;
            return;
        }
        if !self.active || self.key != (self.side, self.halftrack) {
            self.retrack(t);
        }
        let end = self.cell_at(t);
        if end > self.k {
            self.cells(end, &mut on_byte);
        }
        self.due = self.cycle_of(self.time_of(self.k + 8 - self.count as u64));
    }

    fn so_cycle(&self, end: u64) -> u64 {
        let mut c = self.cycle_of(self.time_of(end));
        while self.cell_at(c) < end {
            c += 1;
        }
        c
    }

    fn cells(&mut self, end: u64, on_byte: &mut impl FnMut(Byte)) {
        while self.k < end {
            if let Some((end, value)) = self.run_cells(end) {
                self.latch = value;
                if self.log.is_some() {
                    let t = self.time_of(end);
                    self.record(LOG_BYTE, t, t, value as u32);
                }
                on_byte(Byte {
                    end,
                    value,
                    so: self.so_cycle(end),
                });
            }
        }
    }

    /// Process cells up to `end` or the first byte boundary: the boundary and its byte.
    fn run_cells(&mut self, end: u64) -> Option<(u64, u8)> {
        let n = self.n;
        let writing = self.writing;
        let (mut k, mut pos) = (self.k, self.pos);
        let (mut ones, mut count, mut shreg) = (self.ones, self.count, self.shreg);
        let mut rng = self.rng;
        let wbyte = self.wbyte;
        let key = self.key;
        let mut sync_start = self.sync_start;
        let (armed, mut written, mut under) = (self.armed, self.written, 0);
        self.media += writing as u64;
        let surf = self.surface(key);
        surf.real |= writing;
        let weak = !surf.weak.is_empty();
        let mut byte = None;
        let mut ended = None;
        while k < end && byte.is_none() && ended.is_none() {
            let p = pos as usize;
            if writing {
                surf.cells[p] = shreg >> 7;
                if weak {
                    surf.weak[p] = 0;
                }
                shreg <<= 1;
                count += 1;
                if count == 8 {
                    count = 0;
                    if armed && !written {
                        under += 1;
                    }
                    written = false;
                    shreg = wbyte;
                    byte = Some((k + 1, shreg));
                }
            } else {
                let mut b = surf.cells[p] & 1;
                if weak && surf.weak[p] != 0 {
                    b = (mix(&mut rng) & 1) as u8;
                }
                shreg = shreg << 1 | b;
                let held = if b != 0 {
                    ones += 1;
                    if ones >= SYNC_ONES && sync_start.is_nan() {
                        sync_start = f64::INFINITY;
                        ended = Some((k + 1, 0));
                    }
                    ones >= SYNC_ONES
                } else {
                    if !sync_start.is_nan() {
                        ended = Some((k + 1, ones));
                    }
                    sync_start = f64::NAN;
                    ones = 0;
                    false
                };
                if held {
                    count = 0;
                } else {
                    count += 1;
                    if count == 8 {
                        count = 0;
                        byte = Some((k + 1, shreg));
                    }
                }
            }
            k += 1;
            pos += 1;
            if pos == n {
                pos = 0;
            }
        }
        (self.k, self.pos) = (k, pos);
        (self.ones, self.count, self.shreg, self.rng) = (ones, count, shreg, rng);
        self.written = written;
        self.underruns += under;
        match ended {
            Some((at, 0)) if sync_start.is_infinite() => {
                self.sync_start = self.time_of(at);
            }
            Some((at, run)) => {
                if self.log.is_some() {
                    let t = self.time_of(at);
                    self.record(LOG_SYNC, self.sync_start, t, run);
                }
                self.sync_start = f64::NAN;
            }
            None => self.sync_start = sync_start,
        }
        byte
    }

    /// The cells under the head rescaled to the cell count of a revolution at the selected
    /// density, as entering write mode does.
    fn resample(&mut self, t: u64) {
        let n = (60.0 * bit_rate(self.zone()) / self.rpm).round_ties_even() as usize;
        let key = self.key;
        self.media += 1;
        let surf = self.surface(key);
        let old = surf.cells.len();
        if n != old && old > 0 {
            let pick = |v: &Vec<u8>| -> Vec<u8> { (0..n).map(|i| v[i * old / n]).collect() };
            surf.cells = pick(&surf.cells);
            if !surf.weak.is_empty() {
                surf.weak = pick(&surf.weak);
            }
        }
        surf.real = true;
        self.retrack(t);
    }

    /// Read mode (`false`) or write mode from cycle `t`.
    pub fn set_writing(&mut self, t: u64, writing: bool, on_byte: impl FnMut(Byte)) {
        if writing == self.writing {
            return;
        }
        self.update(t, on_byte);
        if writing && !self.writing && self.active {
            self.resample(t);
        }
        self.writing = writing;
    }

    /// Port B's output pins become `pins` on cycle `t`: motor, stepper phases, density.
    pub fn set_pins(&mut self, t: u64, pins: u8, mut on_byte: impl FnMut(Byte)) {
        if pins == self.pins {
            return;
        }
        self.update(t, &mut on_byte);
        let step = pins.wrapping_sub(self.pins) & PB_PHASE;
        if pins & PB_MOTOR != 0 && self.pins & PB_MOTOR == 0 {
            self.active = false;
            self.ones = 0;
            self.count = 0;
        }
        self.pins = pins;
        if step == 1 || step == 3 {
            let mut ht = self.halftrack as i32 + if step == 1 { 1 } else { -1 };
            let phase = (pins.wrapping_sub(PHASE_OFFSET) & PB_PHASE) as i32;
            if ht < HT_STOP {
                self.bumps += 1;
                ht = HT_STOP + ((phase - HT_STOP) & PB_PHASE as i32);
            } else if ht > HT_MAX {
                self.inner_stops += 1;
                ht = HT_MAX - ((HT_MAX - phase) & PB_PHASE as i32);
            }
            self.halftrack = ht as u8;
        }
        self.update(t, on_byte);
    }

    /// The head on side `side` from cycle `t`.
    pub fn set_side(&mut self, t: u64, side: u8, mut on_byte: impl FnMut(Byte)) {
        if side != self.side {
            self.update(t, &mut on_byte);
            self.side = side;
            self.update(t, on_byte);
        }
    }

    /// Put the head on `halftrack` without stepping, from cycle `t`.
    pub fn place(&mut self, t: u64, halftrack: u8, mut on_byte: impl FnMut(Byte)) {
        self.update(t, &mut on_byte);
        self.halftrack = halftrack.min(HT_MAX as u8);
        self.update(t, on_byte);
    }

    /// Whether the 1571's track 0 sensor covers the head.
    pub fn track0(&self) -> bool {
        self.halftrack as i16 <= self.sensor_edge as i16
    }

    /// Put the sensor's edge at `edge`, from [`SENSOR_STUCK_OFF`] to [`SENSOR_STUCK_ON`].
    pub fn set_sensor_edge(&mut self, edge: i8) -> Result<(), String> {
        if !(SENSOR_STUCK_OFF..=SENSOR_STUCK_ON).contains(&edge) {
            return Err(format!("a sensor edge of {edge}"));
        }
        self.sensor_edge = edge;
        Ok(())
    }

    /// Swap the media at cycle `t`: `change` alters the tracks, and the head reads on from
    /// the cell now under it, the shift register and SYNC kept.
    pub fn swap(&mut self, t: u64, mut on_byte: impl FnMut(Byte), change: impl FnOnce(&mut Self)) {
        self.update(t, &mut on_byte);
        change(self);
        self.media += 1;
        self.active = false;
        self.update(t, on_byte);
    }

    /// The index hole is under its sensor on cycle `t`, the motor turning.
    pub fn index(&self, t: u64) -> bool {
        self.motor() && self.turns(t) % 1.0 < self.index_fraction
    }

    pub const SAVE_LEN: usize =
        8 + 8 + 1 + 6 + 1 + 1 + 2 + 3 * 8 + 4 + 4 + 1 + 1 + 8 + 8 + 4 + EXTRA_LEN;

    /// The fixed-size state; the tracks are saved apart.
    pub fn save(&self, out: &mut Vec<u8>) {
        self.rpm.to_bits().put(out);
        self.seed.put(out);
        self.write_protect.put(out);
        [
            self.halftrack,
            self.side,
            self.pins,
            self.wbyte,
            self.key.0,
            self.key.1,
        ]
        .put(out);
        self.writing.put(out);
        self.active.put(out);
        // The edge as its offset from the default: a zero byte loads the default.
        [(self.sensor_edge - SENSOR_EDGE) as u8, self.ready as u8].put(out);
        [self.n, self.k, self.pos].put(out);
        self.ones.put(out);
        self.count.put(out);
        self.shreg.put(out);
        self.latch.put(out);
        self.due.put(out);
        self.rng.put(out);
        self.bumps.put(out);
        [self.wander.0.to_bits(), self.wander.1.to_bits()].put(out);
        self.clock.save(out);
        [self.inner_stops, self.underruns].put(out);
        [self.armed, self.written].put(out);
        self.sync_start.to_bits().put(out);
        self.index_fraction.to_bits().put(out);
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        self.rpm = f64::from_bits(u64::take(r));
        self.seed = u64::take(r);
        self.write_protect = bool::take(r);
        let [ht, side, pins, wbyte, k0, k1]: [u8; 6] = Wire::take(r);
        (self.halftrack, self.side, self.pins, self.wbyte) = (ht, side, pins, wbyte);
        self.key = (k0, k1);
        self.writing = bool::take(r);
        self.active = bool::take(r);
        let [edge, ready]: [u8; 2] = Wire::take(r);
        self.ready = ready != 0;
        self.sensor_edge = (edge as i8).wrapping_add(SENSOR_EDGE);
        [self.n, self.k, self.pos] = Wire::take(r);
        self.ones = u32::take(r);
        self.count = u32::take(r);
        self.shreg = u8::take(r);
        self.latch = u8::take(r);
        self.due = u64::take(r);
        self.rng = u64::take(r);
        self.bumps = u32::take(r);
        let [a, p]: [u64; 2] = Wire::take(r);
        self.wander = (f64::from_bits(a), f64::from_bits(p));
        self.clock.load(r);
        [self.inner_stops, self.underruns] = Wire::take(r);
        [self.armed, self.written] = Wire::take(r);
        self.sync_start = f64::from_bits(u64::take(r));
        self.index_fraction = f64::from_bits(u64::take(r));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gcr_track(bytes: &[u8], n: usize) -> Vec<u8> {
        let mut cells: Vec<u8> = bytes
            .iter()
            .flat_map(|b| (0..8).rev().map(move |i| b >> i & 1))
            .collect();
        cells.resize(n, 0x01);
        cells
    }

    fn mech_with(cells: Vec<u8>) -> Mech {
        let mut tracks = BTreeMap::new();
        tracks.insert(
            (0, 36),
            Surface {
                cells,
                weak: Vec::new(),
                real: true,
            },
        );
        Mech::new(tracks, 300.0, 1, false)
    }

    #[test]
    fn zones_and_noise() {
        assert_eq!(
            [1, 17, 18, 24, 25, 30, 31, 40].map(speed_zone),
            [3, 3, 2, 2, 1, 1, 0, 0]
        );
        assert_eq!(noise_cells(2, 300.0), 61538);
        assert_eq!(noise_cells(0, 300.0), 61538);
        assert_eq!(noise_cells(70, 300.0), 50000);
        let mut m = mech_with(vec![1; 8]);
        let a = m.surface((0, 70)).cells.clone();
        let mut m2 = mech_with(vec![1; 8]);
        assert_eq!(a, m2.surface((0, 70)).cells);
        let ones = a.iter().map(|&c| c as usize).sum::<usize>();
        assert!(ones > 20_000 && ones < 30_000);
        assert!(!m.tracks[&(0, 70)].real);
    }

    #[test]
    fn reads_bytes_and_sync() {
        let mut data = vec![0x55u8, 0xFF, 0xFF, 0x52, 0x94];
        data.extend([0x55; 10]);
        let mut m = mech_with(gcr_track(&data, 2000));
        let mut seen = Vec::new();
        m.set_pins(0, PB_MOTOR, |b| seen.push(b));
        assert!(seen.is_empty() && m.active);
        let t_rev = 200_000;
        let mut sync_seen = false;
        for t in (0..t_rev).step_by(3) {
            m.update(t, |b| seen.push(b));
            sync_seen |= m.sync();
            if seen.len() > 4 {
                break;
            }
        }
        assert!(sync_seen);
        let values: Vec<u8> = seen.iter().map(|b| b.value).collect();
        assert_eq!(values, [0x55, 0xFF, 0x52, 0x94, 0x55]);
        for b in &seen {
            assert!(b.so as f64 >= m.time_of(b.end));
            assert!(m.cell_at(b.so) >= b.end);
        }
        assert_eq!(m.pb_pins() & PB_WPS, PB_WPS);
    }

    #[test]
    fn steps_halftracks_against_the_stops() {
        let mut m = mech_with(vec![0; 16]);
        m.pins = (36 + PHASE_OFFSET) & PB_PHASE;
        for phase in [1u8, 0, 3, 2] {
            m.set_pins(0, phase, |_| {});
        }
        assert_eq!(m.halftrack, 32);
        for k in 0..200u8 {
            m.set_pins(0, (m.pins + 3) & 3, |_| {});
            let _ = k;
        }
        assert!(m.halftrack < 4 && m.bumps > 0);
        assert_eq!((m.halftrack + PHASE_OFFSET) & 3, m.pins & 3);
        for _ in 0..200 {
            m.set_pins(0, (m.pins + 1) & 3, |_| {});
        }
        assert!(m.halftrack as i32 > HT_MAX - 4);
        m.place(0, 200, |_| {});
        assert_eq!(m.halftrack as i32, HT_MAX);
    }

    #[test]
    fn writes_at_the_selected_density() {
        let mut m = mech_with(vec![0; 1000]);
        m.set_pins(0, PB_MOTOR | 0x60, |_| {});
        m.wbyte = 0xA5;
        m.set_writing(10, true, |_| {});
        assert_eq!(m.tracks[&(0, 36)].cells.len(), 61538);
        let mut bytes = 0;
        m.update(5000, |b| {
            bytes += 1;
            assert_eq!(b.value, 0xA5);
        });
        assert!(bytes > 100);
        assert!(!m.sync());
        m.set_writing(5000, false, |_| {});
        let cells = &m.tracks[&(0, 36)].cells;
        let at = cells.windows(8).position(|w| w == [1, 0, 1, 0, 0, 1, 0, 1]);
        assert!(at.is_some());
        assert!(m.tracks[&(0, 36)].real);
    }

    #[test]
    fn weak_cells_read_random_and_motor_stops() {
        let mut m = mech_with(vec![0; 64]);
        m.tracks.get_mut(&(0, 36)).unwrap().weak = vec![1; 64];
        m.set_pins(0, PB_MOTOR, |_| {});
        let mut seen = Vec::new();
        m.update(100_000, |b| seen.push(b.value));
        assert!(seen.iter().any(|&v| v != 0));
        m.set_pins(100_000, 0, |_| {});
        assert_eq!(m.due, NEVER);
        let mut out = Vec::new();
        m.save(&mut out);
        assert_eq!(out.len(), Mech::SAVE_LEN);
        let mut m2 = mech_with(vec![]);
        m2.load(&mut &out[..]);
        let mut again = Vec::new();
        m2.save(&mut again);
        assert_eq!(out, again);
        assert!(m.index(0) == m.motor());
    }

    #[test]
    fn log_records_bytes_and_syncs_and_underruns_count() {
        let mut cells = vec![0u8; 2000];
        cells[100..112].fill(1);
        let mut m = mech_with(cells);
        m.log = Some(Vec::new());
        m.set_pins(0, PB_MOTOR, |_| {});
        m.update(100_000, |_| {});
        let log = m.log.take().expect("a log");
        assert_eq!(log.len() % LOG_BYTES, 0);
        let kinds: Vec<u8> = log.chunks(LOG_BYTES).map(|r| r[0]).collect();
        assert!(kinds.contains(&LOG_BYTE) && kinds.contains(&LOG_SYNC));
        let sync = log
            .chunks(LOG_BYTES)
            .find(|r| r[0] == LOG_SYNC)
            .expect("a sync");
        let f = |i: usize| f64::from_le_bytes(sync[i..i + 8].try_into().expect("8"));
        assert!(f(9) > f(1) && u32::from_le_bytes(sync[17..21].try_into().expect("4")) >= 12);
        m.armed = true;
        m.set_writing(100_000, true, |_| {});
        m.update(101_000, |_| {});
        assert!(m.underruns > 0);
    }

    #[test]
    fn wander_and_clock_keep_time_consistent() {
        let mut m = mech_with(vec![0; 1000]);
        let plain = m.turns(1_100_000);
        m.wander = (3.0, 0.5);
        assert!((m.turns(1_100_000) - plain).abs() > 1e-6);
        for x in [0.1, 1.0, 7.25] {
            assert!((m.turns_at(m.time_at(x)) - x).abs() < 1e-9);
        }
        m.clock.set(1000, 2_000_000);
        assert_eq!(m.clock.hz(1001), 2_000_000);
        assert_eq!(m.clock.unit(1002) - m.clock.unit(1001), 1);
        assert_eq!(m.clock.cycle_at(m.clock.unit(5000) as f64), 5000);
        let mut out = Vec::new();
        m.clock.save(&mut out);
        let mut c = Clock::new(1);
        c.load(&mut &out[..]);
        assert_eq!(c, m.clock);
        m.place(0, 1, |_| {});
        m.set_pins(10, PB_MOTOR, |_| {});
        for k in 0..200u64 {
            m.set_pins(20 + k * 4, PB_MOTOR | (k as u8 + 1) & 3, |_| {});
        }
        assert!(m.inner_stops > 0);
    }
}
