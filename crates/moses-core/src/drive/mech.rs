//! The disk mechanism: a spindle turning the tracks under the head, the stepper, the GCR
//! read and write shift registers, SYNC and BYTE READY.
//!
//! Cell `j` of an `n`-cell track passes the head at turn `j / n` (the index at cell 0),
//! the turn at drive cycle `t` being `rpm * t / 60e6`; the arithmetic is nybulah's
//! `simdisk.Media` in f64, step for step, so the cells a cycle reaches agree with it.
//! Reading follows the track's own cell rate and writing the density VIA2 PB5-6 selects.
//! Ten ones in a row hold the bit counter in SYNC; otherwise each eighth cell latches a
//! byte and pulses BYTE READY. Work happens only when asked, up to the cycle asked for.

use std::collections::BTreeMap;

use crate::wire::Wire;

use super::via::NEVER;

pub const CPU_HZ: f64 = 1_000_000.0;
pub const CELL_EPS: f64 = 1e-6;
pub const SYNC_ONES: u32 = 10;
pub const HT_STOP: i32 = 0;
pub const HT_MAX: i32 = 84;
pub const PHASE_OFFSET: u8 = 2;
pub const PB_PHASE: u8 = 0x03;
pub const PB_MOTOR: u8 = 0x04;
pub const PB_WPS: u8 = 0x10;
pub const PB_SYNC: u8 = 0x80;
const CLOCK_HZ: f64 = 16_000_000.0;
const ZONE_BOUNDARIES: [u8; 3] = [18, 25, 31];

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
    pub seed: u64,
    pub write_protect: bool,
    pub halftrack: u8,
    pub side: u8,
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
    /// The cycle the next byte boundary is due.
    pub due: u64,
    rng: u64,
    pub bumps: u32,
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
            seed,
            write_protect,
            halftrack: 36,
            side: 0,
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
            due: NEVER,
            rng: seed ^ 0x5745_414B,
            bumps: 0,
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

    /// Revolutions since cycle 0.
    pub fn turns(&self, t: u64) -> f64 {
        self.rpm * t as f64 / (60.0 * CPU_HZ)
    }

    fn cell_at(&self, t: u64) -> u64 {
        (self.turns(t) * self.n as f64 + CELL_EPS).floor() as u64
    }

    fn time_of(&self, cell: u64) -> f64 {
        cell as f64 / self.n as f64 * 60.0 * CPU_HZ / self.rpm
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
        self.due = self.time_of(self.k + 8 - self.count as u64).ceil() as u64;
    }

    fn so_cycle(&self, end: u64) -> u64 {
        let mut c = self.time_of(end).ceil() as u64;
        while self.cell_at(c) < end {
            c += 1;
        }
        c
    }

    fn cells(&mut self, end: u64, on_byte: &mut impl FnMut(Byte)) {
        while self.k < end {
            if let Some((end, value)) = self.run_cells(end) {
                self.latch = value;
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
        let surf = self.surface(key);
        surf.real |= writing;
        let weak = !surf.weak.is_empty();
        let mut byte = None;
        while k < end && byte.is_none() {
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
                    ones >= SYNC_ONES
                } else {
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
        byte
    }

    /// The cells under the head rescaled to the cell count of a revolution at the selected
    /// density, as entering write mode does.
    fn resample(&mut self, t: u64) {
        let n = (60.0 * bit_rate(self.zone()) / self.rpm).round_ties_even() as usize;
        let key = self.key;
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

    /// The index hole is under its sensor on cycle `t`, the motor turning.
    pub fn index(&self, t: u64, fraction: f64) -> bool {
        self.motor() && self.turns(t) % 1.0 < fraction
    }

    pub const SAVE_LEN: usize = 8 + 8 + 1 + 6 + 1 + 1 + 2 + 3 * 8 + 4 + 4 + 1 + 1 + 8 + 8 + 4;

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
        [0u8; 2].put(out);
        [self.n, self.k, self.pos].put(out);
        self.ones.put(out);
        self.count.put(out);
        self.shreg.put(out);
        self.latch.put(out);
        self.due.put(out);
        self.rng.put(out);
        self.bumps.put(out);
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
        let _: [u8; 2] = Wire::take(r);
        [self.n, self.k, self.pos] = Wire::take(r);
        self.ones = u32::take(r);
        self.count = u32::take(r);
        self.shreg = u8::take(r);
        self.latch = u8::take(r);
        self.due = u64::take(r);
        self.rng = u64::take(r);
        self.bumps = u32::take(r);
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
        assert!(m.index(0, 0.02) == m.motor());
    }
}
