//! Drives on their own wires with the host end of the bus: the drives as the cores of one
//! system, the first leading, and the host as a source that is not a core.
//!
//! The wires keep nanosecond ticks, so host changes land between drive cycles: a last core
//! clocked at [`HOST_HZ`] that never runs sets them, as a core's own clocks must all keep
//! its mid-cycle access point on a tick. Each drive reaches the wires mid-cycle, released CLK,
//! DATA and SRQ may rise slowly, and port B's bus reads may jitter. A run that stops on a
//! drive's own lines watches the private copies it holds (`iec::own`).

use jennings_core::{Core, System, Wires};

use super::{Drive, Stop, IEC_LINES, LINE_BYTES};
use crate::bus::{set_rise, ticks};
use crate::iec::{self, ACK_MASK, ATN, CLK, DATA, RESET, SRQ};

/// Leader cycles between catch-ups.
pub const QUANTUM: u64 = 20_000;
/// The host's clock: the wires' ticks are nanoseconds.
pub const HOST_HZ: u64 = 1_000_000_000;
/// Ticks per microsecond.
pub const TICKS_US: f64 = (HOST_HZ / 1_000_000) as f64;
const IEC_MASK: u32 = (1 << IEC_LINES) - 1;
/// Ticks of drives kept behind the slowest drive: a drive samples the bus from its last
/// sample, at most a cycle and a half back.
const HISTORY: u64 = 4_000;
/// Drive cycles past which a limit is no limit: their ticks stay in range.
pub(super) const FOREVER: u64 = 1 << 50;
/// Ticks short of a time asked for that a run goes in one go; past them it checks each
/// instruction against that time.
const UNTIL_MARGIN: u64 = 24_000;
/// A fenced follower can be parked one instruction behind the leader at 1 MHz.
const MAX_INSTRUCTION: u64 = 8_000;
/// The lines only the host drives, as they stand.
const HOST_ONLY: u32 = 1 << ATN | 1 << RESET;
const COPIED: [u32; 3] = [CLK, DATA, SRQ];

/// The private lines the host holds with its lines `low` held: CLK, DATA and SRQ's copies,
/// and every acknowledge line while ATN is released.
fn host_extra(low: u32) -> u32 {
    let copies = COPIED
        .iter()
        .filter(|&&l| low >> l & 1 != 0)
        .fold(0, |m, &l| m | 1 << iec::host(l));
    copies | if low >> ATN & 1 == 0 { ACK_MASK } else { 0 }
}

/// Every line the host drives.
const HOST_MASK: u32 = IEC_MASK | ACK_MASK | 0b111 << iec::HOST;
const CONFIG_MAGIC: &[u8; 4] = b"VMS1";

/// A clock parked at a cycle boundary without running a CPU.
struct Clock(u64, u64);

impl Core for Clock {
    fn hz(&self) -> u64 {
        self.0
    }

    fn cycles(&self) -> u64 {
        self.1
    }

    fn run(&mut self, _until: u64, _wires: &Wires) -> u64 {
        self.cycles()
    }

    fn save(&mut self, _out: &mut Vec<u8>) {}

    fn load(&mut self, state: &[u8]) -> Result<(), &'static str> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("a clock core holds no state")
        }
    }
}

/// Drives and the host end of their bus.
pub struct Standalone {
    pub drives: Vec<Drive>,
    host: u32,
    /// Each drive's trace rows of the host's changes.
    host_trace: Vec<Vec<u8>>,
    rise_us: f64,
    /// Each drive's read jitter (µs) and seed.
    jitter: Vec<(f64, u64)>,
    wires: Box<Wires>,
}

impl Standalone {
    /// One drive and the host.
    pub fn new(drive: Drive) -> Self {
        Self::join(vec![drive], 0.0).expect("one drive")
    }

    /// `drives` on one bus from their cycle 0, the first leading, released lines rising for
    /// `rise_us`.
    pub fn join(mut drives: Vec<Drive>, rise_us: f64) -> Result<Self, String> {
        if drives.is_empty() || drives.len() > iec::SLOTS as usize {
            return Err(format!("{} drives on one bus", drives.len()));
        }
        let clocks: Vec<Vec<u64>> = drives
            .iter()
            .map(|d| d.model().clocks())
            .chain(std::iter::once(vec![HOST_HZ]))
            .collect();
        let slices: Vec<&[u64]> = clocks.iter().map(Vec::as_slice).collect();
        let wires = Wires::with_clocks(&slices).map_err(str::to_string)?;
        set_rise(&wires, rise_us);
        wires.set_history(HISTORY + if drives.len() > 1 { MAX_INSTRUCTION } else { 0 });
        let host = wires.add_source();
        wires.schedule(host, None, &[(0, host_extra(0))], HOST_MASK)?;
        for (i, d) in drives.iter_mut().enumerate() {
            wires.set_access(i as u32, 1, 2)?;
            d.connect_slot(&wires, i as u32, i as u32, true);
        }
        let n = drives.len();
        Ok(Standalone {
            drives,
            host,
            host_trace: vec![Vec::new(); n],
            rise_us,
            jitter: vec![(0.0, 0); n],
            wires,
        })
    }

    /// The drives, back off the wires.
    pub fn split(self) -> Vec<Drive> {
        let mut drives = self.drives;
        for d in &mut drives {
            d.disconnect();
        }
        drives
    }

    fn system(&mut self, fence: Option<u64>) -> System<'_> {
        self.system_at(fence, None)
    }

    fn system_at(&mut self, fence: Option<u64>, parked: Option<u64>) -> System<'_> {
        let cores: Vec<Box<dyn Core + '_>> = self
            .drives
            .iter_mut()
            .enumerate()
            .map(|(i, d)| {
                if let (0, Some(c)) = (i, parked) {
                    return Box::new(Clock(d.hz(), c)) as Box<dyn Core>;
                }
                Box::new(super::DriveCore {
                    d,
                    index: i as u32,
                    fence: fence.filter(|_| i != 0).map(|t| (&*self.wires, t)),
                }) as Box<dyn Core>
            })
            .chain(std::iter::once(
                Box::new(Clock(HOST_HZ, u64::MAX / 4)) as Box<dyn Core>
            ))
            .collect();
        System::new(&self.wires, cores, QUANTUM).expect("cores on their wires")
    }

    /// The tick drive `i`'s next instruction starts on.
    pub fn tick(&self, i: usize) -> u64 {
        self.wires.tick_of(i, self.drives[i].cpu().cycles)
    }

    /// The tick drive `i`'s cycle `cycles` starts on, as far as ticks reach.
    pub(crate) fn tick_at(&self, i: usize, cycles: u64) -> u64 {
        self.wires.tick_of(i, cycles.min(FOREVER))
    }

    /// The tick drive `i` reaches the wires on in its current cycle: when it sees the bus now.
    pub fn seen(&self, i: usize) -> u64 {
        self.wires.access_tick(i, self.drives[i].cpu().cycles)
    }

    /// The tick the leader's next instruction starts on: the host's now.
    pub fn now(&self) -> u64 {
        self.tick(0)
    }

    /// Has any completed cycle sampled the wires at or after `at`?
    pub fn sampled_since(&self, at: u64) -> bool {
        self.drives.iter().enumerate().any(|(i, d)| {
            let cycles = d.cpu().cycles;
            cycles > 0 && self.wires.access_tick(i, cycles - 1) >= at
        })
    }

    /// Run every drive to its first instruction boundary at or after tick `limit`, or until
    /// a line in `mask` changes: the tick of the change. A change the run went past, as
    /// when an instruction that starts before `limit` makes it after `limit`, counts.
    pub(crate) fn run_ticks(&mut self, mask: u32, limit: u64) -> Option<u64> {
        self.run_step(mask, limit, None)
    }

    fn run_step(&mut self, mask: u32, limit: u64, fence: Option<u64>) -> Option<u64> {
        if self.now() >= limit && mask == 0 {
            return None;
        }
        let from = self.now();
        let base = self.wires.low_at(from) & mask;
        if let Some(t) = self.system(fence).run_until(mask, limit) {
            return Some(t);
        }
        self.changed_since(mask, base, from, self.now())
    }

    fn changed_since(&self, mask: u32, base: u32, from: u64, now: u64) -> Option<u64> {
        if mask == 0 {
            return None;
        }
        if self.wires.low_at(from) & mask != base {
            return Some(from);
        }
        let mut t = from;
        while let Some(e) = self.wires.next_event(t).filter(|&e| e <= now) {
            if self.wires.low_at(e) & mask != base {
                return Some(e);
            }
            t = e;
        }
        None
    }

    /// Run `cycles` of drive `i`'s cycles, every drive to its first instruction boundary at
    /// or after that time.
    pub fn run_drive(&mut self, i: usize, cycles: u64) {
        if i == 0 {
            self.system(None).run(cycles.min(FOREVER));
            return;
        }
        let limit = self.tick_at(i, self.drives[i].cpu().cycles.saturating_add(cycles));
        self.run_ticks(0, limit);
    }

    /// Run `cycles` of the leader's cycles.
    pub fn run(&mut self, cycles: u64) {
        self.run_drive(0, cycles);
    }

    /// Run until one of the drives `watch` changes a line in `mask` that it drives (as `iec`
    /// numbers them), every drive stopping at its first instruction boundary at or after the
    /// change; or until one of them halts from a `call`, or `limit` cycles of the first of
    /// them pass. Runs at least one instruction unless every one watched is halted or
    /// `limit` is 0. Why it stopped and the first one's cycle count.
    pub fn run_until_of(&mut self, watch: &[usize], mask: u32, limit: u64) -> (Stop, u64) {
        self.run_until_at(watch, mask, limit, None)
    }

    /// [`Standalone::run_until_of`], also stopping ([`Stop::Until`]) before any drive's
    /// next instruction could reach the wires (an access or a line poll, at its access
    /// point) at or after tick `until` (`run_fenced`); it may then run no instruction.
    pub fn run_until_at(
        &mut self,
        watch: &[usize],
        mask: u32,
        limit: u64,
        until: Option<u64>,
    ) -> (Stop, u64) {
        let first = watch[0];
        let start = self.drives[first].cpu().cycles;
        if watch.iter().all(|&i| self.drives[i].halted()) {
            return (Stop::Halted, start);
        }
        if limit == 0 {
            return (Stop::Limit, start);
        }
        let halted: Vec<bool> = watch.iter().map(|&i| self.drives[i].halted()).collect();
        let bits = watch
            .iter()
            .fold(0, |m, &i| m | iec::own_mask(i as u32, mask));
        let end = self.tick_at(first, start.saturating_add(limit));
        let (changed, fenced) = match until {
            Some(u) => {
                let (changed, fenced) = self.run_fenced(bits, end, u);
                (changed.is_some(), fenced)
            }
            None => (self.run_ticks(bits, end).is_some(), false),
        };
        let cycles = self.drives[first].cpu().cycles;
        let newly = watch
            .iter()
            .zip(halted)
            .any(|(&i, h)| !h && self.drives[i].halted());
        let why = if newly {
            Stop::Halted
        } else if changed {
            Stop::Changed
        } else if fenced {
            Stop::Until
        } else {
            Stop::Limit
        };
        (why, cycles)
    }

    /// Run every drive to tick `end` or, the leader exactly, to its last instruction
    /// boundary from which the next instruction's last cycle reaches the wires before tick
    /// `until`, the others catching up only while their accesses also precede
    /// that tick: whether `until` stopped it first.
    pub(crate) fn fence_leader(&mut self, end: u64, until: u64) -> bool {
        self.run_fenced(0, end, until).1
    }

    /// [`Standalone::fence_leader`], also stopping as [`Standalone::run_ticks`] does when a
    /// line of `mask` changes: the tick of the change, and whether `until` stopped it.
    pub(crate) fn change_before(&mut self, mask: u32, end: u64, until: u64) -> (Option<u64>, bool) {
        self.run_fenced(mask, end, until)
    }

    fn run_fenced(&mut self, bits: u32, end: u64, until: u64) -> (Option<u64>, bool) {
        let early = until.saturating_sub(UNTIL_MARGIN).min(end);
        if self.now() < early {
            if let Some(t) = self.run_ticks(bits, early) {
                return (Some(t), false);
            }
        }
        loop {
            if self.now() >= end {
                return (None, false);
            }
            let c = self.drives[0].cpu().cycles;
            let span = self.drives[0].next_span();
            if self.wires.access_tick(0, c + span - 1) >= until {
                let next = (1..self.drives.len())
                    .filter(|&i| {
                        let d = &self.drives[i];
                        self.wires
                            .access_tick(i, d.cpu().cycles + d.next_span() - 1)
                            < until
                    })
                    .map(|i| self.tick(i))
                    .min();
                if let Some(from) = next {
                    // A parked leader supplies the catch-up time without executing the
                    // instruction that crosses the fence. Each peer still checks its span.
                    let base = self.wires.low_at(from) & bits;
                    self.system_at(Some(until), Some(c + span))
                        .run_until(0, until);
                    if let Some(t) = self.changed_since(bits, base, from, until.saturating_sub(1)) {
                        return (Some(t), false);
                    }
                }
                return (None, true);
            }
            let step = self.tick_at(0, c + 1);
            if let Some(t) = self.run_step(bits, step, Some(until)) {
                return (Some(t), false);
            }
        }
    }

    /// Run the drives `watch` until the bus lines in `mask` read `low` held low, rise
    /// included, as the first of them sees the bus ([`Stop::Reached`]); or until one of them
    /// halts from a `call`, `limit` cycles of the first pass, or (as `run_until_at`) before
    /// tick `until`. A level that a bus event (a host change, a rise ending) brings stops the
    /// drives as `until` would at its tick. Why it stopped, the first one's cycle count, and
    /// the tick it read the bus at last (no earlier than the first one's) and the lines
    /// then low.
    pub fn wait_low(
        &mut self,
        watch: &[usize],
        mask: u32,
        low: u32,
        limit: u64,
        until: Option<u64>,
    ) -> (Stop, u64, u64, u32) {
        let first = watch[0];
        let (bits, want) = (mask & IEC_MASK, low & mask & IEC_MASK);
        let end = self.drives[first].cpu().cycles.saturating_add(limit);
        let mut cursor = 0;
        loop {
            let cycles = self.drives[first].cpu().cycles;
            let at = self.seen(first).max(cursor);
            let now = self.bus_low(at);
            if now & bits == want {
                return (Stop::Reached, cycles, at, now);
            }
            if until.is_some_and(|u| at >= u) {
                return (Stop::Until, cycles, at, now);
            }
            if cycles >= end {
                return (Stop::Limit, cycles, at, now);
            }
            let fence = match (self.wires.next_event(at), until) {
                (Some(e), Some(u)) => Some(e.min(u)),
                (e, u) => e.or(u),
            };
            match self.run_until_at(watch, bits, end - cycles, fence) {
                (Stop::Halted, c) => {
                    let seen = self.seen(first);
                    return (Stop::Halted, c, seen, self.bus_low(seen));
                }
                (Stop::Until, _) => cursor = fence.expect("a fence"),
                _ => {}
            }
        }
    }

    /// The first tick, from the leader's now, after which no change already made or
    /// scheduled on the wires, rise included, can change a line.
    pub fn settled(&self) -> u64 {
        let mut t = self.now();
        while let Some(e) = self.wires.next_event(t) {
            t = e;
        }
        t
    }

    /// [`Standalone::run_until_of`] watching every drive.
    pub fn run_until(&mut self, mask: u32, limit: u64) -> (Stop, u64) {
        let all: Vec<usize> = (0..self.drives.len()).collect();
        self.run_until_of(&all, mask, limit)
    }

    /// The host pulls `line` low (`true`) or releases it from tick `at` (None: now); a
    /// change before its last change of the line lands on that one.
    pub fn set_line(&mut self, line: u32, low: bool, at: Option<u64>) {
        let at = at.unwrap_or_else(|| self.now());
        let was = self.host_low(at);
        let held = if low {
            was | 1 << line
        } else {
            was & !(1 << line)
        };
        if held == was {
            return;
        }
        let w = &self.wires;
        let lines = 1 << line | host_extra(held) ^ host_extra(was);
        let mut m = lines;
        while m != 0 {
            let l = m.trailing_zeros();
            let now_low = (held | host_extra(held)) >> l & 1 != 0;
            w.drive_source(self.host, l, now_low, at).expect("a line");
            m &= m - 1;
        }
        self.trace_host(at);
    }

    /// The host holds exactly the lines in `low` low from tick `at` (None: now), one bit
    /// per line below [`IEC_LINES`].
    pub fn set_host_low(&mut self, low: u32, at: Option<u64>) {
        let at = at.unwrap_or_else(|| self.now());
        let mut m = (low ^ self.host_low(at)) & IEC_MASK;
        while m != 0 {
            let line = m.trailing_zeros();
            self.set_line(line, low >> line & 1 != 0, Some(at));
            m &= m - 1;
        }
    }

    /// Replace the host's changes after tick `after` (None: every change) with `changes`,
    /// `(tick, lines held low)`, each no earlier than the last change of its line.
    pub fn schedule(&mut self, after: Option<u64>, changes: &[(u64, u32)]) -> Result<(), String> {
        let full: Vec<(u64, u32)> = changes
            .iter()
            .map(|&(t, low)| (t, low & IEC_MASK | host_extra(low & IEC_MASK)))
            .collect();
        self.wires
            .schedule(self.host, after, &full, HOST_MASK)
            .map_err(str::to_string)?;
        for &(t, _) in changes {
            self.trace_host(t);
        }
        Ok(())
    }

    /// A host change at tick `at` in each tracing drive's line trace.
    fn trace_host(&mut self, at: u64) {
        let low = self.bus_low(at) as u8;
        for (i, d) in self.drives.iter().enumerate() {
            if !d.tracing() {
                continue;
            }
            let (c, now) = (d.cpu().cycles, self.tick(i));
            let k = self.wires.ticks_per_cycle(i);
            let cycle = if at >= now {
                c + (at - now).div_ceil(k)
            } else {
                c.saturating_sub((now - at) / k)
            };
            self.host_trace[i].extend(cycle.to_le_bytes());
            self.host_trace[i].push(low);
        }
    }

    /// The lines the host holds low at tick `at`.
    pub fn host_low(&self, at: u64) -> u32 {
        let low = self.wires.low_at(at);
        COPIED
            .iter()
            .fold(low & HOST_ONLY, |m, &l| m | (low >> iec::host(l) & 1) << l)
    }

    /// The lines low on the bus at tick `at`, rise included, with the serial port
    /// changes each drive makes before `at` that its run has not reached yet.
    pub fn bus_low(&self, at: u64) -> u32 {
        let ahead: Vec<(usize, u64)> = (0..self.drives.len())
            .filter_map(|i| {
                let from = self.drives[i].schedule_ahead(|c| self.tick_at(i, c) <= at)?;
                Some((i, from))
            })
            .collect();
        let low = self.wires.low_at(at) & IEC_MASK;
        for (i, from) in ahead {
            self.drives[i].unschedule_ahead(from);
        }
        low
    }

    /// Released CLK, DATA and SRQ read low `rise_us` more.
    pub fn set_rise(&mut self, rise_us: f64) {
        self.rise_us = rise_us;
        set_rise(&self.wires, rise_us);
    }

    pub fn rise_us(&self) -> f64 {
        self.rise_us
    }

    /// Drive `i`'s port B bus reads jitter uniformly over `±jitter_us`, from `seed`.
    pub fn set_jitter(&mut self, i: usize, jitter_us: f64, seed: u64) -> Result<(), String> {
        let t = (jitter_us * TICKS_US).round().max(0.0) as u64;
        self.wires
            .set_jitter(i as u32, t, seed)
            .map_err(str::to_string)?;
        self.jitter[i] = (jitter_us, seed);
        Ok(())
    }

    pub fn jitter(&self, i: usize) -> (f64, u64) {
        self.jitter[i]
    }

    /// `us` microseconds in ticks.
    pub fn ticks(&self, us: f64) -> u64 {
        ticks(&self.wires, us)
    }

    pub fn set_trace(&mut self, i: usize, on: bool) {
        self.drives[i].set_trace(on);
        if !on {
            self.host_trace[i].clear();
        }
    }

    /// Drive `i`'s instruction and access traces, and the line trace with the host's changes
    /// merged in cycle order.
    pub fn take_trace(&mut self, i: usize) -> super::Trace {
        let mut t = self.drives[i].take_trace();
        let host = std::mem::take(&mut self.host_trace[i]);
        let mut rows: Vec<&[u8]> = t
            .lines
            .chunks(LINE_BYTES)
            .chain(host.chunks(LINE_BYTES))
            .collect();
        rows.sort_by_key(|r| u64::from_le_bytes(r[..8].try_into().expect("8")));
        t.lines = rows.concat();
        t
    }

    /// The whole state: the rise and jitter settings, every drive and the wires.
    pub fn save(&mut self) -> Vec<u8> {
        let mut out = CONFIG_MAGIC.to_vec();
        out.extend(self.rise_us.to_le_bytes());
        for &(j, seed) in &self.jitter {
            out.extend(j.to_le_bytes());
            out.extend(seed.to_le_bytes());
        }
        out.extend(self.system(None).save());
        out
    }

    pub fn load(&mut self, state: &[u8]) -> Result<(), String> {
        let head = 4 + 8 + 16 * self.drives.len();
        if state.len() < head || &state[..4] != CONFIG_MAGIC {
            return Err("not a drive bus state".into());
        }
        let f = |at: usize| f64::from_le_bytes(state[at..at + 8].try_into().expect("8"));
        let u = |at: usize| u64::from_le_bytes(state[at..at + 8].try_into().expect("8"));
        self.system(None)
            .load(&state[head..])
            .map_err(str::to_string)?;
        self.rise_us = f(4);
        for i in 0..self.jitter.len() {
            self.jitter[i] = (f(12 + 16 * i), u(20 + 16 * i));
        }
        Ok(())
    }
}
