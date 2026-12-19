//! A host bus program: one byte's worth of an adapter's timed line operations, run `n`
//! times beside the drives, natively. It knows no protocol: the caller's table says when
//! to poll for what, when to drive which line and when to sample.
//!
//! Time is counted in whole adapter clocks from the transfer's origin, the host's time
//! when it began: `mark` is the last detection (t = 0) and `h` the host's time. A clock
//! becomes a wire tick only where it is used, rounded to the nearest. Every read (a poll,
//! [`GET`], [`EXPECT`]) sees the bus as it was `sync` clocks before its instant; before
//! a read or an output the drives run up to its instant
//! ([`Standalone::run_until_at`] with `until`).

use super::standalone::Standalone;
use super::IEC_LINES;

/// Poll the lines `a & 0xFF` for `a >> 8 & 0xFF` held low at `mark + b`, then every `c`
/// clocks, at most `d & MAX_POLLS` polls (0: no bound); with [`CONT`] in `d`, go on with
/// the last wait's polls instead. The poll that reads them becomes `mark` and `h`.
pub const WAIT: u8 = 0;
/// `h = mark + a`; it never moves back.
pub const AT: u8 = 1;
/// `b == 0`: `mark += a`; `b == 1`: `mark = h + a`.
pub const MARK: u8 = 2;
/// Hold lines `a` and release lines `b` at `h`: one output.
pub const OUT: u8 = 3;
/// At `h`, hold line `a` iff bit `b & 0xFF` of the byte, inverted when `b >> 8 & 1`, else
/// release it: one output.
pub const PUT: u8 = 4;
/// Sample line `a` (held low: 1) into bit `b` of the byte.
pub const GET: u8 = 5;
/// Stop ([`HostStop::Expect`]) unless lines `a & 0xFF` read `a >> 8 & 0xFF` held low.
pub const EXPECT: u8 = 6;
/// Run the drives `a` of the leader's cycles, watching nothing; nothing when all are halted.
pub const IDLE: u8 = 7;
/// If the accumulator masked with `a` is `b`, `c` or `d`, the byte ends here, complete,
/// and the program stops ([`HostStop::Match`]); else go on.
pub const STOP: u8 = 8;

/// [`WAIT`]: continue the last wait's poll grid and count.
pub const CONT: u32 = 1 << 31;
/// [`WAIT`]: the bits of `d` holding the poll bound.
pub const MAX_POLLS: u32 = CONT - 1;

/// One operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Op {
    pub op: u8,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
}

/// Why a program stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostStop {
    /// Every byte ran.
    Done,
    /// A wait could not be met: every drive is halted.
    Halted,
    /// A wait ran past its budget.
    Budget,
    /// The output the cut allows no more of was not made.
    Cut,
    /// The call's cycle limit passed; resumable.
    Limit,
    /// A wait's polls ran out.
    Timeout,
    /// An [`AT`] lay before the host's time.
    Late,
    /// An [`EXPECT`] read other lines.
    Expect,
    /// A [`STOP`] matched the byte just completed.
    Match,
}

/// A program's options.
#[derive(Clone, Debug)]
pub struct HostOpts {
    /// The most of the leader's cycles one wait may run.
    pub budget: u64,
    /// The most of the leader's cycles the call may run.
    pub limit: u64,
    /// `(byte, outputs)`: from the start of that byte of the transfer (0: its first op),
    /// `outputs` more outputs are made, counted in [`HostRun::cut_ops`], and the next is
    /// not.
    pub cut: Option<(usize, u64)>,
    /// `(if any held, then also held)` pairs: lines the host holds as others would.
    pub follow: Vec<(u32, u32)>,
    /// Record the leader's cycle count as each byte completes.
    pub stamps: bool,
    /// The adapter's clock, in Hz.
    pub clock_hz: u64,
    /// Clocks from a line's change to the first poll that can see it.
    pub sync: u64,
}

impl Default for HostOpts {
    fn default() -> Self {
        Self {
            budget: u64::MAX / 4,
            limit: u64::MAX / 4,
            cut: None,
            follow: Vec::new(),
            stamps: false,
            clock_hz: 16_000_000,
            sync: 0,
        }
    }
}

/// Where a program stands: carried between calls to resume one stopped at its limit, or to
/// run the next table from its time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostRun {
    /// Bytes completed, their accumulators' low 16 bits.
    pub data: Vec<u16>,
    /// The leader's cycle count at each byte's completion, when stamped.
    pub stamps: Vec<u64>,
    /// Each byte's `mark` as it completed, when stamped.
    pub marks: Vec<i64>,
    /// The op of the unfinished byte to run next.
    pub pc: usize,
    pub acc: u32,
    /// Whether the unfinished byte has begun (its accumulator loaded).
    pub begun: bool,
    /// A [`STOP`] ended the byte.
    pub matched: bool,
    /// The leader's cycles an unfinished `IDLE` has still to run.
    pub idle_left: u64,
    /// Outputs counted since the cut's byte began.
    pub cut_ops: u64,
    /// The tick of clock 0.
    pub origin: u64,
    /// The last detection, in clocks.
    pub mark: i64,
    /// The host's time, in clocks.
    pub h: i64,
    /// The next poll of the current wait, in clocks.
    pub poll: i64,
    /// The current wait's polls made.
    pub polls: u32,
    /// The last poll made, in clocks.
    pub last_poll: i64,
    /// The unfinished op is a wait already begun.
    pub waiting: bool,
    /// The leader's cycle count when the current wait began.
    pub wait_from: u64,
    /// The lines the host holds, its own (without `follow`).
    pub held: u32,
    /// Per line, times the host released it.
    pub releases: [u32; IEC_LINES as usize],
}

impl HostRun {
    /// A program begun at tick `origin` with the host holding `held`.
    pub fn new(origin: u64, held: u32) -> Self {
        Self {
            origin,
            held,
            ..Self::default()
        }
    }

    /// The next program on from where this one stands: its time and lines, nothing else.
    pub fn after(&self) -> Self {
        Self {
            origin: self.origin,
            mark: self.mark,
            h: self.h,
            poll: self.poll,
            polls: self.polls,
            held: self.held,
            releases: self.releases,
            ..Self::default()
        }
    }

    /// Clock `c` as a tick at `clock_hz`, rounded to the nearest (half up).
    pub fn tick(&self, c: i64, clock_hz: u64) -> u64 {
        let hz = clock_hz as i128;
        let t = self.origin as i128 + (c as i128 * 2_000_000_000 + hz).div_euclid(2 * hz);
        t.max(0) as u64
    }

    /// The first clock whose tick is at or after `t`.
    pub fn clock_from(&self, t: u64, clock_hz: u64) -> i64 {
        let d = t as i128 - self.origin as i128;
        let mut c = (d * clock_hz as i128).div_euclid(1_000_000_000) as i64 - 1;
        while self.tick(c, clock_hz) < t {
            c += 1;
        }
        c
    }
}

/// The extra lines `follow` holds for `held`.
fn followed(follow: &[(u32, u32)], held: u32) -> u32 {
    follow
        .iter()
        .filter(|(when, _)| held & when != 0)
        .fold(0, |m, (_, then)| m | then)
}

/// The drives run up to tick `t`, the leader stopping before any instruction that would
/// reach the wires at or after it ([`Standalone::fence_leader`]); `false` when the call's
/// limit, cycle `end` of the leader, stopped them first.
fn fence(bus: &mut Standalone, watch: &[usize], t: u64, end: u64) -> bool {
    let first = watch[0];
    if bus.seen(first) >= t || watch.iter().all(|&i| bus.drives[i].halted()) {
        return true;
    }
    let now = bus.drives[first].cpu().cycles;
    now < end && bus.fence_leader(bus.tick_at(first, end), t)
}

/// The lines low at clock `c`'s read, `sync` before it, the drives run up to it first.
fn read(
    bus: &mut Standalone,
    watch: &[usize],
    run: &HostRun,
    opts: &HostOpts,
    c: i64,
    end: u64,
) -> Option<u32> {
    let t = run.tick(c - opts.sync as i64, opts.clock_hz);
    fence(bus, watch, t, end).then(|| bus.bus_low(t))
}

/// One wait: `HostStop::Done` when met. Between polls the drives run until a line of the
/// mask changes; the polls the run passed are read from the wires as they were.
fn wait(
    bus: &mut Standalone,
    watch: &[usize],
    op: Op,
    opts: &HostOpts,
    run: &mut HostRun,
    end: u64,
) -> HostStop {
    let first = watch[0];
    let (mask, low) = (op.a & 0xFF, op.a >> 8 & op.a & 0xFF);
    let period = op.c.max(1) as i64;
    let bound = op.d & MAX_POLLS;
    let sync = opts.sync as i64;
    if !run.waiting {
        run.waiting = true;
        run.wait_from = bus.drives[first].cpu().cycles;
        if op.d & CONT == 0 {
            run.poll = run.mark + op.b as i64;
            run.polls = 0;
        }
    }
    loop {
        if bound != 0 && run.polls >= bound {
            return HostStop::Timeout;
        }
        let p = run.poll;
        let r = run.tick(p - sync, opts.clock_hz);
        let halted = watch.iter().all(|&i| bus.drives[i].halted());
        if r > bus.now() && !halted && !fence(bus, watch, r, end) {
            return HostStop::Limit;
        }
        run.polls += 1;
        run.last_poll = p;
        run.poll = p + period;
        if bus.bus_low(r) & mask == low {
            run.mark = p;
            run.h = p;
            run.waiting = false;
            return HostStop::Done;
        }
        if bound != 0 && run.polls >= bound {
            return HostStop::Timeout;
        }
        if halted || r <= bus.now() {
            if halted && r >= bus.settled() {
                return if bound == 0 {
                    HostStop::Halted
                } else {
                    HostStop::Timeout
                };
            }
            continue;
        }
        let stop = (run.wait_from.saturating_add(opts.budget)).min(end);
        let now = bus.drives[first].cpu().cycles;
        if now >= stop {
            return if stop == end {
                HostStop::Limit
            } else {
                HostStop::Budget
            };
        }
        let limit = bus.tick_at(first, stop);
        let last = (bound != 0).then(|| run.poll + (bound - run.polls) as i64 * period - period);
        let last_read = last.map(|l| run.tick(l - sync, opts.clock_hz));
        let changed = match last_read.filter(|&r| r <= limit) {
            Some(r) => match bus.change_before(mask, limit, r) {
                (Some(t), _) => Some(t),
                (None, true) => {
                    run.polls = bound - 1;
                    run.poll = last.expect("a bound");
                    None
                }
                (None, false) => None,
            },
            None => bus.run_ticks(mask, limit),
        };
        let Some(t) = changed else {
            continue;
        };
        let c = run.clock_from(t, opts.clock_hz) + sync;
        if c > run.poll {
            let mut skip = (c - run.poll + period - 1) / period;
            if bound != 0 {
                skip = skip.min((bound - run.polls) as i64);
            }
            run.polls += skip as u32;
            run.poll += skip * period;
        }
    }
}

/// Run `ops` for each byte to `n` (bytes already in `run.data` done) with the drives
/// `watch` (the first the leader), byte `i` loading `data[i]` (0 without `data`).
pub fn run(
    bus: &mut Standalone,
    watch: &[usize],
    ops: &[Op],
    n: usize,
    data: Option<&[u8]>,
    opts: &HostOpts,
    run: &mut HostRun,
) -> HostStop {
    let first = watch[0];
    let start = bus.drives[first].cpu().cycles;
    let end = start.saturating_add(opts.limit);
    while run.data.len() < n {
        if !run.begun {
            run.acc = data
                .and_then(|d| d.get(run.data.len()))
                .map_or(0, |&v| v as u32);
            run.pc = 0;
            run.begun = true;
        }
        while run.pc < ops.len() {
            let op = ops[run.pc];
            let now = bus.drives[first].cpu().cycles;
            match op.op {
                WAIT => match wait(bus, watch, op, opts, run, end) {
                    HostStop::Done => {}
                    why => return why,
                },
                AT => {
                    let at = run.mark + op.a as i64;
                    if at < run.h {
                        return HostStop::Late;
                    }
                    run.h = at;
                }
                MARK if op.b == 0 => run.mark += op.a as i64,
                MARK => run.mark = run.h + op.a as i64,
                OUT | PUT => {
                    let t = run.tick(run.h, opts.clock_hz);
                    if !fence(bus, watch, t, end) {
                        return HostStop::Limit;
                    }
                    if let Some((at, outputs)) = opts.cut {
                        if run.data.len() >= at {
                            if run.cut_ops >= outputs {
                                return HostStop::Cut;
                            }
                            run.cut_ops += 1;
                        }
                    }
                    let held = if op.op == OUT {
                        (run.held | op.a) & !op.b
                    } else {
                        let bit = (run.acc >> (op.b & 0xFF)) & 1 != 0;
                        if bit != (op.b >> 8 & 1 != 0) {
                            run.held | op.a
                        } else {
                            run.held & !op.a
                        }
                    };
                    let mut released = run.held & !held;
                    while released != 0 {
                        let l = released.trailing_zeros();
                        if l < IEC_LINES {
                            run.releases[l as usize] += 1;
                        }
                        released &= released - 1;
                    }
                    run.held = held;
                    bus.set_host_low(held | followed(&opts.follow, held), Some(t));
                }
                STOP => {
                    let v = run.acc & op.a;
                    if v == op.b || v == op.c || v == op.d {
                        run.matched = true;
                        break;
                    }
                }
                GET | EXPECT => {
                    let Some(seen) = read(bus, watch, run, opts, run.h, end) else {
                        return HostStop::Limit;
                    };
                    if op.op == GET {
                        run.acc |= ((seen & op.a != 0) as u32) << op.b;
                    } else if seen & op.a & 0xFF != op.a >> 8 & op.a & 0xFF {
                        return HostStop::Expect;
                    }
                }
                IDLE if !watch.iter().all(|&i| bus.drives[i].halted()) => {
                    if run.idle_left == 0 {
                        run.idle_left = op.a as u64;
                    }
                    let cycles = run.idle_left.min(end.saturating_sub(now));
                    if cycles > 0 {
                        bus.run_until_at(watch, 0, cycles, None);
                    }
                    let ran = bus.drives[first].cpu().cycles - now;
                    run.idle_left = run.idle_left.saturating_sub(ran);
                    if watch.iter().all(|&i| bus.drives[i].halted()) {
                        run.idle_left = 0;
                    }
                    run.h = run.h.max(run.clock_from(bus.now(), opts.clock_hz));
                    if run.idle_left > 0 {
                        return HostStop::Limit;
                    }
                }
                _ => {}
            }
            run.pc += 1;
        }
        run.data.push(run.acc as u16);
        if opts.stamps {
            run.stamps.push(bus.drives[first].cpu().cycles);
            run.marks.push(run.mark);
        }
        run.begun = false;
        if std::mem::take(&mut run.matched) {
            return HostStop::Match;
        }
    }
    HostStop::Done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocks_round_to_the_nearest_tick_without_drift() {
        let r = HostRun::new(1000, 0);
        let hz = 16_000_000;
        assert_eq!(r.tick(0, hz), 1000);
        assert_eq!(r.tick(1, hz), 1063);
        assert_eq!(r.tick(2, hz), 1125);
        assert_eq!(r.tick(1072 * 64, hz), 1000 + 1072 * 64 * 125 / 2);
        assert_eq!(r.tick(-1, hz), 938);
        for t in 990..1300 {
            let c = r.clock_from(t, hz);
            assert!(r.tick(c, hz) >= t && r.tick(c - 1, hz) < t);
        }
    }
}
