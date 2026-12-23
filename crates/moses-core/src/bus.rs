//! The serial bus: the C64 leading other CPUs on jennings' shared wires.
//!
//! CIA 2 port A drives ATN (PA3), CLK (PA4) and DATA (PA5) through inverters and reads CLK
//! (PA6) and DATA (PA7); CIA 1's FLAG takes SRQ's falling edges, every one the wires hold
//! since it last looked, looked at while software can see them (its ICR read, and each
//! instruction start while FLAG's interrupt is enabled).
//!
//! [`Bus::run_until`] is jennings' `System::run_until`: the C64 stops at its first
//! instruction start at or after a watched line's change, the drives before theirs. A
//! drive that stops at a watchpoint hit or a breakpoint flips its halt line, which every
//! run watches while one is set, so the run ends there the same way.

use jennings_core::{Core as Lagger, System, Wires};

use crate::iec::{self, ACK_MASK, ATN, CLK, DATA, SRQ, STOP};
use crate::sys::Host;
use crate::wire::Wire;
use crate::Core;

/// The C64's view of the wires while a [`Bus`] runs it.
pub struct Iec {
    wires: *const Wires,
    held: u32,
    srq: bool,
    /// The cycle SRQ was last looked at, None before the first look.
    srq_at: Option<u64>,
    /// The halt lines of the drives with stops set, and which of them were low at the run's
    /// start.
    stops: u32,
    base: u32,
}

// SAFETY: set only for the length of [`Bus::run`], on the thread running it.
unsafe impl Send for Iec {}
// SAFETY: as for Send; forks and other threads never hold it.
unsafe impl Sync for Iec {}

impl Iec {
    fn wires(&self) -> &Wires {
        // SAFETY: the bus that set this outlives it (see [`Bus::run`]).
        unsafe { &*self.wires }
    }

    /// The instruction starting on cycle `t`: whether the C64 is to stop here, as a
    /// [`Bus::run_until`] has seen its change or reached its limit.
    #[inline(always)]
    pub fn started(&self, t: i64) -> bool {
        !self.wires().started(0, t as u64)
    }

    /// At an instruction start on cycle `t` the C64 stops at: whether a drive stopped
    /// first, so the C64's own stops wait for the next run.
    pub fn fenced(&self, t: i64) -> bool {
        let w = self.wires();
        self.stops != 0 && (w.low_at(w.tick_of(0, t as u64)) ^ self.base) & self.stops != 0
    }

    /// Drive the lines CIA 2 port A's pins `out` (`PRA | !DDRA`) hold low, on cycle `t`;
    /// the acknowledge lines follow ATN released.
    pub fn drive(&mut self, out: u8, t: i64) {
        let held = held(out);
        let changed = held ^ self.held;
        let w = self.wires();
        for line in [ATN, CLK, DATA] {
            if changed >> line & 1 != 0 {
                w.drive(0, line, held >> line & 1 != 0, t as u64);
            }
        }
        if changed >> ATN & 1 != 0 {
            let released = held >> ATN & 1 == 0;
            let mut m = ACK_MASK;
            while m != 0 {
                w.drive(0, m.trailing_zeros(), released, t as u64);
                m &= m - 1;
            }
        }
        self.held = held;
    }

    /// PA6 and PA7 as the bus sets them on cycle `t`.
    pub fn read(&self, t: i64) -> u8 {
        let w = self.wires();
        (w.level(0, CLK, t as u64) as u8) << 6 | (w.level(0, DATA, t as u64) as u8) << 7
    }

    /// Whether SRQ fell since last looked at, looking on cycle `t`.
    pub fn srq_fell(&mut self, t: i64) -> bool {
        let t = t as u64;
        // SAFETY: as in `wires`; the wires are not part of `self`.
        let w = unsafe { &*self.wires };
        let Some(mut at) = self.srq_at.filter(|&a| a < t) else {
            return false;
        };
        let mut fell = false;
        while let Some((e, high)) = w.edge(0, SRQ, at).filter(|e| e.0 <= t) {
            fell |= self.srq && !high;
            self.srq = high;
            at = e;
        }
        self.srq_at = Some(t);
        fell
    }
}

/// The lines CIA 2 port A's pins `out` pull low, one bit per line number.
pub fn held(out: u8) -> u32 {
    (out as u32 >> 3 & 1) << ATN | (out as u32 >> 4 & 1) << CLK | (out as u32 >> 5 & 1) << DATA
}

/// PA6 and PA7 with only the C64 on the bus: each line low while the C64 holds it.
pub fn loopback(out: u8) -> u8 {
    (!out >> 4 & 1) << 6 | (!out >> 5 & 1) << 7
}

/// Another CPU on the bus, run as a lagger behind the C64.
pub trait Peer: Send {
    /// The clocks it may run at, the first its clock at the start.
    fn clocks(&self) -> Vec<u64>;
    /// Attach its devices to `wires` as core `index`.
    fn connect(&mut self, wires: &Wires, index: u32);
    fn core(&mut self, index: u32) -> Box<dyn Lagger + '_>;
    /// The peer itself, for its owner to reach its own type.
    fn as_any(&mut self) -> &mut dyn std::any::Any;
    /// An independent copy in its state now, on no wires, for [`Peer::rejoin`]; refused
    /// for a peer that cannot be copied.
    fn fork(&mut self) -> Result<Box<dyn Peer>, String> {
        Err("a peer that cannot be copied".into())
    }
    /// Attach to `wires` as core `index` with its state kept as it stands, for wires whose
    /// state is loaded next.
    fn rejoin(&mut self, wires: &Wires, index: u32) {
        self.connect(wires, index);
    }
    /// Its canonical bytes for a digest: its whole state, the same for the same state;
    /// none for a peer that keeps no state of its own.
    fn canon(&mut self, _out: &mut Vec<u8>) {}
    /// Whether it may stop a run (a drive's watchpoints and breakpoints), flipping its halt
    /// line ([`iec::halt`]) where it stops.
    fn stops(&self) -> bool {
        false
    }
    /// Whether it stopped in the run in progress or the last.
    fn stopped(&self) -> bool {
        false
    }
    /// A run starts: nothing stopped yet.
    fn begin_run(&mut self) {}
    /// The run is over: the line a stop flipped is put back, its history with it.
    fn end_run(&mut self) {}
}

/// The C64 as the system's leading core.
struct Lead<'a, H: Host> {
    core: &'a mut Core,
    h: &'a mut H,
    hz: u64,
}

impl<H: Host> Lagger for Lead<'_, H> {
    fn hz(&self) -> u64 {
        self.hz
    }

    fn cycles(&self) -> u64 {
        self.core.start() as u64
    }

    /// Run to the first instruction start at or after `until`, or until the wires stop the
    /// C64 at an instruction start; a jam or a failed hook stops it as a stop does.
    fn run(&mut self, until: u64, wires: &Wires) -> u64 {
        let core = &mut *self.core;
        let until = until as i64;
        while !(core.fetched() && core.start() >= until) && !core.jammed && !self.h.failed() {
            let t = core.t;
            let target = until + core.fetched() as i64;
            core.run(self.h, target.max(t + 1));
            if core.stop || core.jammed || self.h.failed() {
                let at = core.start() as u64;
                if wires.started(0, at) {
                    wires.drive(0, STOP, wires.level(0, STOP, at), at);
                }
                break;
            }
        }
        core.start() as u64
    }

    fn save(&mut self, _out: &mut Vec<u8>) {}

    fn load(&mut self, _state: &[u8]) -> Result<(), &'static str> {
        Err("the C64 is saved by its machine")
    }
}

/// Why [`Bus::run_until`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Until {
    /// A watched line changed.
    Changed,
    /// A hook or a jam stopped the C64, or a drive stopped ([`Bus::run`]).
    Stopped,
    /// The C64 reached the limit.
    Limit,
}

/// The wires and the CPUs the C64 leads on them.
pub struct Bus {
    wires: Box<Wires>,
    pub peers: Vec<Box<dyn Peer>>,
    pub quantum: u64,
    hz: u64,
    held: u32,
    srq: bool,
    srq_at: Option<u64>,
    rise_us: f64,
}

// SAFETY: the wires' cells and pointers are reached only from inside [`Bus::run`], by
// the one thread running it; between runs the bus moves whole.
unsafe impl Send for Bus {}

/// `us` microseconds in ticks of `wires`, rounded.
pub fn ticks(wires: &Wires, us: f64) -> u64 {
    (us * wires.lcm as f64 / 1e6).round().max(0.0) as u64
}

/// Released CLK, DATA and SRQ read low `rise_us` more on `wires`.
pub fn set_rise(wires: &Wires, rise_us: f64) {
    let t = ticks(wires, rise_us);
    for line in [CLK, DATA, SRQ] {
        wires.set_rise(line, t).expect("a serial line");
    }
}

impl Bus {
    pub(crate) fn checkpoint(
        &mut self,
        io: &mut crate::machine::checkpoint::Codec,
    ) -> crate::machine::checkpoint::Result<()> {
        io.expect(self.hz)?;
        io.expect(self.rise_us.to_bits())?;
        io.expect(self.peers.len() as u32)?;
        crate::machine::checkpoint::fields!(io, self, quantum, held, srq);
        io.option(&mut self.srq_at)?;
        if let Some(bytes) = io.data(|| self.wires.save())? {
            self.wires.load(bytes)?;
        }
        for peer in &mut self.peers {
            peer.as_any()
                .downcast_mut::<crate::drive::Drive>()
                .ok_or("unsupported serial peer")?
                .checkpoint(io)?;
        }
        Ok(())
    }

    /// A bus for a C64 clocked at `hz` and `peers`, caught up every `quantum` C64 cycles.
    pub fn new(hz: u64, peers: Vec<Box<dyn Peer>>, quantum: u64) -> Result<Self, String> {
        Self::with_rise(hz, peers, quantum, 0.0)
    }

    /// As [`Bus::new`], released CLK, DATA and SRQ reading low `rise_us` more.
    pub fn with_rise(
        hz: u64,
        mut peers: Vec<Box<dyn Peer>>,
        quantum: u64,
        rise_us: f64,
    ) -> Result<Self, String> {
        let wires = Self::new_wires(hz, &peers)?;
        set_rise(&wires, rise_us);
        wires.set_history(quantum * wires.ticks_per_cycle(0));
        let mut m = ACK_MASK;
        while m != 0 {
            wires.drive(0, m.trailing_zeros(), true, 0);
            m &= m - 1;
        }
        for (i, p) in peers.iter_mut().enumerate() {
            p.connect(&wires, i as u32 + 1);
        }
        Ok(Bus {
            wires,
            peers,
            quantum,
            hz,
            held: 0,
            srq: true,
            srq_at: None,
            rise_us,
        })
    }

    /// Wires for a C64 clocked at `hz` and `peers`, in their initial state.
    fn new_wires(hz: u64, peers: &[Box<dyn Peer>]) -> Result<Box<Wires>, String> {
        if peers.len() > crate::iec::SLOTS as usize {
            return Err(format!("{} drives on one bus", peers.len()));
        }
        let clocks: Vec<Vec<u64>> = std::iter::once(vec![hz])
            .chain(peers.iter().map(|p| p.clocks()))
            .collect();
        let slices: Vec<&[u64]> = clocks.iter().map(Vec::as_slice).collect();
        Wires::with_clocks(&slices).map_err(str::to_string)
    }

    /// An independent copy between runs: each peer forked ([`Peer::fork`]) onto new wires
    /// holding these wires' state, their history included. Run beside a fork of its
    /// C64, it runs as this bus does.
    pub fn fork(&mut self) -> Result<Self, String> {
        let mut peers = self
            .peers
            .iter_mut()
            .map(|p| p.fork())
            .collect::<Result<Vec<_>, _>>()?;
        let wires = Self::new_wires(self.hz, &peers)?;
        for (i, p) in peers.iter_mut().enumerate() {
            p.rejoin(&wires, i as u32 + 1);
        }
        wires.load(&self.wires.save()).map_err(str::to_string)?;
        Ok(Bus {
            wires,
            peers,
            quantum: self.quantum,
            hz: self.hz,
            held: self.held,
            srq: self.srq,
            srq_at: self.srq_at,
            rise_us: self.rise_us,
        })
    }

    /// The bus's canonical bytes for a digest, between runs, `core` its C64: its clock,
    /// quantum and rise, the lines the C64 holds, SRQ as the C64 would next find it (its
    /// falls up to the wires' horizon taken in), the wires' canonical state
    /// (`Wires::save_canonical` at the C64's next instruction), and each peer's
    /// [`Peer::canon`], each length-prefixed. Times in it are absolute.
    pub fn canon(&mut self, core: &Core, out: &mut Vec<u8>) {
        [self.hz, self.quantum, self.rise_us.to_bits()].put(out);
        self.held.put(out);
        let w = &self.wires;
        let now = w.tick_of(0, core.start() as u64);
        let cut = w.horizon(now);
        let (mut srq, mut fell) = (self.srq, false);
        let mut at = self.srq_at;
        if let Some(mut a) = at {
            while let Some((e, high)) = w.edge(0, SRQ, a).filter(|e| w.tick_of(0, e.0) <= cut) {
                fell |= srq && !high;
                srq = high;
                a = e;
            }
            at = (w.tick_of(0, a) > cut).then_some(a);
        }
        [srq, fell, self.srq_at.is_some(), at.is_some()].put(out);
        at.unwrap_or(0).put(out);
        let state = w.save_canonical(now);
        (state.len() as u64).put(out);
        out.extend(state);
        (self.peers.len() as u32).put(out);
        for p in &mut self.peers {
            let mut c = Vec::new();
            p.canon(&mut c);
            (c.len() as u64).put(out);
            out.extend(c);
        }
    }

    /// The bus with `peer` added as the last core; drives start their lines afresh.
    pub fn with(self, peer: Box<dyn Peer>) -> Result<Self, String> {
        let mut peers = self.peers;
        peers.push(peer);
        Bus::with_rise(self.hz, peers, self.quantum, self.rise_us)
    }

    /// Released CLK, DATA and SRQ read low `rise_us` more, on every source.
    pub fn set_rise(&mut self, rise_us: f64) {
        self.rise_us = rise_us;
        set_rise(&self.wires, rise_us);
    }

    pub fn rise_us(&self) -> f64 {
        self.rise_us
    }

    /// The wires the C64 and its peers share.
    pub fn wires(&self) -> &Wires {
        &self.wires
    }

    /// The serial lines held low now, one bit per line number.
    pub fn low(&self, core: &Core) -> u32 {
        let at = core.start() as u64 * self.wires.ticks_per_cycle(0);
        self.wires.low_at(at) & ((1 << crate::drive::IEC_LINES) - 1)
    }

    /// Run `core` to its first instruction boundary at or after cycle `limit` (`t >= limit`
    /// there, see [`Core::boundary`]), or to the decode a hook stops it at, the peers to the
    /// same time.
    ///
    /// With stops set on a drive ([`Peer::stops`]) the run also ends where one stops: the
    /// drive before the instruction it stopped at, every other drive before its first
    /// instruction starting at or after that, and the C64 at its first instruction start
    /// after it, its own stops there left for the next run.
    pub fn run<H: Host>(&mut self, core: &mut Core, h: &mut H, limit: i64) {
        core.last_stop = None;
        self.begin_run();
        if core.boundary() && core.t >= limit || core.jammed {
            return;
        }
        let stops = self.stops();
        if stops == 0 {
            self.run_system(core, h, 0, limit);
        } else if !self.settle(core, stops) {
            self.run_system(core, h, stops, limit);
        }
        self.peers.iter_mut().for_each(|p| p.end_run());
    }

    fn run_system<H: Host>(&mut self, core: &mut Core, h: &mut H, stops: u32, limit: i64) {
        let end = (limit - 1).max(core.start() + 1) as u64;
        let end = self.wires.tick_of(0, end.min(1 << 44));
        self.with_system(core, h, stops, |sys| {
            sys.run_until(1 << STOP | stops, end);
        });
    }

    fn begin_run(&mut self) {
        self.peers.iter_mut().for_each(|p| p.begin_run());
    }

    /// The halt lines of the peers with stops set.
    fn stops(&self) -> u32 {
        self.peers
            .iter()
            .enumerate()
            .filter(|(_, p)| p.stops())
            .fold(0, |m, (i, _)| m | 1 << iec::halt(i as u32))
    }

    /// Bring the peers behind the C64 (after a stop of one of them, or attached afresh) up
    /// to its next instruction, in start order as a catch-up does, checking their stops:
    /// whether one stopped, flipping a line of `stops`.
    fn settle(&mut self, core: &Core, stops: u32) -> bool {
        let w = &*self.wires;
        let now = w.tick_of(0, core.start() as u64);
        let v = w.version_of(stops);
        let mut cores: Vec<Box<dyn Lagger + '_>> = self
            .peers
            .iter_mut()
            .enumerate()
            .map(|(i, p)| p.core(i as u32 + 1))
            .collect();
        loop {
            let next = cores
                .iter()
                .enumerate()
                .map(|(i, c)| (w.tick_of(i + 1, c.cycles()), i))
                .filter(|&(at, _)| at < now)
                .min();
            let Some((_, i)) = next else {
                return false;
            };
            let c = cores[i].cycles();
            cores[i].run(c + 1, w);
            if w.version_of(stops) != v {
                return true;
            }
        }
    }

    /// Run as [`Bus::run`] until the wired level of a line in `mask` changes from its level
    /// at the start, or the C64's next instruction starts on or after `limit`: whether it
    /// changed, or a hook, a drive's stop ([`Bus::run`]) or a jam stopped it first. The C64
    /// stops at its first instruction start at or after the change, each drive before its
    /// first instruction starting there.
    pub fn run_until<H: Host>(
        &mut self,
        core: &mut Core,
        h: &mut H,
        mask: u32,
        limit: i64,
    ) -> Until {
        core.last_stop = None;
        self.begin_run();
        if core.start() >= limit {
            return Until::Limit;
        }
        if core.jammed {
            return Until::Stopped;
        }
        let stops = self.stops();
        if stops != 0 && self.settle(core, stops) {
            self.peers.iter_mut().for_each(|p| p.end_run());
            return Until::Stopped;
        }
        let end = self.wires.tick_of(0, (limit as u64).min(1 << 44));
        let stopped = |w: &Wires, core: &Core| w.level(0, STOP, core.start() as u64);
        let before = stopped(&self.wires, core);
        let mut fired = false;
        self.with_system(core, h, stops, |sys| {
            fired = sys.run_until(mask | 1 << STOP | stops, end).is_some();
        });
        let drive = self.peers.iter().any(|p| p.stopped());
        self.peers.iter_mut().for_each(|p| p.end_run());
        if stopped(&self.wires, core) != before || drive {
            Until::Stopped
        } else if fired {
            Until::Changed
        } else {
            Until::Limit
        }
    }

    fn with_system<H: Host>(
        &mut self,
        core: &mut Core,
        h: &mut H,
        stops: u32,
        run: impl FnOnce(&mut System<'_>),
    ) {
        let out = core.s.cia[1].pa_pins();
        let now = self.wires.tick_of(0, core.start() as u64);
        let mut iec = Iec {
            wires: &*self.wires,
            held: self.held,
            srq: self.srq,
            srq_at: self.srq_at,
            stops,
            base: self.wires.low_at(now) & stops,
        };
        iec.drive(out, core.t);
        if iec.srq_at.is_none() {
            let t = core.t as u64;
            (iec.srq, iec.srq_at) = (self.wires.level(0, SRQ, t), Some(t));
        }
        core.s.iec = Some(iec);
        {
            let mut cores: Vec<Box<dyn Lagger + '_>> = vec![Box::new(Lead {
                core: &mut *core,
                h,
                hz: self.hz,
            })];
            for (i, p) in self.peers.iter_mut().enumerate() {
                cores.push(p.core(i as u32 + 1));
            }
            let mut sys = System::new(&self.wires, cores, self.quantum).expect("clocks");
            run(&mut sys);
        }
        if let Some(iec) = core.s.iec.take() {
            (self.held, self.srq, self.srq_at) = (iec.held, iec.srq, iec.srq_at);
        }
    }
}
