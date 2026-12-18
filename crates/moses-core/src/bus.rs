//! The serial bus: the C64 leading other CPUs on jennings' shared wires.
//!
//! CIA 2 port A drives ATN (PA3), CLK (PA4) and DATA (PA5) through inverters and reads CLK
//! (PA6) and DATA (PA7); CIA 1's FLAG takes SRQ's falling edges, sampled while software can
//! see them (its ICR read, and each instruction start while FLAG's interrupt is enabled).
//!
//! [`Bus::run_until`] runs until a watched line's wired level changes: each core checks the
//! lines after it drives them (the C64) or after each instruction (the drives), and the
//! C64 stops at its next instruction start.

use std::cell::Cell;

use jennings_core::{Core as Lagger, System, Wires};

use crate::iec::{ATN, CLK, DATA, SRQ};
use crate::sys::Host;
use crate::Core;

/// Lines watched for a change of their wired level, and the tick of the first change.
pub struct Watch {
    pub mask: u32,
    /// The watched lines low when the run began.
    pub levels: Cell<u32>,
    /// The tick of the first change seen, `u64::MAX` before one.
    pub fired: Cell<u64>,
    /// Whether the C64 has stopped for it; until then the drives run as far as it reads.
    pub stopped: Cell<bool>,
}

impl Watch {
    pub fn new(mask: u32) -> Self {
        Watch {
            mask,
            levels: Cell::new(0),
            fired: Cell::new(u64::MAX),
            stopped: Cell::new(false),
        }
    }

    /// Note the wired levels on tick `at`: a change from the start fires the watch.
    pub fn check(&self, wires: &Wires, at: u64) {
        if wires.low_at(at) & self.mask != self.levels.get() {
            self.fired.set(self.fired.get().min(at));
        }
    }

    pub fn fired(&self) -> bool {
        self.fired.get() != u64::MAX
    }
}

/// A peer's handle on a [`Bus::run_until`]'s watch: the watch, and whether the peer is to
/// stop at its first instruction from the change on once the C64 has stopped.
#[derive(Clone, Copy)]
pub struct WatchRef {
    pub watch: *const Watch,
    pub sticky: bool,
}

// SAFETY: set only for the length of [`Bus::run_until`], on the thread running it.
unsafe impl Send for WatchRef {}

impl WatchRef {
    pub fn get(&self) -> &Watch {
        // SAFETY: the run that set it outlives it.
        unsafe { &*self.watch }
    }
}

/// The C64's view of the wires while a [`Bus`] runs it.
pub struct Iec {
    wires: *const Wires,
    held: u32,
    srq: bool,
    watch: *const Watch,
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

    /// The instruction starting on cycle `t`: whether a watched line has changed, and the C64
    /// is to stop here.
    #[inline(always)]
    pub fn started(&self, t: i64) -> bool {
        let _ = self.wires().started(0, t as u64);
        // SAFETY: set by the run that owns the watch.
        !self.watch.is_null() && unsafe { &*self.watch }.fired()
    }

    /// Drive the lines CIA 2 port A's pins `out` (`PRA | !DDRA`) hold low, on cycle `t`.
    pub fn drive(&mut self, out: u8, t: i64) {
        let held = held(out);
        let changed = held ^ self.held;
        for line in [ATN, CLK, DATA] {
            if changed >> line & 1 != 0 {
                self.wires().drive(0, line, held >> line & 1 != 0, t as u64);
            }
        }
        self.held = held;
        if changed != 0 && !self.watch.is_null() {
            let w = self.wires();
            // SAFETY: as in `started`.
            unsafe { &*self.watch }.check(w, w.tick_of(0, t as u64));
        }
    }

    /// PA6 and PA7 as the bus sets them on cycle `t`.
    pub fn read(&self, t: i64) -> u8 {
        let w = self.wires();
        (w.level(0, CLK, t as u64) as u8) << 6 | (w.level(0, DATA, t as u64) as u8) << 7
    }

    /// Whether SRQ fell since last sampled, sampling it on cycle `t`.
    pub fn srq_fell(&mut self, t: i64) -> bool {
        let high = self.wires().level(0, SRQ, t as u64);
        let fell = self.srq && !high;
        self.srq = high;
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
    /// Check `watch` after each instruction while it is set.
    fn watch(&mut self, _watch: Option<WatchRef>) {}
}

/// The C64 as the system's leading core.
struct Lead<'a, H: Host> {
    core: &'a mut Core,
    h: &'a mut H,
    hz: u64,
    watch: Option<&'a Watch>,
    /// The cycle the system's run ends on, and once the watch has stopped the C64, how
    /// many more times its true cycle count is given before that end.
    end: u64,
    honest: Cell<Option<u8>>,
}

impl<H: Host> Lagger for Lead<'_, H> {
    fn hz(&self) -> u64 {
        self.hz
    }

    /// A C64 the watch stopped gives its cycle count for the system's catch-up of the run
    /// it returns from, then the run's end, so that the system's run ends there.
    fn cycles(&self) -> u64 {
        match self.honest.get() {
            Some(0) => self.end,
            Some(n) => {
                self.honest.set(Some(n - 1));
                self.core.start() as u64
            }
            None => self.core.start() as u64,
        }
    }

    fn run(&mut self, until: u64, _wires: &Wires) -> u64 {
        let core = &mut *self.core;
        let until = until as i64;
        let fired = |w: Option<&Watch>| w.is_some_and(Watch::fired);
        while !(core.boundary() && core.start() >= until) && !core.jammed && !self.h.failed() {
            if core.boundary() && fired(self.watch) {
                self.honest.set(Some(2));
                if let Some(w) = self.watch {
                    w.stopped.set(true);
                }
                break;
            }
            let t = core.t;
            let target = until + core.boundary() as i64;
            core.run(self.h, target.max(t + 1));
        }
        core.start() as u64
    }

    fn save(&mut self, _out: &mut Vec<u8>) {}

    fn load(&mut self, _state: &[u8]) -> Result<(), &'static str> {
        Err("the C64 is saved by its machine")
    }
}

/// The wires and the CPUs the C64 leads on them.
pub struct Bus {
    wires: Box<Wires>,
    pub peers: Vec<Box<dyn Peer>>,
    pub quantum: u64,
    hz: u64,
    held: u32,
    srq: bool,
}

// SAFETY: the wires' cells and pointers are reached only from inside [`Bus::run`], by
// the one thread running it; between runs the bus moves whole.
unsafe impl Send for Bus {}

impl Bus {
    /// A bus for a C64 clocked at `hz` and `peers`, caught up every `quantum` C64 cycles.
    pub fn new(hz: u64, mut peers: Vec<Box<dyn Peer>>, quantum: u64) -> Result<Self, String> {
        let clocks: Vec<Vec<u64>> = std::iter::once(vec![hz])
            .chain(peers.iter().map(|p| p.clocks()))
            .collect();
        let slices: Vec<&[u64]> = clocks.iter().map(Vec::as_slice).collect();
        let wires = Wires::with_clocks(&slices).map_err(str::to_string)?;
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
        })
    }

    /// The bus with `peer` added as the last core; drives start their lines afresh.
    pub fn with(self, peer: Box<dyn Peer>) -> Result<Self, String> {
        let mut peers = self.peers;
        peers.push(peer);
        Bus::new(self.hz, peers, self.quantum)
    }

    /// The lines held low now, one bit per line number.
    pub fn low(&self, core: &Core) -> u32 {
        self.wires
            .low_at(core.start() as u64 * self.wires.ticks_per_cycle(0))
    }

    /// Run `core` until its next instruction starts on or after cycle `limit` (see
    /// [`Core::start`]), the peers to the same time.
    pub fn run<H: Host>(&mut self, core: &mut Core, h: &mut H, limit: i64) {
        self.run_watched(core, h, limit, None);
    }

    /// Run as [`Bus::run`] until the wired level of a line in `mask` changes from its level
    /// at the start, or `limit`: whether it changed. The C64 stops at its first instruction
    /// start after the change. With one drive the drive stops at its first instruction
    /// start from the change on; with more, they run to the C64's time.
    pub fn run_until<H: Host>(
        &mut self,
        core: &mut Core,
        h: &mut H,
        mask: u32,
        limit: i64,
    ) -> bool {
        let watch = Watch::new(mask);
        let sticky = self.peers.len() == 1;
        for p in &mut self.peers {
            p.watch(Some(WatchRef {
                watch: &watch,
                sticky,
            }));
        }
        self.run_watched(core, h, limit, Some(&watch));
        for p in &mut self.peers {
            p.watch(None);
        }
        watch.fired()
    }

    fn run_watched<H: Host>(
        &mut self,
        core: &mut Core,
        h: &mut H,
        limit: i64,
        watch: Option<&Watch>,
    ) {
        if core.start() >= limit {
            return;
        }
        let out = core.s.cia[1].pa_pins();
        let mut iec = Iec {
            wires: &*self.wires,
            held: self.held,
            srq: self.srq,
            watch: std::ptr::null(),
        };
        iec.drive(out, core.t);
        if let Some(w) = watch {
            w.levels.set(
                self.wires
                    .low_at(self.wires.tick_of(0, core.start() as u64))
                    & w.mask,
            );
            iec.watch = w;
        }
        core.s.iec = Some(iec);
        let cycles = (limit - core.start()) as u64;
        {
            let mut cores: Vec<Box<dyn Lagger + '_>> = vec![Box::new(Lead {
                end: core.start() as u64 + cycles,
                core: &mut *core,
                h,
                hz: self.hz,
                watch,
                honest: Cell::new(None),
            })];
            for (i, p) in self.peers.iter_mut().enumerate() {
                cores.push(p.core(i as u32 + 1));
            }
            let mut sys = System::new(&self.wires, cores, self.quantum).expect("clocks");
            sys.run(cycles);
        }
        if let Some(iec) = core.s.iec.take() {
            (self.held, self.srq) = (iec.held, iec.srq);
        }
    }
}
