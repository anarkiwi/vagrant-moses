//! The serial bus: the C64 leading other CPUs on jennings' shared wires.
//!
//! CIA 2 port A drives ATN (PA3), CLK (PA4) and DATA (PA5) through inverters and reads CLK
//! (PA6) and DATA (PA7); CIA 1's FLAG takes SRQ's falling edges, sampled while software can
//! see them (its ICR read, and each instruction start while FLAG's interrupt is enabled).

use jennings_core::{Core as Lagger, System, Wires};

use crate::iec::{ATN, CLK, DATA, SRQ};
use crate::sys::Host;
use crate::Core;

/// The C64's view of the wires while a [`Bus`] runs it.
pub struct Iec {
    wires: *const Wires,
    held: u32,
    srq: bool,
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

    /// The instruction starting on cycle `t`.
    #[inline(always)]
    pub fn started(&self, t: i64) {
        let _ = self.wires().started(0, t as u64);
    }

    /// Drive the lines CIA 2 port A's pins `out` (`PRA | !DDRA`) hold low, on cycle `t`.
    pub fn drive(&mut self, out: u8, t: i64) {
        let held = held(out);
        for line in [ATN, CLK, DATA] {
            if (held ^ self.held) >> line & 1 != 0 {
                self.wires().drive(0, line, held >> line & 1 != 0, t as u64);
            }
        }
        self.held = held;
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

    fn run(&mut self, until: u64, _wires: &Wires) -> u64 {
        let core = &mut *self.core;
        let until = until as i64;
        while !(core.boundary() && core.start() >= until) && !core.jammed && !self.h.failed() {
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
        if core.start() >= limit {
            return;
        }
        let out = core.s.cia[1].pa_pins();
        let mut iec = Iec {
            wires: &*self.wires,
            held: self.held,
            srq: self.srq,
        };
        iec.drive(out, core.t);
        core.s.iec = Some(iec);
        let cycles = (limit - core.start()) as u64;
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
            sys.run(cycles);
        }
        if let Some(iec) = core.s.iec.take() {
            (self.held, self.srq) = (iec.held, iec.srq);
        }
    }
}
