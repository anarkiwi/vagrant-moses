//! A drive on its own wires with the host side of the bus: a two-core system whose leader
//! only advances time and holds the lines the host asserts, the drive as core 1.

use jennings_core::{Core, System, Wires};

use super::{Drive, HZ, IEC_LINES, LINE_BYTES};
use crate::bus::Peer;
use crate::wire::Wire;

/// Leader cycles between catch-ups.
pub const QUANTUM: u64 = 20_000;

/// The host core: time, and the lines the host holds low.
struct Host<'a> {
    cycles: &'a mut u64,
    low: &'a mut u32,
}

impl Core for Host<'_> {
    fn hz(&self) -> u64 {
        HZ
    }

    fn cycles(&self) -> u64 {
        *self.cycles
    }

    fn run(&mut self, until: u64, _wires: &Wires) -> u64 {
        *self.cycles = (*self.cycles).max(until);
        *self.cycles
    }

    fn save(&mut self, out: &mut Vec<u8>) {
        self.cycles.put(out);
        self.low.put(out);
    }

    fn load(&mut self, state: &[u8]) -> Result<(), &'static str> {
        if state.len() != 12 {
            return Err("a host state of another length");
        }
        let mut r = state;
        *self.cycles = u64::take(&mut r);
        *self.low = u32::take(&mut r);
        Ok(())
    }
}

/// A drive and the host end of its bus.
pub struct Standalone {
    pub drive: Drive,
    host: u64,
    low: u32,
    host_trace: Vec<u8>,
    tracing: bool,
    wires: Box<Wires>,
}

impl Standalone {
    pub fn new(mut drive: Drive) -> Self {
        let clocks = drive.clocks();
        let wires = Wires::with_clocks(&[&[HZ], &clocks]).expect("the drive's clocks");
        drive.connect(&wires, 1);
        Standalone {
            host: drive.cpu().cycles,
            drive,
            low: 0,
            host_trace: Vec::new(),
            tracing: false,
            wires,
        }
    }

    fn system(&mut self) -> System<'_> {
        let cores: Vec<Box<dyn Core + '_>> = vec![
            Box::new(Host {
                cycles: &mut self.host,
                low: &mut self.low,
            }),
            self.drive.core(1),
        ];
        System::new(&self.wires, cores, QUANTUM).expect("cores on their wires")
    }

    /// Run `cycles` drive cycles, to the drive's first instruction boundary past them; the
    /// host's time is then the drive's.
    pub fn run(&mut self, cycles: u64) {
        self.system().run(cycles);
        self.host = self.host.max(self.drive.cpu().cycles);
    }

    /// The host's cycle count.
    pub fn now(&self) -> u64 {
        self.host
    }

    /// The host pulls `line` low (`true`) or releases it, now.
    pub fn set_line(&mut self, line: u32, low: bool) {
        let bit = 1 << line;
        let held = if low { self.low | bit } else { self.low & !bit };
        if held == self.low {
            return;
        }
        self.low = held;
        self.wires.drive(0, line, low, self.host);
        if self.tracing {
            self.host_trace.extend(self.host.to_le_bytes());
            self.host_trace.push(self.bus_low() as u8);
        }
    }

    /// The lines the host holds low.
    pub fn host_low(&self) -> u32 {
        self.low
    }

    /// The lines low on the bus now.
    pub fn bus_low(&self) -> u32 {
        let at = self.host * self.wires.ticks_per_cycle(0);
        self.wires.low_at(at) & ((1 << IEC_LINES) - 1)
    }

    pub fn set_trace(&mut self, on: bool) {
        self.tracing = on;
        self.drive.set_trace(on);
    }

    /// The drive's instruction and access traces, and the line trace with the host's
    /// changes merged in cycle order.
    pub fn take_trace(&mut self) -> super::Trace {
        let mut t = self.drive.take_trace();
        let host = std::mem::take(&mut self.host_trace);
        let mut rows: Vec<&[u8]> = t
            .lines
            .chunks(LINE_BYTES)
            .chain(host.chunks(LINE_BYTES))
            .collect();
        rows.sort_by_key(|r| u64::from_le_bytes(r[..8].try_into().expect("8")));
        t.lines = rows.concat();
        t
    }

    /// The whole state: both cores and the wires.
    pub fn save(&mut self) -> Vec<u8> {
        self.system().save()
    }

    pub fn load(&mut self, state: &[u8]) -> Result<(), String> {
        self.system().load(state).map_err(str::to_string)
    }
}
