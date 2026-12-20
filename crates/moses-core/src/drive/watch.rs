//! Watchpoints and breakpoints on a drive's CPU (docs/drives.md, Stops): its data accesses
//! checked as the CPU makes them, each placed on its bus cycle by jennings' `access_offset`,
//! and its dummy accesses of the chips as the device sees them.

use jennings_core::device::access_offset;
use jennings_core::{Bus, Cpu, FlatMemory};

use super::faults::FaultHooks;
use super::{Region, State};
use crate::wp::Watchpoints;

/// The chips a drive's hit reports, indexed by [`crate::wp::Hit::chip`]: RAM (its mirrors
/// and expansion RAM included), the VIAs, the 6526 or 8520, the WD1770 or WD1772, the ROM,
/// and nothing (an address no chip answers).
pub const CHIPS: [&str; 7] = ["ram", "via1", "via2", "cia", "wd", "rom", "open"];
const RAM: u8 = 0;
const ROM: u8 = 5;

/// The chip a device access of a register in `r` reaches.
pub(super) fn region_chip(r: Region) -> u8 {
    match r {
        Region::Ram(_) => RAM,
        Region::Via1(_) => 1,
        Region::Via2(_) => 2,
        Region::Cia(_) => 3,
        Region::Wd(_) | Region::Fdc(_) => 4,
        Region::Open | Region::Unmapped => 6,
    }
}

/// A drive's memory as its watchpoints see it: RAM spans, the device below `$8000` and the
/// ROM.
#[derive(Clone, Copy)]
pub(super) struct Probe {
    pub mem: *const FlatMemory,
    pub st: *const State,
    pub ram: *const [(u16, u32)],
}

impl Probe {
    fn st(&self) -> &State {
        // SAFETY: the drive owning the state outlives the run that made this probe, and the
        // probe reads it only between the device's accesses.
        unsafe { &*self.st }
    }

    fn in_ram(&self, addr: u16) -> bool {
        // SAFETY: the drive's spans, unchanged while it runs.
        let ram = unsafe { &*self.ram };
        ram.iter()
            .any(|&(lo, hi)| (lo as u32..hi).contains(&(addr as u32)))
    }

    /// The chip a CPU access of `addr` reaches.
    fn chip(&self, addr: u16) -> u8 {
        if self.in_ram(addr) {
            RAM
        } else if addr < 0x8000 {
            region_chip(self.st().decode(addr))
        } else {
            ROM
        }
    }

    /// The byte at `addr` on cycle `t` as the CPU would read it, changing nothing.
    pub(super) fn peek(&self, addr: u16, t: u64) -> u8 {
        if !self.in_ram(addr) && addr < 0x8000 {
            return self.st().peek(addr, t);
        }
        // SAFETY: as in `st`.
        let mem = unsafe { &*self.mem };
        mem.peek(&mut FaultHooks(&self.st().faults), addr)
    }
}

/// The instruction start a drive step or a run to a drive cycle waits for (docs/drives.md,
/// Drive steps): the first at or after `cycle`; `step` for a step's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Goal {
    pub cycle: u64,
    pub step: bool,
}

/// Whether the instruction the CPU last ran, at `last` (`-1`: none this run, `before`
/// then), was followed by an interrupt sequence: the step left `op` 0 and the opcode was
/// not a BRK.
pub(super) fn entered(cpu: &Cpu, last: i64, before: bool, probe: &Probe) -> bool {
    if last < 0 {
        return before;
    }
    cpu.op == 0 && !cpu.jammed && probe.peek(last as u16, cpu.cycles) != 0
}

/// `inner` with each data access the CPU makes checked against the watchpoints `w`.
pub(super) struct WatchBus<'a, B: Bus> {
    pub inner: &'a mut B,
    pub w: *mut Watchpoints,
    pub cpu: *const Cpu,
    pub probe: Probe,
}

impl<B: Bus> WatchBus<'_, B> {
    fn w(&self) -> &Watchpoints {
        // SAFETY: the drive's watchpoints, reached only through this bus and its device
        // between accesses while it runs.
        unsafe { &*self.w }
    }

    /// The access of `addr` with byte `v` (a write of it over `old`) the instruction in
    /// progress made: a hit when it meets a watchpoint.
    #[cold]
    #[inline(never)]
    fn hit(&mut self, addr: u16, v: u8, old: Option<u8>) {
        // SAFETY: `Bus::sync` set it for the instruction in progress, whose `Cpu` is not
        // written until after its last access.
        let cpu = unsafe { &*self.cpu };
        let inner = &mut *self.inner;
        let k = access_offset(cpu, addr, old.is_some(), |a| inner.fetched(a));
        let chip = self.probe.chip(addr);
        // SAFETY: as in `w`.
        let w = unsafe { &mut *self.w };
        let cycle = (cpu.cycles + k as u64) as i64;
        w.now(cpu.pc, addr, v, old, cycle, false, chip);
    }

    #[inline(always)]
    fn read_with(&mut self, addr: u16, f: impl FnOnce(&mut B) -> u8) -> u8 {
        let v = f(self.inner);
        if self.w().reads(addr) {
            self.hit(addr, v, None);
        }
        v
    }

    #[inline(always)]
    fn write_with(&mut self, addr: u16, v: u8, f: impl FnOnce(&mut B, u8)) {
        if !self.w().writes(addr) {
            return f(self.inner, v);
        }
        // SAFETY: as in `hit`.
        let t = unsafe { (*self.cpu).cycles };
        let old = self.probe.peek(addr, t);
        f(self.inner, v);
        self.hit(addr, v, Some(old));
    }
}

impl<B: Bus> Bus for WatchBus<'_, B> {
    jennings_core::forward_devices!(B, inner);

    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.read_with(addr, |b| b.read(addr))
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.write_with(addr, v, |b, v| b.write(addr, v))
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.read_with(addr, |b| b.load(addr))
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.write_with(addr, v, |b, v| b.store(addr, v))
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.read_with(addr, |b| b.stack_read(addr))
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.write_with(addr, v, |b, v| b.stack_write(addr, v))
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        self.cpu = cpu;
        self.inner.sync(cpu)
    }

    #[inline(always)]
    fn target(&self, addr: u16) -> Option<i32> {
        self.inner.target(addr)
    }

    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.inner.peek(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.inner.poke(addr, v)
    }
}

impl State {
    /// A dummy access of a register the device sees on cycle `t`, `v` the byte read or
    /// written over `old`: a hit of the drive's watchpoints when it meets one.
    #[cold]
    #[inline(never)]
    pub(super) fn dummy_hit(&mut self, addr: u16, v: u8, old: Option<u8>, t: u64) {
        // SAFETY: set by the run of the drive owning both, cleared when it ends.
        let w = unsafe { &mut *self.wp };
        let watched = if old.is_some() {
            w.writes(addr)
        } else {
            w.reads(addr)
        };
        if watched {
            let chip = region_chip(self.decode(addr));
            w.now(self.pc as u16, addr, v, old, t as i64, true, chip);
        }
    }

    /// Flip the halt line from cycle `t`: the drive stopped at a watchpoint hit or a
    /// breakpoint, which ends a bus run fencing on it (`Bus::run`).
    pub(super) fn drive_stop(&mut self, t: u64) {
        if let Some(w) = self.wire {
            let line = crate::iec::halt(self.slot);
            w.drive(line, w.level(line, t), t);
        }
    }

    /// Take back the flip [`State::drive_stop`] made on cycle `t`, once the run it ended is
    /// over: the wires keep no trace of the stop (on cycle 0, none once it is history).
    pub(super) fn undo_stop(&mut self, t: u64) {
        if let Some(w) = self.wire {
            let line = crate::iec::halt(self.slot);
            if t == 0 {
                w.drive(line, w.level(line, t), t);
            } else {
                w.schedule(t - 1, &[], 1 << line);
            }
        }
    }
}
