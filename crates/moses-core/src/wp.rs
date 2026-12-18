//! Data watchpoints: CPU reads and writes of address ranges, with a condition on the byte,
//! that stop the run at the next decode (`docs/native.md`, Watchpoints).

use std::collections::VecDeque;

use jennings_core::device::access_offset;
use jennings_core::{AddrSet, Cpu};

use crate::machine::Core;
use crate::prog::peek;
use crate::sys::{Host, Sys};

/// CPU data reads (`read`) and writes (`write`) of `lo..=hi` meeting a condition on the byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watchpoint {
    pub id: u32,
    pub lo: u16,
    pub hi: u16,
    pub read: bool,
    pub write: bool,
    /// `Some(v)`: only a byte `b` with `b & mask == v & mask` meets it.
    pub value: Option<u8>,
    pub mask: u8,
    /// Only a write that changes the byte meets it (reads are not affected).
    pub changed: bool,
}

impl Watchpoint {
    /// Whether an access of `addr` with byte `v` meets it: a write when `old` (the byte it
    /// replaces) is given, else a read.
    #[inline]
    pub fn holds(&self, addr: u16, v: u8, old: Option<u8>) -> bool {
        (if old.is_some() { self.write } else { self.read })
            && (self.lo..=self.hi).contains(&addr)
            && self.value.is_none_or(|w| (v ^ w) & self.mask == 0)
            && !(self.changed && old == Some(v))
    }
}

/// The access that met a watchpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    /// The accessing instruction's pc; for an interrupt sequence, the pc it pushes.
    pub pc: u16,
    pub addr: u16,
    /// The byte read or written.
    pub value: u8,
    /// The byte a write replaces; `None` for a read.
    pub old: Option<u8>,
    /// The id of the watchpoint met.
    pub target: u32,
    /// The cycle of the access's bus cycle.
    pub cycle: i64,
    /// A dummy access: an indexed mode's read at the uncarried address, or the first of an
    /// I/O read-modify-write's two writes.
    pub dummy: bool,
}

/// The instruction `Core::step` is running, as its accesses are placed on their cycles.
#[derive(Clone, Copy, Default)]
struct Insn {
    pc: u16,
    op: u8,
    x: u8,
    y: u8,
    sp: u8,
}

/// The watchpoints set, the hits waiting for a decode to stop at, and the cycles the
/// instruction in progress ran its bus cycles on.
#[derive(Clone, Default)]
pub struct Watchpoints {
    list: Vec<Watchpoint>,
    reads: AddrSet,
    writes: AddrSet,
    next: u32,
    /// The hits not yet stopped at, oldest first: one stop at a decode each.
    pub hits: VecDeque<Hit>,
    insn: Insn,
    /// `at[k]`: the cycle of bus cycle `k` (the opcode fetch is 0) of the instruction in
    /// progress, for the `n` run so far.
    at: [i64; 8],
    n: usize,
}

impl Watchpoints {
    /// Set `w` (its `id` is assigned): its id.
    pub fn add(&mut self, mut w: Watchpoint) -> u32 {
        w.id = self.next;
        self.next += 1;
        self.list.push(w);
        self.index();
        w.id
    }

    /// Clear watchpoint `id`, and its hits waiting: whether it was set.
    pub fn remove(&mut self, id: u32) -> bool {
        let n = self.list.len();
        self.list.retain(|w| w.id != id);
        self.hits.retain(|h| h.target != id);
        self.index();
        self.list.len() != n
    }

    fn index(&mut self) {
        (self.reads, self.writes) = (AddrSet::default(), AddrSet::default());
        for w in &self.list {
            let (lo, hi) = (w.lo as u32, w.hi as u32 + 1);
            if w.read {
                self.reads.insert_range(lo, hi);
            }
            if w.write {
                self.writes.insert_range(lo, hi);
            }
        }
    }

    /// The watchpoints set, in the order set.
    pub fn list(&self) -> &[Watchpoint] {
        &self.list
    }

    /// Whether any watchpoint is set.
    pub fn any(&self) -> bool {
        !self.list.is_empty()
    }

    #[inline(always)]
    pub fn reads(&self, addr: u16) -> bool {
        self.reads.contains(addr)
    }

    #[inline(always)]
    pub fn writes(&self, addr: u16) -> bool {
        self.writes.contains(addr)
    }

    /// An opcode fetch (or an interrupt's first cycle) on cycle `t`.
    #[inline(always)]
    pub fn fetch(&mut self, t: i64) {
        self.at[0] = t;
        self.n = 1;
    }

    /// The instruction in progress ran its next bus cycle on cycle `t`.
    #[inline(always)]
    pub fn tick(&mut self, t: i64) {
        if self.n < self.at.len() {
            self.at[self.n] = t;
            self.n += 1;
        }
    }

    /// `Core::step` runs opcode `op` at `pc` with `cpu`'s registers.
    #[inline(always)]
    pub fn begin(&mut self, pc: u16, op: u8, cpu: &Cpu) {
        self.insn = Insn {
            pc,
            op,
            x: cpu.x,
            y: cpu.y,
            sp: cpu.sp,
        };
    }

    /// The first watchpoint an access meets.
    fn met(&self, addr: u16, v: u8, old: Option<u8>) -> Option<u32> {
        self.list
            .iter()
            .find(|w| w.holds(addr, v, old))
            .map(|w| w.id)
    }

    /// An access made on its own bus cycle `cycle`, by the instruction or interrupt at `pc`.
    pub fn now(&mut self, pc: u16, addr: u16, v: u8, old: Option<u8>, cycle: i64, dummy: bool) {
        if let Some(target) = self.met(addr, v, old) {
            self.hits.push_back(Hit {
                pc,
                addr,
                value: v,
                old,
                target,
                cycle,
                dummy,
            });
        }
    }

    /// An access the instruction in `Core::step` makes, `s` as it stands: placed on its bus
    /// cycle by jennings' `access_offset`, past cycles as they ran, later ones counted on.
    fn stepped(&mut self, s: &Sys, addr: u16, v: u8, old: Option<u8>) {
        let Some(target) = self.met(addr, v, old) else {
            return;
        };
        let mut cpu = Cpu::new();
        let i = self.insn;
        (cpu.pc, cpu.op, cpu.x, cpu.y, cpu.sp) = (i.pc, i.op, i.x, i.y, i.sp);
        let k = access_offset(&cpu, addr, old.is_some(), |a| {
            peek(s, a).unwrap_or(s.ram[a as usize])
        }) as usize;
        let last = self.n.max(1) - 1;
        let cycle = if k <= last {
            self.at[k]
        } else {
            self.at[last] + (k - last) as i64
        };
        self.hits.push_back(Hit {
            pc: i.pc,
            addr,
            value: v,
            old,
            target,
            cycle,
            dummy: false,
        });
    }
}

/// Check an access `Core::step`'s instruction makes against `s`'s watchpoints.
#[cold]
#[inline(never)]
pub fn stepped(s: &mut Sys, addr: u16, v: u8, old: Option<u8>) {
    if let Some(mut w) = s.wp.take() {
        w.stepped(s, addr, v, old);
        s.wp = Some(w);
    }
}

/// A run with watchpoints set: a host with [`Host::WATCH`].
pub struct Watched<'a, H: Host>(pub &'a mut H);

impl<H: Host> Host for Watched<'_, H> {
    const SEG: bool = H::SEG;
    const WATCH: bool = true;
    fn sid_read(&mut self, dev: usize, cycle: i64, reg: u8) -> u8 {
        self.0.sid_read(dev, cycle, reg)
    }
    fn sid_write(&mut self, dev: usize, cycle: i64, reg: u8, value: u8) {
        self.0.sid_write(dev, cycle, reg, value)
    }
    fn event(&mut self, cycle: i64, name: u8) {
        self.0.event(cycle, name)
    }
    fn trap(&mut self, core: &mut Core) -> bool {
        self.0.trap(core)
    }
    fn decode(&mut self, core: &mut Core) {
        self.0.decode(core)
    }
    fn port_write(&mut self, core: &mut Core) {
        self.0.port_write(core)
    }
    fn trap_writes(&self) -> bool {
        self.0.trap_writes()
    }
    fn io(&mut self, addr: u16, value: u8, write: bool) {
        self.0.io(addr, value, write)
    }
    fn failed(&self) -> bool {
        self.0.failed()
    }
    const EXT: bool = H::EXT;
    fn ext_read(&mut self, addr: u16) -> u8 {
        self.0.ext_read(addr)
    }
    fn ext_write(&mut self, addr: u16, value: u8) {
        self.0.ext_write(addr, value)
    }
}
