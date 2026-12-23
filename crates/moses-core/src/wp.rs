//! Data watchpoints: CPU reads and writes of address ranges, with a condition on the byte,
//! that stop the run at the next decode; and pc breakpoints, that stop it at a decode
//! (`docs/native.md`, Watchpoints).

use std::collections::VecDeque;

use jennings_core::device::{access_offset, timing};
use jennings_core::{AddrSet, Cpu};

use crate::cart::{CART, OPEN};
use crate::machine::Core;
use crate::prog::peek;
use crate::smc::{io_target, T_RAM};
use crate::sys::{Host, Sys, BASIC, CHARGEN, IO, KERNAL, RAM};

/// The chips a hit reports beyond `smc`'s `T_*` (RAM and the I/O chips): the three ROMs a
/// read can reach, and the 6510's on-chip port at `$00`/`$01`.
pub const T_BASIC: u8 = 8;
pub const T_CHARGEN: u8 = 9;
pub const T_KERNAL: u8 = 10;
pub const T_PORT: u8 = 11;
/// A cartridge's `$8000` window, its `$A000`/`$E000` window, and the pages Ultimax leaves
/// unconnected.
pub const T_ROML: u8 = 12;
pub const T_ROMH: u8 = 13;
pub const T_OPEN: u8 = 14;
/// The names of the chips a hit reports, indexed by code: `smc.TARGETS` and then the ROMs,
/// the port and the cartridge's.
pub const CHIPS: [&str; 15] = [
    "ram", "vic", "sid", "colour", "cia1", "cia2", "io1", "io2", "basic", "chargen", "kernal",
    "port", "roml", "romh", "open",
];

/// The chip a CPU access of `addr` reaches under `s`'s banking: a write under a ROM reaches
/// the RAM below it, except in Ultimax, where the RAM is not there.
pub fn chip(s: &Sys, addr: u16, write: bool) -> u8 {
    if addr < 2 {
        return T_PORT;
    }
    let ultimax = s.cart.as_deref().is_some_and(|c| c.ultimax());
    match s.map[(addr >> 12) as usize] {
        IO => io_target(addr),
        OPEN => T_OPEN,
        _ if write && !ultimax => T_RAM,
        CART if addr < 0xA000 => T_ROML,
        CART => T_ROMH,
        k if k == BASIC as u8 => T_BASIC,
        k if k == CHARGEN as u8 => T_CHARGEN,
        k if k == KERNAL as u8 => T_KERNAL,
        k => {
            debug_assert_eq!(k, RAM as u8);
            T_RAM
        }
    }
}

/// The cartridge bank an access reaching `chip` reached: `None` but through ROML or ROMH.
pub fn bank(s: &Sys, chip: u8) -> Option<u16> {
    if chip == T_ROML || chip == T_ROMH {
        s.cart.as_deref().map(|c| c.bank)
    } else {
        None
    }
}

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
    /// Dummy accesses meet it too.
    pub dummy: bool,
}

impl Watchpoint {
    /// Whether an access of `addr` with byte `v` meets it: a write when `old` (the byte it
    /// replaces) is given, else a read; `dummy` for a dummy access.
    #[inline]
    pub fn holds(&self, addr: u16, v: u8, old: Option<u8>, dummy: bool) -> bool {
        (if old.is_some() { self.write } else { self.read })
            && (self.lo..=self.hi).contains(&addr)
            && (self.dummy || !dummy)
            && self.value.is_none_or(|w| (v ^ w) & self.mask == 0)
            && !(self.changed && old == Some(v))
    }
}

/// A pc breakpoint on the inclusive interval `addr..=end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Breakpoint {
    pub id: u32,
    pub addr: u16,
    pub end: u16,
}

/// What a run stopped at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// An access that met watchpoints.
    Watch(Hit),
    /// A decode of a breakpoint's address: the pc, and the cycle of its opcode fetch.
    Break { pc: u16, cycle: i64 },
    /// A drive's CPU at the instruction start a step or a run to a drive cycle waited for
    /// (`docs/drives.md`, Drive steps): its pc and cycle, and whether the CPU entered an
    /// interrupt handler after the instruction before it (`pc` the handler's first).
    Step { pc: u16, cycle: i64, entered: bool },
}

/// The access that met watchpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    /// The accessing instruction's pc; for an interrupt sequence, the pc it pushes.
    pub pc: u16,
    pub addr: u16,
    /// The byte read or written.
    pub value: u8,
    /// The byte a write replaces; `None` for a read.
    pub old: Option<u8>,
    /// The ids of the watchpoints met, in the order set.
    pub targets: Vec<u32>,
    /// The cycle of the access's bus cycle.
    pub cycle: i64,
    /// A dummy access: an indexed mode's read at the uncarried address, or the first of an
    /// I/O read-modify-write's two writes.
    pub dummy: bool,
    /// The chip the access reached: an index of [`CHIPS`].
    pub chip: u8,
    /// The cartridge bank the access reached through ROML or ROMH.
    pub bank: Option<u16>,
}

impl Hit {
    /// The first watchpoint met.
    pub fn target(&self) -> u32 {
        self.targets[0]
    }

    /// The access was a write.
    pub fn write(&self) -> bool {
        self.old.is_some()
    }
}

/// One CPU data transfer and the decode it belongs to.
#[derive(Clone, Copy)]
pub struct Access {
    pub cycle: i64,
    pub start: i64,
    pub pc: u16,
    pub op: u16,
    pub addr: u16,
    pub mapping: u16,
    pub value: u8,
    pub chip: u8,
    pub write: bool,
    pub dummy: bool,
}

/// Bounded CPU data history, independent of stops.
#[derive(Clone, Default)]
pub struct AccessLog {
    pub limit: usize,
    pub active: bool,
    pub rows: VecDeque<Access>,
    pub dropped: usize,
}

impl AccessLog {
    pub fn push(&mut self, row: Access) {
        if !self.active {
            return;
        }
        // Pointer reads can be delivered after the indexed dummy read.
        let mut at = self.rows.len();
        while at > 0 && self.rows[at - 1].cycle > row.cycle {
            at -= 1;
        }
        self.rows.insert(at, row);
        if self.rows.len() > self.limit {
            self.rows.pop_front();
            self.dropped += 1;
        }
    }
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

/// The watchpoints and breakpoints set, the hits waiting for a decode to stop at, and the
/// cycles the instruction in progress ran its bus cycles on.
#[derive(Clone, Default)]
pub struct Watchpoints {
    list: Vec<Watchpoint>,
    reads: AddrSet,
    writes: AddrSet,
    next: u32,
    breaks: Vec<Breakpoint>,
    pcs: AddrSet,
    next_break: u32,
    /// The hits not yet stopped at, oldest first: one stop at a decode each.
    pub hits: VecDeque<Hit>,
    /// A breakpoint stop a hit's stop pre-empted at its decode: the opcode fetch's cycle and
    /// the pc, for the next run starting at that decode once the hits there are stopped at.
    pub owed: Option<(i64, u16)>,
    pub accesses: AccessLog,
    insn: Insn,
    ordinal: usize,
    cross: bool,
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

    /// Clear watchpoint `id`, and its hits waiting (a hit that met others stays, for them):
    /// whether it was set.
    pub fn remove(&mut self, id: u32) -> bool {
        let n = self.list.len();
        self.list.retain(|w| w.id != id);
        for h in &mut self.hits {
            h.targets.retain(|&t| t != id);
        }
        self.hits.retain(|h| !h.targets.is_empty());
        self.index();
        self.list.len() != n
    }

    /// Set a breakpoint at `addr`: its id.
    pub fn add_break(&mut self, addr: u16) -> u32 {
        self.add_break_range(addr, addr)
    }

    /// Set a breakpoint across an inclusive address range.
    pub fn add_break_range(&mut self, addr: u16, end: u16) -> u32 {
        let id = self.next_break;
        self.next_break += 1;
        self.breaks.push(Breakpoint { id, addr, end });
        self.pcs.insert_range(addr as u32, end as u32 + 1);
        id
    }

    /// Clear breakpoint `id`: whether it was set.
    pub fn remove_break(&mut self, id: u32) -> bool {
        let n = self.breaks.len();
        self.breaks.retain(|b| b.id != id);
        self.pcs = AddrSet::default();
        for b in &self.breaks {
            self.pcs.insert_range(b.addr as u32, b.end as u32 + 1);
        }
        if self.owed.is_some_and(|(_, pc)| !self.pcs.contains(pc)) {
            self.owed = None;
        }
        self.breaks.len() != n
    }

    /// Discard the hits waiting and a breakpoint stop owed.
    pub fn drop_hits(&mut self) {
        self.discard(true, true);
    }

    pub fn discard(&mut self, hits: bool, brk: bool) {
        if hits {
            self.hits.clear();
        }
        if brk {
            self.owed = None;
        }
    }

    /// The stop a run starting at the decode of `pc`, its opcode fetched on cycle `fetch`,
    /// makes there at once: the oldest hit waiting, else the breakpoint owed there.
    pub fn resume(&mut self, fetch: i64, pc: u16) -> Option<Stop> {
        if let Some(hit) = self.hits.pop_front() {
            return Some(Stop::Watch(hit));
        }
        self.owed
            .take()
            .filter(|&owed| owed == (fetch, pc) && self.pcs.contains(pc))
            .map(|(cycle, pc)| Stop::Break { pc, cycle })
    }

    /// The stop a CPU that runs whole instructions (a drive's) makes at its instruction
    /// start at `pc` on cycle `t`: where it stopped before (`again`), as
    /// [`Watchpoints::resume`]; else, as at a decode, the oldest hit waiting with a
    /// breakpoint at `pc` owed behind it, or that breakpoint.
    pub fn start(&mut self, t: i64, pc: u16, again: bool) -> Option<Stop> {
        if again {
            return self.resume(t, pc);
        }
        self.owed = None;
        let hit = self.hits.pop_front();
        if self.breaks_at(pc) {
            if hit.is_none() {
                return Some(Stop::Break { pc, cycle: t });
            }
            self.owed = Some((t, pc));
        }
        hit.map(Stop::Watch)
    }

    /// The oldest breakpoint at `pc` whose stop is owed at the decode of `pc` fetched on
    /// cycle `fetch`.
    pub fn owed_at(&self, fetch: i64, pc: u16) -> Option<u32> {
        self.owed.filter(|&owed| owed == (fetch, pc))?;
        self.breaks
            .iter()
            .find(|b| (b.addr..=b.end).contains(&pc))
            .map(|b| b.id)
    }

    /// The breakpoints set, in the order set.
    pub fn breaks(&self) -> &[Breakpoint] {
        &self.breaks
    }

    /// Whether a breakpoint is set at `pc`.
    #[inline(always)]
    pub fn breaks_at(&self, pc: u16) -> bool {
        self.pcs.contains(pc)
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

    /// Whether any watchpoint or breakpoint is set.
    pub fn any(&self) -> bool {
        self.accesses.limit != 0 || !self.list.is_empty() || !self.breaks.is_empty()
    }

    #[inline(always)]
    pub fn reads(&self, addr: u16) -> bool {
        self.accesses.active || self.reads.contains(addr)
    }

    #[inline(always)]
    pub fn writes(&self, addr: u16) -> bool {
        self.accesses.active || self.writes.contains(addr)
    }

    /// An opcode fetch (or an interrupt's first cycle) on cycle `t`: a breakpoint stop owed
    /// at an earlier decode lapses.
    #[inline(always)]
    pub fn fetch(&mut self, t: i64) {
        self.owed = None;
        self.accesses.active = self.accesses.limit != 0;
        self.at[0] = t;
        self.n = 1;
    }

    pub fn start_cycle(&self) -> i64 {
        self.at[0]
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
    pub fn begin(&mut self, pc: u16, op: u8, cpu: &Cpu, cross: bool) {
        self.ordinal = 0;
        self.cross = cross;
        self.insn = Insn {
            pc,
            op,
            x: cpu.x,
            y: cpu.y,
            sp: cpu.sp,
        };
    }

    /// The watchpoints an access meets, in the order set.
    fn met(&self, addr: u16, v: u8, old: Option<u8>, dummy: bool) -> Vec<u32> {
        self.list
            .iter()
            .filter(|w| w.holds(addr, v, old, dummy))
            .map(|w| w.id)
            .collect()
    }

    /// An access reaching `chip`, made on its own bus cycle `cycle` by the instruction or
    /// interrupt at `pc`.
    #[allow(clippy::too_many_arguments)]
    pub fn now(
        &mut self,
        pc: u16,
        addr: u16,
        v: u8,
        old: Option<u8>,
        cycle: i64,
        dummy: bool,
        chip: u8,
    ) {
        self.now_banked(pc, addr, v, old, cycle, dummy, (chip, None));
    }

    /// [`Watchpoints::now`] with the cartridge bank reached through ROML or ROMH.
    #[allow(clippy::too_many_arguments)]
    pub fn now_banked(
        &mut self,
        pc: u16,
        addr: u16,
        v: u8,
        old: Option<u8>,
        cycle: i64,
        dummy: bool,
        (chip, bank): (u8, Option<u16>),
    ) {
        let targets = self.met(addr, v, old, dummy);
        if !targets.is_empty() {
            self.hits.push_back(Hit {
                pc,
                addr,
                value: v,
                old,
                targets,
                cycle,
                dummy,
                chip,
                bank,
            });
        }
    }

    /// An access the instruction in `Core::step` makes, `s` as it stands: placed on its bus
    /// cycle by jennings' timing, past cycles as they ran, later ones counted on.
    fn stepped(&mut self, s: &Sys, addr: u16, v: u8, old: Option<u8>) {
        let i = self.insn;
        let offset = if self.accesses.active {
            // An effective address can alias a pointer byte. Count semantic accesses.
            let tm = timing(i.op);
            let j = self.ordinal;
            self.ordinal += 1;
            tm.at.get(j).map(|&at| {
                at as usize + usize::from(self.cross && tm.cross && j == tm.data as usize)
            })
        } else {
            None
        };
        let k = offset.unwrap_or_else(|| {
            let mut cpu = Cpu::new();
            (cpu.pc, cpu.op, cpu.x, cpu.y, cpu.sp) = (i.pc, i.op, i.x, i.y, i.sp);
            access_offset(&cpu, addr, old.is_some(), |a| {
                peek(s, a).unwrap_or(s.ram[a as usize])
            }) as usize
        });
        let last = self.n.max(1) - 1;
        let cycle = if k <= last {
            self.at[k]
        } else {
            self.at[last] + (k - last) as i64
        };
        let target = chip(s, addr, old.is_some());
        if self.accesses.active && offset.is_none() {
            // A host edit after decode can invalidate the opcode's timing table.
            self.accesses.dropped += 1;
        } else if self.accesses.active {
            self.accesses.push(Access {
                start: self.at[0],
                cycle,
                pc: i.pc,
                op: i.op.into(),
                addr,
                mapping: s.mapping() | (s.bits as u16 & 7),
                value: v,
                chip: target,
                write: old.is_some(),
                dummy: false,
            });
        }
        self.now_banked(i.pc, addr, v, old, cycle, false, (target, bank(s, target)));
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
