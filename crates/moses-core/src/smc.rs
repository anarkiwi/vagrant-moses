//! The self-modifying-code recorder: RAM and I/O writers, and every fetch or control
//! read whose byte departs from the image armed at lift time, as deduplicated event keys.
//!
//! A decode attributes the writes made since the previous decode to the instruction that made
//! them (or to the interrupt entry that pushed them), when they changed the byte; follows the
//! interrupt contexts by stack pointer; and checks the bytes the instruction at `pc` fetches or
//! reads as control (opcode, operands, indirect pointers with the `JMP ($xxFF)` page wrap,
//! `RTS`/`RTI` return bytes) under the live bank view.

use crate::calls::Calls;
use crate::frames::Frames;
use crate::machine::{IRQ_VECTOR, NMI_VECTOR};
use crate::sys::{banking, Sys, IO, RAM};
use crate::trace::{Scan, Tracer};

/// Writer kinds; [`W_HOST`] marks a byte the host wrote and is never reported.
pub const W_NONE: u8 = 0;
pub const W_CPU: u8 = 1;
pub const W_IRQ: u8 = 2;
pub const W_NMI: u8 = 3;
pub const W_BRK: u8 = 4;
pub const W_DMA: u8 = 5;
pub const W_PORT: u8 = 6;
pub const W_RESET: u8 = 7;
pub const W_HOST: u8 = 8;
pub const WRITERS: [&str; 8] = [
    "none", "cpu", "irq_push", "nmi_push", "brk_push", "reu_dma", "cpu_port", "cpu_port",
];

pub const R_OPCODE: u8 = 0;
pub const R_OPERAND: u8 = 1;
pub const R_PTR: u8 = 2;
pub const R_RET: u8 = 3;
pub const R_HWVEC: u8 = 4;
pub const R_KVEC: u8 = 5;
pub const R_BANK: u8 = 6;
pub const ROLES: [&str; 7] = [
    "opcode",
    "operand",
    "ptr_indirect",
    "ret_addr",
    "hw_vector",
    "kernal_vector",
    "bank_reg",
];

pub const T_PRE: u8 = 0;
pub const T_EARLIER: u8 = 1;
pub const T_SAME_CALL: u8 = 2;
pub const T_SAME_INSN: u8 = 3;
pub const T_ASYNC: u8 = 4;
pub const TIMINGS: [&str; 5] = [
    "pre_lift",
    "earlier_call",
    "same_call_earlier",
    "same_insn",
    "async",
];

pub const M_FLAT: u8 = 0;
pub const M_UNDER_ROM: u8 = 1;
pub const M_UNDER_IO: u8 = 2;
pub const M_ROM_VS_RAM: u8 = 3;
pub const MAPPINGS: [&str; 4] = ["flat", "ram_under_rom", "ram_under_io", "rom_vs_ram"];

/// Unclassified event kinds.
pub const U_UNOWNED: u8 = 0;
pub const U_UNATTRIBUTED: u8 = 1;
pub const UNCLASSIFIED: [&str; 2] = ["unowned", "unattributed"];
/// How many unclassified events are kept as a sample.
pub const SAMPLE: usize = 16;

/// Why a run was stopped (`STOPS`); a unit is a call or a frame, a song all of them.
pub const STOP_NONE: u8 = 0;
pub const STOP_UNIT_CYCLES: u8 = 1;
pub const STOP_UNIT_INSNS: u8 = 2;
pub const STOP_SONG_CYCLES: u8 = 3;
pub const STOP_SONG_INSNS: u8 = 4;
pub const STOP_JAM: u8 = 5;
pub const STOPS: [&str; 6] = [
    "none",
    "unit_cycles",
    "unit_insns",
    "song_cycles",
    "song_insns",
    "jam",
];

/// The cycles and instructions a unit and a song (the sum of its units) may run; 0: no limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub unit_cycles: u64,
    pub unit_insns: u64,
    pub song_cycles: u64,
    pub song_insns: u64,
}

const C_MAIN: u8 = 0;
const C_IRQ: u8 = 1;
const C_NMI: u8 = 2;

/// Opcode table entries (`opcode_table`): length in bits 0-1, pointer form in bits 2-3,
/// return pull in bits 4-5.
pub const P_IND: u8 = 1;
pub const P_INDY: u8 = 2;
pub const P_INDX: u8 = 3;
pub const RET_RTS: u8 = 1;
pub const RET_RTI: u8 = 2;

const V_RAM: u8 = 0;
const V_ROM: u8 = 1;
pub(crate) const V_IO: u8 = 2;
const KVEC: std::ops::Range<u16> = 0x0314..0x031A;
const IO_WINDOW: std::ops::RangeInclusive<u16> = 0xD000..=0xDFFF;
/// A decode window holds an instruction's stores and one interrupt entry's pushes.
const WINDOW: usize = 8;
const KEYS: usize = 1 << 19;

/// The last writer of a byte, or of the port's bank bits: `t` the cycle the writing
/// instruction was decoded on (a push: the handler's first decode; DMA: the write's cycle).
#[derive(Clone, Copy)]
struct Owner {
    call: i32,
    pc: u16,
    kind: u8,
    op: u8,
    ctx: u8,
    under_rom: bool,
    t: i64,
}

impl Default for Owner {
    fn default() -> Self {
        Owner {
            call: 0,
            pc: 0,
            kind: W_NONE,
            op: 0,
            ctx: C_MAIN,
            under_rom: false,
            t: -1,
        }
    }
}

const RESET: Owner = Owner {
    call: -1,
    pc: 0,
    kind: W_RESET,
    op: 0,
    ctx: C_MAIN,
    under_rom: false,
    t: -1,
};

#[derive(Clone, Copy)]
struct Prev {
    pc: u16,
    op: u8,
    x: u8,
    sp: u8,
    bits: i32,
    t: i64,
}

/// A byte's last writer as the host reads it: `(kind, pc, opcode, cycle)`, `W_NONE` and cycle
/// -1 when nothing wrote it since the recorder was armed.
pub type Writer = (u8, u16, u8, i64);

/// A logged write: `(cycle, addr, pc, value, old, opcode, kind, target)`.
pub type Write = (i64, u16, u16, u8, u8, u8, u8, u8);

/// A write awaiting attribution: `(addr, old RAM byte, push, (I/O value, register before))`.
type Pending = (u16, u8, bool, Option<(u8, u8)>);

/// Where a store landed: RAM, or the I/O chip that took it.
pub const T_RAM: u8 = 0;
pub const T_VIC: u8 = 1;
pub const T_SID: u8 = 2;
pub const T_COLOUR: u8 = 3;
pub const T_CIA1: u8 = 4;
pub const T_CIA2: u8 = 5;
pub const T_IO1: u8 = 6;
pub const T_IO2: u8 = 7;

/// The chip an I/O-window store to `addr` reaches.
pub fn io_target(addr: u16) -> u8 {
    match addr >> 8 & 0x0F {
        0x0..=0x3 => T_VIC,
        0x4..=0x7 => T_SID,
        0x8..=0xB => T_COLOUR,
        0xC => T_CIA1,
        0xD => T_CIA2,
        0xE => T_IO1,
        _ => T_IO2,
    }
}

/// A bounded log of the writes to `lo..=hi`, the latest `limit` kept.
pub struct WatchLog {
    bus: bool,
    lo: u16,
    hi: u16,
    limit: usize,
    pub log: std::collections::VecDeque<Write>,
    pub dropped: u64,
}

impl WatchLog {
    fn push(&mut self, w: Write) {
        if self.limit == 0 {
            self.dropped += 1;
            return;
        }
        if self.log.len() == self.limit {
            self.log.pop_front();
            self.dropped += 1;
        }
        self.log.push_back(w);
    }
}

/// One deduplicated event: its key and the index (call, or frame once a frame clock is set)
/// it was first seen at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub key: u32,
    pub first: i64,
}

impl Event {
    /// `(writer, writer opcode, role, timing, mapping)` indices; the opcode is the store's
    /// for `cpu` and the port write's for `cpu_port`, `None` for a reset port.
    pub fn fields(&self) -> (u8, Option<u8>, u8, u8, u8) {
        let k = self.key;
        let writer = (k >> 16) as u8;
        let op = (writer == W_CPU || writer == W_PORT).then_some((k >> 8) as u8);
        (
            writer,
            op,
            (k >> 5 & 7) as u8,
            (k >> 2 & 7) as u8,
            (k & 3) as u8,
        )
    }
}

/// The bytes of the zero-page pointer at `p`, wrapping in page zero.
pub(crate) fn zp_ptr(p: u8) -> [u16; 2] {
    [p as u16, p.wrapping_add(1) as u16]
}

/// The bytes of the `JMP ($xxxx)` pointer at `w`, wrapping in its page.
pub(crate) fn ind_ptr(w: u16) -> [u16; 2] {
    [w, w & 0xFF00 | (w as u8).wrapping_add(1) as u16]
}

/// What the CPU sees at `addr` under port bits `bits`: RAM, ROM or I/O (`$00`/`$01` are I/O).
pub(crate) fn view(bits: i32, addr: u16) -> u8 {
    if addr < 2 {
        return V_IO;
    }
    let (basic, kernal, chargen, io) = banking(bits as u8);
    let rom = match addr >> 12 {
        0xA | 0xB => basic,
        0xD if io => return V_IO,
        0xD => chargen,
        0xE | 0xF => kernal,
        _ => false,
    };
    if rom {
        V_ROM
    } else {
        V_RAM
    }
}

/// A byte as the CPU sees it now, without a device read: RAM stands in under I/O.
pub(crate) fn peek(s: &Sys, addr: u16) -> (u8, u8) {
    if addr < 2 {
        let v = if addr == 0 { s.port_dir } else { s.port_in() };
        return (v, V_IO);
    }
    let k = s.map[(addr >> 12) as usize];
    if k == IO {
        (s.ram[addr as usize], V_IO)
    } else {
        let v = if k as usize == RAM { V_RAM } else { V_ROM };
        (s.image(k)[addr as usize], v)
    }
}

pub struct Recorder {
    base: Box<[u8; 0x10000]>,
    owners: Box<[Owner]>,
    io_writers: Box<[Writer]>,
    table: [u8; 256],
    banked: bool,
    pub call: i32,
    /// Cycles per frame of the frame clock (0: events are indexed by call).
    pub frame_cycles: i64,
    t0: i64,
    index: i64,
    lift_bits: i32,
    ctx: u8,
    stack: [(u8, u8); 256],
    depth: usize,
    port: Owner,
    bits: i32,
    prev: Option<Prev>,
    win: [Pending; WINDOW],
    nwin: usize,
    /// The writer kind of the interrupt entry whose pushes the window holds.
    pub entry: u8,
    /// That entry's kind (`frames::K_*`), for the trace's handler entries.
    pub entry_kind: u8,
    /// The write logs of the watched ranges.
    pub watches: Vec<WatchLog>,
    dirty: bool,
    seen: Box<[u64]>,
    pub events: Vec<Event>,
    pub unclassified: u64,
    pub sample: Vec<(u8, u16, u8, u16)>,
    /// A decode after this cycle stops the run and sets `timed_out`.
    pub deadline: i64,
    pub timed_out: bool,
    song_deadline: i64,
    insn_stop: u64,
    song_insn_stop: u64,
    /// Instructions decoded (the sentinel's fetches not counted).
    pub insns: u64,
    sentinel: u32,
    budget: Budget,
    unit: (i64, u64),
    spent: (u64, u64),
    /// The first limit that stopped the run (`STOPS`).
    pub cause: u8,
    /// The cycle of the decode that hit it.
    pub cause_t: i64,
    /// The lift-fact and record trace, when armed.
    pub tracer: Option<Box<Tracer>>,
    /// The interrupt-driven main-context scan, when armed.
    pub scan: Option<Box<Scan>>,
    /// The native call queue the sentinel's trap runs, when armed.
    pub calls: Option<Box<Calls>>,
    /// The interrupt frame recorder, when armed.
    pub frames: Option<Box<Frames>>,
}

impl Recorder {
    /// A recorder of fetches against `base`; `table` is [`P_IND`]-style per opcode, `banked`
    /// classifies RAM written under ROM or the I/O window by its mapping.
    pub fn new(base: Box<[u8; 0x10000]>, table: [u8; 256], banked: bool) -> Recorder {
        Recorder {
            base,
            owners: vec![Owner::default(); 0x10000].into_boxed_slice(),
            io_writers: vec![(W_NONE, 0, 0, -1); IO_WINDOW.len()].into_boxed_slice(),
            table,
            banked,
            call: -1,
            frame_cycles: 0,
            t0: -1,
            index: -1,
            lift_bits: -1,
            ctx: C_MAIN,
            stack: [(0, 0); 256],
            depth: 0,
            port: RESET,
            bits: -1,
            prev: None,
            win: [(0, 0, false, None); WINDOW],
            nwin: 0,
            entry: W_NONE,
            entry_kind: 0,
            watches: Vec::new(),
            dirty: false,
            seen: vec![0; KEYS / 64].into_boxed_slice(),
            events: Vec::new(),
            unclassified: 0,
            sample: Vec::new(),
            deadline: i64::MAX,
            timed_out: false,
            song_deadline: i64::MAX,
            insn_stop: u64::MAX,
            song_insn_stop: u64::MAX,
            insns: 0,
            sentinel: u32::MAX,
            budget: Budget::default(),
            unit: (0, 0),
            spent: (0, 0),
            cause: STOP_NONE,
            cause_t: 0,
            tracer: None,
            scan: None,
            calls: None,
            frames: None,
        }
    }

    /// Meter units (calls or frames returning to `sentinel`) against `budget` from now.
    pub fn meter(&mut self, budget: Budget, sentinel: u16) {
        (self.budget, self.sentinel) = (budget, sentinel as u32);
        (self.spent, self.cause) = ((0, 0), STOP_NONE);
    }

    /// A unit starts at cycle `t`: its limits, and the song's less what its units spent.
    pub fn begin_unit(&mut self, t: i64) {
        let b = self.budget;
        let cap = |v: u64| v.min(i64::MAX as u64);
        let (song_t, song_i) = (
            cap(b.song_cycles.saturating_sub(self.spent.0)) as i64,
            b.song_insns.saturating_sub(self.spent.1),
        );
        self.unit = (t, self.insns);
        self.deadline = if b.unit_cycles == 0 {
            i64::MAX
        } else {
            t.saturating_add(cap(b.unit_cycles) as i64)
        };
        self.song_deadline = if b.song_cycles == 0 {
            i64::MAX
        } else {
            t.saturating_add(song_t)
        };
        self.insn_stop = if b.unit_insns == 0 {
            u64::MAX
        } else {
            self.insns.saturating_add(b.unit_insns)
        };
        self.song_insn_stop = if b.song_insns == 0 {
            u64::MAX
        } else {
            self.insns.saturating_add(song_i)
        };
        self.timed_out = false;
    }

    /// The unit ends at cycle `t`: its `(instructions, cycles)`, added to the song's.
    pub fn end_unit(&mut self, t: i64) -> (u64, i64) {
        let used = (self.insns - self.unit.1, t - self.unit.0);
        self.spent = (self.spent.0 + used.1 as u64, self.spent.1 + used.0);
        (self.deadline, self.song_deadline) = (i64::MAX, i64::MAX);
        (self.insn_stop, self.song_insn_stop) = (u64::MAX, u64::MAX);
        used
    }

    /// The instruction at `pc` was decoded.
    #[inline(always)]
    pub fn retire(&mut self, pc: u16) {
        self.insns += (pc as u32 != self.sentinel) as u64;
    }

    fn breach(&self, pc: u16, t: i64) -> u8 {
        if t > self.deadline {
            STOP_UNIT_CYCLES
        } else if t > self.song_deadline {
            STOP_SONG_CYCLES
        } else if pc as u32 == self.sentinel {
            STOP_NONE
        } else if self.insns >= self.insn_stop {
            STOP_UNIT_INSNS
        } else if self.insns >= self.song_insn_stop {
            STOP_SONG_INSNS
        } else {
            STOP_NONE
        }
    }

    /// End the pre-lift phase: the bank bits now are the lift-time map.
    pub fn begin(&mut self, bits: i32) {
        (self.call, self.lift_bits, self.index) = (0, bits, 0);
    }

    /// The next call: events are indexed by it unless a frame clock runs.
    pub fn next_call(&mut self) {
        self.call += 1;
        if self.frame_cycles == 0 {
            self.index = self.call as i64;
        }
    }

    /// Index events by frame from the next decode on: `(cycle - t0) / frame_cycles`, `t0`
    /// that decode's cycle.
    pub fn frame_clock(&mut self, frame_cycles: i64) {
        (self.frame_cycles, self.t0) = (frame_cycles, -1);
    }

    /// Whether a watch covers `addr`.
    #[inline(always)]
    pub fn watching(&self, addr: u16) -> bool {
        self.watches.iter().any(|w| (w.lo..=w.hi).contains(&addr))
    }

    /// A CPU write (`push` for an entry or BRK push) of `addr`, which held `old` in RAM;
    /// `io` is `(value, register before)` of a store the I/O window took, which leaves RAM
    /// alone.
    #[inline(always)]
    pub fn note(&mut self, addr: u16, old: u8, push: bool, io: Option<(u8, u8)>) {
        for w in &mut self.win[..self.nwin] {
            if w.0 == addr {
                w.2 |= push;
                w.3 = match (io, w.3) {
                    (Some((v, _)), Some((_, before))) => Some((v, before)),
                    (io, kept) => io.or(kept),
                };
                return;
            }
        }
        if self.nwin < WINDOW {
            self.win[self.nwin] = (addr, old, push, io);
            self.nwin += 1;
        } else {
            self.unclass(U_UNATTRIBUTED, addr, 0, self.prev.map_or(0, |p| p.pc));
        }
    }

    /// A DMA write of `addr` from `old` to `value` under port bits `bits` on cycle `t`.
    pub fn dma(&mut self, addr: u16, old: u8, value: u8, bits: i32, t: i64) {
        let pc = self.prev.map_or(0, |p| p.pc);
        self.watched((t, addr, pc, value, old, 0, W_DMA, T_RAM));
        if old != value {
            self.owners[addr as usize] = Owner {
                call: self.call,
                pc,
                kind: W_DMA,
                op: 0,
                ctx: self.ctx,
                under_rom: view(bits, addr) == V_ROM,
                t,
            };
            self.dirty = true;
        }
    }

    /// Log a write to the ranges watching its address.
    #[inline(always)]
    fn watched(&mut self, w: Write) {
        for log in &mut self.watches {
            if (!log.bus || w.6 == W_DMA) && (log.lo..=log.hi).contains(&w.1) {
                log.push(w);
            }
        }
    }

    /// Log the writes to `lo..=hi` from now, the latest `limit` kept; its index.
    pub fn watch(&mut self, lo: u16, hi: u16, limit: usize) -> usize {
        self.watches.push(WatchLog {
            bus: false,
            lo,
            hi,
            limit,
            log: Default::default(),
            dropped: 0,
        });
        self.watches.len() - 1
    }

    /// Observe individual bus transfers (including both stores of a read-modify-write).
    pub fn bus_watch(&mut self, lo: u16, hi: u16, limit: usize) -> usize {
        let i = self.watch(lo, hi, limit);
        self.watches[i].bus = true;
        i
    }

    pub fn transfer(&mut self, t: i64, addr: u16, value: u8, old: u8, io: bool, push: bool) {
        for log in &mut self.watches {
            if log.bus && (log.lo..=log.hi).contains(&addr) {
                let (pc, op) = self.prev.map_or((0, 0), |p| (p.pc, p.op));
                let kind = if push { self.entry } else { W_CPU };
                let target = if io { io_target(addr) } else { T_RAM };
                log.push((t, addr, pc, value, old, op, kind, target));
            }
        }
    }

    /// Last writer in the current store view, including the I/O window when selected.
    pub fn mapped_writer(&self, addr: u16, io: bool) -> Writer {
        if io && IO_WINDOW.contains(&addr) {
            self.io_writers[(addr & 0xfff) as usize]
        } else {
            self.writer(addr)
        }
    }

    /// The last RAM writer of `addr`, the pending instruction's writes attributed first.
    pub fn writer(&self, addr: u16) -> Writer {
        let o = &self.owners[addr as usize];
        match o.kind {
            W_HOST => (W_HOST, 0, 0, -1),
            k => (k, o.pc, o.op, o.t),
        }
    }

    /// Attribute the writes made since the last decode now, as the next decode would.
    pub fn settle(&mut self, s: &Sys, t: i64) {
        if let Some(p) = self.prev {
            self.attribute(s, p, t);
        }
    }

    pub(crate) fn host_mapped(&mut self, addr: u16, bits: i32, io: bool) {
        if io && IO_WINDOW.contains(&addr) {
            self.io_writers[(addr & 0xfff) as usize] = (W_HOST, 0, 0, -1);
        } else {
            self.host(addr, bits);
        }
    }

    /// The host wrote `addr` (a call frame or the port): no instruction owns it; a port
    /// write resets the bank-bit writer and the map the next decode compares against.
    pub fn host(&mut self, addr: u16, bits: i32) {
        self.dirty = true;
        if addr < 2 {
            self.port = RESET;
            self.bits = bits;
        } else {
            self.owners[addr as usize] = Owner {
                kind: W_HOST,
                ..Owner::default()
            };
        }
    }

    fn unclass(&mut self, kind: u8, addr: u16, role: u8, pc: u16) {
        self.unclassified += 1;
        if self.sample.len() < SAMPLE {
            self.sample.push((kind, addr, role, pc));
        }
    }

    fn timing(&self, o: &Owner, pc: u16) -> u8 {
        if o.kind == W_IRQ || o.kind == W_NMI || o.ctx != C_MAIN {
            T_ASYNC
        } else if o.call < 0 {
            T_PRE
        } else if o.call < self.call {
            T_EARLIER
        } else if o.pc == pc && self.ctx == C_MAIN {
            T_SAME_INSN
        } else {
            T_SAME_CALL
        }
    }

    fn emit(&mut self, o: Owner, role: u8, pc: u16, mapping: u8) {
        let timing = self.timing(&o, pc);
        let key = (o.kind as u32) << 16
            | (o.op as u32) << 8
            | (role as u32) << 5
            | (timing as u32) << 2
            | mapping as u32;
        let (word, bit) = ((key >> 6) as usize, 1u64 << (key & 63));
        if self.seen[word] & bit == 0 {
            self.seen[word] |= bit;
            self.events.push(Event {
                key,
                first: self.index,
            });
        }
    }

    /// A byte fetched or read as control by the instruction at `pc`.
    fn check(&mut self, addr: u16, (value, fview): (u8, u8), role: u8, pc: u16, from_rom: bool) {
        if self.call < 0 {
            return;
        }
        let role = if role == R_PTR && from_rom && KVEC.contains(&addr) {
            R_KVEC
        } else {
            role
        };
        if fview != V_RAM {
            if fview == V_IO || value != self.base[addr as usize] {
                self.emit(self.port, role, pc, M_ROM_VS_RAM);
            }
            return;
        }
        let o = self.owners[addr as usize];
        match o.kind {
            W_NONE => {
                if value != self.base[addr as usize] {
                    self.unclass(U_UNOWNED, addr, role, pc);
                }
            }
            W_HOST => {}
            _ => {
                let mapping = if self.banked && o.under_rom {
                    M_UNDER_ROM
                } else if self.banked && IO_WINDOW.contains(&addr) {
                    M_UNDER_IO
                } else {
                    M_FLAT
                };
                self.emit(o, role, pc, mapping);
            }
        }
    }

    /// Give the window's changed bytes to the instruction `p` (or the entry that pushed them,
    /// whose handler is decoded at `t`).
    fn attribute(&mut self, s: &Sys, p: Prev, t: i64) {
        for i in 0..std::mem::take(&mut self.nwin) {
            let (addr, old, push, io) = self.win[i];
            let kind = if !push { W_CPU } else { self.entry };
            let (op, when) = if kind == W_CPU { (p.op, p.t) } else { (0, t) };
            let (value, before, target) = match io {
                Some((v, reg)) => (v, reg, io_target(addr)),
                None => (s.ram[addr as usize], old, T_RAM),
            };
            self.watched((when, addr, p.pc, value, before, op, kind, target));
            if value == before {
                continue;
            }
            if io.is_some() {
                self.io_writers[(addr & 0xfff) as usize] = (kind, p.pc, op, when);
                continue;
            }
            if kind == W_NONE {
                self.unclass(U_UNATTRIBUTED, addr, 0, p.pc);
                continue;
            }
            self.owners[addr as usize] = Owner {
                call: self.call,
                pc: p.pc,
                kind,
                op,
                ctx: self.ctx,
                under_rom: view(p.bits, addr) == V_ROM,
                t: when,
            };
        }
    }

    /// The decode of the instruction at the CPU's `pc` (registers `a`, `x`, `y`, `sp`) at
    /// cycle `t`; true stops the run.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(&mut self, s: &Sys, pc: u16, a: u8, x: u8, y: u8, sp: u8, t: i64) -> bool {
        if self.frame_cycles > 0 {
            if self.t0 < 0 {
                self.t0 = t;
            }
            self.index = (t - self.t0) / self.frame_cycles;
        }
        let cause = self.breach(pc, t);
        let stop = cause != STOP_NONE;
        if stop && self.cause == STOP_NONE {
            (self.cause, self.cause_t) = (cause, t);
        }
        self.timed_out |= stop;
        if let Some(tr) = self.tracer.as_deref_mut() {
            tr.decode(s, pc, a, x, y, sp, self.timed_out);
        }
        if let Some(p) = self.prev {
            let idle = p.pc == pc && p.x == x && p.sp == sp && p.bits == s.bits;
            if idle && self.nwin == 0 && self.entry == W_NONE && !self.dirty {
                self.scan(s, pc, x, y, t);
                return stop;
            }
            self.attribute(s, p, t);
            if self.bits >= 0 && s.bits != self.bits {
                self.port = Owner {
                    call: self.call,
                    pc: p.pc,
                    kind: W_PORT,
                    op: p.op,
                    ctx: self.ctx,
                    under_rom: false,
                    t: p.t,
                };
            }
        }
        self.dirty = false;
        self.bits = s.bits;
        while self.depth > 0 && sp > self.stack[self.depth - 1].1 {
            self.depth -= 1;
        }
        let top = self.top();
        let entry = std::mem::take(&mut self.entry);
        if entry != W_NONE {
            if let Some(tr) = self.tracer.as_deref_mut() {
                tr.enter(pc, self.entry_kind);
            }
            let ctx = match entry {
                W_IRQ => C_IRQ,
                W_NMI => C_NMI,
                _ => top,
            };
            if self.depth < self.stack.len() {
                self.stack[self.depth] = (ctx, sp);
                self.depth += 1;
            }
            let va = if entry == W_NMI {
                NMI_VECTOR
            } else {
                IRQ_VECTOR
            };
            for a in [va, va + 1] {
                self.check(a, peek(s, a), R_HWVEC, pc, false);
            }
        }
        self.ctx = self.top();
        let fetched = [0u16, 1, 2].map(|k| peek(s, pc.wrapping_add(k)));
        let op = fetched[0].0;
        let from_rom = fetched[0].1 == V_ROM;
        let d = self.table[op as usize];
        self.check(pc, fetched[0], R_OPCODE, pc, from_rom);
        for k in 1..(d & 3) as u16 {
            self.check(
                pc.wrapping_add(k),
                fetched[k as usize],
                R_OPERAND,
                pc,
                from_rom,
            );
        }
        let b1 = fetched[1].0;
        let ptrs = match d >> 2 & 3 {
            P_IND => Some(ind_ptr(u16::from_le_bytes([b1, fetched[2].0]))),
            P_INDY => Some(zp_ptr(b1)),
            P_INDX => Some(zp_ptr(b1.wrapping_add(x))),
            _ => None,
        };
        for a in ptrs.into_iter().flatten() {
            self.check(a, peek(s, a), R_PTR, pc, from_rom);
        }
        let ret = d >> 4 & 3;
        if ret != 0 {
            for i in 0..2 {
                let a = 0x100 | sp.wrapping_add(ret + i) as u16;
                self.check(a, peek(s, a), R_RET, pc, from_rom);
            }
        }
        if self.call >= 0 && s.bits != self.lift_bits {
            self.emit(self.port, R_BANK, pc, M_FLAT);
        }
        self.scan(s, pc, x, y, t);
        self.prev = Some(Prev {
            pc,
            op,
            x,
            sp,
            bits: s.bits,
            t,
        });
        stop
    }

    /// The innermost context on the stack.
    fn top(&self) -> u8 {
        if self.depth > 0 {
            self.stack[self.depth - 1].0
        } else {
            C_MAIN
        }
    }

    fn scan(&mut self, s: &Sys, pc: u16, x: u8, y: u8, t: i64) {
        let main = self.ctx == C_MAIN;
        if let Some(sc) = self.scan.as_deref_mut() {
            sc.decode(s, pc, x, y, main, t);
        }
    }

    /// Attribute the last instruction's writes once the run is over; pushes of an entry
    /// whose handler was never decoded stay unattributed.
    pub fn finish(&mut self, s: &Sys, t: i64) {
        self.entry = W_NONE;
        if let Some(p) = self.prev {
            self.attribute(s, p, t);
        }
        if let Some(tr) = self.tracer.as_deref_mut() {
            tr.finish(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_follow_the_pla() {
        assert_eq!(view(7, 0xA000), V_ROM);
        assert_eq!(view(6, 0xA000), V_RAM);
        assert_eq!(view(7, 0xD000), V_IO);
        assert_eq!(view(3, 0xD000), V_ROM);
        assert_eq!(view(0, 0xD000), V_RAM);
        assert_eq!(view(5, 0xE000), V_RAM);
        assert_eq!(view(7, 0x0001), V_IO);
        assert_eq!(view(7, 0x8000), V_RAM);
    }

    #[test]
    fn an_event_key_round_trips_and_dedupes() {
        let mut r = Recorder::new(Box::new([0; 0x10000]), [0; 256], true);
        r.begin(7);
        let o = Owner {
            call: 0,
            pc: 0x1000,
            kind: W_CPU,
            op: 0x8D,
            ctx: C_MAIN,
            under_rom: false,
            t: 0,
        };
        r.emit(o, R_OPERAND, 0x1000, M_FLAT);
        r.emit(o, R_OPERAND, 0x1000, M_FLAT);
        r.next_call();
        r.emit(o, R_OPERAND, 0x1000, M_FLAT);
        r.emit(RESET, R_BANK, 0x1000, M_FLAT);
        let got: Vec<_> = r.events.iter().map(|e| (e.fields(), e.first)).collect();
        assert_eq!(
            got,
            [
                ((W_CPU, Some(0x8D), R_OPERAND, T_SAME_INSN, M_FLAT), 0),
                ((W_CPU, Some(0x8D), R_OPERAND, T_EARLIER, M_FLAT), 1),
                ((W_RESET, None, R_BANK, T_PRE, M_FLAT), 1),
            ]
        );
    }

    fn metered(b: Budget) -> Recorder {
        let mut r = Recorder::new(Box::new([0; 0x10000]), [0; 256], false);
        r.meter(b, 0xCFF0);
        r
    }

    #[test]
    fn a_unit_may_run_its_limit_and_the_next_decode_breaches() {
        let mut r = metered(Budget {
            unit_cycles: 10,
            unit_insns: 3,
            ..Budget::default()
        });
        r.begin_unit(100);
        assert_eq!(r.breach(0x1000, 110), STOP_NONE);
        assert_eq!(r.breach(0x1000, 111), STOP_UNIT_CYCLES);
        (r.insns, r.deadline) = (2, i64::MAX);
        assert_eq!(r.breach(0x1000, 0), STOP_NONE);
        r.retire(0x1000);
        r.retire(0xCFF0);
        assert_eq!(r.insns, 3);
        assert_eq!(r.breach(0xCFF0, 0), STOP_NONE);
        assert_eq!(r.breach(0x1000, 0), STOP_UNIT_INSNS);
    }

    #[test]
    fn a_song_limit_is_the_sum_of_what_its_units_spent() {
        let mut r = metered(Budget {
            song_cycles: 50,
            song_insns: 9,
            ..Budget::default()
        });
        r.begin_unit(0);
        (r.insns, r.cause) = (4, STOP_NONE);
        assert_eq!(r.end_unit(30), (4, 30));
        r.begin_unit(500);
        assert_eq!(r.breach(0x1000, 520), STOP_NONE);
        assert_eq!(r.breach(0x1000, 521), STOP_SONG_CYCLES);
        r.deadline = i64::MAX;
        r.song_deadline = i64::MAX;
        r.insns = 8;
        assert_eq!(r.breach(0x1000, 0), STOP_NONE);
        r.insns = 9;
        assert_eq!(r.breach(0x1000, 0), STOP_SONG_INSNS);
        r.end_unit(520);
        assert_eq!(r.breach(0x1000, 1 << 40), STOP_NONE);
    }

    #[test]
    fn a_watch_keeps_the_latest_writes_in_its_range() {
        let mut r = Recorder::new(Box::new([0; 0x10000]), [0; 256], false);
        let (w, none) = (r.watch(0x10, 0x11, 2), r.watch(0x10, 0x10, 0));
        for (t, addr) in [(1, 0x10), (2, 0x12), (3, 0x11), (4, 0x10)] {
            r.watched((t, addr, 0x1000, 1, 0, 0x8D, W_CPU, T_RAM));
        }
        let got: Vec<_> = r.watches[w].log.iter().map(|x| (x.0, x.1)).collect();
        assert_eq!(got, [(3, 0x11), (4, 0x10)]);
        assert_eq!((r.watches[w].dropped, r.watches[none].dropped), (1, 2));
        assert!(r.watches[none].log.is_empty());
        assert_eq!(r.writer(0x10), (W_NONE, 0, 0, -1));
    }

    #[test]
    fn a_full_window_counts_the_overflow() {
        let mut r = Recorder::new(Box::new([0; 0x10000]), [0; 256], false);
        for a in 0..=WINDOW as u16 {
            r.note(0x200 + a, 0, false, None);
        }
        r.note(0x200, 0, true, None);
        assert_eq!((r.nwin, r.unclassified), (WINDOW, 1));
        assert!(r.win[0].2);
    }
}
