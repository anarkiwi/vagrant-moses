//! The recorder's trace: per-instruction lift facts of the call phase and per-phase records
//! (the window's I/O accesses in order and the RAM change since the previous record).
//!
//! Fed at the recorder's decodes and at the CPU and DMA accesses the machine makes to its I/O
//! page, which it observes without answering. Its state is fixed-size bitsets and tables
//! except for distinct edges and cartridge mappings.

use crate::machine::IRQ_VECTOR;
use crate::smc::{ind_ptr, peek, view, zp_ptr, V_IO};
use crate::sys::Sys;
use std::collections::{HashMap, HashSet};

/// The memory a traced CPU sees, as the trace reads it between instructions.
pub trait Space {
    /// The byte the CPU reads at `addr`, changing nothing.
    fn peek(&self, addr: u16) -> u8;
    /// The RAM byte at `addr`: what a store there left, under ROM included.
    fn ram(&self, addr: u16) -> u8;
    /// The bank bits now.
    fn bits(&self) -> i32;
    fn mapping(&self) -> u16 {
        0
    }
    /// Whether a store to `addr` under bank bits `bits` reaches a device, not RAM.
    fn io(&self, bits: i32, addr: u16) -> bool;
}

impl Space for Sys {
    #[inline(always)]
    fn peek(&self, addr: u16) -> u8 {
        peek(self, addr).0
    }

    #[inline(always)]
    fn ram(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    #[inline(always)]
    fn mapping(&self) -> u16 {
        Sys::mapping(self)
    }

    fn bits(&self) -> i32 {
        self.bits
    }

    #[inline(always)]
    fn io(&self, bits: i32, addr: u16) -> bool {
        addr >= 2 && view(bits, addr) == V_IO
    }
}

pub const PH_NONE: u8 = 0;
pub const PH_INIT: u8 = 1;
pub const PH_CALL: u8 = 2;

/// Opcode table entries (`u16`): address form in bits 0-3 ([`A_ZP`]..[`A_IND`]), a data read
/// of the form's address ([`T_READ`]), a store to it ([`T_WRITE`]), the register a plain store
/// stores in bits 6-8 ([`S_A`]..[`S_AX`]) and the bytes pushed in bits 9-10.
pub const A_ZP: u16 = 1;
pub const A_ZPX: u16 = 2;
pub const A_ZPY: u16 = 3;
pub const A_ABS: u16 = 4;
pub const A_ABSX: u16 = 5;
pub const A_ABSY: u16 = 6;
pub const A_INDX: u16 = 7;
pub const A_INDY: u16 = 8;
pub const A_IND: u16 = 9;
pub const T_READ: u16 = 1 << 4;
pub const T_WRITE: u16 = 1 << 5;
pub const S_A: u16 = 1;
pub const S_X: u16 = 2;
pub const S_Y: u16 = 3;
pub const S_AX: u16 = 4;

/// Height bits per pc: `sp - sp0` in `-255..=255`, indexed by its low 9 bits.
const HWORDS: usize = 8;
/// Value bits per address.
const VWORDS: usize = 4;

/// An instruction's stores, resolved at its decode and valued at the next.
#[derive(Clone, Copy)]
struct Stores {
    bits: i32,
    n: usize,
    addrs: [u16; 3],
    stored: Option<u8>,
}

/// One phase's record: the I/O log (with each access's cycle when the trace keeps them) and
/// the RAM bytes that changed since the previous one.
pub struct Record {
    pub log: Vec<(u16, u8, bool)>,
    pub cycles: Vec<u64>,
    pub idx: Vec<u16>,
    pub vals: Vec<u8>,
}

/// Lift facts: starts, `(pc << 16 | next)` edges, stored values, page-1 data ranges, stack
/// heights and bank bits per pc; the opcodes fetched per pc, the data addresses read
/// (`false`) and stored (`true`) per pc, and the interrupt kinds entered at each handler pc;
/// all ascending.
pub struct Facts {
    pub starts: Vec<u16>,
    pub edges: Vec<u32>,
    pub writes: Vec<(u16, Vec<u8>)>,
    pub page1: Vec<(u16, u16, u16)>,
    pub heights: Vec<(u16, Vec<i16>)>,
    pub banks: Vec<(u16, Vec<u16>)>,
    pub fetches: Vec<(u16, Vec<u8>)>,
    pub accesses: Vec<(u16, bool, Vec<u16>)>,
    pub entries: Vec<(u16, Vec<u8>)>,
}

fn set(bits: &mut [u64], i: usize) {
    bits[i >> 6] |= 1 << (i & 63);
}

fn ones(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(w, &v)| {
        (0..64)
            .filter(move |b| v >> b & 1 != 0)
            .map(move |b| w * 64 + b)
    })
}

/// The bytes the instruction at `pc` fetches, as the CPU sees them.
fn fetch<S: Space>(s: &S, pc: u16) -> [u8; 3] {
    [0u16, 1, 2].map(|k| s.peek(pc.wrapping_add(k)))
}

/// The data address and pointer bytes of the instruction at `pc` (bytes `fetched`) by the
/// form in `e`'s bits 0-3, read from its own bytes and RAM as it is decoded.
fn operands<S: Space>(
    s: &S,
    pc: u16,
    fetched: [u8; 3],
    x: u8,
    y: u8,
    e: u16,
) -> (Option<u16>, Option<[u16; 2]>) {
    let mem = |addr: u16| {
        let k = addr.wrapping_sub(pc) as usize;
        if k < 3 {
            fetched[k]
        } else {
            s.ram(addr)
        }
    };
    let (b1, w) = (fetched[1], fetched[1] as u16 | (fetched[2] as u16) << 8);
    let word = |p: u8| mem(p as u16) as u16 | (mem(p.wrapping_add(1) as u16) as u16) << 8;
    match e & 0xF {
        A_ZP => (Some(b1 as u16), None),
        A_ZPX => (Some(b1.wrapping_add(x) as u16), None),
        A_ZPY => (Some(b1.wrapping_add(y) as u16), None),
        A_ABS => (Some(w), None),
        A_ABSX => (Some(w.wrapping_add(x as u16)), None),
        A_ABSY => (Some(w.wrapping_add(y as u16)), None),
        A_INDX => (
            Some(word(b1.wrapping_add(x))),
            Some(zp_ptr(b1.wrapping_add(x))),
        ),
        A_INDY => (Some(word(b1).wrapping_add(y as u16)), Some(zp_ptr(b1))),
        A_IND => (None, Some(ind_ptr(w))),
        _ => (None, None),
    }
}

/// The main context of an interrupt-driven phase, from its first decode: the port bits and the
/// RAM `$0314` and `$FFFE` vectors then, the main context's instructions (not the sentinel)
/// until the first that stores outside page 1 or touches I/O, and that one's frame.
pub struct Scan {
    table: [u16; 256],
    sentinel: u16,
    frame_cycles: i64,
    t0: i64,
    pub vector: Option<(u8, u16, u16)>,
    pub insns: u64,
    pub busy: Option<i64>,
}

impl Scan {
    /// A scan by `table` ([`T_READ`]: reads the form's address, [`T_WRITE`]: a CPU store).
    pub fn new(table: [u16; 256], sentinel: u16) -> Scan {
        Scan {
            table,
            sentinel,
            frame_cycles: 0,
            t0: -1,
            vector: None,
            insns: 0,
            busy: None,
        }
    }

    /// Start at the next decode, frames of `frame_cycles` from it.
    pub fn start(&mut self, frame_cycles: i64) {
        self.frame_cycles = frame_cycles;
    }

    /// The decode at `pc` at cycle `t`, `main` when no interrupt context is open.
    pub fn decode(&mut self, s: &Sys, pc: u16, x: u8, y: u8, main: bool, t: i64) {
        if self.frame_cycles == 0 || self.busy.is_some() {
            return;
        }
        if self.t0 < 0 {
            let ram = &s.ram;
            let word = |a: usize| ram[a] as u16 | (ram[a + 1] as u16) << 8;
            (self.t0, self.vector) = (
                t,
                Some((s.bits as u8, word(0x314), word(IRQ_VECTOR.into()))),
            );
        }
        if !main || pc == self.sentinel {
            return;
        }
        self.insns += 1;
        let fetched = fetch(s, pc);
        let e = self.table[fetched[0] as usize];
        let (ea, ptrs) = operands(s, pc, fetched, x, y, e);
        let io = |a: u16| view(s.bits, a) == V_IO;
        let store = e & T_WRITE != 0;
        let data = ea.filter(|_| store || e & T_READ != 0);
        if store && ea.is_some_and(|a| a >> 8 != 1)
            || data.is_some_and(io)
            || ptrs.is_some_and(|p| p.into_iter().any(io))
        {
            self.busy = Some((t - self.t0) / self.frame_cycles);
        }
    }
}

/// Mapped data values by instruction, access direction, mapping, slot and address.
pub type Operand = (u16, bool, u16, u8, u16, u8);
/// Same operand key, followed by the base and index.
pub type Pair = (u16, bool, u16, u8, u16, u16, u16);

/// Distinct CPU bus operands. The slot counts only data loads and stores.
#[derive(Default)]
pub struct Operands {
    pub fetches: HashSet<(u16, u16, u8)>,
    pub values: HashSet<Operand>,
    pub bases: HashSet<Pair>,
    pub sample: Option<(u16, u16)>,
    pub sampled: HashSet<(u16, Option<u8>)>,
    pc: u16,
    map: u16,
    mode: u16,
    x: u8,
    y: u8,
    slot: u8,
    first: u16,
    active: bool,
}

impl Operands {
    pub(crate) fn fetch(&mut self, addr: u16, value: u8) {
        if self.active {
            self.fetches.insert((addr, self.map, value));
        }
    }

    pub(crate) fn data(&mut self, addr: u16, value: u8, store: bool) {
        if !self.active {
            return;
        }
        let i = self.slot;
        self.slot += 1;
        self.values
            .insert((self.pc, store, self.map, i, addr, value));
        if i == 0 {
            self.first = addr;
        }
        let pair = |index: u8, mask: u16| (addr.wrapping_sub(index as u16) & mask, index as u16);
        let (base, index) = match self.mode {
            A_ZPX => pair(self.x, 255),
            A_ZPY => pair(self.y, 255),
            A_ABSX => pair(self.x, 65535),
            A_ABSY => pair(self.y, 65535),
            A_INDY if i >= 2 => pair(self.y, 65535),
            A_INDX if i >= 2 => (self.first, addr),
            _ => return,
        };
        self.bases
            .insert((self.pc, store, self.map, i, addr, base, index));
    }
}

pub struct Tracer {
    pub operands: Option<Box<Operands>>,
    table: [u16; 256],
    sentinel: u16,
    lo: u16,
    hi: u32,
    base: Box<[u8; 0x10000]>,
    pub phase: u8,
    pub sp0: u8,
    /// Whether the call phase's lift facts are kept (else only the records).
    pub facts: bool,
    /// Whether each logged access keeps its cycle.
    pub cycles: bool,
    starts: Box<[u64]>,
    banks: Box<[u8]>,
    mappings: HashMap<u16, Vec<u16>>,
    heights: Box<[u64]>,
    succ: Box<[[u32; 2]]>,
    edges: HashSet<u32>,
    last: Option<u16>,
    writes: Box<[u64]>,
    page1: Box<[(u16, u16)]>,
    pend: Option<Stores>,
    log: Vec<(u16, u8, bool)>,
    log_t: Vec<u64>,
    fetched: Box<[u64]>,
    reached: Box<[[u32; 2]]>,
    accesses: HashSet<u64>,
    entries: Box<[u8]>,
}

impl Tracer {
    /// A trace logging the I/O accesses at `lo..hi`, RAM changes against `ram`; calls return
    /// to `sentinel`.
    pub fn new(table: [u16; 256], sentinel: u16, lo: u16, hi: u32, ram: &[u8; 0x10000]) -> Tracer {
        Tracer {
            operands: None,
            table,
            sentinel,
            lo,
            hi,
            base: Box::new(*ram),
            phase: PH_NONE,
            sp0: 0,
            facts: true,
            starts: vec![0; 0x10000 / 64].into_boxed_slice(),
            mappings: HashMap::new(),
            banks: vec![0; 0x10000].into_boxed_slice(),
            heights: vec![0; 0x10000 * HWORDS].into_boxed_slice(),
            succ: vec![[0; 2]; 0x10000].into_boxed_slice(),
            edges: HashSet::new(),
            last: None,
            writes: vec![0; 0x10000 * VWORDS].into_boxed_slice(),
            page1: vec![(u16::MAX, 0); 0x10000].into_boxed_slice(),
            pend: None,
            log: Vec::new(),
            cycles: false,
            log_t: Vec::new(),
            fetched: vec![0; 0x10000 * 4].into_boxed_slice(),
            reached: vec![[0; 2]; 0x10000].into_boxed_slice(),
            accesses: HashSet::new(),
            entries: vec![0; 0x10000].into_boxed_slice(),
        }
    }

    fn window(&self, addr: u16) -> bool {
        addr >= self.lo && (addr as u32) < self.hi
    }

    /// An I/O access the machine made on cycle `t`: `value` read from or written to `addr`.
    pub fn access(&mut self, addr: u16, value: u8, write: bool, t: i64) {
        if self.phase != PH_NONE && self.window(addr) {
            self.log.push((addr, value, write));
            if self.cycles {
                self.log_t.push(t as u64);
            }
            if write && self.phase == PH_CALL && self.facts {
                self.stored(addr, value);
            }
        }
    }

    fn stored(&mut self, addr: u16, value: u8) {
        set(
            &mut self.writes,
            addr as usize * VWORDS * 64 + value as usize,
        );
    }

    fn page1(&mut self, pc: u16, addr: u16) {
        if addr >> 8 == 1 {
            let r = &mut self.page1[pc as usize];
            *r = (r.0.min(addr), r.1.max(addr));
        }
    }

    /// The instruction at `pc` reads (`store` false) or stores data at `addr`.
    fn reach(&mut self, pc: u16, addr: u16, store: bool) {
        let n = (addr as u32 | (store as u32) << 16) + 1;
        let c = &mut self.reached[pc as usize];
        if c[0] == n || c[1] == n {
            return;
        }
        *c = [n, c[0]];
        self.accesses
            .insert((pc as u64) << 17 | (store as u64) << 16 | addr as u64);
    }

    /// An interrupt of `kind` (`frames::K_*`) entered its handler at `pc`.
    pub fn enter(&mut self, pc: u16, kind: u8) {
        if self.phase != PH_NONE && self.facts && kind < 8 {
            self.entries[pc as usize] |= 1 << kind;
        }
    }

    fn edge(&mut self, pc: u16, next: u16) {
        let s = &mut self.succ[pc as usize];
        let n = next as u32 + 1;
        if s[0] == n || s[1] == n {
            return;
        }
        *s = [n, s[0]];
        self.edges.insert((pc as u32) << 16 | next as u32);
    }

    /// Value the previous instruction's stores from RAM after it: a byte the CPU does not see
    /// as I/O, else (outside the window) the register a plain store stored.
    fn settle<S: Space>(&mut self, s: &S) {
        let Some(st) = self.pend.take() else {
            return;
        };
        for &addr in &st.addrs[..st.n] {
            if !s.io(st.bits, addr) {
                self.stored(addr, s.ram(addr));
            } else if !self.window(addr) {
                if let Some(v) = st.stored {
                    self.stored(addr, v);
                }
            }
        }
    }

    /// The decode of the instruction at `pc` with registers `a`, `x`, `y`, `sp`; a call's
    /// instruction is traced unless it is the sentinel or the call `timed_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode<S: Space>(
        &mut self,
        s: &S,
        pc: u16,
        a: u8,
        x: u8,
        y: u8,
        sp: u8,
        timed_out: bool,
    ) {
        self.settle(s);
        if let Some(ops) = &mut self.operands {
            ops.active = false;
        }
        if self.phase != PH_CALL || pc == self.sentinel || timed_out || !self.facts {
            return;
        }
        let h = (sp as i32 - self.sp0 as i32) as usize & 0x1FF;
        set(&mut self.starts, pc as usize);
        set(&mut self.heights, pc as usize * HWORDS * 64 + h);
        let bits = s.bits();
        let mapping = s.mapping();
        if mapping == 0 {
            self.banks[pc as usize] |= 1 << bits;
        } else {
            let seen = self.mappings.entry(pc).or_default();
            if let Err(i) = seen.binary_search(&mapping) {
                seen.insert(i, mapping);
            }
        }
        if let Some(p) = self.last.replace(pc) {
            self.edge(p, pc);
        }
        let fetched = fetch(s, pc);
        set(&mut self.fetched, pc as usize * 256 + fetched[0] as usize);
        let e = self.table[fetched[0] as usize];
        if let Some(ops) = &mut self.operands {
            ops.active = true;
            ops.map = if mapping == 0 { bits as u16 } else { mapping };
            (ops.pc, ops.mode, ops.x, ops.y, ops.slot) = (pc, e & 15, x, y, 0);
            if let Some((site, addr)) = ops.sample {
                if pc == site {
                    let value = (!s.io(bits, addr)).then(|| s.peek(addr));
                    ops.sampled.insert((ops.map, value));
                }
            }
        }
        if e == 0 {
            return;
        }
        let (ea, ptrs) = operands(s, pc, fetched, x, y, e);
        for p in ptrs.into_iter().flatten() {
            self.page1(pc, p);
        }
        if let (true, Some(t)) = (e & T_READ != 0, ea) {
            self.page1(pc, t);
            self.reach(pc, t, false);
        }
        if let (true, Some(t)) = (e & T_WRITE != 0, ea) {
            self.reach(pc, t, true);
        }
        let pushes = (e >> 9 & 3) as usize;
        let mut st = Stores {
            bits,
            n: pushes,
            addrs: [0; 3],
            stored: match e >> 6 & 7 {
                S_A => Some(a),
                S_X => Some(x),
                S_Y => Some(y),
                S_AX => Some(a & x),
                _ => None,
            },
        };
        if pushes > 0 {
            for (k, d) in st.addrs[..pushes].iter_mut().enumerate() {
                *d = 0x100 | sp.wrapping_sub(k as u8) as u16;
            }
        } else if let (true, Some(t)) = (e & T_WRITE != 0, ea) {
            self.page1(pc, t);
            (st.n, st.addrs[0]) = (1, t);
        }
        if st.n > 0 {
            self.pend = Some(st);
        }
    }

    /// The I/O accesses logged in the open phase.
    pub fn logged(&self) -> usize {
        self.log.len()
    }

    /// The next instruction follows none: an interrupt context changes.
    pub fn cut(&mut self) {
        self.last = None;
    }

    /// Whether `ram` differs from the RAM the next record is against outside page `skip`.
    pub fn differs_outside(&self, ram: &[u8; 0x10000], skip: usize) -> bool {
        let (lo, hi) = (skip << 8, (skip + 1) << 8);
        ram[..lo] != self.base[..lo] || ram[hi..] != self.base[hi..]
    }

    /// Forget the open phase's I/O accesses.
    pub fn forget(&mut self) {
        self.log.clear();
        self.log_t.clear();
        self.last = None;
    }

    /// The RAM the next record's changes are against.
    pub fn base(&self) -> &[u8; 0x10000] {
        &self.base
    }

    /// Value the last instruction's stores once the run is over.
    pub fn finish<S: Space>(&mut self, s: &S) {
        self.settle(s);
    }

    /// Close the current phase: its record, edges restarting at the next call.
    pub fn snap(&mut self, s: &Sys) -> Record {
        self.last = None;
        let (ram, base) = (&s.ram, &mut *self.base);
        let mut idx = Vec::new();
        let (pages, olds) = (ram.as_chunks::<256>().0, base.as_chunks_mut::<256>().0);
        for (p, (r, b)) in pages.iter().zip(olds).enumerate() {
            if r != b {
                idx.extend(
                    (0..256)
                        .filter(|&k| r[k] != b[k])
                        .map(|k| (p * 256 + k) as u16),
                );
                b.copy_from_slice(r);
            }
        }
        let vals = idx.iter().map(|&i| ram[i as usize]).collect();
        Record {
            log: std::mem::take(&mut self.log),
            cycles: std::mem::take(&mut self.log_t),
            idx,
            vals,
        }
    }

    pub fn facts(&self) -> Facts {
        let starts: Vec<u16> = ones(&self.starts).map(|p| p as u16).collect();
        let mut edges: Vec<u32> = self.edges.iter().copied().collect();
        edges.sort_unstable();
        let per = |p: u16| p as usize;
        let heights = starts
            .iter()
            .map(|&p| {
                let row = &self.heights[per(p) * HWORDS..][..HWORDS];
                (p, ones(row).map(|h| (h as i16) << 7 >> 7).collect())
            })
            .collect();
        let banks = starts
            .iter()
            .map(|&p| {
                let b = self.banks[per(p)];
                let plain = (0..8).filter(|k| b >> k & 1 != 0);
                (
                    p,
                    plain
                        .chain(self.mappings.get(&p).into_iter().flatten().copied())
                        .collect(),
                )
            })
            .collect();
        let writes = (0..0x10000)
            .filter_map(|a| {
                let row = &self.writes[a * VWORDS..][..VWORDS];
                row.iter()
                    .any(|&w| w != 0)
                    .then(|| (a as u16, ones(row).map(|v| v as u8).collect()))
            })
            .collect();
        let page1 = (0..0x10000)
            .filter_map(|p| {
                let (lo, hi) = self.page1[p];
                (lo <= hi).then_some((p as u16, lo, hi))
            })
            .collect();
        let fetches = starts
            .iter()
            .map(|&p| {
                let row = &self.fetched[per(p) * 4..][..4];
                (p, ones(row).map(|v| v as u8).collect())
            })
            .collect();
        let mut keys: Vec<u64> = self.accesses.iter().copied().collect();
        keys.sort_unstable();
        let mut accesses: Vec<(u16, bool, Vec<u16>)> = Vec::new();
        for k in keys {
            let (pc, store, addr) = ((k >> 17) as u16, k >> 16 & 1 != 0, k as u16);
            match accesses.last_mut() {
                Some(l) if l.0 == pc && l.1 == store => l.2.push(addr),
                _ => accesses.push((pc, store, vec![addr])),
            }
        }
        let entries = (0..0x10000)
            .filter(|&p| self.entries[p] != 0)
            .map(|p| {
                let b = self.entries[p];
                (p as u16, (0..8).filter(|k| b >> k & 1 != 0).collect())
            })
            .collect();
        Facts {
            starts,
            edges,
            writes,
            page1,
            heights,
            banks,
            fetches,
            accesses,
            entries,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracer(lo: u16, hi: u32) -> Tracer {
        Tracer::new([0; 256], 0xCFF0, lo, hi, &[0; 0x10000])
    }

    #[test]
    fn traced_phases_log_the_window_raw_and_calls_store_its_writes() {
        let mut t = tracer(0xD400, 0xD800);
        t.access(0xD400, 1, true, 0);
        t.phase = PH_INIT;
        t.access(0xD401, 2, true, 0);
        assert!(t.facts().writes.is_empty());
        t.phase = PH_CALL;
        t.access(0xD5F8, 0x1F, true, 0);
        t.access(0xD3FF, 3, false, 0);
        t.access(0xD800, 4, true, 0);
        t.access(0xD7FF, 5, false, 0);
        assert_eq!(
            t.log,
            [(0xD401, 2, true), (0xD5F8, 0x1F, true), (0xD7FF, 5, false)]
        );
        assert_eq!(t.facts().writes, [(0xD5F8, vec![0x1F])]);
    }

    #[test]
    fn accesses_group_by_pc_and_direction() {
        let mut t = tracer(0xD400, 0xD800);
        for (pc, addr, store) in [
            (0x1002, 0x30, true),
            (0x1000, 0x21, false),
            (0x1000, 0x20, false),
            (0x1000, 0x21, false),
            (0x1000, 0x40, true),
        ] {
            t.reach(pc, addr, store);
        }
        t.phase = PH_CALL;
        t.enter(0x2000, 2);
        t.enter(0x2000, 4);
        let f = t.facts();
        assert_eq!(
            f.accesses,
            [
                (0x1000, false, vec![0x20, 0x21]),
                (0x1000, true, vec![0x40]),
                (0x1002, true, vec![0x30]),
            ]
        );
        assert_eq!(f.entries, [(0x2000, vec![2, 4])]);
    }

    #[test]
    fn edges_dedupe_through_the_successor_cache() {
        let mut t = tracer(0xD400, 0xD800);
        for n in [0x1002, 0x1010, 0x1002, 0x1020, 0x1010] {
            t.edge(0x1000, n);
        }
        let mut e: Vec<_> = t.edges.iter().copied().collect();
        e.sort_unstable();
        assert_eq!(e, [0x1000_1002, 0x1000_1010, 0x1000_1020]);
    }

    #[test]
    fn heights_read_back_signed_in_unsigned_order() {
        let mut t = tracer(0xD400, 0xD800);
        set(&mut t.starts, 0x1000);
        for h in [-1i32, 2, -255, 0, 255] {
            set(&mut t.heights, 0x1000 * HWORDS * 64 + (h as usize & 0x1FF));
        }
        t.banks[0x1000] = 0b1000_0010;
        t.page1(0x1000, 0x01F0);
        t.page1(0x1000, 0x0105);
        t.page1(0x1000, 0x0200);
        let f = t.facts();
        assert_eq!(f.starts, [0x1000]);
        assert_eq!(f.heights, [(0x1000, vec![0, 2, 255, -255, -1])]);
        assert_eq!(f.banks, [(0x1000, vec![1, 7])]);
        assert_eq!(f.page1, [(0x1000, 0x0105, 0x01F0)]);
    }
}
