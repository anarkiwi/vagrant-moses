//! Copy provenance: the address each of A, X, Y and every stack byte was loaded from, and a
//! bounded log of the stores that write such a byte out unchanged (`docs/native.md`, Copy
//! provenance).

use std::collections::VecDeque;

use crate::sys::Sys;
use crate::wp;

/// What an instruction does to a register's origin.
pub const KEEP: u8 = 0;
pub const CLEAR: u8 = 1;
/// The address of its last data load.
pub const LOAD: u8 = 2;
pub const FROM_A: u8 = 3;
pub const FROM_X: u8 = 4;
pub const FROM_Y: u8 = 5;
/// The origin of the stack byte it pulls.
pub const PULL: u8 = 6;

/// The register a store writes out.
pub const S_NONE: u8 = 0;
pub const S_A: u8 = 1;
pub const S_X: u8 = 2;
pub const S_Y: u8 = 3;
/// `SAX`: `A & X`, a copy when A and X hold the same byte from the same origin.
pub const S_AX: u8 = 4;
/// `PHA`: A's origin carried to the stack byte, not logged.
pub const S_PUSH: u8 = 5;

/// The rows of `ORA`, `AND`, `EOR`, `ADC`, `SBC` and of the undocumented read-modify-writes
/// that also set A, and their columns.
const ALU_ROWS: [u8; 5] = [0x00, 0x20, 0x40, 0x60, 0xE0];
const ALU_MODES: [u8; 8] = [0x01, 0x05, 0x09, 0x0D, 0x11, 0x15, 0x19, 0x1D];
const RMW_MODES: [u8; 7] = [0x03, 0x07, 0x0F, 0x13, 0x17, 0x1B, 0x1F];

const fn set(t: &mut [[u8; 3]; 256], ops: &[u8], reg: usize, fx: u8) {
    let mut i = 0;
    while i < ops.len() {
        t[ops[i] as usize][reg] = fx;
        i += 1;
    }
}

const fn effects() -> [[u8; 3]; 256] {
    let mut t = [[KEEP; 3]; 256];
    let mut r = 0;
    while r < ALU_ROWS.len() {
        let mut m = 0;
        while m < ALU_MODES.len() {
            t[(ALU_ROWS[r] + ALU_MODES[m]) as usize][0] = CLEAR;
            if m < RMW_MODES.len() {
                t[(ALU_ROWS[r] + RMW_MODES[m]) as usize][0] = CLEAR;
            }
            m += 1;
        }
        r += 1;
    }
    let clear_a = [
        0x0A, 0x2A, 0x4A, 0x6A, 0x0B, 0x2B, 0x4B, 0x6B, 0x8B, 0xA9, 0xAB, 0xBB, 0xEB,
    ];
    set(&mut t, &clear_a, 0, CLEAR);
    set(
        &mut t,
        &[0xA2, 0xAB, 0xBA, 0xBB, 0xCA, 0xCB, 0xE8],
        1,
        CLEAR,
    );
    set(&mut t, &[0x88, 0xA0, 0xC8], 2, CLEAR);
    let lax = [0xA3, 0xA7, 0xAF, 0xB3, 0xB7, 0xBF];
    set(&mut t, &[0xA1, 0xA5, 0xAD, 0xB1, 0xB5, 0xB9, 0xBD], 0, LOAD);
    set(&mut t, &lax, 0, LOAD);
    set(&mut t, &lax, 1, LOAD);
    set(&mut t, &[0xA6, 0xAE, 0xB6, 0xBE], 1, LOAD);
    set(&mut t, &[0xA4, 0xAC, 0xB4, 0xBC], 2, LOAD);
    set(&mut t, &[0xAA], 1, FROM_A);
    set(&mut t, &[0xA8], 2, FROM_A);
    set(&mut t, &[0x8A], 0, FROM_X);
    set(&mut t, &[0x98], 0, FROM_Y);
    set(&mut t, &[0x68], 0, PULL);
    t
}

const fn sources() -> [u8; 256] {
    let mut t = [S_NONE; 256];
    let groups: [(u8, &[u8]); 5] = [
        (S_A, &[0x81, 0x85, 0x8D, 0x91, 0x95, 0x99, 0x9D]),
        (S_X, &[0x86, 0x8E, 0x96]),
        (S_Y, &[0x84, 0x8C, 0x94]),
        (S_AX, &[0x83, 0x87, 0x8F, 0x97]),
        (S_PUSH, &[0x48]),
    ];
    let mut g = 0;
    while g < groups.len() {
        let (src, ops) = groups[g];
        let mut i = 0;
        while i < ops.len() {
            t[ops[i] as usize] = src;
            i += 1;
        }
        g += 1;
    }
    t
}

/// Per opcode, what it does to the origins of A, X and Y.
pub static EFFECTS: [[u8; 3]; 256] = effects();
/// Per opcode, the register its store writes out.
pub static SOURCES: [u8; 256] = sources();

/// Where a byte was loaded from: its address and the chip the load reached ([`wp::CHIPS`]).
pub type Origin = Option<(u16, u8, u16)>;

/// A store of a byte with an origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The storing instruction's opcode fetch.
    pub cycle: i64,
    pub pc: u16,
    pub dst: u16,
    pub src: u16,
    /// What the store reached ([`wp::CHIPS`]): `ram` for RAM whatever the banking hides.
    pub chip: u8,
    /// What the load of the byte reached.
    pub src_chip: u8,
    pub src_mapping: u16,
    pub dst_mapping: u16,
}

impl Entry {
    /// The store reached the RAM under the I/O area (`$D000-$DFFF`).
    pub fn under_io(&self) -> bool {
        self.chip == crate::smc::T_RAM && self.dst >> 12 == 0xD
    }
}

/// The accesses of the instruction `Core::step` runs: the last data load's and pull's
/// addresses, and its writes as `(addr, a data store or push)`, the first [`Notes::WRITES`].
#[derive(Clone, Copy, Default)]
pub struct Notes {
    pub load: Option<u16>,
    pub pull: Option<u16>,
    pub writes: [(u16, bool); 4],
    pub n: usize,
}

impl Notes {
    pub const WRITES: usize = 4;

    #[inline(always)]
    pub fn write(&mut self, addr: u16, data: bool) {
        if self.n < Self::WRITES {
            self.writes[self.n] = (addr, data);
            self.n += 1;
        }
    }

    /// The writes noted.
    pub fn written(&self) -> &[(u16, bool)] {
        &self.writes[..self.n]
    }
}

/// The origins and the log, the latest `limit` stores kept.
#[derive(Clone)]
pub struct Copies {
    pub regs: [Origin; 3],
    pub stack: [Origin; 256],
    /// The opcode fetch of the instruction in progress.
    pub fetch: i64,
    limit: usize,
    pub log: VecDeque<Entry>,
    pub dropped: u64,
    /// The instruction in progress: its accesses, the origins before it, and the one its
    /// store writes out.
    pub notes: Notes,
    before: [Origin; 3],
    src: Origin,
}

impl Copies {
    pub fn new(limit: usize) -> Copies {
        Copies {
            regs: [None; 3],
            stack: [None; 256],
            fetch: 0,
            limit,
            log: VecDeque::new(),
            dropped: 0,
            notes: Notes::default(),
            before: [None; 3],
            src: None,
        }
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    fn push(&mut self, e: Entry) {
        if self.limit == 0 {
            self.dropped += 1;
            return;
        }
        if self.log.len() == self.limit {
            self.log.pop_front();
            self.dropped += 1;
        }
        self.log.push_back(e);
    }

    /// A write to `addr` that carries no origin (an interrupt's push).
    #[inline(always)]
    pub fn wrote(&mut self, addr: u16) {
        if addr >> 8 == 1 {
            self.stack[addr as u8 as usize] = None;
        }
    }

    /// Opcode `op` is about to run with A and X holding `a` and `x`.
    pub fn begin(&mut self, op: u8, a: u8, x: u8) {
        self.notes = Notes::default();
        self.before = self.regs;
        self.src = source(op, &self.regs, a, x);
    }
}

/// The origin the store of opcode `op` writes out, the registers `a`, `x` before it.
fn source(op: u8, regs: &[Origin; 3], a: u8, x: u8) -> Origin {
    match SOURCES[op as usize] {
        S_A | S_PUSH => regs[0],
        S_X => regs[1],
        S_Y => regs[2],
        S_AX if a == x && regs[0] == regs[1] => regs[0],
        _ => None,
    }
}

/// Opcode `op` at `pc` ran since [`Copies::begin`]: carry the origins and log its store.
#[cold]
#[inline(never)]
pub fn end(s: &mut Sys, pc: u16, op: u8, mapping: u16) {
    let Some(c) = s.cp.as_deref() else {
        return;
    };
    let notes = c.notes;
    let load = notes.load.map(|a| (a, wp::chip(s, a, false), mapping));
    let chips = notes.writes.map(|(addr, _)| wp::chip(s, addr, true));
    let Some(c) = s.cp.as_deref_mut() else {
        return;
    };
    let (before, src) = (c.before, c.src);
    let logged = !matches!(SOURCES[op as usize], S_NONE | S_PUSH);
    for (&(addr, data), &chip) in notes.written().iter().zip(&chips) {
        let carried = if data { src } else { None };
        if addr >> 8 == 1 {
            c.stack[addr as u8 as usize] = carried;
        }
        if let (true, true, Some((from, src_chip, src_mapping))) = (data, logged, carried) {
            let e = Entry {
                cycle: c.fetch,
                pc,
                dst: addr,
                src: from,
                chip,
                src_chip,
                src_mapping,
                dst_mapping: mapping,
            };
            c.push(e);
        }
    }
    let pulled = notes.pull.and_then(|a| c.stack[a as u8 as usize]);
    for (i, fx) in EFFECTS[op as usize].into_iter().enumerate() {
        c.regs[i] = match fx {
            KEEP => c.regs[i],
            LOAD => load,
            FROM_A => before[0],
            FROM_X => before[1],
            FROM_Y => before[2],
            PULL => pulled,
            _ => None,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jennings_core::{Bus, Cpu};

    const JAMS: [u8; 12] = [
        0x02, 0x12, 0x22, 0x32, 0x42, 0x52, 0x62, 0x72, 0x92, 0xB2, 0xD2, 0xF2,
    ];

    /// Memory that notes the accesses as `BusRef` does for an armed recorder.
    struct Mem(Box<[u8; 0x10000]>, Notes);

    impl Bus for Mem {
        fn read(&mut self, addr: u16) -> u8 {
            self.0[addr as usize]
        }

        fn write(&mut self, addr: u16, v: u8) {
            self.1.write(addr, false);
            self.0[addr as usize] = v;
        }

        fn load(&mut self, addr: u16) -> u8 {
            self.1.load = Some(addr);
            self.0[addr as usize]
        }

        fn store(&mut self, addr: u16, v: u8) {
            self.1.write(addr, true);
            self.0[addr as usize] = v;
        }

        fn stack_read(&mut self, addr: u16) -> u8 {
            self.1.pull = Some(addr);
            self.0[addr as usize]
        }

        fn stack_write(&mut self, addr: u16, v: u8) {
            self.1.write(addr, true);
            self.0[addr as usize] = v;
        }
    }

    struct Rng(u64);

    impl Rng {
        fn byte(&mut self) -> u8 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u8
        }
    }

    /// Every opcode, from random registers and memory, against what [`EFFECTS`] and
    /// [`SOURCES`] say of it: a register an opcode keeps is unchanged, one it loads holds the
    /// byte at its last load, one it transfers the source's, one it pulls the byte pulled; a
    /// cleared register changes in some run; a store writes the register it names.
    #[test]
    fn the_tables_agree_with_jennings_semantics() {
        let mut rng = Rng(7);
        for op in 0..=255u8 {
            if JAMS.contains(&op) {
                continue;
            }
            let mut changed = [false; 3];
            let mut mem = Box::new([0u8; 0x10000]);
            for b in mem.iter_mut() {
                *b = rng.byte();
            }
            for _ in 0..64 {
                for b in &mut mem[0x0401..0x0403] {
                    *b = rng.byte();
                }
                let mut cpu = Cpu::new();
                (cpu.a, cpu.x, cpu.y, cpu.sp) = (rng.byte(), rng.byte(), rng.byte(), rng.byte());
                cpu.set_p(rng.byte());
                cpu.pc = 0x0400;
                mem[0x0400] = op;
                let pre = [cpu.a, cpu.x, cpu.y];
                let mut bus = Mem(mem, Notes::default());
                cpu.step(&mut bus);
                let (load, pull, written) = (bus.1.load, bus.1.pull, bus.1.written().to_vec());
                mem = bus.0;
                let post = [cpu.a, cpu.x, cpu.y];
                for i in 0..3 {
                    changed[i] |= pre[i] != post[i];
                    let want = match EFFECTS[op as usize][i] {
                        KEEP => Some(pre[i]),
                        LOAD => Some(mem[load.expect("a load") as usize]),
                        FROM_A => Some(pre[0]),
                        FROM_X => Some(pre[1]),
                        FROM_Y => Some(pre[2]),
                        PULL => Some(mem[pull.expect("a pull") as usize]),
                        _ => None,
                    };
                    if let Some(w) = want {
                        assert_eq!(post[i], w, "opcode {op:02X} register {i}");
                    }
                }
                let data: Vec<_> = written.iter().filter(|w| w.1).map(|w| w.0).collect();
                let stored = match SOURCES[op as usize] {
                    S_NONE => continue,
                    S_A | S_PUSH => pre[0],
                    S_X => pre[1],
                    S_Y => pre[2],
                    _ => pre[0] & pre[1],
                };
                assert_eq!(data.len(), 1, "opcode {op:02X}");
                assert_eq!(mem[data[0] as usize], stored, "opcode {op:02X}");
            }
            for (i, fx) in EFFECTS[op as usize].into_iter().enumerate() {
                if fx == CLEAR && op != 0x8B {
                    assert!(changed[i], "opcode {op:02X} never changes register {i}");
                }
            }
        }
    }

    #[test]
    fn sax_copies_only_a_byte_both_registers_hold_from_one_origin() {
        let regs = [Some((0x1000, 0, 0)), Some((0x1000, 0, 0)), None];
        assert_eq!(source(0x8F, &regs, 5, 5), Some((0x1000, 0, 0)));
        assert_eq!(source(0x8F, &regs, 5, 4), None);
        let apart = [Some((0x1000, 0, 0)), Some((0x1001, 0, 0)), None];
        assert_eq!(source(0x8F, &apart, 5, 5), None);
        assert_eq!(source(0x8C, &regs, 5, 5), None);
        assert_eq!(source(0x48, &regs, 5, 5), Some((0x1000, 0, 0)));
    }

    #[test]
    fn the_log_keeps_the_latest_and_counts_the_rest() {
        let e = |cycle| Entry {
            cycle,
            pc: 0,
            dst: 0xD000,
            src: 0,
            chip: 0,
            src_chip: 0,
            src_mapping: 0,
            dst_mapping: 0,
        };
        let (mut c, mut none) = (Copies::new(2), Copies::new(0));
        for t in 0..5 {
            c.push(e(t));
            none.push(e(t));
        }
        let got: Vec<_> = c.log.iter().map(|e| e.cycle).collect();
        assert_eq!((got, c.dropped), (vec![3, 4], 3));
        assert!(none.log.is_empty());
        assert_eq!((none.dropped, c.limit()), (5, 2));
        assert!(e(0).under_io());
        assert!(!Entry {
            dst: 0xC000,
            ..e(0)
        }
        .under_io());
        assert!(!Entry { chip: 1, ..e(0) }.under_io());
        c.stack[5] = Some((1, 0, 0));
        c.wrote(0x0105);
        c.wrote(0x0206);
        assert_eq!(c.stack[5], None);
    }
}
