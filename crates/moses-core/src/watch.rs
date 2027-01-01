//! What a free run's instructions did, folded from vagrant-moses' instruction and access rings.
//!
//! [`Watch::take`] reads each record of a batch once and keeps the distinct rows it shows in
//! hash sets; [`Groups`] keeps the distinct members of groups in order of first sight.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use retrochipmap::c64;

/// A packed record: its size and each field's name, numpy type string and offset.
pub struct Layout {
    pub size: usize,
    pub fields: &'static [(&'static str, &'static str, usize)],
}

/// Bytes of a record of the instruction ring.
pub const FETCH: usize = 15;
/// Bytes of a record of the access ring.
pub const ACCESS: usize = 28;

/// The instruction ring's records, as [`Watch::take`] reads them.
pub const FETCHES: Layout = Layout {
    size: FETCH,
    fields: &[
        ("cycle", "<u8", 0),
        ("pc", "<u2", 8),
        ("mapping", "<u2", 10),
        ("bytes", "|V3", 12),
    ],
};

/// The access ring's records, as [`Watch::take`] reads them.
pub const ACCESSES: Layout = Layout {
    size: ACCESS,
    fields: &[
        ("cycle", "<i8", 0),
        ("start", "<i8", 8),
        ("pc", "<u2", 16),
        ("op", "<u2", 18),
        ("addr", "<u2", 20),
        ("mapping", "<u2", 22),
        ("value", "|u1", 24),
        ("chip", "|u1", 25),
        ("write", "|b1", 26),
        ("dummy", "|b1", 27),
    ],
};

/// The opcode table's bits: the address form, a data read and a data store.
const FORM: u16 = 0x0F;
const READ: u16 = 0x10;
const STORE: u16 = 0x20;
/// The forms ``(zp,X)`` and ``(zp),Y``, which read two pointer bytes before their data.
const POINTERS: [u16; 2] = [7, 8];
/// An access's ``op`` is an opcode below this, else an interrupt entry's; an entry's vector
/// read has a multiple of it, 0 for ``BRK``.
const ENTRY: u16 = 256;
const VECTORS: [u16; 2] = [c64::CPU_NMI_VECTOR, c64::CPU_IRQ_VECTOR];
const IO: std::ops::RangeInclusive<u16> = c64::IO_BASE as u16..=(c64::IO_END - 1) as u16;
/// The SID's registers, mirrored through its page.
pub const SID: usize = c64::SID_SIZE as usize;

/// A hasher of one integer: the halves of its product with an odd constant, folded.
#[derive(Default)]
pub struct Folded(u64);

impl Hasher for Folded {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(b as u64));
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }

    fn write_u64(&mut self, v: u64) {
        let p = (self.0 ^ v) as u128 * 0x9E37_79B9_7F4A_7C15;
        self.0 = p as u64 ^ (p >> 64) as u64;
    }
}

type Keys = HashSet<u64, BuildHasherDefault<Folded>>;

fn ascending(keys: &Keys) -> Vec<u64> {
    let mut v: Vec<u64> = keys.iter().copied().collect();
    v.sort_unstable();
    v
}

/// The distinct members of groups, the groups in order of first sight.
#[derive(Default)]
pub struct Groups {
    at: HashMap<u32, usize, BuildHasherDefault<Folded>>,
    groups: Vec<(u32, Keys)>,
}

impl Groups {
    pub fn add(&mut self, group: u32, member: u64) {
        let at = *self.at.entry(group).or_insert_with(|| {
            self.groups.push((group, Keys::default()));
            self.groups.len() - 1
        });
        self.groups[at].1.insert(member);
    }

    /// Each group and its members, ascending.
    pub fn iter(&self) -> impl Iterator<Item = (u32, Vec<u64>)> + '_ {
        self.groups.iter().map(|(g, keys)| (*g, ascending(keys)))
    }
}

fn le<const N: usize>(record: &[u8], at: usize) -> [u8; N] {
    record[at..at + N].try_into().unwrap()
}

/// An instruction start: `phase` is the open phase's index it is observed in, None outside.
struct Step {
    cycle: i64,
    pc: u16,
    mapping: u16,
    phase: Option<usize>,
}

struct Access {
    cycle: i64,
    start: i64,
    pc: u16,
    op: u16,
    addr: u16,
    mapping: u16,
    value: u8,
    chip: u8,
    write: bool,
    dummy: bool,
}

impl Access {
    fn read(r: &[u8; ACCESS]) -> Self {
        Access {
            cycle: i64::from_le_bytes(le(r, 0)),
            start: i64::from_le_bytes(le(r, 8)),
            pc: u16::from_le_bytes(le(r, 16)),
            op: u16::from_le_bytes(le(r, 18)),
            addr: u16::from_le_bytes(le(r, 20)),
            mapping: u16::from_le_bytes(le(r, 22)),
            value: r[24],
            chip: r[25],
            write: r[26] != 0,
            dummy: r[27] != 0,
        }
    }
}

/// The numbers the access ring's `chip` gives the parts told apart: those whose I/O accesses
/// have a beam, the cartridge's windows and the SID.
pub struct Chips {
    pub devices: Vec<u8>,
    pub cart: Vec<u8>,
    pub sid: u8,
}

/// The distinct rows of a run, each packed in an integer, its first column highest.
#[derive(Default)]
struct Rows {
    edges: Keys,
    fetches: Keys,
    accesses: Keys,
    cart_reads: Keys,
    io: Keys,
}

/// What the instructions of the open phases fetched and accessed, the first instruction after
/// each interrupt vector read and the last value written to each SID register.
pub struct Watch {
    table: [u16; 256],
    chips: Chips,
    sentinel: u16,
    frame: i64,
    rows: Rows,
    entered: Vec<[i64; 3]>,
    sid: [u8; SID],
    steps: Vec<Step>,
    held: Vec<Access>,
}

impl Watch {
    /// A fold by the opcode `table` of a run whose video frames are `frame` cycles, the
    /// instruction at `sentinel` left out.
    pub fn new(table: [u16; 256], chips: Chips, sentinel: u16, frame: i64) -> Self {
        Watch {
            table,
            chips,
            sentinel,
            frame,
            rows: Rows::default(),
            entered: Vec::new(),
            sid: [0; SID],
            steps: Vec::new(),
            held: Vec::new(),
        }
    }

    /// Fold the instruction starts `fetches`, ascending in cycles, and the `accesses` logged
    /// since the last take, but hold over those of the last instruction and later unless
    /// this is the `last`. `marks` are the cycles phases begin at, each open or closed, from
    /// the one the first instruction is in; cycle 0 is `origin` cycles into a video frame.
    pub fn take(
        &mut self,
        fetches: &[[u8; FETCH]],
        accesses: &[[u8; ACCESS]],
        marks: &[(i64, bool)],
        origin: i64,
        last: bool,
    ) {
        let held = std::mem::take(&mut self.held);
        let bus = held.into_iter().chain(accesses.iter().map(Access::read));
        let mut steps = std::mem::take(&mut self.steps);
        self.fetched(fetches, marks, &mut steps);
        let Some(end) = steps.last().map(|s| s.cycle) else {
            self.held = bus.collect();
            return;
        };
        let (mut at, mut reads) = (0, (i64::MIN, 0));
        for a in bus {
            if !last && a.start >= end {
                self.held.push(a);
                continue;
            }
            if a.dummy {
                continue;
            }
            if a.write && a.chip == self.chips.sid {
                self.sid[a.addr as usize % SID] = a.value;
            }
            if !a.write && a.op % ENTRY == 0 && VECTORS.contains(&a.addr) {
                let first = steps.partition_point(|s| s.cycle < a.cycle);
                let entered = steps.get(first);
                self.entered
                    .extend(entered.map(|s| [s.cycle, s.pc as i64, s.mapping as i64]));
            }
            while at < steps.len() && steps[at].cycle < a.start {
                at += 1;
            }
            while at > 0 && steps[at - 1].cycle >= a.start {
                at -= 1;
            }
            if let Some(s) = steps.get(at) {
                if a.op < ENTRY && s.cycle == a.start && s.phase.is_some() {
                    self.accessed(&a, s.mapping, origin, &mut reads);
                }
            }
        }
        self.steps = steps;
    }

    /// Read `fetches` into `steps` and keep the instructions observed and the transfers
    /// between two of one phase.
    fn fetched(&mut self, fetches: &[[u8; FETCH]], marks: &[(i64, bool)], steps: &mut Vec<Step>) {
        steps.clear();
        let mut mark = 0;
        for r in fetches {
            let cycle = i64::from_le_bytes(le(r, 0));
            let pc = u16::from_le_bytes(le(r, 8));
            let mapping = u16::from_le_bytes(le(r, 10));
            while mark < marks.len() && marks[mark].0 <= cycle {
                mark += 1;
            }
            let open = mark > 0 && marks[mark - 1].1 && pc != self.sentinel;
            let site = (pc as u64) << 16 | mapping as u64;
            if open {
                self.rows.fetches.insert(site << 8 | r[12] as u64);
                if let Some(s) = steps.last().filter(|s| s.phase == Some(mark)) {
                    let from = (s.pc as u64) << 16 | s.mapping as u64;
                    self.rows.edges.insert(from << 32 | site);
                }
            }
            steps.push(Step {
                cycle,
                pc,
                mapping,
                phase: open.then_some(mark),
            });
        }
    }

    /// Keep an access of an observed instruction fetched under `mapping`; `reads` counts the
    /// reads of the instruction started last.
    fn accessed(&mut self, a: &Access, mapping: u16, origin: i64, reads: &mut (i64, u32)) {
        let flags = self.table[a.op as usize];
        let (pc, addr, bank) = (a.pc as u64, a.addr as u64, mapping as u64);
        let site = pc << 1 | a.write as u64;
        let data = if a.write {
            flags & STORE != 0
        } else {
            if reads.0 != a.start {
                *reads = (a.start, 0);
            }
            let nth = reads.1;
            reads.1 += 1;
            let pointer = POINTERS.contains(&(flags & FORM));
            flags & READ != 0 && nth == if pointer { 2 } else { 0 }
        };
        if data {
            self.rows.accesses.insert(site << 32 | bank << 16 | addr);
        }
        if !a.write && self.chips.cart.contains(&a.chip) {
            let cart = (a.mapping >> 7) as u64;
            self.rows.cart_reads.insert(pc << 25 | cart << 16 | addr);
        }
        if IO.contains(&a.addr) && self.chips.devices.contains(&a.chip) {
            let beam = (a.cycle + origin).rem_euclid(self.frame) as u64;
            let site = pc << 17 | addr << 1 | a.write as u64;
            self.rows.io.insert(site << 31 | bank << 15 | beam);
        }
    }

    /// The distinct rows by name, ascending. The bits of their columns: `edges` pc 16, mapping
    /// 16, next pc 16, its mapping 16; `fetches` pc 16, mapping 16, opcode 8; `accesses` pc 16,
    /// write 1, mapping 16, address 16; `cart_reads` pc 16, cartridge bank 9, address 16; `io`
    /// pc 16, address 16, write 1, mapping 16, cycle of the frame 15.
    pub fn rows(&self) -> [(&'static str, Vec<u64>); 5] {
        let r = &self.rows;
        [
            ("edges", ascending(&r.edges)),
            ("fetches", ascending(&r.fetches)),
            ("accesses", ascending(&r.accesses)),
            ("cart_reads", ascending(&r.cart_reads)),
            ("io", ascending(&r.io)),
        ]
    }

    /// The cycle, pc and mapping of the first instruction after each interrupt vector read.
    pub fn entered(&self) -> &[[i64; 3]] {
        &self.entered
    }

    /// The last value written to each SID register.
    pub fn sid(&self) -> &[u8; SID] {
        &self.sid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fetch(cycle: u64, pc: u16, op: u8) -> [u8; FETCH] {
        let mut r = [0; FETCH];
        r[..8].copy_from_slice(&cycle.to_le_bytes());
        r[8..10].copy_from_slice(&pc.to_le_bytes());
        r[10] = 7;
        r[12] = op;
        r
    }

    fn access(cycle: i64, start: i64, op: u16, addr: u16, chip: u8, write: bool) -> [u8; ACCESS] {
        let mut r = [0; ACCESS];
        r[..8].copy_from_slice(&cycle.to_le_bytes());
        r[8..16].copy_from_slice(&start.to_le_bytes());
        r[16..18].copy_from_slice(&0x1000u16.to_le_bytes());
        r[18..20].copy_from_slice(&op.to_le_bytes());
        r[20..22].copy_from_slice(&addr.to_le_bytes());
        r[24] = 9;
        r[25] = chip;
        r[26] = write as u8;
        r
    }

    fn watch() -> Watch {
        let mut table = [0; 256];
        table[0xB1] = READ | POINTERS[1];
        table[0x8D] = STORE;
        let chips = Chips {
            devices: vec![2],
            cart: vec![12],
            sid: 2,
        };
        Watch::new(table, chips, 0xFFFF, 100)
    }

    fn rows(w: &Watch) -> HashMap<&'static str, Vec<u64>> {
        w.rows().into_iter().collect()
    }

    #[test]
    fn the_last_instructions_accesses_are_held_until_the_next_take() {
        let mut w = watch();
        let (a, b) = (fetch(10, 0x1000, 0xB1), fetch(15, 0x1002, 0x60));
        let marks = [(0, true)];
        let bus = [
            access(12, 10, 0xB1, 0xFB, 0, false),
            access(13, 10, 0xB1, 0xFC, 0, false),
        ];
        w.take(&[a], &bus, &marks, 0, false);
        assert!(rows(&w)["accesses"].is_empty());
        w.take(
            &[a, b],
            &[access(14, 10, 0xB1, 0x2000, 0, false)],
            &marks,
            0,
            false,
        );
        let r = rows(&w);
        assert_eq!(r["accesses"], [0x1000 << 33 | 7 << 16 | 0x2000]);
        assert_eq!(r["edges"], [0x1000_0007_1002_0007]);
        assert_eq!(r["fetches"], [0x10_0000_07B1, 0x10_0200_0760]);
    }

    #[test]
    fn a_closed_phase_keeps_only_the_sid_and_the_entries() {
        let mut w = watch();
        let steps = [fetch(10, 0x1000, 0x8D), fetch(20, 0x2000, 0xEA)];
        let bus = [
            access(13, 10, 0x8D, 0xD438, 2, true),
            access(18, 14, 256, 0xFFFE, 10, false),
        ];
        w.take(&steps, &bus, &[(0, true), (5, false)], 0, true);
        assert!(w.rows().iter().all(|(_, keys)| keys.is_empty()));
        assert_eq!(w.sid()[0x18], 9);
        assert_eq!(w.entered(), [[20, 0x2000, 7]]);
        w.take(&steps, &bus, &[(5, true)], 90, true);
        let site = 0x1000 << 17 | 0xD438 << 1 | 1;
        assert_eq!(rows(&w)["io"], [site << 31 | 7 << 15 | 3]);
    }

    #[test]
    fn groups_keep_the_order_they_were_first_seen_in() {
        let mut g = Groups::default();
        for (group, member) in [(9, 4), (2, 1), (9, 3), (9, 4)] {
            g.add(group, member);
        }
        let got: Vec<_> = g.iter().collect();
        assert_eq!(got, [(9, vec![3, 4]), (2, vec![1])]);
    }
}
