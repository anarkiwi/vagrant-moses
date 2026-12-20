//! Call-stack profile: the C64 CPU's cycles per routine (a `JSR` target or an interrupt
//! handler's entry) over a shadow call stack, self and inclusive, with call counts, caller to
//! callee edges, stalls, and cycles per raster line (`docs/native.md`, Call-stack profile).

use std::collections::HashMap;

/// Routine kinds: the routine running when armed, a `JSR` target, an IRQ, NMI or `BRK`
/// handler.
pub const K_ROOT: u8 = 0;
pub const K_JSR: u8 = 1;
pub const K_IRQ: u8 = 2;
pub const K_NMI: u8 = 3;
pub const K_BRK: u8 = 4;
pub const KINDS: [&str; 5] = ["root", "jsr", "irq", "nmi", "brk"];

/// How the CPU reached a decode, beyond the interrupt kinds: the previous instruction ran
/// into it, or the host moved the pc (a re-decode, `reset`, `resume`).
pub const VIA_RAN: u8 = 0xFE;
pub const VIA_MOVED: u8 = 0xFF;

const JSR: u8 = 0x20;
/// The root frame's stack height: above any SP, so never popped.
const ROOT_SP: u16 = 0x1FF;

/// A routine's counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Routine {
    /// The entry address; -1 for the root.
    pub entry: i32,
    pub kind: u8,
    pub calls: u64,
    pub self_cycles: u64,
    /// The cycles of the frames closed while it was on the stack at most once (see
    /// [`Profiler::totals`]).
    pub total: u64,
    /// The stall cycles in its self cycles.
    pub stalls: u64,
    /// Its frames on the stack.
    active: u32,
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    routine: u32,
    /// The SP after the entry's pushes: the frame closes once SP rises above it.
    sp: u16,
    /// The decode it opened at.
    start: i64,
    /// The outermost frame of its routine on the stack: its cycles count to the total.
    outer: bool,
}

/// The beam's geometry: cycle `t` is on line `((t + origin) mod frame) / cpl`.
#[derive(Clone, Copy, Debug)]
pub struct Beam {
    pub origin: i64,
    pub lines: usize,
    pub cpl: i64,
}

#[derive(Clone, Debug)]
pub struct Profiler {
    pub routines: Vec<Routine>,
    index: HashMap<(i32, u8), u32>,
    /// `(caller, callee)` routine indices to the frames the callee opened over the caller.
    pub edges: HashMap<(u32, u32), u64>,
    frames: Vec<Frame>,
    /// Cycles per raster line.
    pub raster: Vec<u64>,
    /// Self cycles per routine and raster line, `beam.lines` per routine.
    pub by_line: Vec<u64>,
    beam: Beam,
    /// The last decode's opcode fetch: cycles up to it are counted.
    pub last: i64,
    /// Where the counts start.
    pub first: i64,
    /// The opcode last decoded, until the next decode.
    prev_op: Option<u8>,
    /// How the CPU reaches the next decode: [`VIA_RAN`], [`VIA_MOVED`] or the kind of the
    /// interrupt sequence entering it.
    pub via: u8,
    /// The CPU's stall counter (`Lines::stalls`) at the last decode.
    stall_mark: u64,
}

impl Profiler {
    /// Armed at cycle `at` with opcode `prev_op` decoded and not yet run (`None`: none), the
    /// routine running the root, the CPU's stall counter at `stalls`.
    pub fn new(beam: Beam, at: i64, prev_op: Option<u8>, stalls: u64) -> Profiler {
        let mut p = Profiler {
            routines: Vec::new(),
            index: HashMap::new(),
            edges: HashMap::new(),
            frames: Vec::new(),
            raster: vec![0; beam.lines],
            by_line: Vec::new(),
            beam,
            last: at,
            first: at,
            prev_op,
            via: VIA_RAN,
            stall_mark: stalls,
        };
        let root = p.routine(-1, K_ROOT);
        p.routines[root as usize].active = 1;
        p.frames.push(Frame {
            routine: root,
            sp: ROOT_SP,
            start: at,
            outer: true,
        });
        p
    }

    /// The cycles counted.
    pub fn cycles(&self) -> u64 {
        (self.last - self.first) as u64
    }

    /// The routine indices on the shadow stack, the root first.
    pub fn stack(&self) -> Vec<u32> {
        self.frames.iter().map(|f| f.routine).collect()
    }

    /// The routine of `(entry, kind)`'s index, added if new.
    fn routine(&mut self, entry: i32, kind: u8) -> u32 {
        if let Some(&r) = self.index.get(&(entry, kind)) {
            return r;
        }
        let r = self.routines.len() as u32;
        self.routines.push(Routine {
            entry,
            kind,
            ..Routine::default()
        });
        self.index.insert((entry, kind), r);
        self.by_line.resize(self.by_line.len() + self.beam.lines, 0);
        r
    }

    /// Count cycles `a..b` to routine `r` and their raster lines.
    fn charge(&mut self, r: u32, a: i64, b: i64) {
        self.routines[r as usize].self_cycles += (b - a) as u64;
        let frame = self.beam.lines as i64 * self.beam.cpl;
        let row = r as usize * self.beam.lines;
        let mut c = a;
        while c < b {
            let off = (c + self.beam.origin).rem_euclid(frame);
            let line = (off / self.beam.cpl) as usize;
            let n = (b - c).min(self.beam.cpl - off % self.beam.cpl);
            self.raster[line] += n as u64;
            self.by_line[row + line] += n as u64;
            c += n;
        }
    }

    fn pop(&mut self, t: i64) {
        let f = self.frames.pop().expect("a frame above the root");
        let r = &mut self.routines[f.routine as usize];
        r.active -= 1;
        if f.outer {
            r.total += (t - f.start) as u64;
        }
    }

    /// Close the frames below SP `sp` (`strict`) or at or below it.
    fn unwind(&mut self, sp: u16, strict: bool, t: i64) {
        while self.frames.len() > 1 {
            let top = self.frames[self.frames.len() - 1].sp;
            if sp < top || (strict && sp == top) {
                break;
            }
            self.pop(t);
        }
    }

    /// Open a frame of `(entry, kind)` at SP `sp`, closing the frames it is not below first.
    fn push(&mut self, entry: i32, kind: u8, sp: u8, t: i64) {
        self.unwind(sp as u16, false, t);
        let r = self.routine(entry, kind);
        let caller = self.frames[self.frames.len() - 1].routine;
        *self.edges.entry((caller, r)).or_default() += 1;
        let routine = &mut self.routines[r as usize];
        routine.calls += 1;
        let outer = routine.active == 0;
        routine.active += 1;
        self.frames.push(Frame {
            routine: r,
            sp: sp as u16,
            start: t,
            outer,
        });
    }

    /// The decode of opcode `op` at `pc` fetched on cycle `fetch`, SP `sp`, the CPU's stall
    /// counter at `stalls`; `ret` the return address an interrupt entering it pushed. The
    /// cycles since the last decode go to the routine on top, then the frames move as the
    /// previous instruction and the way here say.
    pub fn decode(&mut self, fetch: i64, pc: u16, sp: u8, op: u8, ret: u16, stalls: u64) {
        let top = self.frames[self.frames.len() - 1].routine;
        let from = self.last.min(fetch);
        self.charge(top, from, fetch);
        let stalled = stalls.wrapping_sub(std::mem::replace(&mut self.stall_mark, stalls));
        self.routines[top as usize].stalls += stalled;
        self.last = fetch;
        let via = std::mem::replace(&mut self.via, VIA_RAN);
        let prev = self.prev_op.replace(op);
        let entered = via != VIA_RAN && via != VIA_MOVED;
        let before = if entered { sp.wrapping_add(3) } else { sp };
        self.unwind(before as u16, true, fetch);
        if via != VIA_MOVED && prev == Some(JSR) {
            let entry = if entered { ret } else { pc };
            self.push(entry as i32, K_JSR, before, fetch);
        }
        if entered {
            self.push(pc as i32, via, sp, fetch);
        }
    }

    /// Each routine's inclusive cycles: the cycles from the opening of its outermost frame on
    /// the stack to its closing, the open ones to the last decode.
    pub fn totals(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self.routines.iter().map(|r| r.total).collect();
        for f in self.frames.iter().filter(|f| f.outer) {
            out[f.routine as usize] += (self.last - f.start) as u64;
        }
        out
    }

    /// Zero the counts, keeping the routines, their indices and the stack: the next counts
    /// start at the last decode.
    pub fn clear(&mut self) {
        for r in &mut self.routines {
            (r.calls, r.self_cycles, r.total, r.stalls) = (0, 0, 0, 0);
        }
        self.edges.clear();
        self.raster.fill(0);
        self.by_line.fill(0);
        let last = self.last;
        for f in &mut self.frames {
            f.start = last;
        }
        self.first = last;
    }
}

/// The routine kind of an interrupt sequence of `ikind` (`frames::K_*`) entering a decode.
pub fn via(ikind: u8) -> u8 {
    match ikind {
        crate::frames::K_NONE => VIA_MOVED,
        crate::frames::K_BRK => K_BRK,
        k if k == crate::lines::NMI as u8 => K_NMI,
        _ => K_IRQ,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEAM: Beam = Beam {
        origin: 0,
        lines: 4,
        cpl: 10,
    };

    fn row(p: &Profiler, entry: i32, kind: u8) -> Routine {
        p.routines[p.index[&(entry, kind)] as usize].clone()
    }

    #[test]
    fn jsr_and_rts_open_and_close_a_frame() {
        let mut p = Profiler::new(BEAM, 0, None, 0);
        p.decode(0, 0x1000, 0xFF, JSR, 0, 0);
        p.decode(6, 0x2000, 0xFD, 0xEA, 0, 0);
        p.decode(8, 0x2001, 0xFD, 0x60, 0, 0);
        p.decode(14, 0x1003, 0xFF, 0xEA, 0, 0);
        let sub = row(&p, 0x2000, K_JSR);
        assert_eq!((sub.calls, sub.self_cycles), (1, 8));
        assert_eq!(p.totals(), vec![14, 8]);
        assert_eq!(p.routines[0].self_cycles, 6);
        assert_eq!(p.edges[&(0, 1)], 1);
        assert_eq!(p.stack(), vec![0]);
        assert_eq!(p.raster, vec![10, 4, 0, 0]);
        assert_eq!(&p.by_line[4..], &[4, 4, 0, 0]);
    }

    #[test]
    fn recursion_counts_the_outermost_frame_once() {
        let mut p = Profiler::new(BEAM, 0, None, 0);
        p.decode(0, 0x1000, 0xFF, JSR, 0, 0);
        p.decode(6, 0x2000, 0xFD, JSR, 0, 0);
        p.decode(12, 0x2000, 0xFB, 0x60, 0, 0);
        p.decode(18, 0x2003, 0xFD, 0x60, 0, 0);
        p.decode(24, 0x1003, 0xFF, 0xEA, 0, 0);
        let sub = row(&p, 0x2000, K_JSR);
        assert_eq!((sub.calls, sub.self_cycles, p.totals()[1]), (2, 18, 18));
        assert_eq!(p.edges[&(1, 1)], 1);
    }

    #[test]
    fn an_interrupt_after_a_jsr_opens_both() {
        let mut p = Profiler::new(BEAM, 0, None, 0);
        p.decode(0, 0x1000, 0xFF, JSR, 0, 0);
        p.via = via(crate::lines::VIDEO as u8);
        p.decode(13, 0x3000, 0xFA, 0x40, 0x2000, 0);
        assert_eq!(p.stack(), vec![0, 1, 2]);
        assert_eq!(row(&p, 0x2000, K_JSR).calls, 1);
        assert_eq!(row(&p, 0x3000, K_IRQ).calls, 1);
        p.decode(19, 0x2000, 0xFD, 0x60, 0, 0);
        assert_eq!(p.stack(), vec![0, 1]);
        p.decode(25, 0x1003, 0xFF, 0xEA, 0, 0);
        assert_eq!(p.totals(), vec![25, 12, 6]);
    }

    #[test]
    fn a_moved_pc_closes_frames_but_opens_none() {
        let mut p = Profiler::new(BEAM, 5, Some(JSR), 0);
        p.via = via(crate::frames::K_NONE);
        p.decode(5, 0x4000, 0xF0, JSR, 0, 0);
        assert_eq!(p.stack(), vec![0]);
        p.decode(11, 0x5000, 0xEE, 0xEA, 0, 0);
        assert_eq!(p.stack(), vec![0, 1]);
        p.via = via(crate::frames::K_BRK);
        p.decode(20, 0x6000, 0xEB, 0xEA, 0, 0);
        p.via = via(crate::lines::NMI as u8);
        p.decode(30, 0x7000, 0xE8, 0xEA, 0, 0);
        assert_eq!(p.stack(), vec![0, 1, 2, 3]);
        assert_eq!(row(&p, 0x6000, K_BRK).calls, 1);
        assert_eq!(row(&p, 0x7000, K_NMI).calls, 1);
        p.decode(31, 0x7001, 0xFF, 0xEA, 0, 0);
        assert_eq!(p.stack(), vec![0]);
        assert_eq!(p.cycles(), 26);
    }

    #[test]
    fn a_wrapped_stack_closes_the_frames_it_is_not_below() {
        let mut p = Profiler::new(BEAM, 0, None, 0);
        p.decode(0, 0x1000, 0x01, JSR, 0, 0);
        p.decode(6, 0x2000, 0xFF, JSR, 0, 0);
        assert_eq!(p.stack(), vec![0, 1]);
        p.decode(12, 0x3000, 0xFD, 0xEA, 0, 0);
        assert_eq!(p.stack(), vec![0, 1, 2]);
        let mut q = Profiler::new(BEAM, 0, None, 0);
        q.decode(0, 0x1000, 0x80, JSR, 0, 0);
        q.decode(6, 0x2000, 0x7E, 0xEA, 0, 0);
        q.via = K_IRQ;
        q.decode(15, 0x3000, 0xFE, 0xEA, 0, 0);
        assert_eq!(q.stack(), vec![0, 2]);
    }

    #[test]
    fn the_stack_stays_bounded() {
        let mut p = Profiler::new(BEAM, 0, None, 0);
        let mut sp = 0xFFu8;
        for i in 0..10_000i64 {
            p.decode(i * 6, 0x2000 + (i as u16 & 7), sp, JSR, 0, 0);
            sp = sp.wrapping_sub(2);
            assert!(p.frames.len() <= 129);
        }
        assert_eq!(p.routines.len(), 9);
    }

    #[test]
    fn clear_keeps_the_stack_and_restarts_the_counts() {
        let mut p = Profiler::new(BEAM, 0, None, 0);
        p.decode(0, 0x1000, 0xFF, JSR, 0, 2);
        p.decode(6, 0x2000, 0xFD, 0xEA, 0, 2);
        assert_eq!(p.routines[0].stalls, 2);
        p.clear();
        p.decode(9, 0x2001, 0xFD, 0x60, 0, 2);
        assert_eq!(p.totals(), vec![3, 3]);
        assert_eq!((p.cycles(), p.routines[1].calls), (3, 0));
        assert!(p.edges.is_empty());
        assert_eq!(p.raster.iter().sum::<u64>(), 3);
    }
}
