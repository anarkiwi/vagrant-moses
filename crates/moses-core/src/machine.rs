//! The cycle loop: libsidplayfp's `MOS6510` cycle tables, RDY stalls and interrupt delay
//! around jennings' instruction semantics.

use std::collections::VecDeque;
use std::sync::Arc;

use jennings_core::{AddrSet, Cpu};
use retrochipmap::c64;
pub use retrochipmap::c64::{CPU_IRQ_VECTOR as IRQ_VECTOR, CPU_NMI_VECTOR as NMI_VECTOR};

use crate::cia::Cia;
use crate::copies;
use crate::coverage::Coverage;
use crate::frames::{K_BRK, K_NONE};
use crate::inputs::{Input, Inputs};
use crate::lines::{self, Lines, MAX};
use crate::profile::{self, Beam, Profiler};
use crate::prog::peek_io;
use crate::reu::Reu;
use crate::sched::{Sched, PHI2};
use crate::seg::{self, Profiled, END_EVENT, END_IRQ};
use crate::smc;
use crate::sys::{Host, SidDev, Sys, RAM};
use crate::vic::Vic;
use crate::wire::Wire;
use crate::wp::{self, Watched};

// Entry kinds of libsidplayfp's per-opcode cycle tables; those below `R` write.
pub const W: u8 = 0;
pub const PUSHPCH: u8 = 1;
pub const LOWPC: u8 = 2;
pub const PUSHSR: u8 = 3;
pub const R: u8 = 4;
pub const X2: u8 = 5;
pub const F: u8 = 6;
pub const CLI: u8 = 7;
pub const SEI: u8 = 8;
pub const POPSR: u8 = 9;
pub const BR: u8 = 10;
pub const BRK0: u8 = 11;
pub const VECLO: u8 = 12;
pub const VECHI: u8 = 13;
pub const FN: u8 = 14;
pub const RTI: u8 = 15;
pub const HALT: u8 = 16;
pub const ANE: u8 = 17;
/// A throw-away read of the byte after the opcode.
pub const DP: u8 = 18;
/// A throw-away read of the address [`Core::decode`] works out for the opcode's mode.
pub const DA: u8 = 19;
pub const BRK_ENTRIES: [u8; 7] = [BRK0, PUSHPCH, LOWPC, PUSHSR, VECLO, VECHI, FN];
/// Index of [`BRK_ENTRIES`] in the layout table.
pub const BRK_LAYOUT: usize = 256;
/// A reset boundary with PC valid and the opcode fetch still due.
const RESET_LAYOUT: usize = BRK_LAYOUT + 1;

/// The addressing an opcode's [`DA`] read derives from (`Machine._decode`).
pub const M_NONE: u8 = 0;
pub const M_ABSX: u8 = 1;
pub const M_ABSY: u8 = 2;
pub const M_INDY: u8 = 3;
pub const M_RTS: u8 = 4;

const ANE_MAGIC: u8 = 0xEF;
const CLI_BASE: i32 = 0x58 << 3;
const SEI_BASE: i32 = 0x78 << 3;
const IRQ_I: u8 = 0x04;

/// One opcode's cycles after its fetch (`Machine.LAYOUTS`).
#[derive(Clone, Default)]
pub struct Layout {
    pub ents: Vec<u8>,
    pub exec_at: i32,
    pub rmw: bool,
    pub mode: u8,
    pub base: i32,
    /// `(flag mask, wanted value)` of a conditional branch.
    pub branch: Option<(u8, bool)>,
}

/// The addresses a trap is called at.
#[derive(Clone)]
pub enum Watch {
    All,
    Set(Arc<AddrSet>),
}

impl Watch {
    /// An empty set: nothing is watched.
    pub fn none() -> Watch {
        Watch::Set(Arc::default())
    }

    #[inline(always)]
    pub fn contains(&self, pc: u16) -> bool {
        match self {
            Watch::All => true,
            Watch::Set(s) => s.contains(pc),
        }
    }
}

pub struct Config {
    pub ntsc: bool,
    pub cia_new: bool,
    pub ram: Box<[u8; 0x10000]>,
    /// BASIC, CHARGEN and KERNAL as whole-address-space images indexed by absolute address.
    pub roms: [Box<[u8; 0x10000]>; 3],
    pub layouts: Vec<Layout>,
    pub sids: Vec<(u32, SidDev)>,
    pub custom_sink: bool,
    pub lines: i32,
    pub cycles_per_line: i32,
    /// The size in KiB of an REU at `$DF00`, if any (one of [`crate::reu::SIZES`]).
    pub reu: Option<u32>,
}

pub struct Instruction {
    pub host_cycle: u64,
    pub mapping: u16,
    pub clock: u64,
    pub pc: u16,
    pub regs: [u8; 5],
    pub bytes: [u8; 3],
    pub via: u8,
}

#[derive(Default)]
pub struct History {
    depth: usize,
    pub rows: VecDeque<Instruction>,
    fetched: Option<(u64, [u8; 3], u16)>,
    via: u8,
}

impl History {
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            ..Self::default()
        }
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn enabled(&self) -> bool {
        self.depth != 0
    }

    pub(crate) fn push(
        &mut self,
        cpu: &Cpu,
        clock: u64,
        host_cycle: u64,
        bytes: [u8; 3],
        mapping: u16,
    ) {
        if self.rows.len() == self.depth {
            self.rows.pop_front();
        }
        self.rows.push_back(Instruction {
            host_cycle,
            mapping,
            clock,
            pc: cpu.pc,
            regs: [cpu.a, cpu.x, cpu.y, cpu.sp, cpu.p()],
            bytes,
            via: std::mem::take(&mut self.via),
        });
    }
}

pub struct Core {
    pub history: History,
    /// The opcode coverage recorder, when armed.
    pub coverage: Option<Box<Coverage>>,
    pub cpu: Cpu,
    pub s: Sys,
    layouts: Arc<[Layout]>,
    layout: usize,
    idx: i32,
    base: i32,
    exec_at: i32,
    rmw: bool,
    taken: bool,
    cross: bool,
    op_pc: u16,
    dummy: u16,
    vec_addr: u16,
    target: u16,
    d1x1: bool,
    ikind: u8,
    pub t: i64,
    pub jammed: bool,
    pub stop: bool,
    pub ntsc: bool,
    pub armed: bool,
    pub arm_pc: Option<u16>,
    pub watch: Watch,
    pub trap_set: bool,
    pub decode_set: bool,
    pub port_set: bool,
    /// The last run stopped at a program's trap, before the instruction at `cpu.pc` ran.
    pub parked: bool,
    /// The watchpoint hit or breakpoint the last run stopped at, if it stopped at one.
    pub last_stop: Option<wp::Stop>,
    /// A host edit requires an opcode fetch on the original fetch cycle.
    redecode: bool,
}

impl Core {
    pub fn new(cfg: Config) -> Core {
        let [basic, chargen, kernal] = cfg.roms;
        let mut sched = Sched::new();
        let mut vic = Vic::new(cfg.ntsc, cfg.lines, cfg.cycles_per_line);
        let mut cia = [
            Cia::new(0, false, cfg.cia_new),
            Cia::new(1, true, cfg.cia_new),
        ];
        vic.reset(&mut sched);
        cia[0].reset(&mut sched);
        cia[1].reset(&mut sched);
        vic.reset(&mut sched);
        let (dir, data) = (cfg.ram[0], cfg.ram[1]);
        let mut s = Sys {
            sched,
            vic,
            cia,
            ln: Lines::new(),
            ram: cfg.ram,
            rom: [
                basic.into(),
                chargen.into(),
                kernal.into(),
                Sys::blank(),
                Sys::blank(),
            ],
            rom_pinned: false,
            map: [RAM as u8; 16],
            colour: Box::new([0; 0x400]),
            port_dir: dir,
            port_data: data,
            bits: -1,
            io: false,
            pending: VecDeque::new(),
            last_read: 0,
            last_load: -1,
            seed: 3686734,
            sids: cfg.sids,
            events: Vec::new(),
            custom_sink: cfg.custom_sink,
            port_dirty: false,
            reu: cfg.reu.and_then(Reu::new).map(Box::new),
            dma: false,
            rmw: false,
            rec: None,
            seg: None,
            inputs: Inputs::default(),
            iec: None,
            wp: None,
            cp: None,
            tape: None,
            cart: None,
            pf: None,
        };
        s.remap();
        let mut layouts = cfg.layouts;
        layouts.resize(BRK_LAYOUT, Layout::default());
        layouts.push(Layout {
            ents: BRK_ENTRIES.to_vec(),
            ..Layout::default()
        });
        layouts.push(Layout {
            ents: vec![FN],
            ..Layout::default()
        });
        Core {
            cpu: Cpu::new(),
            s,
            layouts: layouts.into(),
            layout: BRK_LAYOUT,
            idx: 6,
            base: 0,
            exec_at: 0,
            rmw: false,
            taken: false,
            cross: false,
            op_pc: 0,
            dummy: 0,
            vec_addr: 0,
            target: 0,
            d1x1: false,
            ikind: K_NONE,
            t: 0,
            jammed: false,
            stop: false,
            ntsc: cfg.ntsc,
            armed: false,
            arm_pc: None,
            watch: Watch::none(),
            trap_set: false,
            decode_set: false,
            port_set: false,
            parked: false,
            last_stop: None,
            history: History::default(),
            coverage: None,
            redecode: false,
        }
    }

    /// An independent copy that runs cycle-identically to this core, or `None` while the
    /// SMC recorder is armed (see [`Sys::fork`]).
    pub fn fork(&self) -> Option<Core> {
        let Core {
            cpu,
            s,
            layouts,
            layout,
            idx,
            base,
            exec_at,
            rmw,
            taken,
            cross,
            op_pc,
            dummy,
            vec_addr,
            target,
            d1x1,
            ikind,
            t,
            jammed,
            stop,
            ntsc,
            armed,
            arm_pc,
            watch,
            trap_set,
            decode_set,
            port_set,
            parked,
            last_stop: _,
            history: _,
            coverage: _,
            redecode,
        } = self;
        Some(Core {
            cpu: cpu.clone(),
            s: s.fork()?,
            layouts: Arc::clone(layouts),
            layout: *layout,
            idx: *idx,
            base: *base,
            exec_at: *exec_at,
            rmw: *rmw,
            taken: *taken,
            cross: *cross,
            op_pc: *op_pc,
            dummy: *dummy,
            vec_addr: *vec_addr,
            target: *target,
            d1x1: *d1x1,
            ikind: *ikind,
            t: *t,
            jammed: *jammed,
            stop: *stop,
            ntsc: *ntsc,
            armed: *armed,
            arm_pc: *arm_pc,
            watch: watch.clone(),
            trap_set: *trap_set,
            decode_set: *decode_set,
            port_set: *port_set,
            parked: *parked,
            last_stop: None,
            history: History::default(),
            coverage: None,
            redecode: *redecode,
        })
    }

    /// Drop the host hooks and the event sink: events collect in `s.events`.
    pub fn bare(&mut self) {
        (self.trap_set, self.decode_set, self.port_set) = (false, false, false);
        self.s.custom_sink = false;
    }

    /// Bring the chips to `cycle` and start the CPU at `entry` (`Machine.reset`).
    pub fn reset<H: Host>(&mut self, h: &mut H, entry: impl Into<Option<u16>>, cycle: i64) {
        self.s.run_sched(cycle << 1);
        self.s.sched.now = cycle << 1 | PHI2;
        self.s.flush(h);
        self.t = cycle;
        self.s.last_load = -1;
        if let Some(c) = self.s.cart.as_deref_mut() {
            c.reset();
            self.s.ln.nmi_cart = false;
            self.s.cart_changed();
        }
        self.poke(c64::CPU_DDR, c64::DDR_RESET);
        self.poke(c64::CPU_PORT, c64::PORT_RESET);
        let cpu = &mut self.cpu;
        (cpu.sp, cpu.a, cpu.x, cpu.y) = (0xFF, 0, 0, 0);
        cpu.set_p(0);
        self.forget_regs();
        let pc = entry.into().unwrap_or_else(|| {
            u16::from_le_bytes([0, 1].map(|i| self.s.look(h, c64::CPU_RESET_VECTOR + i)))
        });
        self.cpu.pc = pc;
        self.target = pc;
        self.op_pc = pc;
        self.layout = RESET_LAYOUT;
        self.idx = 0;
        self.base = 6;
        self.s.ln.cc = self.base;
        self.ikind = K_NONE;
        self.history.fetched = None;
        self.history.via = 0;
        if let Some(c) = self.coverage.as_deref_mut() {
            c.fetched = None;
        }
        self.redecode = false;
        self.last_stop = None;
        self.stop = false;
        self.jammed = false;
        self.parked = false;
    }

    /// Continue at `pc` through the BRK sequence's last cycle ([`FN`]).
    fn restart(&mut self, pc: u16) {
        self.redecode = false;
        self.target = pc;
        self.layout = BRK_LAYOUT;
        self.idx = 6;
        self.base = 0;
        self.ikind = K_NONE;
        self.history.fetched = None;
        self.history.via = 0;
        if let Some(c) = self.coverage.as_deref_mut() {
            c.fetched = None;
        }
        self.s.ln.cc = 6;
    }

    /// Fetch the opcode at `pc` on cycle `cycle` with the registers `(a, x, y, sp, p)`, the
    /// chips as they stand: the CPU between instructions, as after an `RTS`.
    pub fn resume(&mut self, pc: u16, cycle: i64, regs: (u8, u8, u8, u8, u8)) {
        let cpu = &mut self.cpu;
        (cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3);
        cpu.set_p(regs.4);
        self.forget_regs();
        self.restart(pc);
        self.t = cycle;
        (self.parked, self.jammed, self.stop) = (false, false, false);
    }

    /// Fetch the opcode at `pc` on the current cycle with the registers `(a, x, y, sp, p)`:
    /// the I flag follows `p`, and an interrupt already pending is taken after that opcode.
    pub fn resume_here(&mut self, pc: u16, regs: (u8, u8, u8, u8, u8)) {
        self.resume(pc, self.t, regs);
        let ln = &mut self.s.ln;
        ln.iflag = regs.4 & IRQ_I != 0;
        ln.ic = if ln.check() { -MAX } else { MAX };
    }

    /// The host set the registers: none holds a byte from memory.
    pub fn forget_regs(&mut self) {
        if let Some(c) = self.s.cp.as_deref_mut() {
            c.regs = [None; 3];
        }
    }

    /// `machine[addr]` from the host.
    pub fn peek<H: Host>(&mut self, h: &mut H, addr: u16) -> u8 {
        let v = self.s.look(h, addr);
        self.s.flush(h);
        v
    }

    /// The registers and the cycle sequencer as canonical bytes (`docs/native.md`, Digest):
    /// a `BRK` opcode's layout counts as the interrupt sequence's, which it equals.
    pub fn canon_cpu(&self, out: &mut Vec<u8>) {
        let c = &self.cpu;
        [c.a, c.x, c.y, c.sp, c.p()].put(out);
        c.pc.put(out);
        let layout = if self.layout == 0 {
            BRK_LAYOUT
        } else {
            self.layout
        };
        (layout as u16).put(out);
        [self.idx, self.base, self.exec_at].put(out);
        [self.rmw, self.taken, self.cross].put(out);
        [self.op_pc, self.dummy, self.vec_addr, self.target].put(out);
        [self.d1x1, self.jammed].put(out);
    }

    /// `machine[addr] = value` from the host.
    pub fn poke(&mut self, addr: u16, value: u8) {
        let tape = if addr < 2 { self.s.tape.take() } else { None };
        self.s.wr(addr, value);
        if let Some(mut tape) = tape {
            let s = &mut self.s;
            tape.port(s.port_dir, s.port_data, self.t, &mut s.inputs);
            s.tape = Some(tape);
        }
    }

    fn check(&self) -> bool {
        self.s.ln.check()
    }

    /// Fetch the opcode at PC (`fetchNextOpcode`) and lay out its cycles; a re-decode keeps
    /// the cycle its opcode was fetched on.
    fn decode<H: Host>(&mut self, h: &mut H) {
        let fetch = self.t - self.redecode as i64;
        let mut fenced = false;
        if let Some(iec) = &self.s.iec {
            if iec.started(fetch) {
                self.stop = true;
                fenced = H::WATCH && iec.fenced(fetch);
            }
            if self.s.cia[0].icr_mask() & 0x10 != 0 {
                self.s.srq_poll();
            }
        }
        if H::WATCH {
            if let Some(c) = self.s.cp.as_deref_mut() {
                c.fetch = fetch;
            }
            self.watch_decode(fetch, fenced);
        }
        let mut regs = None;
        if H::SEG {
            let pc = self.cpu.pc;
            let trap = self.watch.contains(pc) || !self.armed && self.arm_pc == Some(pc);
            let host = self.decode_set
                || self.trap_set && trap && (self.s.rec.is_some() || h.trap_writes());
            let r = seg::regs(&self.cpu);
            if let Some(g) = self.s.seg.as_deref_mut() {
                g.decode(r, pc, self.t, host);
            }
            regs = (!host).then_some(r);
        }
        if self.decode_set {
            self.s.flush(h);
            h.decode(self);
        }
        self.record();
        if self.trap_set {
            if !self.armed && self.arm_pc == Some(self.cpu.pc) {
                self.armed = true;
                self.watch = Watch::All;
            }
            while self.watch.contains(self.cpu.pc) {
                self.s.flush(h);
                let (calls, frames) = match self.s.rec.as_deref_mut() {
                    Some(r) => (r.calls.take(), r.frames.take()),
                    None => (None, None),
                };
                let go = if let Some(mut c) = calls {
                    let go = c.trap(self);
                    if let Some(r) = self.s.rec.as_deref_mut() {
                        r.calls = Some(c);
                    }
                    go
                } else if let Some(mut f) = frames {
                    let go = f.trap(self);
                    if let Some(r) = self.s.rec.as_deref_mut() {
                        r.frames = Some(f);
                    }
                    go
                } else {
                    h.trap(self)
                };
                if !go {
                    break;
                }
                self.record();
            }
        }
        if H::WATCH && !self.redecode {
            self.watch_break(fenced);
        }
        let pc = self.cpu.pc;
        if let Some(r) = self.s.rec.as_deref_mut() {
            if !self.stop {
                r.retire(pc);
            }
        }
        if H::SEG && self.s.seg.as_ref().is_some_and(|g| !g.open) && !self.stop {
            let entry = regs.unwrap_or_else(|| seg::regs(&self.cpu))
                | ((self.s.bits & 7) as u64) << 56
                | self.s.ln.seg_bits() << 59;
            let mapping = self.s.mapping();
            if let Some(g) = self.s.seg.as_deref_mut() {
                g.open_mapped(entry, self.t, mapping);
            }
        }
        let op = self.s.look(h, pc) as usize;
        if H::WATCH && self.s.pf.is_some() {
            self.profile_decode(h, fetch, op as u8);
        }
        if H::SEG {
            if let Some(g) = self.s.seg.as_deref_mut() {
                g.op = op as u8;
            }
        }
        let l = &self.layouts[op];
        let (mode, branch) = (l.mode, l.branch);
        self.exec_at = l.exec_at;
        self.base = l.base;
        self.rmw = l.rmw;
        self.layout = op;
        self.idx = 0;
        self.op_pc = pc;
        if H::WATCH && self.history.enabled() {
            self.history.fetched = Some(self.history_fetch(fetch as u64));
        }
        if let Some(c) = self.coverage.as_deref_mut() {
            c.fetched = Some(fetch as u64);
        }
        self.s.rmw = self.rmw;
        let nxt = pc.wrapping_add(2);
        if let Some((mask, want)) = branch {
            self.taken = (self.cpu.p() & mask != 0) == want;
            let rel = self.s.look(h, pc.wrapping_add(1));
            let target = nxt.wrapping_add(rel as i8 as u16);
            self.cross = (target ^ nxt) & 0xFF00 != 0;
            self.dummy = nxt & 0xFF00 | target & 0xFF;
        } else if mode == M_RTS {
            let at = |i: u8| 0x100 | self.cpu.sp.wrapping_add(i) as u16;
            let (lo, hi) = (at(1), at(2));
            self.dummy = if H::EXT {
                u16::from_le_bytes([h.ext_read(lo), h.ext_read(hi)])
            } else {
                u16::from_le_bytes([self.s.ram[lo as usize], self.s.ram[hi as usize]])
            };
        } else if mode != M_NONE {
            let (lo, hi) = if mode == M_INDY {
                let ptr = self.s.look(h, pc.wrapping_add(1));
                let lo = self.s.look(h, ptr as u16);
                (lo, self.s.look(h, ptr.wrapping_add(1) as u16))
            } else {
                (self.s.look(h, pc.wrapping_add(1)), self.s.look(h, nxt))
            };
            let idx = if mode == M_ABSX {
                self.cpu.x
            } else {
                self.cpu.y
            };
            let (low, cross) = lo.overflowing_add(idx);
            self.cross = cross;
            self.dummy = u16::from_le_bytes([low, hi]);
        }
        if !self.check() {
            self.s.ln.ic = MAX;
        } else if self.s.ln.ic != MAX {
            self.s.ln.ic = -MAX;
        }
    }

    /// `interruptsAndNextOpcode`: start an interrupt or the next opcode.
    fn fetch<H: Host>(&mut self, h: &mut H) {
        let ln = &self.s.ln;
        if ln.ic != MAX && ln.cc > ln.ic + 2 {
            if H::SEG {
                if let Some(g) = self.s.seg.as_deref_mut() {
                    g.interrupt(seg::regs(&self.cpu), self.t);
                }
            }
            if let Some(iec) = &self.s.iec {
                let _ = iec.started(self.t);
            }
            self.s.look(h, self.cpu.pc);
            if H::WATCH {
                if let Some(w) = self.s.wp.as_deref_mut() {
                    w.fetch(self.t);
                }
            }
            self.layout = BRK_LAYOUT;
            self.idx = 0;
            self.base = 0;
            self.d1x1 = true;
            self.s.ln.ic = MAX;
        } else {
            self.decode(h);
        }
    }

    /// The interrupt just entered reaches the armed call queue or frame recorder, after the
    /// recorder has attributed the entry's pushes.
    fn entered(&mut self) {
        let kind = std::mem::replace(&mut self.ikind, K_NONE);
        let Some(r) = self.s.rec.as_deref_mut() else {
            return;
        };
        let (calls, frames) = (r.calls.take(), r.frames.take());
        if kind == K_NONE || (calls.is_none() && frames.is_none()) {
            if let Some(r) = self.s.rec.as_deref_mut() {
                (r.calls, r.frames) = (calls, frames);
            }
            return;
        }
        self.record();
        if let Some(mut c) = calls {
            c.enter(self, kind);
            if let Some(r) = self.s.rec.as_deref_mut() {
                r.calls = Some(c);
            }
        }
        if let Some(mut f) = frames {
            f.enter(self, kind);
            if let Some(r) = self.s.rec.as_deref_mut() {
                r.frames = Some(f);
            }
        }
    }

    /// Arm `rec`; parked at a decode, it takes that decode as its first, so the parked
    /// instruction owns its writes.
    pub fn arm(&mut self, rec: Box<smc::Recorder>) {
        self.s.rec = Some(rec);
        if self.fetched() && !self.moved() {
            self.record();
        }
    }

    /// Arm the call-stack profiler afresh: counts start at the instruction to run next, or
    /// at the current cycle inside one (`docs/native.md`, Call-stack profile).
    pub fn profile_arm(&mut self) {
        let vic = &self.s.vic;
        let beam = Beam {
            origin: vic.beam_origin(),
            lines: vic.lines() as usize,
            cpl: vic.cycles_per_line() as i64,
        };
        let op = u8::try_from(self.layout).ok();
        let at = self.t - (op.is_some() && self.boundary()) as i64;
        let mut p = Profiler::new(beam, at, op, self.s.ln.stalls);
        if self.moved() {
            p.via = profile::VIA_MOVED;
        }
        self.s.pf = Some(Box::new(p));
    }

    /// The profiler's look at the decode of opcode `op` fetched on cycle `fetch`.
    #[inline(never)]
    fn profile_decode<H: Host>(&mut self, h: &mut H, fetch: i64, op: u8) {
        let (pc, sp) = (self.cpu.pc, self.cpu.sp);
        let Some(p) = self.s.pf.as_deref_mut() else {
            return;
        };
        if self.redecode {
            p.via = profile::VIA_MOVED;
        }
        let ret = if matches!(p.via, profile::VIA_RAN | profile::VIA_MOVED) {
            0
        } else {
            let at = |i: u8| 0x100 | sp.wrapping_add(i) as u16;
            let (lo, hi) = (at(2), at(3));
            if H::EXT {
                u16::from_le_bytes([h.ext_read(lo), h.ext_read(hi)])
            } else {
                u16::from_le_bytes([self.s.ram[lo as usize], self.s.ram[hi as usize]])
            }
        };
        let stalls = self.s.ln.stalls;
        if let Some(p) = self.s.pf.as_deref_mut() {
            p.decode(fetch, pc, sp, op, ret, stalls);
        }
    }

    /// The SMC recorder's look at the instruction about to be decoded.
    #[inline(always)]
    fn record(&mut self) {
        if let Some(mut r) = self.s.rec.take() {
            let c = &self.cpu;
            self.stop |= r.decode(&self.s, c.pc, c.a, c.x, c.y, c.sp, self.t);
            self.s.rec = Some(r);
        }
    }

    fn push<H: Host>(&mut self, h: &mut H, value: u8) {
        let addr = 0x100 | self.cpu.sp as usize;
        if H::WATCH {
            let old = self.s.ram[addr];
            self.watch_now(addr as u16, value, Some(old), false);
        }
        if H::EXT {
            h.ext_write(addr as u16, value);
        }
        if let Some(r) = self.s.rec.as_deref_mut() {
            r.transfer(self.t, addr as u16, value, self.s.ram[addr], false, true);
            r.note(addr as u16, self.s.ram[addr], true, None);
        }
        if H::WATCH {
            if let Some(c) = self.s.cp.as_deref_mut() {
                c.wrote(addr as u16);
            }
        }
        if H::SEG {
            if let Some(g) = self.s.seg.as_deref_mut() {
                g.write(addr as u16, value);
            }
        }
        self.s.ram[addr] = value;
        self.cpu.sp = self.cpu.sp.wrapping_sub(1);
    }

    fn stall(&mut self, cc: i32) {
        let ln = &mut self.s.ln;
        ln.stalls = ln.stalls.wrapping_add(1);
        if cc == CLI_BASE {
            ln.iflag = false;
            if ln.pin && ln.ic == MAX {
                ln.ic = -MAX;
            }
        } else if cc == SEI_BASE {
            ln.iflag = true;
            if !ln.nmi && cc <= ln.ic + 2 {
                ln.ic = MAX;
            }
        }
        if ln.ic == cc {
            ln.ic = cc - 1;
        }
    }

    fn special<H: Host>(&mut self, h: &mut H, kind: u8, t: i64) {
        match kind {
            F => self.fetch(h),
            W => {
                let dummy = self.rmw && self.s.pending.len() > 1;
                if let Some((addr, value)) = self.s.pending.pop_front() {
                    if H::WATCH && self.s.wp.as_deref().is_some_and(|w| w.writes(addr)) {
                        let old = peek_io(&self.s, addr).unwrap_or(self.s.ram[addr as usize]);
                        self.watch_now(addr, value, Some(old), dummy);
                    }
                    self.s.cpu_write(h, addr, value, self.op_pc);
                }
            }
            X2 => {
                if !self.cross {
                    self.idx += 1;
                    self.s.ln.cc += 1;
                }
            }
            DP | DA => {
                let addr = if kind == DP {
                    self.op_pc.wrapping_add(1)
                } else {
                    self.dummy
                };
                let v = self.s.rd(h, addr);
                if H::WATCH
                    && kind == DA
                    && matches!(self.layouts[self.layout].mode, M_ABSX | M_ABSY | M_INDY)
                {
                    self.watch_now(addr, v, None, true);
                }
                if self.idx == self.exec_at {
                    self.step(h);
                }
            }
            BR => {
                if !self.taken {
                    self.fetch(h);
                    return;
                }
                self.s.rd(h, self.op_pc.wrapping_add(2));
                if !self.cross {
                    self.idx += 1;
                    self.s.ln.cc += 1;
                    if self.s.ln.ic >> 3 == self.s.ln.cc >> 3 {
                        self.s.ln.ic += 2;
                    }
                }
            }
            CLI => {
                self.s.ln.iflag = false;
                self.s.ln.calc();
                self.fetch(h);
            }
            SEI => {
                self.s.ln.iflag = true;
                self.fetch(h);
                if !self.s.ln.nmi && self.s.ln.ic != MAX {
                    self.s.ln.ic = MAX;
                }
            }
            POPSR => {
                self.s.ln.iflag = self.cpu.p() & IRQ_I != 0;
                self.s.ln.calc();
            }
            RTI => {
                self.s.ln.emit(t + 1, lines::EV_RTI);
                self.fetch(h);
            }
            BRK0 => {
                self.s.rd(h, self.cpu.pc.wrapping_add(!self.d1x1 as u16));
                if !self.d1x1 {
                    self.cpu.pc = self.cpu.pc.wrapping_add(2);
                }
            }
            PUSHPCH => self.push(h, (self.cpu.pc >> 8) as u8),
            LOWPC => {
                self.s.seg_cut::<H>(END_IRQ);
                self.push(h, self.cpu.pc as u8);
                let nmi = self.s.ln.nmi;
                self.vec_addr = if nmi { NMI_VECTOR } else { IRQ_VECTOR };
                self.s.ln.nmi = false;
                self.s.ln.calc();
                let (name, writer, ikind) = if nmi {
                    let nmi = lines::NMI as u8;
                    (lines::EV_ENTRY + nmi, smc::W_NMI, nmi)
                } else if self.d1x1 {
                    let cause = self.s.ln.irq_cause as u8;
                    (lines::EV_ENTRY + cause, smc::W_IRQ, cause)
                } else {
                    (lines::EV_BRK_ENTRY, smc::W_BRK, K_BRK)
                };
                if let Some(r) = self.s.rec.as_deref_mut() {
                    (r.entry, r.entry_kind) = (writer, ikind);
                }
                self.s.ln.emit(t + 1, name);
                self.ikind = ikind;
            }
            PUSHSR => {
                let p = self.cpu.p() & !0x30 | if self.d1x1 { 0x20 } else { 0x30 };
                self.push(h, p);
            }
            VECLO => {
                if self.s.cart.as_deref().is_some_and(|c| c.freezing) {
                    self.cart_frozen();
                }
                let v = self.s.rd(h, self.vec_addr);
                if H::WATCH {
                    self.watch_now(self.vec_addr, v, None, false);
                }
                self.target = v as u16;
                self.d1x1 = false;
            }
            VECHI => {
                let addr = self.vec_addr.wrapping_add(1);
                let v = self.s.rd(h, addr);
                if H::WATCH {
                    self.watch_now(addr, v, None, false);
                }
                self.target |= (v as u16) << 8;
                self.s.ln.iflag = true;
                self.cpu.i = 1;
            }
            FN if self.layout == RESET_LAYOUT => self.decode(h),
            FN => {
                self.cpu.pc = self.target;
                if H::WATCH {
                    let via = profile::via(self.ikind);
                    if self.history.enabled() {
                        self.history.via = via;
                    }
                    if let Some(p) = self.s.pf.as_deref_mut() {
                        p.via = via;
                    }
                }
                self.entered();
                self.decode(h);
            }
            HALT => self.jammed = true,
            _ => {
                let operand = self.s.rd(h, self.cpu.pc.wrapping_add(1));
                let value = (self.cpu.a | ANE_MAGIC) & self.cpu.x & operand;
                self.cpu.a = value;
                if let Some(c) = self.s.cp.as_deref_mut() {
                    c.regs[0] = None;
                }
                let p = self.cpu.p() & 0x7D | value & 0x80 | if value == 0 { 0x02 } else { 0 };
                self.cpu.set_p(p);
                self.cpu.pc = self.cpu.pc.wrapping_add(2);
            }
        }
    }

    /// Put `cart` on the expansion port (`None` takes it off), the PLA mapping it now.
    pub fn attach_cart(&mut self, cart: Option<crate::cart::Cart>) {
        self.s.cart = cart.map(Box::new);
        self.s.ln.nmi_cart = false;
        self.s.cart_changed();
    }

    /// Press the cartridge's freeze button now: it holds NMI and takes over at the next
    /// interrupt sequence's three pushes. False when the cartridge has none.
    pub fn cart_freeze(&mut self) -> bool {
        self.cart_freeze_at(self.t)
    }

    fn cart_freeze_at(&mut self, t: i64) -> bool {
        let Some(c) = self.s.cart.as_deref_mut() else {
            return false;
        };
        if !c.press_freeze() {
            return false;
        }
        self.s.ln.cc = self.base + self.idx;
        self.s.ln.cart_nmi(true, t);
        true
    }

    #[cold]
    #[inline(never)]
    fn cart_frozen(&mut self) {
        if let Some(c) = self.s.cart.as_deref_mut() {
            c.frozen();
        }
        self.s.cart_changed();
    }

    /// Apply `input` at the start of cycle `t`, before the chips clock it.
    pub fn input(&mut self, input: Input, t: i64) {
        let s = &mut self.s;
        match input {
            Input::Key { row, col, down } => {
                let keys = &mut s.cia[0].keys[row as usize & 7];
                *keys = *keys & !(1 << (col & 7)) | (down as u8) << (col & 7);
            }
            Input::Joy { port, bits } => s.cia[0].joy[(port == 2) as usize] = bits & 0x1F,
            Input::Freeze => {
                self.cart_freeze_at(t);
            }
            Input::Tape(button) => {
                self.tape_button_at(button, t);
            }
            Input::Seek(pulse) => {
                self.tape_seek_at(pulse, t);
            }
            Input::Restore(down) => {
                s.ln.cc = self.base + self.idx;
                s.ln.set_restore(down, t);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn inputs_due<H: Host>(&mut self, t: i64) {
        self.s.seg_cut::<H>(END_EVENT);
        while let Some(input) = self.s.inputs.pop_due(t) {
            self.input(input, t);
        }
        if self.s.inputs.tape <= t {
            self.s.tape_edge(t);
        }
    }

    /// Run the CPU and the chips up to cycle `limit`.
    pub fn run<H: Host>(&mut self, h: &mut H, limit: i64) {
        let watching = self.s.wp.as_deref().is_some_and(wp::Watchpoints::any)
            || self.history.enabled()
            || self.s.cp.is_some()
            || self.s.pf.is_some();
        match (self.s.seg.is_some(), watching) {
            (false, false) if self.coverage.is_none() => self.cycles::<_, false>(h, limit),
            (false, false) => self.cycles::<_, true>(h, limit),
            (true, false) => self.cycles::<_, true>(&mut Profiled(h), limit),
            (false, true) => self.cycles::<_, true>(&mut Watched(h), limit),
            (true, true) => self.cycles::<_, true>(&mut Profiled(&mut Watched(h)), limit),
        }
    }

    /// A decode of the opcode fetched on cycle `fetch`, and a stop at the oldest hit waiting
    /// unless a drive's stop `fenced` the run first, which leaves it for the next run.
    #[inline(always)]
    fn watch_decode(&mut self, fetch: i64, fenced: bool) {
        if let Some(w) = self.s.wp.as_deref_mut() {
            w.fetch(fetch);
            if fenced {
                return;
            }
            if let Some(hit) = w.hits.pop_front() {
                self.last_stop = Some(wp::Stop::Watch(hit));
                self.stop = true;
            }
        }
    }

    /// A decode, its decode hook and trap run, at a breakpoint: a stop there, or, behind the
    /// hit popped at that decode or a drive's stop (`fenced`), a stop owed to the next run
    /// starting there.
    #[inline(always)]
    fn watch_break(&mut self, fenced: bool) {
        let pc = self.cpu.pc;
        let Some(w) = self.s.wp.as_deref_mut() else {
            return;
        };
        if !w.breaks_at(pc) {
            return;
        }
        if fenced || matches!(self.last_stop, Some(wp::Stop::Watch(_))) {
            w.owed = Some((self.t, pc));
        } else {
            self.last_stop = Some(wp::Stop::Break { pc, cycle: self.t });
        }
        self.stop = true;
    }

    /// An access on the current cycle `t` by the instruction, or the interrupt sequence, in
    /// progress: checked against the watchpoints.
    #[inline(always)]
    fn watch_now(&mut self, addr: u16, v: u8, old: Option<u8>, dummy: bool) {
        let pc = if self.layout == BRK_LAYOUT {
            self.cpu.pc
        } else {
            self.op_pc
        };
        let watched = self.s.wp.as_deref().is_some_and(|w| {
            if old.is_some() {
                w.writes(addr)
            } else {
                w.reads(addr)
            }
        });
        if !watched {
            return;
        }
        let (t, chip) = (self.t, wp::chip(&self.s, addr, old.is_some()));
        let bank = wp::bank(&self.s, chip);
        let mapping = self.s.mapping() | (self.s.bits as u16 & 7);
        if let Some(w) = self.s.wp.as_deref_mut() {
            w.accesses.push(wp::Access {
                cycle: t,
                start: w.start_cycle(),
                pc,
                op: self.layout as u16,
                addr,
                mapping,
                value: v,
                chip,
                write: old.is_some(),
                dummy,
            });
            w.now_banked(pc, addr, v, old, t, dummy, (chip, bank));
        }
    }

    /// Run as [`Core::run`], then on to the first decode at or after `limit`: the CPU parked
    /// at an instruction boundary with `t >= limit`, unless it jams, a hook stops it or the
    /// host fails.
    pub fn run_boundary<H: Host>(&mut self, h: &mut H, limit: i64) {
        self.run(h, limit);
        while !(self.boundary() && self.t >= limit) && !self.jammed && !self.stop && !h.failed() {
            let t = self.t;
            self.run(h, t + 1);
        }
    }

    /// Whether the CPU stands at an instruction boundary, including reset.
    pub fn boundary(&self) -> bool {
        self.idx == 0
    }

    /// Whether the first opcode fetch after reset is still due.
    pub fn reset_pending(&self) -> bool {
        self.layout == RESET_LAYOUT
    }

    /// A boundary whose opcode or interrupt fetch took place on the previous cycle.
    pub(crate) fn fetched(&self) -> bool {
        self.boundary() && !self.reset_pending()
    }

    /// The cycle the next instruction to run starts on: its opcode fetch.
    pub fn start(&self) -> i64 {
        self.t - self.fetched() as i64
    }

    /// The breakpoint whose stop is owed at this decode, delivered by a run after the hits
    /// waiting.
    pub fn pending_break(&self) -> Option<u32> {
        if !self.boundary() || self.layout >= BRK_LAYOUT {
            return None;
        }
        self.s.wp.as_deref()?.owed_at(self.t - 1, self.cpu.pc)
    }

    /// A monitor edit can change the opcode, effective address or branch decision.
    pub fn monitor_edit(&mut self) {
        self.redecode = self.boundary() && self.layout < BRK_LAYOUT;
    }

    /// Whether the host moved `pc` since the CPU stopped at a decode.
    pub fn moved(&self) -> bool {
        self.layout < BRK_LAYOUT && self.idx == 0 && self.cpu.pc != self.op_pc
    }

    fn history_fetch(&self, cycle: u64) -> (u64, [u8; 3], u16) {
        let mapping = self.s.mapping() | (self.s.bits as u16 & 7);
        (cycle, self.instruction_bytes(), mapping)
    }

    fn instruction_bytes(&self) -> [u8; 3] {
        let operand = |offset| {
            let addr = self.cpu.pc.wrapping_add(offset);
            crate::prog::peek(&self.s, addr).unwrap_or_else(|| self.s.io_peek(addr))
        };
        [self.layout as u8, operand(1), operand(2)]
    }

    /// The run loop; with `COVER` it feeds the opcode coverage recorder when armed.
    fn cycles<H: Host, const COVER: bool>(&mut self, h: &mut H, limit: i64) {
        self.stop = false;
        self.last_stop = None;
        let mut t = self.t;
        let start = t;
        if t < limit {
            self.parked = false;
            if self.redecode || self.moved() {
                self.redecode = true;
                self.decode(h);
                self.redecode = false;
            } else if H::WATCH && self.idx == 0 && self.layout < BRK_LAYOUT {
                let (fetch, pc) = (self.t - 1, self.cpu.pc);
                if let Some(stop) = self.s.wp.as_deref_mut().and_then(|w| w.resume(fetch, pc)) {
                    self.last_stop = Some(stop);
                    self.stop = true;
                }
            }
        }
        while t < limit && !self.jammed && !self.stop && !h.failed() {
            if t >= self.s.inputs.next {
                self.inputs_due::<H>(t);
            }
            let t2 = t << 1;
            if self.s.sched.next <= t2 {
                self.s.ln.cc = self.base + self.idx;
                if H::SEG {
                    let view = self.s.ln.cpu_view();
                    self.s.run_sched(t2);
                    if self.s.ln.cpu_view() != view {
                        self.s.seg_cut::<H>(END_EVENT);
                    }
                } else {
                    self.s.run_sched(t2);
                }
                self.s.flush(h);
            }
            let kind = self.layouts[self.layout].ents[self.idx as usize];
            self.s.sched.now = t2 + 1;
            if kind >= R && (!self.s.ln.rdy || self.s.dma) {
                self.s.seg_cut::<H>(END_EVENT);
                let mut go = false;
                if self.s.dma {
                    self.s.ln.cc = self.base + self.idx;
                    go = self.s.reu_step(h, !self.s.ln.rdy);
                    self.s.dma = !go;
                    self.s.flush(h);
                }
                if !go {
                    self.stall(self.base + self.idx);
                    t += 1;
                    continue;
                }
            }
            if H::WATCH && self.idx == 0 && self.layout < BRK_LAYOUT && self.history.enabled() {
                let (clock, bytes, mapping) = self
                    .history
                    .fetched
                    .take()
                    .unwrap_or_else(|| self.history_fetch((t - 1) as u64));
                self.history.push(&self.cpu, clock, clock, bytes, mapping);
            }
            if COVER && self.idx == 0 && self.layout < BRK_LAYOUT {
                if let Some(c) = self.coverage.as_deref_mut() {
                    c.mark(self.cpu.pc, self.layout as u8, t);
                }
            }
            self.idx += 1;
            if H::WATCH {
                if let Some(w) = self.s.wp.as_deref_mut() {
                    w.tick(t);
                }
            }
            self.s.ln.cc = self.base + self.idx;
            if kind == R {
                if self.idx == self.exec_at {
                    self.step(h);
                }
            } else {
                self.t = t;
                self.special(h, kind, t);
            }
            self.s.flush(h);
            t += 1;
        }
        self.t = t;
        if H::SEG {
            if let Some(g) = self.s.seg.as_deref_mut() {
                g.end_run(t - start);
            }
        }
    }

    fn step<H: Host>(&mut self, h: &mut H) {
        if H::WATCH {
            if let Some(w) = self.s.wp.as_deref_mut() {
                w.begin(self.op_pc, self.layout as u8, &self.cpu, self.cross);
            }
        }
        let copying = H::WATCH && self.s.cp.is_some();
        let mapping = if copying { self.s.mapping() } else { 0 };
        if copying {
            if let Some(c) = self.s.cp.as_deref_mut() {
                c.begin(self.layout as u8, self.cpu.a, self.cpu.x);
            }
        }
        h.execute(&mut self.cpu, &mut self.s);
        if copying {
            copies::end(&mut self.s, self.op_pc, self.layout as u8, mapping);
        }
        let s = &mut self.s;
        if self.rmw {
            if let Some(&(addr, _)) = s.pending.front() {
                s.pending.push_front((addr, s.last_read));
            }
        }
        if std::mem::take(&mut s.port_dirty) && self.armed && self.port_set {
            s.flush(h);
            h.port_write(self);
        }
    }
}

pub mod checkpoint;
