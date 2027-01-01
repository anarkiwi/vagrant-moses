//! The C64's I/O chips as one device for jennings' proofs (the `jennings.device.v1` ABI).
//!
//! The device is the machine's own [`Sys`] without the CPU: the VIC-II, both CIAs, colour
//! RAM and the libresidfp SIDs over their shared scheduler, answering accesses as
//! [`Sys::io_get`] and [`Sys::io_put`] answer the machine's. See `docs/devices.md`.

use std::sync::Arc;

use jennings_core::device::{export, Exported, Mem, Model, PartSpec, DUMMY, NEVER};
use retrochipmap::c64;

use crate::lines::{EV_ENTRY, NMI};
use crate::machine::Watch;
use crate::sched::PHI1;
use crate::sid::SidState;
use crate::sys::{run_chips, Host, SidDev, Sys};
use crate::wire::Wire;
use crate::Core;

/// The 6510 port banks (`(port | !ddr) & 7`) in which the I/O page is mapped.
pub const IO_BANKS: u8 = 0xE0;

/// The VIC-II registers whose writes may change when it steals cycles (mirrored every
/// `$40`): control 1, sprite enable, sprite Y expansion and the sprite Y positions.
pub const CONTROLS: [u16; 11] = [
    0x11, 0x15, 0x17, 0x01, 0x03, 0x05, 0x07, 0x09, 0x0B, 0x0D, 0x0F,
];

/// The CIA answering `addr`, if one does.
fn cia_at(addr: u16) -> Option<usize> {
    match addr {
        _ if c64::CIA1_WINDOW.contains(addr) => Some(0),
        _ if c64::CIA2_WINDOW.contains(addr) => Some(1),
        _ => None,
    }
}

/// [`Seen::steady`]'s bit for CIA `cia`'s control register `r` (`$0E` or `$0F`).
fn steady_bit(cia: usize, r: u16) -> u8 {
    1 << (2 * cia + (r & 1) as usize)
}

fn is_control(addr: u16) -> bool {
    c64::VIC_WINDOW.contains(addr) && CONTROLS.contains(&c64::VIC_WINDOW.register(addr))
}

/// BA over four frames from a cycle with no access: the first low cycle, the longest run of
/// low cycles, and whether the VIC's whole state at two frames equals that at three, so that
/// the pattern of the last two frames repeats for ever.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub first_low: Option<i64>,
    pub longest: i64,
    pub periodic: bool,
    pub horizon: i64,
}

/// What a part models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Vic,
    Cia(usize),
    Colour,
    /// I/O addresses nothing answers: every one an input.
    Open,
    /// The SID at this index of the machine's SIDs.
    Sid(usize),
}

/// A part as built: what it models, its ranges and inputs as `[lo, hi)` pairs.
#[derive(Clone, Debug)]
pub struct Spec {
    pub kind: Kind,
    pub ranges: Vec<u32>,
    pub inputs: Vec<u32>,
    pub canon_len: u32,
}

/// What a host access does: a read, a write, or a read-modify-write (read, the old value
/// written back a cycle later, the new one a cycle after that, as the 6510 makes them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Read,
    Write(u8),
    Inc,
    Dec,
    Asl,
    Lsr,
}

/// One host access around a call: `dt` cycles after the call's entry (or return), before it
/// when negative but never before the device's last access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostOp {
    pub dt: i64,
    pub addr: u16,
    pub act: Act,
}

/// The host's code after a call returns, cycle by cycle from the return: `reads[i]` whether
/// cycle `i` is a read (which waits for RDY, as the 6510's do) or a write, and the accesses to
/// the device among them (`dt` the index of an access's first cycle).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostCode {
    pub reads: Vec<bool>,
    pub ops: Vec<HostOp>,
}

impl Act {
    /// The value a read-modify-write of `v` writes last (`v` for a read or a write).
    fn modify(self, v: u8) -> u8 {
        match self {
            Act::Inc => v.wrapping_add(1),
            Act::Dec => v.wrapping_sub(1),
            Act::Asl => v << 1,
            Act::Lsr => v >> 1,
            Act::Read | Act::Write(_) => v,
        }
    }
}

impl HostOp {
    fn writes_control(&self) -> bool {
        self.act != Act::Read && is_control(self.addr)
    }
}

/// A host for [`Sys`] with no CPU: its SIDs are chips, its events are dropped.
struct NoHost;

impl Host for NoHost {
    fn sid_read(&mut self, _dev: usize, _cycle: i64, _reg: u8) -> u8 {
        unreachable!("device SIDs answer from their chips")
    }
    fn sid_write(&mut self, _dev: usize, _cycle: i64, _reg: u8, _value: u8) {
        unreachable!("device SIDs log natively")
    }
    fn event(&mut self, _cycle: i64, _name: u8) {}
    fn trap(&mut self, _core: &mut Core) -> bool {
        false
    }
    fn decode(&mut self, _core: &mut Core) {}
    fn port_write(&mut self, _core: &mut Core) {}
}

/// Pairs `[lo, hi)` of the runs of `addrs` (ascending) for which `keep` holds.
fn runs(addrs: impl Iterator<Item = u32>, keep: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for a in addrs.filter(|&a| keep(a)) {
        if out.last() == Some(&a) {
            *out.last_mut().unwrap() = a + 1;
        } else {
            out.extend([a, a + 1]);
        }
    }
    out
}

/// Whether a read of `addr` gives a value that depends on the cycle it is made on: the
/// VIC's raster and interrupt flags, the CIAs' timers, ICR, control and TOD registers and
/// port B (timer outputs), and every SID register but the paddles, which are inputs
/// (oscillator, envelope and the decaying bus value). Every other register reads back what
/// was written.
pub fn timed(addr: u16) -> bool {
    match addr >> 8 {
        0xD0..=0xD3 => matches!(addr & 0x3F, 0x11..=0x14 | 0x19),
        0xD8..=0xDB => false,
        0xDC | 0xDD => !matches!(addr & 0x0F, 0 | 2 | 3 | 0x0C),
        _ => !matches!(addr & 0x1F, 0x19 | 0x1A),
    }
}

/// What the calls have observed of the chips' timing, each flag sticky but `steady`:
/// `timed` once a [`timed`] register's value has reached the program (or the host's code
/// ran at a time that depends on it); per CIA whether its timed registers were read and
/// whether its ICR mask was ever set (its timers can interrupt); per SID whether its
/// oscillator or envelope (`sids`) or only its bus value (`buses`) was read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    pub timed: bool,
    pub cia: [bool; 2],
    pub armed: [bool; 2],
    pub sids: u8,
    pub buses: u8,
    /// Bit `2 * cia + timer`: the last write to that control register left one-shot mode
    /// off and found it off, so no underflow can since have cleared its start bit.
    pub steady: u8,
}

impl Seen {
    pub const LEN: usize = 8;

    fn put(&self, out: &mut Vec<u8>) {
        let [c0, c1] = self.cia.map(u8::from);
        let [a0, a1] = self.armed.map(u8::from);
        out.extend([self.timed as u8, c0, c1, a0, a1]);
        out.extend([self.sids, self.buses, self.steady]);
    }

    fn take(r: &mut &[u8]) -> Seen {
        let b = crate::wire::take_bytes(r, Self::LEN);
        Seen {
            timed: b[0] != 0,
            cia: [b[1] != 0, b[2] != 0],
            armed: [b[3] != 0, b[4] != 0],
            sids: b[5],
            buses: b[6],
            steady: b[7],
        }
    }

    /// A write of `value` to `addr` over `old`: an ICR write that sets mask bits arms its
    /// CIA; a control register write is steady only from and to continuous mode (`old`
    /// `None`, unknown, is not).
    fn wrote(&mut self, addr: u16, value: u8, old: Option<u8>) {
        let Some(cia) = cia_at(addr) else {
            return;
        };
        match addr & 0x0F {
            0x0D if value & 0x80 != 0 => self.armed[cia] |= value & 0x7F != 0,
            r @ (0x0E | 0x0F) => {
                let bit = steady_bit(cia, r);
                let steady = value & 8 == 0 && old.is_some_and(|o| o & 8 == 0);
                self.steady = self.steady & !bit | if steady { bit } else { 0 };
            }
            _ => {}
        }
    }
}

fn mirrors(base: u32, end: u32, stride: u32, regs: &[(u32, u32)]) -> Vec<u32> {
    (base..end)
        .step_by(stride as usize)
        .flat_map(|m| regs.iter().flat_map(move |&(lo, hi)| [m + lo, m + hi]))
        .collect()
}

/// The parts of a machine whose SIDs are `sids`, in the device's order (`canon_len` unset).
pub fn specs(sids: &[(u32, SidDev)]) -> Vec<Spec> {
    let mut out = vec![
        Spec {
            kind: Kind::Vic,
            ranges: vec![c64::VIC_BASE, c64::VIC_END],
            inputs: mirrors(c64::VIC_BASE, c64::VIC_END, c64::VIC_SIZE, &[(0x13, 0x15)]),
            canon_len: 0,
        },
        Spec {
            kind: Kind::Cia(0),
            ranges: vec![c64::CIA1_BASE, c64::CIA1_END],
            inputs: mirrors(
                c64::CIA1_BASE,
                c64::CIA1_END,
                c64::CIA1_SIZE,
                &[(0, 2), (8, 12)],
            ),
            canon_len: 0,
        },
        Spec {
            kind: Kind::Cia(1),
            ranges: vec![c64::CIA2_BASE, c64::CIA2_END],
            inputs: mirrors(c64::CIA2_BASE, c64::CIA2_END, c64::CIA2_SIZE, &[(8, 12)]),
            canon_len: 0,
        },
        Spec {
            kind: Kind::Colour,
            ranges: vec![c64::COLOUR_RAM_BASE, c64::COLOUR_RAM_END],
            inputs: vec![],
            canon_len: 0,
        },
    ];
    let space = || (c64::SID_BASE..c64::SID_END).chain(c64::CIA2_END..c64::IO_END);
    let owner = |a: u32| {
        let dev = Sys::sid(sids, a as u16)?;
        sids.iter().position(|(_, d)| std::ptr::eq(d, dev))
    };
    let open = runs(space(), |a| owner(a).is_none());
    if !open.is_empty() {
        out.push(Spec {
            kind: Kind::Open,
            ranges: open.clone(),
            inputs: open,
            canon_len: 0,
        });
    }
    for k in 0..sids.len() {
        let ranges = runs(space(), |a| owner(a) == Some(k));
        if ranges.is_empty() {
            continue;
        }
        let inputs = runs(space(), |a| {
            owner(a) == Some(k) && matches!(a & 0x1F, 0x19 | 0x1A)
        });
        out.push(Spec {
            kind: Kind::Sid(k),
            ranges,
            inputs,
            canon_len: 0,
        });
    }
    out
}

/// The host's driver as the CPU runs it between calls: from `ret` (where play's `RTS`
/// returns) with play's entry registers `regs` (`sp` after the `RTS`) to the fetch at `play`.
pub struct Driver {
    pub core: Core,
    pub ret: u16,
    pub play: u16,
    pub regs: (u8, u8, u8, u8, u8),
    /// The driver's instructions whose device reads reach neither memory nor play's
    /// registers (an acknowledging `LDA $DC0D` whose value is pulled over, `DEC $D019`).
    pub quiet: Arc<[u16]>,
    /// The last `(return, entry, registers)` [`C64::drive`] found, the registers `(a, x, y,
    /// p)` at that entry's fetch.
    pub next: Option<(u64, u64, [u8; 4])>,
}

/// The cycles [`C64::drive`] runs the driver for before it gives up on another call.
pub const DRIVE_LIMIT: i64 = 1 << 21;

/// [`Stop::seen`]: the byte is known.
const SEEN: u16 = 0x100;

/// The memory a proof's CPU sees, which the driver runs on instead of the device's own.
pub trait ProofMem {
    fn read(&mut self, addr: u16) -> u8;
    fn write(&mut self, addr: u16, value: u8);
}

/// jennings' view of the proof's memory, as `leave` hands it.
struct View<'a>(&'a Mem);

impl ProofMem for View<'_> {
    fn read(&mut self, addr: u16) -> u8 {
        self.0.read(addr)
    }
    fn write(&mut self, addr: u16, value: u8) {
        self.0.write(addr, value)
    }
}

/// Stops a run at the fetch at `play`, keeping that fetch's cycle and registers `(a, x, y,
/// p)`; RAM is `mem`'s where it is given ([`Host::EXT`]).
struct Stop<'a, const EXT: bool> {
    play: u16,
    hit: Option<(i64, [u8; 4])>,
    /// The instructions whose device reads are not observed ([`Driver::quiet`]).
    quiet: &'a [u16],
    /// The instruction running.
    pc: u16,
    /// Whether the run's effects may depend on its timing other than through `reads`: an
    /// interrupt other than one IRQ taken at a `JMP *`.
    timed: bool,
    /// The [`timed`] registers instructions not in `quiet` read.
    reads: Vec<u16>,
    /// The run's writes as [`Seen::wrote`] takes them.
    wrote: Seen,
    /// The machine's events this run has looked at, and the interrupts among them.
    events: usize,
    interrupts: u32,
    mem: Option<&'a mut dyn ProofMem>,
    /// `mem`'s bytes as this run has read or written them: only the run changes `mem`.
    seen: Vec<u16>,
}

impl<'a, const EXT: bool> Stop<'a, EXT> {
    /// A stop at `play` for a run from `ret`, its RAM `mem`'s when [`Host::EXT`].
    fn new(play: u16, ret: u16, quiet: &'a [u16], mem: Option<&'a mut dyn ProofMem>) -> Self {
        Stop {
            play,
            hit: None,
            quiet,
            pc: ret,
            timed: false,
            reads: Vec::new(),
            wrote: Seen {
                steady: 0xFF,
                ..Seen::default()
            },
            events: 0,
            interrupts: 0,
            mem,
            seen: if EXT { vec![0; 0x10000] } else { Vec::new() },
        }
    }

    /// Run `core` to the stop or `limit`: the stop's hit, whether the run was timed, the
    /// timed registers read and the writes seen.
    #[allow(clippy::type_complexity)]
    fn run(
        mut self,
        core: &mut Core,
        limit: i64,
    ) -> (Option<(i64, [u8; 4])>, bool, Vec<u16>, Seen) {
        core.run(&mut self, limit);
        (self.hit, self.timed, self.reads, self.wrote)
    }
}

impl<const EXT: bool> Host for Stop<'_, EXT> {
    const EXT: bool = EXT;
    fn sid_read(&mut self, _dev: usize, _cycle: i64, _reg: u8) -> u8 {
        unreachable!("device SIDs answer from their chips")
    }
    fn sid_write(&mut self, _dev: usize, _cycle: i64, _reg: u8, _value: u8) {
        unreachable!("device SIDs log natively")
    }
    fn event(&mut self, _cycle: i64, _name: u8) {}
    fn trap(&mut self, core: &mut Core) -> bool {
        let mut entered = false;
        for &(_, name) in &core.s.events[self.events.min(core.s.events.len())..] {
            if name >= EV_ENTRY {
                entered = true;
                self.interrupts += 1;
                self.timed |= name == EV_ENTRY + NMI as u8;
            }
        }
        self.events = core.s.events.len();
        if entered && !self.timed {
            let sp = core.cpu.sp;
            let byte = |h: &mut Self, core: &mut Core, a: u16| core.peek(h, a) as u16;
            let lo = byte(self, core, 0x100 | sp.wrapping_add(2) as u16);
            let at = lo | byte(self, core, 0x100 | sp.wrapping_add(3) as u16) << 8;
            let target =
                byte(self, core, at.wrapping_add(1)) | byte(self, core, at.wrapping_add(2)) << 8;
            let idle = !(c64::IO_BASE..c64::IO_END).contains(&at.into())
                && byte(self, core, at) == 0x4C
                && target == at;
            self.timed = !idle || self.interrupts > 1;
        }
        self.pc = core.cpu.pc;
        if core.cpu.pc == self.play {
            core.stop = true;
            let cpu = &core.cpu;
            self.hit
                .get_or_insert((core.t, [cpu.a, cpu.x, cpu.y, cpu.p()]));
        }
        false
    }
    fn decode(&mut self, _core: &mut Core) {}
    fn port_write(&mut self, _core: &mut Core) {}
    fn io(&mut self, addr: u16, value: u8, write: bool) {
        if write {
            self.wrote.wrote(addr, value, None);
        } else if timed(addr) && !self.quiet.contains(&self.pc) && !self.reads.contains(&addr) {
            self.reads.push(addr);
        }
    }
    fn ext_read(&mut self, addr: u16) -> u8 {
        let seen = &mut self.seen[addr as usize];
        if *seen & SEEN == 0 {
            *seen = SEEN | self.mem.as_mut().map_or(0, |m| m.read(addr)) as u16;
        }
        *seen as u8
    }
    fn ext_write(&mut self, addr: u16, value: u8) {
        self.seen[addr as usize] = SEEN | value as u16;
        if let Some(m) = self.mem.as_mut() {
            m.write(addr, value);
        }
    }
}

/// The C64's I/O chips at a machine cycle `offset` cycles after jennings' cycle 0.
pub struct C64 {
    pub s: Sys,
    pub offset: i64,
    pub specs: Arc<[Spec]>,
    pub entry: Arc<[HostOp]>,
    pub leave: Arc<HostCode>,
    pub driver: Option<Box<Driver>>,
    /// What play, and the host's code outside [`Driver::quiet`], observed of the timing.
    pub seen: Seen,
    /// The proofs' `max_cycles` this device is exact under ([`C64::with_limit`]); `None`
    /// sees the timing from the start.
    pub limit: Option<u64>,
    /// The cycle the call in progress entered on.
    pub entered: u64,
}

impl C64 {
    /// The chips of `core` (a machine after init), its SIDs all libresidfp chips.
    pub fn new(
        core: &Core,
        offset: i64,
        entry: Vec<HostOp>,
        leave: HostCode,
    ) -> Result<C64, &'static str> {
        let s = core.s.fork().ok_or("the SMC recorder is armed")?;
        for (_, dev) in &s.sids {
            match dev {
                // SAFETY: the fork is not shared yet.
                SidDev::Logged(state, _) if unsafe { state.view() }.chip.is_some() => {}
                _ => return Err("every SID must be a NativeSid with its chip"),
            }
        }
        if s.reu.is_some() {
            return Err("a machine with an REU is not a device");
        }
        if s.tape.is_some() {
            return Err("a machine with a tape is not a device");
        }
        let specs0 = specs(&s.sids).into();
        let mut dev = C64 {
            s,
            offset,
            specs: specs0,
            entry: entry.into(),
            leave: Arc::new(leave),
            driver: None,
            seen: Seen {
                timed: true,
                ..Seen::default()
            },
            limit: None,
            entered: 0,
        };
        dev.seen.armed = [0, 1].map(|i| dev.s.cia[i].icr_mask() != 0);
        for cia in 0..2 {
            for r in [0x0E, 0x0F] {
                if dev.s.cia[cia].regs[r as usize] & 8 == 0 {
                    dev.seen.steady |= steady_bit(cia, r);
                }
            }
        }
        dev.tidy();
        let mut probe = dev.fork();
        let t = (probe.s.sched.time(PHI1) - offset).max(0) as u64;
        let mut specs = dev.specs.to_vec();
        for (k, spec) in specs.iter_mut().enumerate() {
            let mut out = Vec::new();
            probe.canon_to(k, t, &mut out);
            spec.canon_len = out.len() as u32;
        }
        dev.specs = specs.into();
        Ok(dev)
    }

    fn fork(&self) -> C64 {
        let mut s = self.s.fork().expect("a device has no recorder");
        s.events.clear();
        C64 {
            s,
            offset: self.offset,
            specs: Arc::clone(&self.specs),
            entry: Arc::clone(&self.entry),
            leave: Arc::clone(&self.leave),
            driver: self.driver.as_ref().map(|d| {
                Box::new(Driver {
                    core: d.core.fork().expect("a device has no recorder"),
                    ret: d.ret,
                    play: d.play,
                    regs: d.regs,
                    quiet: Arc::clone(&d.quiet),
                    next: d.next,
                })
            }),
            seen: self.seen,
            limit: self.limit,
            entered: self.entered,
        }
    }

    /// The device whose CPU runs `core`'s driver between calls ([`Driver`]): its RAM as
    /// `core`'s now, the host's accesses those the driver makes.
    pub fn with_driver(
        mut self,
        core: &Core,
        ret: u16,
        play: u16,
        regs: (u8, u8, u8, u8, u8),
        quiet: &[u16],
    ) -> Result<C64, &'static str> {
        if !self.entry.is_empty() || !self.leave.ops.is_empty() {
            return Err("a driven device has no entry or leave accesses");
        }
        let mut core = core.fork().ok_or("the SMC recorder is armed")?;
        core.bare();
        core.trap_set = true;
        core.watch = Watch::All;
        core.armed = true;
        core.arm_pc = None;
        self.driver = Some(Box::new(Driver {
            core,
            ret,
            play,
            regs,
            quiet: quiet.into(),
            next: None,
        }));
        Ok(self)
    }

    /// The driver run from the return on `t` to its next fetch at play: that fetch's cycle,
    /// or [`NEVER`] where it is not reached in [`DRIVE_LIMIT`] cycles.
    pub fn drive(&mut self, t: u64) -> u64 {
        self.drive_on(t, None)
    }

    /// [`C64::drive`] with the run's RAM and port the proof's `mem` where given: it reads
    /// them there and writes its stores back.
    pub fn drive_on(&mut self, t: u64, mem: Option<&mut dyn ProofMem>) -> u64 {
        let Some(mut d) = self.driver.take() else {
            return NEVER;
        };
        if let (Some((r, e, _)), None) = (d.next, mem.as_ref()) {
            if r == t {
                self.driver = Some(d);
                return e;
            }
        }
        let c = self.cycle(t);
        self.s.events.clear();
        std::mem::swap(&mut self.s, &mut d.core.s);
        let (a, x, y, sp, p) = d.regs;
        d.core.resume(d.ret, c, (a, x, y, sp.wrapping_add(2), p));
        let (play, ret, limit) = (d.play, d.ret, c + DRIVE_LIMIT);
        let Driver { core, quiet, .. } = &mut *d;
        let (hit, timed, reads, seen) = match mem {
            None => Stop::<false>::new(play, ret, quiet, None).run(core, limit),
            Some(m) => {
                let s = &mut core.s;
                (s.port_dir, s.port_data) = (m.read(0), m.read(1));
                s.remap();
                Stop::<true>::new(play, ret, quiet, Some(m)).run(core, limit)
            }
        };
        self.seen.timed |= timed;
        self.seen.armed = [0, 1].map(|i| self.seen.armed[i] | seen.armed[i]);
        self.seen.steady &= seen.steady;
        for addr in reads {
            self.observe(addr);
        }
        let (entry, regs) = hit.map_or((NEVER, [0; 4]), |(e, r)| ((e - self.offset) as u64, r));
        std::mem::swap(&mut self.s, &mut d.core.s);
        self.tidy();
        d.next = Some((t, entry, regs));
        self.driver = Some(d);
        entry
    }

    /// The registers `(a, x, y, p)` play is entered with on `t`: those the driver left at the
    /// entry [`C64::drive`] last found, else (the first call) the device's own.
    pub fn entry_regs_at(&self, t: u64) -> [u8; 4] {
        match self.driver.as_deref() {
            Some(Driver {
                next: Some((_, e, regs)),
                ..
            }) if *e == t => *regs,
            Some(d) => [d.regs.0, d.regs.1, d.regs.2, d.regs.4],
            None => [0; 4],
        }
    }

    fn tidy(&mut self) {
        self.s.ln.buf.clear();
        self.s.events.clear();
        for (_, dev) in &self.s.sids {
            if let SidDev::Logged(state, _) = dev {
                // SAFETY: the device is used from one thread; no reference is held.
                let st = unsafe { state.state() };
                st.clear_writes();
                st.rows.clear();
                st.keep_rows = false;
            }
        }
    }

    fn cycle(&self, t: u64) -> i64 {
        t as i64 + self.offset
    }

    /// Run the chips to the CPU's half of machine cycle `c`.
    fn advance(&mut self, c: i64) {
        let s = &mut self.s;
        s.run_sched(c << 1);
        s.sched.now = s.sched.now.max(c << 1 | 1);
    }

    pub fn read_at(&mut self, addr: u16, t: u64) -> u8 {
        self.advance(self.cycle(t));
        let v = self.s.io_get(&mut NoHost, addr);
        self.s.ln.buf.clear();
        v
    }

    pub fn write_at(&mut self, addr: u16, value: u8, t: u64) {
        let old = cia_at(addr).map(|cia| self.s.cia[cia].regs[(addr & 0x0F) as usize]);
        self.seen.wrote(addr, value, old);
        self.advance(self.cycle(t));
        self.s.io_put(&mut NoHost, addr, value);
        self.s.ln.buf.clear();
        for (_, dev) in &self.s.sids {
            if let SidDev::Logged(state, _) = dev {
                // SAFETY: as in `tidy`.
                unsafe { state.state() }.clear_writes();
            }
        }
    }

    pub fn ready_at(&mut self, t: u64) -> u64 {
        let mut c = self.cycle(t);
        loop {
            self.s.run_sched(c << 1);
            if self.s.ln.rdy {
                self.s.ln.buf.clear();
                return (c - self.offset) as u64;
            }
            c = (c + 1).max((self.s.sched.next + 1) >> 1);
        }
    }

    /// BA from machine cycle `c0` on with no access, over four frames (see [`Profile`]).
    pub fn profile(&self, c0: i64) -> Profile {
        self.walk(c0, false)
    }

    /// [`C64::profile`], or with `first` only up to the first cycle BA is low (`longest` and
    /// `periodic` then unset).
    fn walk(&self, c0: i64, first: bool) -> Profile {
        let s = &self.s;
        let (mut sched, mut vic, mut cia, mut ln) =
            (s.sched.clone(), s.vic.clone(), s.cia.clone(), s.ln.clone());
        let frame = vic.frame_cycles();
        let marks = [c0 + 2 * frame, c0 + 3 * frame];
        let horizon = c0 + 4 * frame;
        let mut snaps: Vec<Vec<u8>> = Vec::new();
        let (mut first_low, mut longest, mut run) = (None, 0, 0);
        let mut c = c0;
        while c < horizon {
            run_chips(&mut sched, &mut vic, &mut cia, &mut ln, c << 1);
            ln.buf.clear();
            if marks.contains(&c) {
                sched.now = sched.now.max(c << 1 | 1);
                vic.sync(&mut sched, &mut ln);
                let mut out = Vec::new();
                vic.canon(&sched, ln.rdy, &mut out);
                snaps.push(out);
            }
            let mut next = (c + 1).max((sched.next + 1) >> 1).min(horizon);
            if let Some(&m) = marks.iter().find(|&&m| m > c) {
                next = next.min(m);
            }
            if ln.rdy {
                run = 0;
            } else {
                if first {
                    return Profile {
                        first_low: Some(c),
                        longest: 0,
                        periodic: false,
                        horizon,
                    };
                }
                first_low.get_or_insert(c);
                run += next - c;
                longest = longest.max(run);
            }
            c = next;
        }
        Profile {
            first_low,
            longest,
            periodic: snaps.len() == 2 && snaps[0] == snaps[1],
            horizon,
        }
    }

    /// The first cycle at or after `t` on which BA may be low with no access in between:
    /// exact up to four frames, then never once the VIC's state repeats a frame later, else
    /// the horizon.
    pub fn busy_at(&mut self, t: u64) -> u64 {
        let p = self.walk(self.cycle(t), true);
        match p.first_low {
            Some(c) => (c - self.offset) as u64,
            None if p.periodic => NEVER,
            None => (p.horizon - self.offset) as u64,
        }
    }

    /// The cycles RDY can hold the CPU over `n` of its own from this state, with no write to
    /// a control address ([`CONTROLS`]): each read waits at most the longest BA-low run once
    /// the VIC's state repeats, else one read cycle per raster line is free (line cycle 10).
    pub fn bound(&self, n: u64) -> u64 {
        let global = n.saturating_mul(self.s.vic.cycles_per_line() as u64 - 1);
        if self
            .entry
            .iter()
            .chain(self.leave.ops.iter())
            .any(HostOp::writes_control)
        {
            return global;
        }
        let p = self.profile(self.s.sched.time(PHI1));
        if p.periodic {
            n.saturating_mul(p.longest as u64)
        } else {
            global
        }
    }

    fn host(&mut self, ops: &[HostOp], t: u64) {
        for op in ops {
            let at = (t as i64 + op.dt).max(0) as u64;
            match op.act {
                Act::Read => {
                    self.read_at(op.addr, at);
                }
                Act::Write(v) => self.write_at(op.addr, v, at),
                act => {
                    let v = self.read_at(op.addr, at);
                    self.write_at(op.addr, v, at + 1);
                    self.write_at(op.addr, act.modify(v), at + 2);
                }
            }
        }
    }

    /// A call starts on `t`: the host's accesses around it ([`C64::entry`]), then the chips
    /// run to `t`.
    pub fn enter_at(&mut self, t: u64) {
        self.entered = t;
        self.host(&Arc::clone(&self.entry), t);
        self.advance(self.cycle(t));
    }

    /// The device exact under proofs whose `max_cycles` is at least `limit`: its timing stays
    /// unseen until a call is long enough that stolen cycles could take it there.
    pub fn with_limit(mut self, limit: u64) -> C64 {
        self.limit = Some(limit);
        self.seen.timed = false;
        self
    }

    /// A call that entered on [`C64::entered`] returned on `t`. Its own cycles are at most
    /// `t - entered`, and each read cycle waits less than a line, so from an equal state
    /// it takes under `(t - entered) * cycles_per_line`: at the limit or over, its timing
    /// is seen.
    pub fn returned(&mut self, t: u64) {
        let line = self.s.vic.cycles_per_line() as u64;
        let long = t.saturating_sub(self.entered).saturating_mul(line);
        if self.limit.is_none_or(|limit| long >= limit) {
            self.seen.timed = true;
        }
    }

    /// A call returned on `t`: the host's code after it ([`C64::leave`]) runs from `t`, each
    /// read cycle waiting for RDY, its device accesses on the cycles they land on.
    pub fn leave_at(&mut self, t: u64) {
        if self.driver.is_some() {
            self.drive(t);
            return;
        }
        let code = Arc::clone(&self.leave);
        let mut at = t;
        let mut writes: Vec<(u16, u8)> = Vec::new();
        for (i, &read) in code.reads.iter().enumerate() {
            if read {
                at = self.ready_at(at);
            }
            if let Some(op) = code.ops.iter().find(|o| o.dt == i as i64) {
                match op.act {
                    Act::Read => {
                        self.read_at(op.addr, at);
                    }
                    Act::Write(v) => self.write_at(op.addr, v, at),
                    act => {
                        let v = self.read_at(op.addr, at);
                        writes = vec![(op.addr, act.modify(v)), (op.addr, v)];
                    }
                }
            } else if !read {
                if let Some((addr, v)) = writes.pop() {
                    self.write_at(addr, v, at);
                }
            }
            at += 1;
        }
    }

    /// Whether a read of `addr` now gives a value that depends on its cycle: [`timed`],
    /// less a CIA's control register that is [`Seen::steady`] and its port B with no timer
    /// output on it.
    pub fn reads_time(&self, addr: u16) -> bool {
        if !timed(addr) {
            return false;
        }
        let Some(cia) = cia_at(addr) else {
            return true;
        };
        let regs = &self.s.cia[cia].regs;
        match addr & 0x0F {
            0x01 => (regs[0x0E] | regs[0x0F]) & 0x02 != 0,
            r @ (0x0E | 0x0F) => self.seen.steady & steady_bit(cia, r) == 0,
            _ => true,
        }
    }

    /// A [`timed`] register's value reached the program: the chip answering `addr` is seen.
    pub fn observe(&mut self, addr: u16) {
        self.seen.timed = true;
        if let Some(cia) = cia_at(addr) {
            self.seen.cia[cia] = true;
            return;
        }
        match addr >> 8 {
            0xD0..=0xD3 | 0xD8..=0xDB => {}
            _ => {
                let k = self.specs.iter().find_map(|p| match p.kind {
                    Kind::Sid(k)
                        if p.ranges
                            .chunks(2)
                            .any(|r| (r[0]..r[1]).contains(&(addr as u32))) =>
                    {
                        Some(k)
                    }
                    _ => None,
                });
                if let Some(k) = k {
                    if matches!(addr & 0x1F, 0x1B | 0x1C) {
                        self.seen.sids |= 1 << k;
                    } else {
                        self.seen.buses |= 1 << k;
                    }
                }
            }
        }
    }

    /// Part `part`'s canonical state at `t` (the chips run there first). A part whose
    /// timing is unseen ([`Seen`]) gives only what its untimed reads and its schedule's
    /// shape depend on, zero-padded to its length; the VIC's bytes lead with [`Seen`].
    pub fn canon_to(&mut self, part: usize, t: u64, out: &mut Vec<u8>) {
        self.advance(self.cycle(t));
        let s = &mut self.s;
        let at = out.len();
        let seen = self.seen;
        let pad = |out: &mut Vec<u8>, n: usize| {
            assert!(out.len() <= n, "an untimed canon longer than the part's");
            out.resize(n, 0);
        };
        match self.specs[part].kind {
            Kind::Vic => {
                seen.put(out);
                s.vic.sync(&mut s.sched, &mut s.ln);
                s.vic.canon(&s.sched, s.ln.rdy, out);
                if !seen.timed {
                    let n = out.len();
                    out.truncate(at + Seen::LEN);
                    s.vic.canon_untimed(out);
                    pad(out, n);
                }
            }
            Kind::Cia(i) => {
                s.cia[i].settle(&mut s.sched, &mut s.ln);
                s.cia[i].canon(&s.sched, i == 1, out);
                if !(seen.timed && (seen.cia[i] || seen.armed[i])) {
                    let n = out.len();
                    out.truncate(at);
                    s.cia[i].canon_untimed(i == 1, out);
                    pad(out, n);
                }
            }
            Kind::Colour => {
                out.extend(s.colour.chunks(2).map(|p| p[0] & 0x0F | p[1] << 4));
            }
            Kind::Open => {}
            Kind::Sid(k) => {
                if let SidDev::Logged(state, _) = &s.sids[k].1 {
                    // SAFETY: as in `tidy`.
                    let st = unsafe { state.state() };
                    out.extend(st.canon(s.sched.time(PHI1)));
                    let bit = 1 << k;
                    if !(seen.timed && seen.sids & bit != 0) {
                        let n = out.len();
                        out.truncate(at);
                        if seen.timed && seen.buses & bit != 0 {
                            out.extend(st.canon_bus(s.sched.time(PHI1)));
                        } else {
                            out.push(st.is_8580() as u8);
                        }
                        pad(out, n);
                    }
                }
            }
        }
        s.ln.buf.clear();
    }

    fn sid_states(&mut self) -> Vec<&mut SidState> {
        self.s
            .sids
            .iter()
            .filter_map(|(_, dev)| match dev {
                // SAFETY: as in `tidy`; each state is a distinct allocation.
                SidDev::Logged(state, _) => Some(unsafe { state.state() }),
                SidDev::Host(_) => None,
            })
            .collect()
    }

    pub fn save_len(&mut self) -> usize {
        let fixed = crate::sched::Sched::SAVE_LEN
            + crate::vic::Vic::SAVE_LEN
            + 2 * crate::cia::Cia::SAVE_LEN
            + crate::lines::Lines::SAVE_LEN
            + 0x400
            + 4
            + Seen::LEN
            + 8;
        fixed
            + self
                .sid_states()
                .iter()
                .map(|s| s.save_len())
                .sum::<usize>()
    }

    pub fn save_to(&mut self, out: &mut Vec<u8>) {
        let s = &self.s;
        s.sched.save(out);
        s.vic.save(out);
        s.cia[0].save(out);
        s.cia[1].save(out);
        s.ln.save(out);
        out.extend_from_slice(&s.colour[..]);
        s.seed.put(out);
        self.seen.put(out);
        self.entered.put(out);
        let now = s.sched.time(PHI1);
        for st in self.sid_states() {
            st.save(now, out);
        }
    }

    pub fn load_from(&mut self, mut r: &[u8]) {
        let s = &mut self.s;
        s.sched.load(&mut r);
        s.vic.load(&mut r);
        s.cia[0].load(&mut r);
        s.cia[1].load(&mut r);
        s.ln.load(&mut r);
        s.colour
            .copy_from_slice(crate::wire::take_bytes(&mut r, 0x400));
        s.seed = u32::take(&mut r);
        self.seen = Seen::take(&mut r);
        self.entered = u64::take(&mut r);
        for st in self.sid_states() {
            st.load(&mut r);
        }
    }
}

impl Clone for C64 {
    fn clone(&self) -> Self {
        self.fork()
    }
}

// SAFETY: an instance is used by one thread at a time; its SIDs' shared states are its own
// (forked), and a template is only forked, which reads it.
unsafe impl Send for C64 {}

impl Model for C64 {
    fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8 {
        if flags & DUMMY == 0 && self.reads_time(addr) {
            self.observe(addr);
        }
        self.read_at(addr, t)
    }
    fn write(&mut self, addr: u16, v: u8, t: u64, _flags: u32) {
        self.write_at(addr, v, t)
    }
    fn ready(&mut self, t: u64) -> u64 {
        self.ready_at(t)
    }
    fn busy(&mut self, t: u64) -> u64 {
        self.busy_at(t)
    }
    fn steal_bound(&self, n: u64) -> u64 {
        self.bound(n)
    }
    fn enter(&mut self, t: u64) {
        self.enter_at(t)
    }
    fn leave(&mut self, t: u64, _mem: &Mem) {
        self.returned(t);
        self.leave_at(t)
    }
    fn canon(&mut self, part: u32, t: u64, out: &mut [u8]) {
        let mut buf = Vec::with_capacity(out.len());
        self.canon_to(part as usize, t, &mut buf);
        out.copy_from_slice(&buf);
    }
    fn save(&self, out: &mut [u8]) {
        let mut buf = Vec::with_capacity(out.len());
        self.fork().save_to(&mut buf);
        out.copy_from_slice(&buf);
    }
    fn load(&mut self, state: &[u8]) {
        self.load_from(state)
    }
}

/// A [`C64`] with a [`Driver`]: its `next_entry` schedules the calls.
#[derive(Clone)]
pub struct Driven(pub C64);

impl Model for Driven {
    const SCHEDULES: bool = true;
    const WRITES_MEMORY: bool = true;
    fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8 {
        self.0.read(addr, t, flags)
    }
    fn write(&mut self, addr: u16, v: u8, t: u64, flags: u32) {
        self.0.write(addr, v, t, flags)
    }
    fn ready(&mut self, t: u64) -> u64 {
        self.0.ready(t)
    }
    fn busy(&mut self, t: u64) -> u64 {
        self.0.busy(t)
    }
    fn steal_bound(&self, n: u64) -> u64 {
        self.0.steal_bound(n)
    }
    fn enter(&mut self, t: u64) {
        self.0.enter(t)
    }
    fn leave(&mut self, t: u64, mem: &Mem) {
        self.0.returned(t);
        self.0.drive_on(t, Some(&mut View(mem)));
    }
    fn next_entry(&mut self, t: u64) -> u64 {
        self.0.drive(t)
    }
    const REGS: bool = true;
    fn entry_regs(&mut self, t: u64) -> [u8; 4] {
        self.0.entry_regs_at(t)
    }
    fn canon(&mut self, part: u32, t: u64, out: &mut [u8]) {
        self.0.canon(part, t, out)
    }
    fn save(&self, out: &mut [u8]) {
        self.0.save(out)
    }
    fn load(&mut self, state: &[u8]) {
        self.0.load(state)
    }
}

fn pairs(v: &[u32]) -> Vec<(u32, u32)> {
    v.chunks(2).map(|c| (c[0], c[1])).collect()
}

/// `c64` as a template `jennings.device.v1` device, its parts as [`C64::specs`] gives them.
pub fn device(mut c64: C64) -> Box<Exported> {
    let save_len = c64.save_len() as u32;
    let driven = c64.driver.is_some();
    let controls: Vec<(u32, u32)> = (c64::VIC_BASE..c64::VIC_END)
        .filter(|&a| is_control(a as u16))
        .map(|a| (a, a + 1))
        .collect();
    let parts: Vec<PartSpec> = c64
        .specs
        .iter()
        .map(|p| PartSpec {
            ranges: pairs(&p.ranges),
            inputs: pairs(&p.inputs),
            controls: if p.kind == Kind::Vic {
                controls.clone()
            } else {
                vec![]
            },
            canon_len: p.canon_len,
            deps: 0,
            steals: p.kind == Kind::Vic,
            schedules: driven && matches!(p.kind, Kind::Vic | Kind::Cia(_)),
            banks: IO_BANKS,
        })
        .collect();
    if driven {
        export(Driven(c64), &parts, save_len)
    } else {
        export(c64, &parts, save_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_coalesce() {
        assert_eq!(runs(0..10, |a| a % 5 < 2), vec![0, 2, 5, 7]);
        assert_eq!(mirrors(0, 0x20, 0x10, &[(1, 2)]), vec![1, 2, 0x11, 0x12]);
    }

    #[test]
    fn sid_parts_follow_the_machine_map() {
        let sids = vec![
            (0xD400, SidDev::Host(0)),
            (0xD420, SidDev::Host(1)),
            (0xDE00, SidDev::Host(2)),
        ];
        let specs = specs(&sids);
        let kinds: Vec<Kind> = specs.iter().map(|s| s.kind).collect();
        assert_eq!(
            kinds,
            [
                Kind::Vic,
                Kind::Cia(0),
                Kind::Cia(1),
                Kind::Colour,
                Kind::Open,
                Kind::Sid(0),
                Kind::Sid(1),
                Kind::Sid(2)
            ]
        );
        assert_eq!(specs[5].ranges, vec![0xD400, 0xD420, 0xD440, 0xD800]);
        assert_eq!(specs[6].ranges, vec![0xD420, 0xD440]);
        assert_eq!(specs[6].inputs, vec![0xD439, 0xD43B]);
        assert_eq!(specs[4].ranges, vec![0xDE20, 0xE000]);
        assert_eq!(specs[7].ranges, vec![0xDE00, 0xDE20]);
    }
}
