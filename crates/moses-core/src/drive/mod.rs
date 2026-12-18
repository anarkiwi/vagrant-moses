//! Commodore 1541 and 1571 disk drives: a jennings 6502 on the drive's memory map with its
//! DOS ROM, VIA1 on the serial bus, VIA2 on the disk mechanism, and on the 1571 the 6526
//! and WD1770, as one jennings device on the system's shared wires. docs/drives.md.
//!
//! VIA1 port B drives DATA and CLK through the ATN acknowledge gate and reads the bus; CA1
//! sees ATN inverted. BYTE READY pulses VIA2 CA1 and, while CA2 (SOE) is high, the CPU's SO
//! pin. IRQ is the OR of the VIAs' (and the 6526's). The device does its work only when
//! asked: at each access, and in `lines` once a VIA, the mechanism or the 6526 is due.

pub mod cia6526;
pub mod mech;
pub mod standalone;
pub mod via;
pub mod wd1770;

use std::collections::BTreeMap;

use jennings_core::device::{export, Exported, Model, PartSpec, DUMMY};
use jennings_core::{
    Core, Cpu, DevBus, FlatMemory, Machine, NoHooks, Wire as Line, Wires, CPU_STATE, LINES_STATE,
    LINE_IRQ, LINE_SO,
};

use crate::bus::Peer;
use crate::iec::{ATN, CLK, DATA, SRQ};
use crate::wire::{take_bytes, Wire};

use cia6526::Cia;
use mech::{Byte, Mech, Surface};
use via::{Via, NEVER};
use wd1770::{Wd, FORCE, INDEX_FRACTION};

/// The drive CPU's clock.
pub const HZ: u64 = 1_000_000;
/// Where `call` returns to: an `RTS` there halts the CPU.
pub const RETURN_TRAP: u16 = 0xFFF0;
/// The lines a drive drives on the wires, as `iec` numbers them.
pub const IEC_LINES: u32 = 5;
/// Bytes of one instruction trace record: cycle, PC, A, X, Y, SP, P.
pub const INST_BYTES: usize = 15;
/// Bytes of one access trace record: cycle, address, value, write, dummy.
pub const ACCESS_BYTES: usize = 13;
/// Bytes of one line trace record: cycle and the lines held low.
pub const LINE_BYTES: usize = 9;
const STATE_MAGIC: &[u8; 4] = b"VMD1";
const PB_DATA_OUT: u8 = 0x02;
const PB_CLK_OUT: u8 = 0x08;
const PB_ATNA: u8 = 0x10;
const PA_FSDIR: u8 = 0x02;
const PA_SIDE: u8 = 0x04;
const PA_TRK0: u8 = 0x01;
const SENSOR_EDGE: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveModel {
    D1541,
    D1571,
}

impl DriveModel {
    fn rom_size(self) -> usize {
        match self {
            DriveModel::D1541 => 0x4000,
            DriveModel::D1571 => 0x8000,
        }
    }
}

/// One halftrack's cells, 0 or 1 each, the index at cell 0; `weak` is empty or 1 where a
/// cell reads random.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Track {
    pub cells: Vec<u8>,
    pub weak: Vec<u8>,
}

/// A disk: its tracks by `(side, halftrack)` (track `n` is halftrack `2n`), the spindle
/// speed, the seed of the noise unwritten halftracks read and of weak cells, and the tab.
#[derive(Clone, Debug, PartialEq)]
pub struct Disk {
    pub tracks: Vec<((u8, u8), Track)>,
    pub rpm: f64,
    pub seed: u64,
    pub write_protect: bool,
}

impl Default for Disk {
    fn default() -> Self {
        Disk {
            tracks: Vec::new(),
            rpm: 300.0,
            seed: 0,
            write_protect: false,
        }
    }
}

/// The trace a drive records while tracing, as packed little-endian records.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    /// Each instruction as it starts ([`INST_BYTES`]).
    pub inst: Vec<u8>,
    /// Each device access ([`ACCESS_BYTES`]).
    pub access: Vec<u8>,
    /// Each change of the lines this drive drives, with the bus as it then is ([`LINE_BYTES`]).
    pub lines: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Ram(u16),
    Via1(u8),
    Via2(u8),
    Wd(u8),
    Cia(u8),
    Open,
    Unmapped,
}

/// The device's state: every chip, the mechanism and the drive's view of the wires.
struct State {
    model: DriveModel,
    unit: u8,
    mem: *const FlatMemory,
    via1: Via,
    via2: Via,
    mech: Mech,
    cia: Cia,
    wd: Wd,
    wire: Option<Line>,
    atn: bool,
    srq: bool,
    seen: u64,
    now: u64,
    driven: u32,
    irq: bool,
    next: u64,
    so_a: u64,
    so_b: u64,
    cia_out: u64,
    trace: Option<Box<Trace>>,
}

/// A byte boundary: VIA2 CA1 pulses and, with SOE high, SO falls.
fn byte_ready(via2: &mut Via, so: &mut (u64, u64), b: Byte) {
    via2.pulse_ca1(b.value);
    if via2.ca2_out() {
        if so.0 == NEVER {
            so.0 = b.so;
        } else {
            so.1 = b.so;
        }
    }
}

macro_rules! with_bytes {
    ($s:expr, |$m:ident, $on:ident| $body:expr) => {{
        let mut so = ($s.so_a, $s.so_b);
        let (via2, $m) = (&mut $s.via2, &mut $s.mech);
        #[allow(unused_mut)]
        let mut $on = |b: Byte| byte_ready(via2, &mut so, b);
        $body;
        ($s.so_a, $s.so_b) = so;
    }};
}

impl State {
    fn new(model: DriveModel, unit: u8, mem: *const FlatMemory, disk: Disk) -> Self {
        let tracks: BTreeMap<(u8, u8), Surface> = disk
            .tracks
            .into_iter()
            .map(|(k, t)| {
                let weak = if t.weak.iter().any(|&w| w != 0) {
                    t.weak.iter().map(|&w| (w != 0) as u8).collect()
                } else {
                    Vec::new()
                };
                let cells = t.cells.iter().map(|&c| (c != 0) as u8).collect();
                (
                    k,
                    Surface {
                        cells,
                        weak,
                        real: true,
                    },
                )
            })
            .collect();
        let mut s = State {
            model,
            unit,
            mem,
            via1: Via::new(0),
            via2: Via::new(0),
            mech: Mech::new(tracks, disk.rpm, disk.seed, disk.write_protect),
            cia: Cia::default(),
            wd: Wd::default(),
            wire: None,
            atn: false,
            srq: true,
            seen: 0,
            now: 0,
            driven: 0,
            irq: false,
            next: 0,
            so_a: NEVER,
            so_b: NEVER,
            cia_out: NEVER,
            trace: None,
        };
        s.via1.init_ca1(false);
        s.outputs(0);
        s
    }

    fn mem(&self) -> &FlatMemory {
        // SAFETY: the drive owning this state owns the memory and outlives it.
        unsafe { &*self.mem }
    }

    fn is_1571(&self) -> bool {
        self.model == DriveModel::D1571
    }

    fn decode(&self, a: u16) -> Region {
        match self.model {
            DriveModel::D1541 => match a & 0x1C00 {
                _ if a & 0x1800 == 0 => Region::Ram(a & 0x7FF),
                0x1800 => Region::Via1(a as u8 & 15),
                0x1C00 => Region::Via2(a as u8 & 15),
                _ => Region::Unmapped,
            },
            DriveModel::D1571 => match a {
                0..=0x07FF => Region::Ram(a),
                0x1800..=0x1BFF => Region::Via1(a as u8 & 15),
                0x1C00..=0x1FFF => Region::Via2(a as u8 & 15),
                0x2000..=0x3FFF => Region::Wd(a as u8 & 3),
                0x4000..=0x400F => Region::Cia(a as u8 & 15),
                0x6000..=0x7FFF => Region::Open,
                _ => Region::Unmapped,
            },
        }
    }

    fn fsdir(&self) -> bool {
        self.is_1571() && self.via1.pa_out() & PA_FSDIR != 0
    }

    fn level(&self, line: u32, t: u64) -> bool {
        match self.wire {
            Some(w) => w.level(line, t),
            None => self.driven >> line & 1 == 0,
        }
    }

    fn bus_low(&self, t: u64) -> u8 {
        (0..IEC_LINES).fold(0, |m, l| m | (!self.level(l, t) as u8) << l)
    }

    /// The first cycle in `(lo, hi]` from which `line` stays as it is on `hi`.
    fn edge_at(&self, line: u32, mut lo: u64, mut hi: u64) -> u64 {
        let now = self.level(line, hi);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.level(line, mid) == now {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }

    /// Follow ATN (and on a 1571, SRQ) up to cycle `t`.
    fn sample(&mut self, t: u64) {
        if t <= self.seen || self.wire.is_none() {
            return;
        }
        let atn = !self.level(ATN, t);
        if atn != self.atn {
            let e = self.edge_at(ATN, self.seen, t);
            self.atn = atn;
            self.via1.settle(e);
            let pins = self.via1_pa_pins();
            self.via1.set_ca1(atn, pins);
            self.drive_iec(e);
            self.refresh();
        }
        if self.is_1571() {
            let srq = self.level(SRQ, t);
            if srq != self.srq {
                let e = self.edge_at(SRQ, self.seen, t);
                self.srq = srq;
                if srq && !self.fsdir() {
                    self.cia.settle(e);
                    let sp = self.level(DATA, e);
                    self.cia.edge(sp);
                    self.refresh();
                }
            }
        }
        self.seen = t;
    }

    /// The lines VIA1, the ATN acknowledge gate and the 6526 hold low on cycle `t`, driven.
    fn drive_iec(&mut self, t: u64) {
        let pb = self.via1.pb_out();
        let mut low = 0u32;
        if pb & PB_DATA_OUT != 0 || self.atn != (pb & PB_ATNA != 0) {
            low |= 1 << DATA;
        }
        if pb & PB_CLK_OUT != 0 {
            low |= 1 << CLK;
        }
        if self.fsdir() && self.cia.sending() {
            let (cnt, sp) = self.cia.levels(t);
            low |= (!cnt as u32) << SRQ | (!sp as u32) << DATA;
        }
        let changed = low ^ self.driven;
        if changed == 0 {
            return;
        }
        self.driven = low;
        if let Some(w) = self.wire {
            for line in (0..IEC_LINES).filter(|l| changed >> l & 1 != 0) {
                w.drive(line, low >> line & 1 != 0, t);
            }
        }
        let mask = if self.trace.is_some() {
            self.bus_low(t)
        } else {
            0
        };
        if let Some(tr) = self.trace.as_mut() {
            tr.lines.extend(t.to_le_bytes());
            tr.lines.push(mask);
        }
    }

    fn via1_pa_pins(&self) -> u8 {
        if self.is_1571() && self.mech.halftrack <= SENSOR_EDGE {
            !PA_TRK0
        } else {
            0xFF
        }
    }

    fn via1_pb_pins(&self, t: u64) -> u8 {
        let mut v = 0x1A | (self.unit.wrapping_sub(8) & 3) << 5;
        if !self.level(DATA, t) {
            v |= 0x01;
        }
        if !self.level(CLK, t) {
            v |= 0x04;
        }
        if self.atn {
            v |= 0x80;
        }
        v
    }

    fn mech_update(&mut self, t: u64) {
        with_bytes!(self, |m, on| m.update(t, on));
    }

    /// The mechanism, the head side and the bus follow the chips' outputs on cycle `t`.
    fn outputs(&mut self, t: u64) {
        let pins = self.via2.pb_out();
        let writing = !self.via2.cb2_out();
        let side = if self.is_1571() {
            self.via1.pa_out() >> 2 & (PA_SIDE >> 2)
        } else {
            0
        };
        with_bytes!(self, |m, on| {
            m.set_pins(t, pins, &mut on);
            m.set_writing(t, writing, &mut on);
            m.set_side(t, side, &mut on);
        });
        self.mech.wbyte = if self.via2.ddra == 0xFF {
            self.via2.ora
        } else {
            0xFF
        };
        self.drive_iec(t);
        self.cia_out = self.cia.next_change(t);
        self.refresh();
    }

    fn refresh(&mut self) {
        self.irq = self.via1.irq() || self.via2.irq() || (self.is_1571() && self.cia.irq());
        let mut next = self.via1.next_event().min(self.via2.next_event());
        if self.mech.motor() {
            next = next.min(self.mech.due);
        }
        if self.is_1571() {
            next = next.min(self.cia.next_event()).min(self.cia_out);
        }
        self.next = next;
    }

    /// The 6526's CNT and SP onto the wires at each change up to cycle `t`.
    fn cia_outputs(&mut self, t: u64) {
        while self.cia_out <= t {
            let e = self.cia_out;
            self.drive_iec(e);
            self.cia_out = self.cia.next_change(e);
        }
    }

    fn advance(&mut self, t: u64) {
        self.via1.settle(t);
        self.via2.settle(t);
        if self.mech.motor() && t >= self.mech.due {
            self.mech_update(t);
        }
        if self.is_1571() {
            self.cia_outputs(t);
            self.cia.settle(t);
        }
        self.refresh();
    }

    fn lines(&mut self, t: u64) -> u32 {
        self.sample(t);
        self.now = self.now.max(t);
        if t >= self.next {
            self.advance(t);
        }
        let mut out = if self.irq { LINE_IRQ } else { 0 };
        if self.so_a <= t {
            out |= LINE_SO;
            self.so_a = if self.so_b <= t { NEVER } else { self.so_b };
            self.so_b = NEVER;
        }
        out
    }

    /// Run the device's own changes up to cycle `t` where no access has gone past it.
    fn flush(&mut self, t: u64) {
        if t > self.now {
            self.sample(t);
            if self.is_1571() {
                self.cia_outputs(t);
            }
        }
    }

    fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8 {
        self.now = self.now.max(t);
        let v = match self.decode(addr) {
            Region::Ram(a) => self.mem().ram(a),
            Region::Via1(r) => {
                self.sample(t);
                let pins = match r {
                    0 => self.via1_pb_pins(t),
                    _ => self.via1_pa_pins(),
                };
                self.via1.read(r, t, pins)
            }
            Region::Via2(r) => {
                self.mech_update(t);
                let pins = match r {
                    0 => self.mech.pb_pins(),
                    _ => self.mech.latch,
                };
                self.via2.read(r, t, pins)
            }
            Region::Wd(r) => self.wd.read(r, self.mech.index(t, INDEX_FRACTION)),
            Region::Cia(r) => {
                self.cia_outputs(t);
                self.cia.read(r, t)
            }
            Region::Open => (addr >> 8) as u8,
            Region::Unmapped => 0,
        };
        self.refresh();
        self.record(addr, v, t, flags, false);
        v
    }

    fn write(&mut self, addr: u16, v: u8, t: u64, flags: u32) {
        self.now = self.now.max(t);
        match self.decode(addr) {
            Region::Ram(a) => self.mem().set_ram(a, v),
            Region::Via1(r) => {
                self.sample(t);
                self.via1.write(r, v, t);
                self.outputs(t);
            }
            Region::Via2(r) => {
                self.mech_update(t);
                self.via2.write(r, v, t);
                self.outputs(t);
            }
            Region::Wd(r) => self.wd.write(r, v),
            Region::Cia(r) => {
                self.cia_outputs(t);
                self.cia.write(r, v, t);
                self.outputs(t);
            }
            Region::Open | Region::Unmapped => {}
        }
        self.refresh();
        self.record(addr, v, t, flags, true);
    }

    fn record(&mut self, addr: u16, v: u8, t: u64, flags: u32, write: bool) {
        if let Some(tr) = self.trace.as_mut() {
            tr.access.extend(t.to_le_bytes());
            tr.access.extend(addr.to_le_bytes());
            tr.access
                .extend([v, write as u8, (flags & DUMMY != 0) as u8]);
        }
    }

    fn peek(&self, addr: u16, t: u64) -> u8 {
        match self.decode(addr) {
            Region::Ram(a) => self.mem().ram(a),
            Region::Via1(r) => {
                let pins = match r {
                    0 => self.via1_pb_pins(t),
                    _ => self.via1_pa_pins(),
                };
                self.via1.peek(r, t, pins)
            }
            Region::Via2(r) => {
                let pins = match r {
                    0 => self.mech.pb_pins(),
                    _ => self.mech.latch,
                };
                self.via2.peek(r, t, pins)
            }
            Region::Wd(r) => self.wd.read(r, self.mech.index(t, INDEX_FRACTION)),
            Region::Cia(r) => self.cia.peek(r, t),
            Region::Open => (addr >> 8) as u8,
            Region::Unmapped => 0,
        }
    }

    fn reset(&mut self, t: u64) {
        self.via1.reset(t);
        self.via2.reset(t);
        if self.is_1571() {
            self.cia.reset(t);
        }
        self.wd.write(0, FORCE);
        (self.so_a, self.so_b) = (NEVER, NEVER);
        self.outputs(t);
    }

    /// The wires are attached on cycle `t`: take the bus as it is and drive what this drive
    /// holds.
    fn attach(&mut self, t: u64) {
        self.seen = t;
        self.now = self.now.max(t);
        self.atn = !self.level(ATN, t);
        self.via1.init_ca1(self.atn);
        self.srq = self.level(SRQ, t);
        self.driven = 0;
        self.drive_iec(t);
    }

    const SAVE_LEN: usize =
        2 * Via::SAVE_LEN + Mech::SAVE_LEN + Cia::SAVE_LEN + Wd::SAVE_LEN + 3 + 8 * 6 + 4;

    fn save(&self, out: &mut Vec<u8>) {
        self.via1.save(out);
        self.via2.save(out);
        self.mech.save(out);
        self.cia.save(out);
        self.wd.save(out);
        [self.atn, self.srq, self.irq].put(out);
        [
            self.seen,
            self.now,
            self.next,
            self.so_a,
            self.so_b,
            self.cia_out,
        ]
        .put(out);
        self.driven.put(out);
    }

    fn load(&mut self, r: &mut &[u8]) {
        self.via1.load(r);
        self.via2.load(r);
        self.mech.load(r);
        self.cia.load(r);
        self.wd.load(r);
        [self.atn, self.srq, self.irq] = Wire::take(r);
        [
            self.seen,
            self.now,
            self.next,
            self.so_a,
            self.so_b,
            self.cia_out,
        ] = Wire::take(r);
        self.driven = u32::take(r);
    }
}

/// The exported device: a handle on its drive's [`State`].
#[derive(Clone)]
struct DriveDev(*mut State);

// SAFETY: the state is reached only from the thread running its drive.
unsafe impl Send for DriveDev {}

impl DriveDev {
    #[allow(clippy::mut_from_ref)]
    fn st(&self) -> &mut State {
        // SAFETY: the drive owns the state for as long as its machine holds this device, and
        // the CPU calls the device one access at a time.
        unsafe { &mut *self.0 }
    }
}

impl Model for DriveDev {
    const LINES: u32 = LINE_IRQ | LINE_SO;
    const WIRES: bool = true;

    fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8 {
        self.st().read(addr, t, flags)
    }

    fn write(&mut self, addr: u16, v: u8, t: u64, flags: u32) {
        self.st().write(addr, v, t, flags)
    }

    fn lines(&mut self, t: u64) -> u32 {
        self.st().lines(t)
    }

    fn attach(&mut self, wire: Option<Line>) {
        self.st().wire = wire;
    }

    fn canon(&mut self, _part: u32, _t: u64, _out: &mut [u8]) {}

    fn save(&self, out: &mut [u8]) {
        let mut v = Vec::with_capacity(State::SAVE_LEN);
        self.st().save(&mut v);
        out.copy_from_slice(&v);
    }

    fn load(&mut self, state: &[u8]) {
        self.st().load(&mut &state[..]);
    }
}

/// A 1541 or 1571: its CPU, memory and device, run as a core of a jennings system.
pub struct Drive {
    model: DriveModel,
    unit: u8,
    cpu: Cpu,
    machine: Machine,
    _template: Box<Exported>,
    mem: *mut FlatMemory,
    st: *mut State,
    ram: Vec<(u16, u32)>,
    halted: bool,
    calling: bool,
}

// SAFETY: the memory and state the raw pointers own move with the drive and are reached
// only through it.
unsafe impl Send for Drive {}

impl Drop for Drive {
    fn drop(&mut self) {
        // SAFETY: made by `Box::into_raw` in `with_expansion` and freed once, here; the
        // device instances holding `st` never dereference it as they drop.
        unsafe {
            drop(Box::from_raw(self.st));
            drop(Box::from_raw(self.mem));
        }
    }
}

/// `[lo, hi)` spans of `0x0800..0x8000` not covered by `holes`.
fn device_ranges(holes: &[(u16, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut lo = 0x0800u32;
    let mut cuts: Vec<(u32, u32)> = holes.iter().map(|&(l, h)| (l as u32, h)).collect();
    cuts.sort();
    for (l, h) in cuts {
        if h <= lo || l >= 0x8000 {
            continue;
        }
        if l > lo {
            out.push((lo, l.min(0x8000)));
        }
        lo = lo.max(h);
    }
    if lo < 0x8000 {
        out.push((lo, 0x8000));
    }
    out
}

impl Drive {
    /// A drive of `model` running `rom` as unit `unit` (8-11, the VIA1 PB5-6 jumpers), with
    /// `disk` inserted or none.
    pub fn new(
        model: DriveModel,
        rom: &[u8],
        unit: u8,
        disk: Option<Disk>,
    ) -> Result<Self, String> {
        Self::with_expansion(model, rom, unit, disk, &[])
    }

    /// As [`Drive::new`], with RAM at each `[lo, hi)` of `expansion` (`hi` 0 for `$10000`);
    /// in ROM space a span covers each ROM page it touches.
    pub fn with_expansion(
        model: DriveModel,
        rom: &[u8],
        unit: u8,
        disk: Option<Disk>,
        expansion: &[(u16, u16)],
    ) -> Result<Self, String> {
        if rom.len() != model.rom_size() {
            return Err(format!(
                "a {model:?} ROM is {} bytes, not {}",
                model.rom_size(),
                rom.len()
            ));
        }
        if !(8..=11).contains(&unit) {
            return Err(format!("unit {unit} is not 8 to 11"));
        }
        let mut ram = vec![(0u16, 0x800u32)];
        for &(lo, hi) in expansion {
            let hi = if hi == 0 { 0x10000 } else { hi as u32 };
            if lo as u32 >= hi || ((lo as u32) < 0x800) {
                return Err(format!(
                    "expansion ${lo:04X}-${hi:04X} is empty or over RAM"
                ));
            }
            if hi > 0x8000 && (lo < 0x8000 || lo & 0xFFF != 0 || hi & 0xFFF != 0) {
                return Err(format!("expansion ${lo:04X}-${hi:04X} splits a ROM page"));
            }
            ram.push((lo, hi));
        }
        let disk = disk.unwrap_or_default();
        if !(disk.rpm.is_finite() && disk.rpm > 0.0) {
            return Err(format!("{} rpm", disk.rpm));
        }
        let mem = Box::into_raw(Box::new(FlatMemory::new()));
        // SAFETY: just made, owned by the drive from here on.
        let m = unsafe { &*mem };
        let size = model.rom_size();
        for page in 8u8..16 {
            let at = (page as u32) << 12;
            if ram.iter().any(|&(l, h)| (l as u32) <= at && at < h) {
                continue;
            }
            let off = (at as usize) & (size - 1);
            m.set_page(page, Some(&rom[off..off + 0x1000]));
        }
        let st = Box::into_raw(Box::new(State::new(model, unit, mem, disk)));
        let template = export(
            DriveDev(st),
            &[PartSpec {
                ranges: device_ranges(&ram[1..]),
                ..PartSpec::default()
            }],
            State::SAVE_LEN as u32,
        );
        // SAFETY: the template outlives the machine (both owned by the drive).
        let machine = unsafe { Machine::new(&[template.device()], &[u64::MAX], 0) };
        let mut machine = match machine {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: as in `drop`, nothing else holds them yet.
                unsafe {
                    drop(Box::from_raw(st));
                    drop(Box::from_raw(mem));
                }
                return Err(e);
            }
        };
        machine.enter(0);
        let mut cpu = Cpu::new();
        cpu.reset(&mut m.bus(&mut NoHooks), None);
        Ok(Drive {
            model,
            unit,
            cpu,
            machine,
            _template: template,
            mem,
            st,
            ram,
            halted: false,
            calling: false,
        })
    }

    fn mem(&self) -> &FlatMemory {
        // SAFETY: owned by the drive.
        unsafe { &*self.mem }
    }

    fn st(&self) -> &State {
        // SAFETY: owned by the drive; nothing runs while the drive is borrowed.
        unsafe { &*self.st }
    }

    fn st_mut(&mut self) -> &mut State {
        // SAFETY: as `st`.
        unsafe { &mut *self.st }
    }

    pub fn model(&self) -> DriveModel {
        self.model
    }

    pub fn unit(&self) -> u8 {
        self.unit
    }

    pub fn cpu(&self) -> &Cpu {
        &self.cpu
    }

    pub fn cpu_mut(&mut self) -> &mut Cpu {
        &mut self.cpu
    }

    /// Leave the wires.
    pub fn disconnect(&mut self) {
        // SAFETY: a null handle detaches.
        unsafe { self.machine.attach(std::ptr::null(), 0) };
    }

    /// Run alone, off any wires, to the first instruction boundary at or past `cycles`.
    pub fn run_to(&mut self, cycles: u64) -> u64 {
        DriveCore { d: self, index: 0 }.run_loop(cycles, None)
    }

    /// RESET: the CPU from the reset vector, the cycle count kept; the VIAs, 6526 and WD1770
    /// reset.
    pub fn reset(&mut self) {
        let t = self.cpu.cycles;
        self.st_mut().reset(t);
        // SAFETY: owned by the drive.
        let mem = unsafe { &*self.mem };
        self.cpu.reset(&mut mem.bus(&mut NoHooks), None);
        self.cpu.cycles = t;
        self.halted = false;
        self.calling = false;
    }

    /// Run uploaded code from `addr` as nybulah does: a return address on a fresh stack that
    /// halts the CPU at [`RETURN_TRAP`].
    pub fn call(&mut self, addr: u16) {
        let ret = RETURN_TRAP - 1;
        self.mem().set_ram(0x1FF, (ret >> 8) as u8);
        self.mem().set_ram(0x1FE, ret as u8);
        self.cpu.sp = 0xFD;
        self.cpu.pc = addr;
        self.halted = false;
        self.calling = true;
    }

    /// Whether a `call` has returned.
    pub fn halted(&self) -> bool {
        self.halted
    }

    pub fn set_halted(&mut self, halted: bool) {
        self.halted = halted;
    }

    /// The byte at `addr` as the CPU would read it, changing nothing.
    pub fn peek(&self, addr: u16) -> u8 {
        if self.machine.ranged(addr) {
            self.st().peek(addr, self.cpu.cycles)
        } else {
            self.mem().peek(&mut NoHooks, addr)
        }
    }

    /// A write of `v` to `addr` now: RAM, or a register with its effects.
    pub fn poke(&mut self, addr: u16, v: u8) {
        if self.machine.ranged(addr) {
            let t = self.cpu.cycles;
            self.st_mut().write(addr, v, t, 0);
        } else {
            self.mem().set_ram(addr, v);
        }
    }

    /// The head's halftrack.
    pub fn halftrack(&self) -> u8 {
        self.st().mech.halftrack
    }

    /// Put the head on `halftrack` without stepping.
    pub fn set_halftrack(&mut self, halftrack: u8) {
        let t = self.cpu.cycles;
        let s = self.st_mut();
        with_bytes!(s, |m, on| m.place(t, halftrack, on));
        s.refresh();
    }

    /// The lines this drive holds low, one bit per `iec` line.
    pub fn driven(&self) -> u32 {
        self.st().driven
    }

    /// Record a [`Trace`] from now (`true`) or stop.
    pub fn set_trace(&mut self, on: bool) {
        let s = self.st_mut();
        if on != s.trace.is_some() {
            s.trace = on.then(Box::default);
        }
    }

    /// The trace since last taken.
    pub fn take_trace(&mut self) -> Trace {
        self.st_mut()
            .trace
            .as_mut()
            .map(|t| std::mem::take(&mut **t))
            .unwrap_or_default()
    }

    /// The disk as it now is: the tracks given and those written.
    pub fn disk(&self) -> Disk {
        let m = &self.st().mech;
        Disk {
            tracks: m
                .tracks
                .iter()
                .filter(|(_, s)| s.real)
                .map(|(&k, s)| {
                    (
                        k,
                        Track {
                            cells: s.cells.clone(),
                            weak: s.weak.clone(),
                        },
                    )
                })
                .collect(),
            rpm: m.rpm,
            seed: m.seed,
            write_protect: m.write_protect,
        }
    }

    /// The drive's whole state: CPU, RAM, chips, mechanism and the tracks given or written.
    pub fn save(&mut self) -> Vec<u8> {
        let mut out = STATE_MAGIC.to_vec();
        out.push(self.model as u8);
        out.push(self.unit);
        [self.halted, self.calling].put(&mut out);
        out.extend(self.cpu.save_state());
        out.extend(self.cpu.save_lines());
        for &(lo, hi) in &self.ram {
            out.extend((lo as u32..hi).map(|a| self.mem().ram(a as u16)));
        }
        let dev = self.machine.save();
        (dev.len() as u64).put(&mut out);
        out.extend(dev);
        let tracks: Vec<_> = self
            .st()
            .mech
            .tracks
            .iter()
            .filter(|(_, s)| s.real)
            .collect();
        (tracks.len() as u32).put(&mut out);
        for (&(side, ht), s) in tracks {
            [side, ht].put(&mut out);
            for v in [&s.cells, &s.weak] {
                (v.len() as u32).put(&mut out);
                out.extend(
                    v.chunks(8)
                        .map(|c| c.iter().rev().fold(0u8, |b, &x| b << 1 | x)),
                );
            }
        }
        out
    }

    /// Restore a [`Drive::save`] of a drive of the same model, unit and memory.
    pub fn load(&mut self, state: &[u8]) -> Result<(), String> {
        self.load_state(state).map_err(str::to_string)
    }

    fn load_state(&mut self, state: &[u8]) -> Result<(), &'static str> {
        let short = "a drive state cut short";
        let ram_len: usize = self.ram.iter().map(|&(l, h)| (h - l as u32) as usize).sum();
        let head = 4 + 2 + 2 + CPU_STATE + LINES_STATE + ram_len + 8;
        if state.len() < head || &state[..4] != STATE_MAGIC {
            return Err("not a drive state");
        }
        if state[4] != self.model as u8 || state[5] != self.unit {
            return Err("a drive state of another model or unit");
        }
        let mut r = &state[6..];
        let [halted, calling]: [bool; 2] = Wire::take(&mut r);
        let mut cpu = self.cpu.clone();
        cpu.load_state(take_bytes(&mut r, CPU_STATE))?;
        cpu.load_lines(take_bytes(&mut r, LINES_STATE))?;
        let ram = take_bytes(&mut r, ram_len);
        let n = u64::take(&mut r) as usize;
        if r.len() < n + 4 || n != self.machine.save().len() {
            return Err("a drive state of another layout");
        }
        let dev = take_bytes(&mut r, n);
        let mut tracks = BTreeMap::new();
        for _ in 0..u32::take(&mut r) {
            if r.len() < 2 {
                return Err(short);
            }
            let [side, ht]: [u8; 2] = Wire::take(&mut r);
            let mut two = [Vec::new(), Vec::new()];
            for v in &mut two {
                if r.len() < 4 {
                    return Err(short);
                }
                let len = u32::take(&mut r) as usize;
                let packed = len.div_ceil(8);
                if r.len() < packed {
                    return Err(short);
                }
                let bits = take_bytes(&mut r, packed);
                *v = (0..len).map(|i| bits[i / 8] >> (i % 8) & 1).collect();
            }
            let [cells, weak] = two;
            tracks.insert(
                (side, ht),
                Surface {
                    cells,
                    weak,
                    real: true,
                },
            );
        }
        if !r.is_empty() {
            return Err("a drive state with bytes left over");
        }
        let mut at = 0;
        for &(lo, hi) in &self.ram {
            for a in lo as u32..hi {
                self.mem().set_ram(a as u16, ram[at]);
                at += 1;
            }
        }
        self.machine.load(dev);
        self.st_mut().mech.tracks = tracks;
        self.cpu = cpu;
        (self.halted, self.calling) = (halted, calling);
        Ok(())
    }
}

impl Peer for Drive {
    /// The 1541's clock; the 1571's two, though it stays at the first.
    fn clocks(&self) -> Vec<u64> {
        match self.model {
            DriveModel::D1541 => vec![HZ],
            DriveModel::D1571 => vec![HZ, 2 * HZ],
        }
    }

    /// Attach the drive to `wires` as core `index`, its lines driven as they stand.
    fn connect(&mut self, wires: &Wires, index: u32) {
        wires.connect(index, &mut self.machine);
        let t = self.cpu.cycles;
        self.st_mut().attach(t);
    }

    fn core(&mut self, index: u32) -> Box<dyn Core + '_> {
        Box::new(DriveCore { d: self, index })
    }

    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// A [`Drive`] as a [`Core`].
pub struct DriveCore<'a> {
    d: &'a mut Drive,
    index: u32,
}

impl DriveCore<'_> {
    fn run_loop(&mut self, until: u64, wires: Option<&Wires>) -> u64 {
        let d = &mut *self.d;
        let st = d.st;
        // SAFETY: the state is not otherwise borrowed while the drive runs.
        let tracing = unsafe { (*st).trace.is_some() };
        // SAFETY: owned by the drive.
        let mem = unsafe { &*d.mem };
        let mut hooks = NoHooks;
        let mut bus = mem.bus(&mut hooks);
        let mut dev = DevBus::new(&mut bus, &mut d.machine);
        let cpu = &mut d.cpu;
        while cpu.cycles < until {
            if let Some(w) = wires {
                if !w.started(self.index, cpu.cycles) {
                    break;
                }
            }
            if d.halted {
                cpu.cycles += 1;
                continue;
            }
            if tracing {
                // SAFETY: between instructions nothing else holds the state.
                let tr = unsafe { (*st).trace.as_mut().expect("tracing") };
                tr.inst.extend(cpu.cycles.to_le_bytes());
                tr.inst.extend(cpu.pc.to_le_bytes());
                tr.inst.extend([cpu.a, cpu.x, cpu.y, cpu.sp, cpu.p()]);
            }
            cpu.step(&mut dev);
            if d.calling && cpu.pc == RETURN_TRAP {
                d.halted = true;
                d.calling = false;
            }
        }
        // SAFETY: the run is over.
        unsafe { (*st).flush(cpu.cycles.saturating_sub(1)) };
        cpu.cycles
    }
}

impl Core for DriveCore<'_> {
    fn hz(&self) -> u64 {
        HZ
    }

    fn cycles(&self) -> u64 {
        self.d.cpu.cycles
    }

    fn run(&mut self, until: u64, wires: &Wires) -> u64 {
        self.run_loop(until, Some(wires))
    }

    fn save(&mut self, out: &mut Vec<u8>) {
        out.extend(self.d.save());
    }

    fn load(&mut self, state: &[u8]) -> Result<(), &'static str> {
        self.d.load_state(state)
    }
}

#[cfg(test)]
mod tests;
