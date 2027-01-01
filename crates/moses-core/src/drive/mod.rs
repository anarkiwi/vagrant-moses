//! Commodore 1541, 1571 and 1581 disk drives: a jennings 6502 on the drive's memory map with
//! its DOS ROM, as one jennings device on the system's shared wires. docs/drives.md.
//!
//! On the 1541 and 1571 VIA1 port B drives DATA and CLK through the ATN acknowledge gate and
//! reads the bus; CA1 sees ATN inverted. BYTE READY pulses VIA2 CA1 and, while CA2 (SOE) is
//! high, the CPU's SO pin. The 1571 adds a 6526 and a WD1770 and switches between 1 and
//! 2 MHz through VIA1 PA5. The 1581 has an 8520 on the bus and the mechanism and a WD1772.
//! IRQ is the OR of the VIAs' and the CIA's. The device does its work only when asked: at
//! each access, and in `lines` once a chip or the mechanism is due.

pub mod cia6526;
pub mod faults;
pub mod hostprog;
pub mod mech;
pub mod standalone;
pub mod via;
mod watch;
pub mod wd1770;
pub mod wd1772;

use std::collections::BTreeMap;

use jennings_core::device::{export, Exported, Model, PartSpec, DUMMY};
use jennings_core::{
    Core, Cpu, DevBus, FlatMemory, Machine, NoHooks, Wire as Line, Wires, CPU_STATE, LINES_STATE,
    LINE_IRQ, LINE_SO,
};
use retrochipmap::{cbm1541, cbm1571, cbm1581};

use crate::bus::Peer;
use crate::frames::K_BRK;
use crate::iec::{self, ATN, CLK, DATA, SRQ};
use crate::trace::{Facts, Space, Tracer, PH_CALL};
use crate::wire::{take_bytes, Wire};
use crate::wp::{Stop as WpStop, Watchpoints};

use cia6526::Cia;
pub use faults::Fault;
use faults::{FaultHooks, Faults};
use mech::{Byte, Mech, Surface};
use via::{Via, NEVER};
pub use watch::{Goal, CHIPS};
use wd1770::{Wd, FORCE};
pub use wd1772::{MfmDisk, WdConfig};

/// The 1541's clock, and the 1571's at reset.
pub const HZ: u64 = 1_000_000;
/// The 1581's clock, and the 1571's fast one.
pub const HZ2: u64 = 2_000_000;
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
/// The longest 6526/8520 serial port start delay, in cycles.
pub const CIA_DELAY_MAX: u64 = 0xFFFF;
/// The kind a drive's IRQ (its VIAs' and CIA's) enters its handler as in an smc trace's
/// entries: `frames::SOURCES`' `cia_irq`.
pub const SMC_IRQ: u8 = 2;
const STATE_MAGIC: &[u8; 4] = b"VMD2";
const PB_DATA_OUT: u8 = 0x02;
const PB_CLK_OUT: u8 = 0x08;
const PB_ATNA: u8 = 0x10;
const PA_FSDIR: u8 = 0x02;
const PA_SIDE: u8 = 0x04;
const PA_BYTE_READY: u8 = 0x80;
const PA_TRK0: u8 = 0x01;
const PA_FAST: u8 = 0x20;
const CIA_PB_DATA_IN: u8 = 0x01;
const CIA_PB_CLK_IN: u8 = 0x04;
const CIA_PB_FSDIR: u8 = 0x20;
const CIA_PB_WPRT: u8 = 0x40;
const CIA_PB_ATN_IN: u8 = 0x80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveModel {
    D1541,
    D1571,
    D1581,
}

impl DriveModel {
    fn rom_size(self) -> usize {
        match self {
            DriveModel::D1541 => 0x4000,
            _ => 0x8000,
        }
    }

    /// The top of the RAM the CPU reaches directly, below the chips.
    fn ram_top(self) -> u32 {
        match self {
            DriveModel::D1541 => cbm1541::RAM_END,
            DriveModel::D1571 => cbm1571::RAM_END,
            DriveModel::D1581 => cbm1581::RAM_END,
        }
    }

    /// The clocks the CPU may run at, the first its clock at reset.
    pub fn clocks(self) -> Vec<u64> {
        match self {
            DriveModel::D1541 => vec![HZ],
            DriveModel::D1571 => vec![HZ, HZ2],
            DriveModel::D1581 => vec![HZ2],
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
/// speed and its wander (amplitude rpm, period s), the seed of the noise unwritten
/// halftracks read and of weak cells, the tab, and the part of a turn the 1571's index
/// pulse lasts (0: never).
#[derive(Clone, Debug, PartialEq)]
pub struct Disk {
    pub tracks: Vec<((u8, u8), Track)>,
    pub rpm: f64,
    pub wander: (f64, f64),
    pub seed: u64,
    pub write_protect: bool,
    pub index_fraction: f64,
}

impl Default for Disk {
    fn default() -> Self {
        Disk {
            tracks: Vec::new(),
            rpm: 300.0,
            wander: (0.0, 1.0),
            seed: 0,
            write_protect: false,
            index_fraction: mech::INDEX_FRACTION,
        }
    }
}

/// How a run that watches the lines ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// A watched line changed.
    Changed,
    /// The cycle limit came first.
    Limit,
    /// A `call` returned.
    Halted,
    /// The next instruction would reach the wires at or after the time asked for.
    Until,
    /// The bus reads the lines waited for (`Standalone::wait_low`).
    Reached,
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
    /// The read chain's byte and SYNC records ([`mech::LOG_BYTES`]).
    pub mech: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Ram(u16),
    Via1(u8),
    Via2(u8),
    Wd(u8),
    Fdc(u8),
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
    fdc: Box<wd1772::Wd>,
    /// The PC of the instruction running, -1 between instructions.
    pc: i64,
    wire: Option<Line>,
    /// The drive's place among its bus's drives, for its private lines (`iec::SLOTS`).
    slot: u32,
    /// Whether it also holds copies of its own lines and its halt line.
    own: bool,
    atn: bool,
    srq: bool,
    seen: u64,
    now: u64,
    /// The lines it holds low, its acknowledge included.
    driven: u32,
    /// The lines its core holds low on the wires, private ones included.
    wired: u32,
    /// The acknowledge gate's arming as last given to the wires.
    armed: Option<bool>,
    /// The wires the drive is on, for their version.
    wires: *const Wires,
    /// The version of the lines it samples (ATN, and SRQ with a CIA) at the last full
    /// sample and the cycle of the next change it found on them: until either moves, a
    /// sample finds nothing new.
    quiet: (u64, u64),
    irq: bool,
    next: u64,
    so_a: u64,
    so_b: u64,
    cia_out: u64,
    trace: Option<Box<Trace>>,
    faults: Faults,
    /// The drive's watchpoints while a run checks them, else null.
    wp: *mut Watchpoints,
}

/// A byte boundary: VIA2 CA1 pulses and, with SOE high, SO falls.
fn byte_ready(via2: &mut Via, so: &mut (u64, u64), b: Byte) -> bool {
    via2.pulse_ca1(b.value);
    let enabled = via2.ca2_out();
    if enabled {
        if so.0 == NEVER {
            so.0 = b.so;
        } else {
            so.1 = b.so;
        }
    }
    enabled
}

/// `t` as the mechanism holds it, cells and weak flags 0 or 1.
fn surface(t: Track) -> Surface {
    let weak = if t.weak.iter().any(|&w| w != 0) {
        t.weak.iter().map(|&w| (w != 0) as u8).collect()
    } else {
        Vec::new()
    };
    Surface {
        cells: t.cells.iter().map(|&c| (c != 0) as u8).collect(),
        weak,
        real: true,
    }
}

/// Why `disk` cannot go in a 1541 or 1571, if it cannot.
fn check_disk(disk: &Disk) -> Result<(), String> {
    mech::check_speed(disk.rpm, disk.wander)?;
    mech::check_index(disk.index_fraction)?;
    disk.tracks.iter().try_for_each(|(k, t)| check_track(*k, t))
}

/// Why `t` cannot be halftrack `key`, if it cannot.
fn check_track(key: (u8, u8), t: &Track) -> Result<(), String> {
    let (side, ht) = key;
    if side > 1 || ht as i32 > mech::HT_MAX {
        return Err(format!("no halftrack {ht} on side {side}"));
    }
    if t.cells.is_empty() || !(t.weak.is_empty() || t.weak.len() == t.cells.len()) {
        return Err(format!(
            "a track of {} cells and {} weak flags",
            t.cells.len(),
            t.weak.len()
        ));
    }
    Ok(())
}

macro_rules! with_bytes {
    ($s:expr, |$m:ident, $on:ident| $body:expr) => {{
        let mut so = ($s.so_a, $s.so_b);
        let (via2, $m) = (&mut $s.via2, &mut $s.mech);
        let mut ready = false;
        #[allow(unused_mut)]
        let mut $on = |b: Byte| ready |= byte_ready(via2, &mut so, b);
        $body;
        if ready && $s.is_1571() {
            $s.mech.ready = true;
        }
        ($s.so_a, $s.so_b) = so;
    }};
}

impl State {
    fn new(
        model: DriveModel,
        unit: u8,
        mem: *const FlatMemory,
        disk: Disk,
        fdc: wd1772::Wd,
    ) -> Self {
        let tracks: BTreeMap<(u8, u8), Surface> = disk
            .tracks
            .into_iter()
            .map(|(k, t)| (k, surface(t)))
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
            fdc: Box::new(fdc),
            pc: -1,
            wire: None,
            slot: 0,
            own: false,
            atn: false,
            srq: true,
            seen: 0,
            now: 0,
            driven: 0,
            wired: 0,
            armed: None,
            wires: std::ptr::null(),
            quiet: (0, 0),
            irq: false,
            next: 0,
            so_a: NEVER,
            so_b: NEVER,
            cia_out: NEVER,
            trace: None,
            faults: Faults::default(),
            wp: std::ptr::null_mut(),
        };
        s.mech.wander = disk.wander;
        s.mech.index_fraction = disk.index_fraction;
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

    fn is_1581(&self) -> bool {
        self.model == DriveModel::D1581
    }

    /// Whether the drive has a CIA on the bus.
    fn has_cia(&self) -> bool {
        self.model != DriveModel::D1541
    }

    fn decode(&self, a: u16) -> Region {
        match self.model {
            DriveModel::D1541 => match a {
                _ if a & 0x1800 == 0 => Region::Ram(a & 0x7FF),
                _ if cbm1541::VIA1_WINDOW.contains(a) => {
                    Region::Via1(cbm1541::VIA1_WINDOW.register(a) as u8)
                }
                _ if cbm1541::VIA2_WINDOW.contains(a) => {
                    Region::Via2(cbm1541::VIA2_WINDOW.register(a) as u8)
                }
                _ => Region::Unmapped,
            },
            DriveModel::D1571 => match a {
                _ if u32::from(a) < cbm1571::RAM_END => Region::Ram(a),
                _ if cbm1571::VIA1_WINDOW.contains(a) => {
                    Region::Via1(cbm1571::VIA1_WINDOW.register(a) as u8)
                }
                _ if cbm1571::VIA2_WINDOW.contains(a) => {
                    Region::Via2(cbm1571::VIA2_WINDOW.register(a) as u8)
                }
                _ if cbm1571::WD_WINDOW.contains(a) => {
                    Region::Wd(cbm1571::WD_WINDOW.register(a) as u8)
                }
                _ if cbm1571::CIA_WINDOW.contains(a) => {
                    Region::Cia(cbm1571::CIA_WINDOW.register(a) as u8)
                }
                0x6000..=0x7FFF => Region::Open,
                _ => Region::Unmapped,
            },
            DriveModel::D1581 => match a {
                _ if u32::from(a) < cbm1581::RAM_END => Region::Ram(a),
                0x2000..=0x3FFF => Region::Open,
                _ if cbm1581::CIA_WINDOW.contains(a) => {
                    Region::Cia(cbm1581::CIA_WINDOW.register(a) as u8)
                }
                _ if cbm1581::WD_WINDOW.contains(a) => {
                    Region::Fdc(cbm1581::WD_WINDOW.register(a) as u8)
                }
                _ => Region::Unmapped,
            },
        }
    }

    fn fsdir(&self) -> bool {
        match self.model {
            DriveModel::D1541 => false,
            DriveModel::D1571 => self.via1.pa_out() & PA_FSDIR != 0,
            DriveModel::D1581 => self.cia.port_pins(1) & CIA_PB_FSDIR != 0,
        }
    }

    fn level(&self, line: u32, t: u64) -> bool {
        match self.wire {
            Some(w) => w.level(line, t),
            None => self.driven >> line & 1 == 0,
        }
    }

    /// A port B read of `line` on cycle `t`, with the read jitter when `jitter` is set.
    fn port_level(&self, line: u32, t: u64, jitter: bool) -> bool {
        match self.wire {
            Some(w) if jitter => w.level_jittered(line, t),
            _ => self.level(line, t),
        }
    }

    fn bus_low(&self, t: u64) -> u8 {
        (0..IEC_LINES).fold(0, |m, l| m | (!self.level(l, t) as u8) << l)
    }

    /// The next change of `line` the drive samples after cycle `after`, up to cycle `t`.
    fn next_edge(&self, line: u32, after: u64, t: u64) -> Option<(u64, bool)> {
        self.wire?.edge(line, after).filter(|e| e.0 <= t)
    }

    /// Follow ATN (and with a CIA, SRQ) up to cycle `t`, each change at the cycle whose
    /// access first samples it; a change the host made behind the last sample counts on `t`.
    fn sample(&mut self, t: u64) {
        if t <= self.seen || self.wire.is_none() {
            return;
        }
        // SAFETY: set with the wire by the bus that owns both.
        let wires = unsafe { self.wires.as_ref() };
        let sampled = 1 << ATN | if self.has_cia() { 1 << SRQ } else { 0 };
        if wires.is_some_and(|w| w.version_of(sampled) == self.quiet.0 && t < self.quiet.1) {
            self.seen = t;
            return;
        }
        let mut atn = self.next_edge(ATN, self.seen, t);
        let mut srq = if self.has_cia() {
            self.next_edge(SRQ, self.seen, t)
        } else {
            None
        };
        loop {
            match (atn, srq) {
                (Some(a), s) if s.is_none_or(|s| a.0 <= s.0) => {
                    self.atn_edge(a.0, !a.1);
                    atn = self.next_edge(ATN, a.0, t);
                }
                (_, Some(s)) => {
                    self.srq_edge(s.0, s.1);
                    srq = self.next_edge(SRQ, s.0, t);
                }
                _ => break,
            }
        }
        let late = (self.seen + 1).min(t);
        let atn = !self.level(ATN, t);
        self.atn_edge(late, atn);
        if self.has_cia() {
            let srq = self.level(SRQ, t);
            self.srq_edge(late, srq);
        }
        self.seen = t;
        if let Some(w) = wires {
            let v = w.version_of(sampled);
            let mut next = self
                .wire
                .and_then(|l| l.edge(ATN, t))
                .map_or(NEVER, |e| e.0);
            if self.has_cia() {
                let srq = self
                    .wire
                    .and_then(|l| l.edge(SRQ, t))
                    .map_or(NEVER, |e| e.0);
                next = next.min(srq);
            }
            self.quiet = if w.version_of(sampled) == v {
                (v, next)
            } else {
                (0, 0)
            };
        }
    }

    /// ATN asserted (`atn`) or released as sampled on cycle `e`.
    fn atn_edge(&mut self, e: u64, atn: bool) {
        if atn == self.atn {
            return;
        }
        self.atn = atn;
        if self.is_1581() {
            if atn {
                self.cia.settle(e);
                self.cia.flag();
            }
        } else {
            self.via1.settle(e);
            let pins = self.via1_pa_pins();
            self.via1.set_ca1(atn, pins);
        }
        self.drive_iec(e);
        self.refresh();
    }

    /// SRQ high (`high`) or low as sampled on cycle `e`: a rise shifts DATA into the serial
    /// port while it is an input.
    fn srq_edge(&mut self, e: u64, high: bool) {
        if high == self.srq {
            return;
        }
        self.srq = high;
        if high && !self.fsdir() {
            self.cia.settle(e);
            let sp = self.level(DATA, e);
            self.cia.edge(sp);
            self.refresh();
        }
    }

    /// The lines VIA1 (or the 8520) and the 6526's serial port hold low, and whether port B
    /// sets ATNA.
    fn port_low(&self, t: u64) -> (u32, bool) {
        let pb = if self.is_1581() {
            self.cia.port_pins(1)
        } else {
            self.via1.pb_out()
        };
        let mut low = 0u32;
        if pb & PB_DATA_OUT != 0 {
            low |= 1 << DATA;
        }
        if pb & PB_CLK_OUT != 0 {
            low |= 1 << CLK;
        }
        if self.fsdir() && self.cia.sending() {
            let (cnt, sp) = self.cia.levels(t);
            low |= (!cnt as u32) << SRQ | (!sp as u32) << DATA;
        }
        (low, pb & PB_ATNA != 0)
    }

    /// The lines VIA1, the ATN acknowledge gate and the 6526 hold low on cycle `t`, driven.
    ///
    /// On the wires the acknowledge is a gate on DATA: the 1541 and 1571's follows ATN armed
    /// by ATNA, the 1581's follows its [`iec::ACK`] line, which the host and ATNA hold.
    fn drive_iec(&mut self, t: u64) {
        let (low, atna) = self.port_low(t);
        let ack = if self.is_1581() {
            atna && self.atn
        } else {
            self.atn != atna
        };
        if let Some(w) = self.wire {
            let mut wired = low;
            if self.own {
                wired |= iec::own_mask(self.slot, low) & !(1 << iec::halt(self.slot));
            }
            if self.is_1581() && !atna {
                wired |= 1 << (iec::ACK + self.slot);
            }
            let changed = wired ^ self.wired;
            self.wired = wired;
            let mut m = changed;
            while m != 0 {
                let line = m.trailing_zeros();
                w.drive(line, wired >> line & 1 != 0, t);
                m &= m - 1;
            }
            let (input, arm) = if self.is_1581() {
                (iec::ACK + self.slot, true)
            } else {
                (ATN, atna)
            };
            if self.armed != Some(arm) {
                w.gate(DATA, input, arm, t);
                if self.own {
                    w.gate(iec::own(self.slot, DATA), input, arm, t);
                }
                self.armed = Some(arm);
            }
        }
        let driven = low | (ack as u32) << DATA;
        if driven == self.driven {
            return;
        }
        self.driven = driven;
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

    /// Flip the halt line from cycle `t`, when the drive holds its own lines: each halt is
    /// one change of it and resuming none, so a run stops on halts alone.
    fn drive_halt(&mut self, t: u64) {
        if let (Some(w), true) = (self.wire, self.own) {
            let line = iec::halt(self.slot);
            w.drive(line, w.level(line, t), t);
        }
    }

    fn via1_pa_pins(&self) -> u8 {
        let mut pins = 0xFF;
        if self.is_1571() {
            if self.mech.track0() {
                pins &= !PA_TRK0;
            }
            if self.mech.ready {
                pins &= !PA_BYTE_READY;
            }
        }
        pins
    }

    /// VIA1 port B's inputs on cycle `t`, the bus read with the jitter when `jitter`.
    fn via1_pb_pins(&self, t: u64, jitter: bool) -> u8 {
        let mut v = 0x1A | (self.unit.wrapping_sub(8) & 3) << 5;
        if !self.port_level(DATA, t, jitter) {
            v |= 0x01;
        }
        if !self.port_level(CLK, t, jitter) {
            v |= 0x04;
        }
        if self.atn {
            v |= 0x80;
        }
        v
    }

    /// The 1581's CIA port inputs on cycle `t`: port A the unit switches, /RDY and
    /// /DISK CHNG; port B the bus and write protect.
    fn cia_pins(&mut self, reg: u8, t: u64) -> u8 {
        match reg {
            0 => self.fdc.inputs(t as i64, self.unit_pins()),
            _ => self.cia_pb_pins(t, true),
        }
    }

    fn unit_pins(&self) -> u8 {
        0xE7 | (self.unit.wrapping_sub(8) & 3) << 3
    }

    fn cia_pb_pins(&self, t: u64, jitter: bool) -> u8 {
        let mut v = 0x3A;
        if !self.port_level(DATA, t, jitter) {
            v |= CIA_PB_DATA_IN;
        }
        if !self.port_level(CLK, t, jitter) {
            v |= CIA_PB_CLK_IN;
        }
        if self.atn {
            v |= CIA_PB_ATN_IN;
        }
        if self.fdc.w.wp == 0 {
            v |= CIA_PB_WPRT;
        }
        v
    }

    fn via2_access(&mut self, t: u64, r: u8) {
        self.mech_update(t);
        if matches!(r, 0 | 1 | 15) {
            self.mech.ready = false;
        }
    }

    fn mech_update(&mut self, t: u64) {
        with_bytes!(self, |m, on| m.update(t, on));
    }

    /// The mechanism, the head side and the bus follow the chips' outputs on cycle `t`.
    fn outputs(&mut self, t: u64) {
        if self.is_1581() {
            self.fdc.control(t as i64, self.cia.port_pins(0));
            self.drive_iec(t);
            self.cia_out = self.cia.next_change(t);
            self.refresh();
            return;
        }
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

    /// The 1571's clock follows VIA1 PA5 from the cycle after `t`.
    fn clock(&mut self, t: u64) {
        let hz = if self.via1.pa_out() & PA_FAST != 0 {
            HZ2
        } else {
            HZ
        };
        self.set_clock(t + 1, hz);
    }

    fn set_clock(&mut self, from: u64, hz: u64) {
        if self.mech.clock.hz(from) == hz {
            return;
        }
        self.mech_update(from.saturating_sub(1).max(self.mech.clock.c0));
        self.mech.clock.set(from, hz);
        if let Some(w) = self.wire {
            w.clock(hz, from);
        }
        self.mech_update(from.saturating_sub(1).max(self.mech.clock.c0));
        self.refresh();
    }

    fn refresh(&mut self) {
        if self.is_1581() {
            self.irq = self.cia.irq();
            self.next = self.cia.next_event().min(self.cia_out);
            return;
        }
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

    /// The serial port's changes of SRQ and DATA not yet on the wires, from its next one
    /// while `before` holds of its cycle, as `(cycle, those lines held low)`.
    fn serial_ahead(&self, before: impl Fn(u64) -> bool) -> Vec<(u64, u32)> {
        let mask = 1 << SRQ | 1 << DATA;
        let mut out = Vec::new();
        let mut e = self.cia_out;
        while e != NEVER && before(e) {
            out.push((e, self.port_low(e).0 & mask));
            e = self.cia.next_change(e);
        }
        out
    }

    fn advance(&mut self, t: u64) {
        self.via1.settle(t);
        self.via2.settle(t);
        if self.mech.motor() && t >= self.mech.due {
            self.mech_update(t);
        }
        if self.has_cia() {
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

    /// Put the serial port's changes up to cycle `t` on the wires, before an instruction
    /// starting after `t` runs, so a run waiting on them stops ahead of it.
    #[inline(always)]
    fn outputs_due(&mut self, t: u64) {
        if self.cia_out <= t && self.has_cia() {
            self.cia_outputs(t);
        }
    }

    /// Run the device's own changes up to cycle `t` where no access has gone past it.
    fn flush(&mut self, t: u64) {
        if t > self.now {
            self.sample(t);
            if self.has_cia() {
                self.cia_outputs(t);
            }
        }
    }

    fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8 {
        self.now = self.now.max(t);
        let v = match self.decode(addr) {
            Region::Ram(a) => self.faults.read(self.mem(), a),
            Region::Via1(r) => {
                self.sample(t);
                let pins = match r {
                    0 => self.via1_pb_pins(t, true),
                    _ => self.via1_pa_pins(),
                };
                self.via1.read(r, t, pins)
            }
            Region::Via2(r) => {
                self.via2_access(t, r);
                let pins = match r {
                    0 => self.mech.pb_pins(),
                    _ => self.mech.latch,
                };
                self.via2.read(r, t, pins)
            }
            Region::Wd(r) => self.wd.read(r, self.mech.index(t), self.pc),
            Region::Fdc(r) => self.fdc.read(r, t as i64, self.pc),
            Region::Cia(r) => {
                self.cia_outputs(t);
                self.sample(t);
                if self.is_1581() && r < 2 {
                    let pins = self.cia_pins(r, t);
                    self.cia.port_in(r, pins)
                } else {
                    self.cia.read(r, t)
                }
            }
            Region::Open => (addr >> 8) as u8,
            Region::Unmapped => 0,
        };
        self.refresh();
        self.record(addr, v, t, flags, false);
        if flags & DUMMY != 0 && !self.wp.is_null() {
            self.dummy_hit(addr, v, None, t);
        }
        v
    }

    fn write(&mut self, addr: u16, v: u8, t: u64, flags: u32) {
        let dummy = (flags & DUMMY != 0 && !self.wp.is_null()).then(|| self.peek(addr, t));
        self.now = self.now.max(t);
        match self.decode(addr) {
            Region::Ram(a) => self.faults.write(self.mem(), a, v),
            Region::Via1(r) => {
                self.sample(t);
                self.via1.write(r, v, t);
                self.outputs(t);
                if self.is_1571() && matches!(r, 1 | 3 | 15) {
                    self.clock(t);
                }
            }
            Region::Via2(r) => {
                self.via2_access(t, r);
                self.via2.write(r, v, t);
                match r {
                    1 | 15 => (self.mech.written, self.mech.armed) = (true, self.mech.writing),
                    12 => self.mech.armed = false,
                    _ => {}
                }
                self.outputs(t);
            }
            Region::Wd(r) => self.wd.write(r, v, self.pc),
            Region::Fdc(r) => self.fdc.write(r, v, t as i64, self.pc),
            Region::Cia(r) => {
                self.cia_outputs(t);
                self.sample(t);
                self.cia.write(r, v, t);
                self.outputs(t);
            }
            Region::Open | Region::Unmapped => {}
        }
        self.refresh();
        self.record(addr, v, t, flags, true);
        if dummy.is_some() {
            self.dummy_hit(addr, v, dummy, t);
        }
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
            Region::Ram(a) => self.faults.read(self.mem(), a),
            Region::Via1(r) => {
                let pins = match r {
                    0 => self.via1_pb_pins(t, false),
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
            Region::Wd(r) => self.wd.peek(r, self.mech.index(t)),
            Region::Fdc(r) => self.fdc.peek(r, t as i64),
            Region::Cia(r) if self.is_1581() && r < 2 => {
                let pins = match r {
                    0 => self.fdc.peek_inputs(t as i64, self.unit_pins()),
                    _ => self.cia_pb_pins(t, false),
                };
                self.cia.port_in(r, pins)
            }
            Region::Cia(r) => self.cia.peek(r, t),
            Region::Open => (addr >> 8) as u8,
            Region::Unmapped => 0,
        }
    }

    fn reset(&mut self, t: u64) {
        self.via1.reset(t);
        self.via2.reset(t);
        self.mech.ready = false;
        if self.has_cia() {
            self.cia.reset(t);
        }
        self.wd.write(0, FORCE, -1);
        if self.is_1581() {
            self.fdc.write(0, FORCE, t as i64, -1);
        }
        if self.is_1571() {
            self.set_clock(t, HZ);
        }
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
        self.wired = 0;
        self.armed = None;
        self.drive_iec(t);
    }

    const SAVE_LEN: usize = 2 * Via::SAVE_LEN
        + Mech::SAVE_LEN
        + Cia::SAVE_LEN
        + Wd::SAVE_LEN
        + wd1772::Wd::SAVE_LEN
        + 3
        + 8 * 6
        + 4
        + 4
        + 1;

    fn save(&self, out: &mut Vec<u8>) {
        self.via1.save(out);
        self.via2.save(out);
        self.mech.save(out);
        self.cia.save(out);
        self.wd.save(out);
        self.fdc.save(out);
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
        self.wired.put(out);
        self.armed.map_or(2u8, u8::from).put(out);
    }

    fn load(&mut self, r: &mut &[u8]) {
        self.quiet = (0, 0);
        self.via1.load(r);
        self.via2.load(r);
        self.mech.load(r);
        self.cia.load(r);
        self.wd.load(r);
        self.fdc.load(r);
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
        self.wired = u32::take(r);
        self.armed = match u8::take(r) {
            2 => None,
            a => Some(a != 0),
        };
    }
}

/// A drive's smc trace: the [`Tracer`] fed at each instruction its CPU starts, and the
/// `[lo, hi)` spans its device answers.
struct Smc {
    tracer: Tracer,
    spans: Vec<(u32, u32)>,
}

/// A drive's memory as its smc trace reads it on cycle `t`: no bank bits, the device's
/// registers I/O and its RAM mirrors RAM.
struct View<'a> {
    mem: &'a FlatMemory,
    st: &'a State,
    spans: &'a [(u32, u32)],
    t: u64,
}

impl View<'_> {
    fn ranged(&self, addr: u16) -> bool {
        let a = addr as u32;
        self.spans.iter().any(|&(lo, hi)| lo <= a && a < hi)
    }

    /// The RAM cell the device answers `addr` with, if it answers with RAM.
    fn cell(&self, addr: u16) -> Option<u16> {
        match self.st.decode(addr) {
            Region::Ram(a) => Some(a),
            _ => None,
        }
    }
}

impl Space for View<'_> {
    fn peek(&self, addr: u16) -> u8 {
        if self.ranged(addr) {
            self.st.peek(addr, self.t)
        } else {
            self.mem.peek(&mut FaultHooks(&self.st.faults), addr)
        }
    }

    fn ram(&self, addr: u16) -> u8 {
        if !self.ranged(addr) {
            self.mem.ram(addr)
        } else {
            self.cell(addr).map_or(0, |a| self.mem.ram(a))
        }
    }

    fn bits(&self) -> i32 {
        0
    }

    fn io(&self, _bits: i32, addr: u16) -> bool {
        self.ranged(addr) && self.cell(addr).is_none()
    }
}

/// The exported device: a handle on its drive's [`State`]; `SO` whether the model's CPU
/// has its SO pin wired (the 1541's and 1571's byte ready), so a 1581's CPU never polls it.
#[derive(Clone)]
struct DriveDev<const SO: bool>(*mut State);

// SAFETY: the state is reached only from the thread running its drive.
unsafe impl<const SO: bool> Send for DriveDev<SO> {}

impl<const SO: bool> DriveDev<SO> {
    #[allow(clippy::mut_from_ref)]
    fn st(&self) -> &mut State {
        // SAFETY: the drive owns the state for as long as its machine holds this device, and
        // the CPU calls the device one access at a time.
        unsafe { &mut *self.0 }
    }
}

impl<const SO: bool> Model for DriveDev<SO> {
    const LINES: u32 = if SO { LINE_IRQ | LINE_SO } else { LINE_IRQ };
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
    pub history: crate::machine::History,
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
    rom: Box<[u8]>,
    rom_hash: u128,
    /// The media versions (the mechanism's, the WD1772's) and the hash of the tracks at them.
    media_hash: Option<((u64, u64), u128)>,
    smc: Option<Box<Smc>>,
    /// Its watchpoints and breakpoints (docs/drives.md, Stops).
    wp: Option<Box<Watchpoints>>,
    /// The watchpoint hit or breakpoint its CPU stopped at in the last bus run, if any.
    pub last_stop: Option<WpStop>,
    /// The instruction start (cycle, pc) it last stopped at, until it runs that instruction.
    parked: Option<(u64, u16)>,
    /// The instruction start a step or a run to a cycle waits for.
    goal: Option<Goal>,
    /// Whether an interrupt sequence followed the last instruction it ran.
    entered: bool,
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

/// `[lo, hi)` spans of `top..0x8000` not covered by `holes`.
fn device_ranges(top: u32, holes: &[(u16, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut lo = top;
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
    pub(crate) fn checkpoint(
        &mut self,
        io: &mut crate::machine::checkpoint::Codec,
    ) -> crate::machine::checkpoint::Result<()> {
        io.expect(self.rom_hash)?;
        if let Some(bytes) = io.data(|| self.save())? {
            self.load(bytes).map_err(|_| "invalid drive checkpoint")?;
        }
        Ok(())
    }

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
        Self::with_media(model, rom, unit, disk, None, WdConfig::default(), expansion)
    }

    /// As [`Drive::with_expansion`], a 1581 holding `mfm` (or none) with its WD1772 tuned
    /// by `cfg`.
    pub fn with_media(
        model: DriveModel,
        rom: &[u8],
        unit: u8,
        disk: Option<Disk>,
        mfm: Option<MfmDisk>,
        cfg: WdConfig,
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
        let top = model.ram_top();
        let mut ram = vec![(0u16, top)];
        for &(lo, hi) in expansion {
            let hi = if hi == 0 { 0x10000 } else { hi as u32 };
            if lo as u32 >= hi || ((lo as u32) < top) {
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
        check_disk(&disk)?;
        if mfm.is_some() && model != DriveModel::D1581 {
            return Err(format!("a {model:?} takes no MFM disk"));
        }
        let fdc = wd1772::Wd::new(cfg, mfm, true)?;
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
        let st = Box::into_raw(Box::new(State::new(model, unit, mem, disk, fdc)));
        let parts = [PartSpec {
            ranges: device_ranges(top, &ram[1..]),
            ..PartSpec::default()
        }];
        let template = if model == DriveModel::D1581 {
            export(DriveDev::<false>(st), &parts, State::SAVE_LEN as u32)
        } else {
            export(DriveDev::<true>(st), &parts, State::SAVE_LEN as u32)
        };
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
            rom: rom.into(),
            rom_hash: crate::digest::hash(rom),
            media_hash: None,
            smc: None,
            wp: None,
            last_stop: None,
            history: Default::default(),
            parked: None,
            goal: None,
            entered: false,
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
        self.st_mut().wires = std::ptr::null();
    }

    /// Run alone, off any wires, to the first instruction boundary at or past `cycles`.
    pub fn run_to(&mut self, cycles: u64) -> u64 {
        DriveCore {
            d: self,
            index: 0,
            fence: None,
        }
        .run_loop(cycles, None)
    }

    /// Attach the drive to `wires` as core `index` in bus slot `slot` (`iec::SLOTS`), its
    /// lines driven as they stand; with `own` it also holds copies of its own lines and its
    /// halt line.
    pub fn connect_slot(&mut self, wires: &Wires, index: u32, slot: u32, own: bool) {
        wires.connect(index, &mut self.machine);
        let t = self.cpu.cycles;
        let hz = self.hz();
        if hz != self.model.clocks()[0] {
            let _ = wires.set_clock(index, hz, t);
        }
        let s = self.st_mut();
        (s.slot, s.own, s.wires, s.quiet) = (slot, own, wires, (0, 0));
        s.attach(t);
    }

    /// The CPU's clock in Hz from its next instruction on.
    pub fn hz(&self) -> u64 {
        match self.model {
            DriveModel::D1541 => HZ,
            DriveModel::D1571 => self.st().mech.clock.hz(self.cpu.cycles + 1),
            DriveModel::D1581 => HZ2,
        }
    }

    /// The disk mechanism of a 1541 or 1571.
    pub fn mech(&self) -> &Mech {
        &self.st().mech
    }

    pub fn mech_mut(&mut self) -> &mut Mech {
        let m = &mut self.st_mut().mech;
        m.media += 1;
        m
    }

    /// The 1581's WD1772 and mechanism.
    pub fn fdc(&self) -> &wd1772::Wd {
        &self.st().fdc
    }

    pub fn fdc_mut(&mut self) -> &mut wd1772::Wd {
        let t = self.cpu.cycles as i64;
        let s = self.st_mut();
        s.fdc.sync(t);
        s.fdc.media += 1;
        &mut s.fdc
    }

    /// The 1571's WD1770 registers.
    pub fn wd1770(&self) -> &Wd {
        &self.st().wd
    }

    /// Put `disk` in the 1581 (`None`: eject), /DISK CHNG latching when `changed`.
    pub fn insert(&mut self, disk: Option<MfmDisk>, changed: bool) -> Result<(), String> {
        if self.model != DriveModel::D1581 {
            return Err(format!("a {:?} takes no MFM disk", self.model));
        }
        let t = self.cpu.cycles as i64;
        self.st_mut().fdc.insert(disk, t, changed)
    }

    /// Put `disk` in a 1541 or 1571 in place of the one in it, which has no disk change
    /// latch: the head reads on from the cell under it on the new disk.
    pub fn insert_disk(&mut self, disk: Disk) -> Result<(), String> {
        if self.model == DriveModel::D1581 {
            return Err("a 1581 takes an MFM disk".into());
        }
        check_disk(&disk)?;
        let t = self.cpu.cycles;
        let s = self.st_mut();
        with_bytes!(s, |m, on| m.swap(t, on, |m| {
            m.tracks = disk
                .tracks
                .into_iter()
                .map(|(k, t)| (k, surface(t)))
                .collect();
            (m.rpm, m.wander, m.seed) = (disk.rpm, disk.wander, disk.seed);
            m.index_fraction = disk.index_fraction;
            m.write_protect = disk.write_protect;
        }));
        s.refresh();
        Ok(())
    }

    /// Replace the cells of a 1541 or 1571's halftrack `key` (`(side, halftrack)`) in
    /// place; over that track the head reads on from the cell under it.
    pub fn set_track(&mut self, key: (u8, u8), track: Track) -> Result<(), String> {
        if self.model == DriveModel::D1581 {
            return Err("a 1581 has MFM tracks".into());
        }
        check_track(key, &track)?;
        let t = self.cpu.cycles;
        let s = self.st_mut();
        with_bytes!(s, |m, on| m.swap(t, on, |m| {
            m.tracks.insert(key, surface(track));
        }));
        s.refresh();
        Ok(())
    }

    /// Replace the 1581's track `key` (`(cylinder, head)`) with `data` and its `flags`.
    pub fn set_mfm_track(
        &mut self,
        key: (u8, u8),
        data: &[u8],
        flags: &[u8],
    ) -> Result<(), String> {
        if self.model != DriveModel::D1581 {
            return Err(format!("a {:?} has GCR tracks", self.model));
        }
        let t = self.cpu.cycles as i64;
        self.st_mut().fdc.set_track(t, key, data, flags)
    }

    /// The 1571 track 0 sensor's edge: it covers the head at halftracks up to this one.
    pub fn sensor_edge(&self) -> i8 {
        self.st().mech.sensor_edge
    }

    pub fn set_sensor_edge(&mut self, edge: i8) -> Result<(), String> {
        self.st_mut().mech.set_sensor_edge(edge)
    }

    /// The 6526/8520 serial port's start delay in cycles (`cia6526::Cia::delay`).
    pub fn cia_delay(&self) -> u64 {
        self.st().cia.delay
    }

    /// Set the start delay, up to [`CIA_DELAY_MAX`]; the 1541, with no CIA, keeps it unread.
    pub fn set_cia_delay(&mut self, delay: u64) -> Result<(), String> {
        if delay > CIA_DELAY_MAX {
            return Err(format!("a CIA delay of {delay} cycles"));
        }
        self.st_mut().cia.delay = delay;
        Ok(())
    }

    /// A read of `addr` now, as the CPU's: RAM, or a register with its effects.
    pub fn cpu_read(&mut self, addr: u16) -> u8 {
        if self.machine.ranged(addr) {
            let t = self.cpu.cycles;
            self.st_mut().read(addr, t, 0)
        } else {
            self.mem().peek(&mut self.hooks(), addr)
        }
    }

    /// The 1581's disk as it now is, if any.
    pub fn mfm_disk(&self) -> Option<MfmDisk> {
        self.st().fdc.disk()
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

    /// The most cycles the next instruction can take before an interrupt sequence it lets
    /// in, which reaches no chip: every access and line poll it makes falls within them.
    pub fn next_span(&self) -> u64 {
        if self.halted {
            return 1;
        }
        let op = self.peek(self.cpu.pc);
        if op & 0x1F == 0x10 {
            return 4;
        }
        let tm = jennings_core::device::timing(op);
        (tm.n as u64 + tm.cross as u64).max(1)
    }

    /// Put the serial port's changes of SRQ and DATA on cycles `before` accepts on the
    /// wires ahead of the run, until [`Drive::unschedule_ahead`]: the cycle they follow.
    pub fn schedule_ahead(&self, before: impl Fn(u64) -> bool) -> Option<u64> {
        let st = self.st();
        let w = st.wire?;
        let ahead = st.serial_ahead(before);
        let from = ahead.first()?.0 - 1;
        w.schedule(from, &ahead, 1 << SRQ | 1 << DATA)
            .then_some(from)
    }

    /// Take back the changes [`Drive::schedule_ahead`] put on after cycle `from`.
    pub fn unschedule_ahead(&self, from: u64) {
        if let Some(w) = self.st().wire {
            w.schedule(from, &[], 1 << SRQ | 1 << DATA);
        }
    }

    /// Whether a `call` has returned.
    pub fn halted(&self) -> bool {
        self.halted
    }

    /// Halt or resume the CPU; only a `call` returning flips the halt line.
    pub fn set_halted(&mut self, halted: bool) {
        self.halted = halted;
    }

    /// The byte at `addr` as the CPU would read it, faults included, changing nothing.
    pub fn peek(&self, addr: u16) -> u8 {
        if self.machine.ranged(addr) {
            self.st().peek(addr, self.cpu.cycles)
        } else {
            self.mem().peek(&mut self.hooks(), addr)
        }
    }

    /// A write of `v` to `addr` now: RAM, faults included, or a register with its effects.
    pub fn poke(&mut self, addr: u16, v: u8) {
        if self.machine.ranged(addr) {
            let t = self.cpu.cycles;
            self.st_mut().write(addr, v, t, 0);
        } else {
            self.mem().poke(&mut self.hooks(), addr, v);
        }
    }

    fn hooks(&self) -> FaultHooks {
        FaultHooks(&self.st().faults)
    }

    /// The RAM cell the CPU reaches at `addr`, if RAM is there.
    fn ram_cell(&self, addr: u16) -> Option<u16> {
        if self.machine.ranged(addr) {
            match self.st().decode(addr) {
                Region::Ram(a) => Some(a),
                _ => None,
            }
        } else {
            let a = addr as u32;
            self.ram
                .iter()
                .any(|&(lo, hi)| (lo as u32..hi).contains(&a))
                .then_some(addr)
        }
    }

    /// Why `f` cannot be put on this drive's RAM, if it cannot; `f` with its addresses as
    /// the RAM's cells.
    fn checked(&self, f: Fault) -> Result<Fault, String> {
        let cell = |a: u16| {
            self.ram_cell(a)
                .ok_or_else(|| format!("no RAM at ${a:04X}"))
        };
        Ok(match f {
            Fault::Stuck { addr, mask, value } => Fault::Stuck {
                addr: cell(addr)?,
                mask,
                value,
            },
            Fault::Coupling {
                aggressor,
                bit,
                victim,
            } => {
                if bit == 0 {
                    return Err("a coupling of no bits".into());
                }
                Fault::Coupling {
                    aggressor: cell(aggressor)?,
                    bit,
                    victim: cell(victim)?,
                }
            }
            Fault::Alias { lo, hi, backing } => {
                let inside = self.ram.iter().any(|&(l, h)| l <= lo && hi <= h);
                if lo as u32 >= hi || !inside {
                    return Err(format!("${lo:04X}-${hi:04X} is not in one span of RAM"));
                }
                if backing == 0 || backing >= hi - lo as u32 {
                    return Err(format!("{backing} bytes behind ${lo:04X}-${hi:04X}"));
                }
                f
            }
        })
    }

    /// Put fault `f` on the drive's RAM (addresses as the CPU reaches them).
    pub fn add_fault(&mut self, f: Fault) -> Result<(), String> {
        let f = self.checked(f)?;
        self.set_faults(|fs| fs.list.push(f));
        Ok(())
    }

    /// RAM at `[lo, hi)` built of `backing` bytes, repeated; kept by [`Drive::clear_faults`].
    pub fn add_mirror(&mut self, lo: u16, hi: u32, backing: u32) -> Result<(), String> {
        let f = self.checked(Fault::Alias { lo, hi, backing })?;
        self.set_faults(|fs| fs.mirrors.push(f));
        Ok(())
    }

    /// Take off every fault added (mirrors stay).
    pub fn clear_faults(&mut self) {
        self.set_faults(|fs| fs.list.clear());
    }

    /// The faults added, addresses as the RAM's cells.
    pub fn faults(&self) -> &[Fault] {
        &self.st().faults.list
    }

    fn set_faults(&mut self, change: impl FnOnce(&mut Faults)) {
        // SAFETY: owned by the drive, which no run borrows now.
        let mem = unsafe { &*self.mem };
        let s = self.st_mut();
        s.faults.watch(mem, false);
        change(&mut s.faults);
        s.faults.watch(mem, true);
        s.faults.settle(mem);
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

    /// Whether it records a [`Trace`].
    pub fn tracing(&self) -> bool {
        self.st().trace.is_some()
    }

    /// Record a [`Trace`] from now (`true`) or stop.
    pub fn set_trace(&mut self, on: bool) {
        let s = self.st_mut();
        if on != s.trace.is_some() {
            s.trace = on.then(Box::default);
            s.mech.log = on.then(Vec::new);
        }
    }

    /// The trace since last taken.
    pub fn take_trace(&mut self) -> Trace {
        let s = self.st_mut();
        let mut t = s
            .trace
            .as_mut()
            .map(|t| std::mem::take(&mut **t))
            .unwrap_or_default();
        if let Some(log) = s.mech.log.as_mut() {
            t.mech = std::mem::take(log);
        }
        t
    }

    /// Trace the CPU's lift facts from its next instruction (`docs/drives.md`): a
    /// [`Tracer`] by opcode `table` in its call phase entered at the stack pointer now, the
    /// `sentinel` not traced; a re-arm starts afresh.
    pub fn smc_trace(&mut self, table: [u16; 256], sentinel: u16) -> &mut Tracer {
        let spans = device_ranges(self.model.ram_top(), &self.ram[1..]);
        let mut tracer = Tracer::new(table, sentinel, 0, 0, &[0; 0x10000]);
        (tracer.phase, tracer.sp0) = (PH_CALL, self.cpu.sp);
        &mut self.smc.insert(Box::new(Smc { tracer, spans })).tracer
    }

    /// The smc trace, when armed.
    pub fn smc_tracer(&mut self) -> Option<&mut Tracer> {
        self.smc.as_deref_mut().map(|s| &mut s.tracer)
    }

    /// Stop the smc trace and drop what it gathered.
    pub fn smc_disarm(&mut self) {
        self.smc = None;
    }

    /// The smc trace's facts so far, its last instruction's stores valued from memory now.
    pub fn smc_facts(&mut self) -> Option<Facts> {
        let t = self.cpu.cycles;
        // SAFETY: owned by the drive, which no run borrows now.
        let (mem, st) = unsafe { (&*self.mem, &*self.st) };
        let s = self.smc.as_deref_mut()?;
        let view = View {
            mem,
            st,
            spans: &s.spans,
            t,
        };
        s.tracer.finish(&view);
        Some(s.tracer.facts())
    }

    /// Its watchpoints and breakpoints, if any were set.
    pub fn wp(&self) -> Option<&Watchpoints> {
        self.wp.as_deref()
    }

    /// Its watchpoints and breakpoints, none set at first.
    pub fn wp_mut(&mut self) -> &mut Watchpoints {
        self.wp.get_or_insert_with(Box::default)
    }

    /// Whether a watchpoint, a breakpoint or a goal ([`Drive::step`], [`Drive::until`]) is
    /// set on it.
    pub fn stops(&self) -> bool {
        self.goal.is_some() || self.wp.as_deref().is_some_and(Watchpoints::any)
    }

    /// The instruction start a step or a run to a cycle waits for, until a run reaches it.
    pub fn goal(&self) -> Option<Goal> {
        self.goal
    }

    /// Drop the goal waiting, if any.
    pub fn drop_goal(&mut self) {
        self.goal = None;
    }

    fn running(&self) -> Result<(), String> {
        if self.halted {
            return Err(format!("drive {} is halted", self.unit));
        }
        Ok(())
    }

    /// Wait for the first instruction start after the one the CPU stands at, or for the
    /// step's waiting already: the goal (docs/drives.md, Drive steps). Refused while halted.
    pub fn step(&mut self) -> Result<Goal, String> {
        self.running()?;
        let g = match self.goal {
            Some(g) if g.step => g,
            _ => Goal {
                cycle: self.cpu.cycles + 1,
                step: true,
            },
        };
        self.goal = Some(g);
        Ok(g)
    }

    /// Wait for the first instruction start at or after `cycle`, in place of any goal.
    /// Refused while halted or past `cycle`.
    pub fn until(&mut self, cycle: u64) -> Result<Goal, String> {
        self.running()?;
        if cycle < self.cpu.cycles {
            return Err(format!(
                "drive {} is at cycle {}, past {cycle}",
                self.unit, self.cpu.cycles
            ));
        }
        let g = Goal { cycle, step: false };
        self.goal = Some(g);
        Ok(g)
    }

    /// The breakpoint whose stop is owed at the instruction start the CPU stands at,
    /// delivered by a run after the hits waiting there.
    pub fn pending_break(&self) -> Option<u32> {
        if self.halted {
            return None;
        }
        self.wp
            .as_deref()?
            .owed_at(self.cpu.cycles as i64, self.cpu.pc)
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
            wander: m.wander,
            seed: m.seed,
            write_protect: m.write_protect,
            index_fraction: m.index_fraction,
        }
    }

    /// The drive's whole state: CPU, RAM, chips, mechanism and the tracks given or written.
    pub fn save(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.save_head(&mut out);
        self.save_media(&mut out);
        self.st().faults.save(&mut out);
        out
    }

    /// The part of [`Drive::save`] before the tracks.
    fn save_head(&mut self, out: &mut Vec<u8>) {
        out.extend(STATE_MAGIC);
        out.push(self.model as u8);
        out.push(self.unit);
        [self.halted, self.calling].put(out);
        out.extend(self.cpu.save_state());
        out.extend(self.cpu.save_lines());
        for &(lo, hi) in &self.ram {
            out.extend((lo as u32..hi).map(|a| self.mem().ram(a as u16)));
        }
        let dev = self.machine.save();
        (dev.len() as u64).put(out);
        out.extend(dev);
    }

    /// The tracks of [`Drive::save`]: those given or written, then the WD1772's.
    fn save_media(&self, out: &mut Vec<u8>) {
        let tracks: Vec<_> = self
            .st()
            .mech
            .tracks
            .iter()
            .filter(|(_, s)| s.real)
            .collect();
        (tracks.len() as u32).put(out);
        for (&(side, ht), s) in tracks {
            [side, ht].put(out);
            for v in [&s.cells, &s.weak] {
                (v.len() as u32).put(out);
                out.extend(
                    v.chunks(8)
                        .map(|c| c.iter().rev().fold(0u8, |b, &x| b << 1 | x)),
                );
            }
        }
        self.st().fdc.save_tracks(out);
    }

    /// The media versions: the mechanism's and the WD1772's.
    fn media_version(&self) -> (u64, u64) {
        let s = self.st();
        (s.mech.media, s.fdc.media)
    }

    /// The hash of the tracks [`Drive::save`] keeps, made again only once they change.
    fn media_hash(&mut self) -> u128 {
        let v = self.media_version();
        match self.media_hash {
            Some((at, h)) if at == v => h,
            _ => {
                let mut out = Vec::new();
                self.save_media(&mut out);
                let h = crate::digest::hash(&out);
                self.media_hash = Some((v, h));
                h
            }
        }
    }

    /// The drive's canonical bytes for a digest: [`Drive::save`] with its tracks as their
    /// hash, then the ROM's hash and the mirrors.
    pub fn canon(&mut self, out: &mut Vec<u8>) {
        self.save_head(out);
        self.media_hash().put(out);
        self.st().faults.save(out);
        self.rom_hash.put(out);
        let mirrors = Faults {
            list: self.st().faults.mirrors.clone(),
            mirrors: Vec::new(),
        };
        mirrors.save(out);
    }

    /// An independent copy of the drive in its state now, on no wires: ROM, memory map,
    /// mirrors, CPU, RAM, chips, mechanism and media. Its trace, smc trace and read log
    /// start off.
    pub fn fork(&mut self) -> Result<Drive, String> {
        let expansion: Vec<(u16, u16)> = self.ram[1..]
            .iter()
            .map(|&(lo, hi)| (lo, hi as u16))
            .collect();
        let mut d = Drive::with_media(
            self.model,
            &self.rom,
            self.unit,
            None,
            None,
            WdConfig::default(),
            &expansion,
        )?;
        let mirrors = self.st().faults.mirrors.clone();
        d.set_faults(|fs| fs.mirrors = mirrors);
        d.load(&self.save())?;
        let v = self.media_version();
        if let Some((_, h)) = self.media_hash.filter(|&(at, _)| at == v) {
            d.media_hash = Some((d.media_version(), h));
        }
        (d.parked, d.entered) = (self.parked, self.entered);
        Ok(d)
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
        let mfm = wd1772::Wd::load_tracks(&mut r)?;
        let faults = Faults::load(&mut r)?;
        if !r.is_empty() {
            return Err("a drive state with bytes left over");
        }
        let was = self.machine.save();
        self.machine.load(dev);
        let m = &self.st().mech;
        let media = mech::check_speed(m.rpm, m.wander)
            .and_then(|_| mech::check_index(m.index_fraction))
            .and_then(|_| self.st().fdc.check(&mfm));
        if media.is_err() {
            self.machine.load(&was);
            return Err("a drive state with a disk that cannot turn");
        }
        for f in &faults {
            if self.checked(*f).as_ref() != Ok(f) {
                self.machine.load(&was);
                return Err("a drive state with a fault off its RAM");
            }
        }
        let mut at = 0;
        for &(lo, hi) in &self.ram {
            for a in lo as u32..hi {
                self.mem().set_ram(a as u16, ram[at]);
                at += 1;
            }
        }
        let s = self.st_mut();
        s.mech.tracks = tracks;
        s.fdc.tracks = mfm;
        s.mech.media += 1;
        s.fdc.media += 1;
        self.set_faults(|fs| fs.list = faults);
        self.cpu = cpu;
        (self.halted, self.calling) = (halted, calling);
        Ok(())
    }
}

impl Peer for Drive {
    /// The 1541's clock, the 1571's two and the 1581's.
    fn clocks(&self) -> Vec<u64> {
        self.model.clocks()
    }

    /// Attach the drive to `wires` as core `index`, its lines driven as they stand.
    fn connect(&mut self, wires: &Wires, index: u32) {
        self.connect_slot(wires, index, index - 1, false);
    }

    fn core(&mut self, index: u32) -> Box<dyn Core + '_> {
        Box::new(DriveCore {
            d: self,
            index,
            fence: None,
        })
    }

    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn stops(&self) -> bool {
        Drive::stops(self)
    }

    fn stopped(&self) -> bool {
        self.last_stop.is_some()
    }

    fn begin_run(&mut self) {
        self.last_stop = None;
    }

    fn end_run(&mut self) {
        if let (Some(_), Some((t, _))) = (&self.last_stop, self.parked) {
            self.st_mut().undo_stop(t);
        }
    }

    fn fork(&mut self) -> Result<Box<dyn Peer>, String> {
        Ok(Box::new(Drive::fork(self)?))
    }

    /// Attach as [`Peer::connect`] does, then put the device's state back as it stood.
    fn rejoin(&mut self, wires: &Wires, index: u32) {
        let dev = self.machine.save();
        self.connect(wires, index);
        self.machine.load(&dev);
    }

    fn canon(&mut self, out: &mut Vec<u8>) {
        Drive::canon(self, out);
    }
}

/// A [`Drive`] as a [`Core`].
pub struct DriveCore<'a> {
    d: &'a mut Drive,
    index: u32,
    fence: Option<(&'a Wires, u64)>,
}

impl DriveCore<'_> {
    fn run_loop(&mut self, until: u64, wires: Option<&Wires>) -> u64 {
        if self.d.stops() {
            self.run_with::<true>(until, wires)
        } else {
            self.run_with::<false>(until, wires)
        }
    }

    /// Run whole instructions while the next starts before `until` and the wires allow it;
    /// with `WATCH`, checking its watchpoints and breakpoints and stopping at an instruction
    /// start for a hit or a breakpoint.
    fn run_with<const WATCH: bool>(&mut self, until: u64, wires: Option<&Wires>) -> u64 {
        let d = &mut *self.d;
        let st = d.st;
        // SAFETY: the state is not otherwise borrowed while the drive runs.
        let tracing = unsafe { (*st).trace.is_some() };
        // SAFETY: owned by the drive.
        let mem = unsafe { &*d.mem };
        // SAFETY: as above; the faults do not change during the run.
        let mut hooks = FaultHooks(unsafe { &(*st).faults });
        let mut bus = mem.bus(&mut hooks);
        debug_assert!(!d.machine.steals());
        let mut dev = DevBus::new(&mut bus, &mut d.machine);
        let cpu = &mut d.cpu;
        let mut smc = d.smc.as_deref_mut();
        let wp: *mut Watchpoints = if WATCH {
            &mut **d.wp.get_or_insert_with(Box::default)
        } else {
            std::ptr::null_mut()
        };
        let probe = watch::Probe {
            mem,
            st,
            ram: &d.ram[..],
        };
        if WATCH {
            // SAFETY: between instructions nothing else holds the state.
            unsafe { (*st).wp = wp };
        }
        while cpu.cycles < until {
            if let Some(w) = wires {
                // SAFETY: between instructions nothing else holds the state.
                unsafe { (*st).outputs_due(cpu.cycles.saturating_sub(1)) };
                if !w.started(self.index, cpu.cycles) {
                    break;
                }
            }
            if d.halted {
                cpu.cycles += 1;
                continue;
            }
            if WATCH {
                let at = (cpu.cycles, cpu.pc);
                // SAFETY: the drive's watchpoints, which only this run reaches.
                let mut stop = unsafe { (*wp).start(at.0 as i64, at.1, d.parked == Some(at)) };
                if d.goal.is_some_and(|g| at.0 >= g.cycle) {
                    d.goal = None;
                    if stop.is_none() {
                        stop = Some(WpStop::Step {
                            pc: at.1,
                            cycle: at.0 as i64,
                            entered: d.entered,
                        });
                    }
                }
                if let Some(stop) = stop {
                    (d.last_stop, d.parked) = (Some(stop), Some(at));
                    // SAFETY: between instructions nothing else holds the state.
                    unsafe { (*st).drive_stop(at.0) };
                    break;
                }
                d.parked = None;
            }
            if d.history.enabled() {
                let bytes =
                    std::array::from_fn(|i| probe.peek(cpu.pc.wrapping_add(i as u16), cpu.cycles));
                let host_cycle = wires.map_or(cpu.cycles, |w| {
                    w.tick_of(self.index as usize, cpu.cycles) / w.ticks_per_cycle(0)
                });
                d.history.push(cpu, cpu.cycles, host_cycle, bytes, 0);
            }
            if tracing {
                // SAFETY: between instructions nothing else holds the state.
                let tr = unsafe { (*st).trace.as_mut().expect("tracing") };
                tr.inst.extend(cpu.cycles.to_le_bytes());
                tr.inst.extend(cpu.pc.to_le_bytes());
                tr.inst.extend([cpu.a, cpu.x, cpu.y, cpu.sp, cpu.p()]);
            }
            let op = smc
                .as_deref_mut()
                // SAFETY: between instructions nothing else holds the state.
                .map(|s| smc_decode(s, mem, unsafe { &*st }, cpu));
            // SAFETY: between instructions nothing else holds the state.
            unsafe { (*st).pc = cpu.pc as i64 };
            let cycles = if WATCH {
                cpu.step(&mut watch::WatchBus {
                    inner: &mut dev,
                    w: wp,
                    cpu: std::ptr::null(),
                    probe,
                })
            } else {
                cpu.step(&mut dev)
            };
            // Jennings leaves op zero for BRK and hardware entry. With no bus
            // steals BRK takes seven cycles, IRQ/NMI adds seven to an opcode.
            d.entered = cpu.op == 0 && cycles > 7;
            if let (Some(op), Some(s)) = (op, smc.as_deref_mut()) {
                smc_entered(s, op, cpu);
            }
            if d.calling && cpu.pc == RETURN_TRAP {
                d.halted = true;
                d.calling = false;
                // SAFETY: as above.
                unsafe { (*st).drive_halt(cpu.cycles - 1) };
            }
        }
        // SAFETY: the run is over.
        unsafe {
            (*st).pc = -1;
            (*st).wp = std::ptr::null_mut();
            (*st).flush(cpu.cycles.saturating_sub(1));
        }
        cpu.cycles
    }
}

/// Feed the instruction `cpu` is about to start to the smc trace; its opcode.
fn smc_decode(s: &mut Smc, mem: &FlatMemory, st: &State, cpu: &Cpu) -> u8 {
    let view = View {
        mem,
        st,
        spans: &s.spans,
        t: cpu.cycles,
    };
    s.tracer
        .decode(&view, cpu.pc, cpu.a, cpu.x, cpu.y, cpu.sp, false);
    view.peek(cpu.pc)
}

/// After the instruction of opcode `op`: a BRK, or an interrupt the step took after it,
/// enters its handler at `cpu`'s pc.
fn smc_entered(s: &mut Smc, op: u8, cpu: &Cpu) {
    if cpu.op == 0 && !cpu.jammed {
        s.tracer
            .enter(cpu.pc, if op == 0 { K_BRK } else { SMC_IRQ });
    }
}

impl Core for DriveCore<'_> {
    fn hz(&self) -> u64 {
        self.d.hz()
    }

    fn cycles(&self) -> u64 {
        let c = self.d.cpu.cycles;
        if let Some((w, until)) = self.fence {
            // Park this follower for the fenced step without advancing its CPU.
            if w.access_tick(self.index as usize, c + self.d.next_span() - 1) >= until {
                return standalone::FOREVER;
            }
        }
        c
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
