//! A SID as the bus sees it: the write log, the data-bus value a read of an unreadable
//! register returns, and optionally a libresidfp chip ([`Chip`]) for `$19-$1C`.
//!
//! Bus value rule and constants: libresidfp `SID.cpp` (`BUS_TTL_6581`, `BUS_TTL_8580`,
//! `SID::read`, `SID::write`) and `SID.h` (`ageBusValue`). A write, and a read of a readable
//! register (`$19-$1C`), set the value and its time to live; reading any other register
//! halves the time left; the value becomes 0 once the time has run out.

use std::cell::UnsafeCell;

use crate::residfp::Chip;
use crate::wire::Wire;

pub const REGS: usize = 32;
pub const OSC3: u8 = 0x1B;
const BUS_TTL_6581: i64 = 0x01d00;
const BUS_TTL_8580: i64 = 0xa2000;

/// A write as logged: `(cycle, register, value)`.
pub type Write = (i64, u8, u8);

pub fn readable(reg: u8) -> bool {
    (0x19..=0x1C).contains(&reg)
}

pub struct SidState {
    ttl_model: i64,
    pub writes: Vec<Write>,
    pub sources: Option<Vec<i32>>,
    pub pcs: Option<Vec<i32>>,
    pub rows: Vec<Write>,
    /// Whether `rows` is kept.
    pub keep_rows: bool,
    pub last: [u8; REGS],
    bus: u8,
    ttl: i64,
    clock: i64,
    /// The chip answering `$19-$1C`; without one the host answers them.
    pub chip: Option<Chip>,
}

impl SidState {
    pub fn new(is_8580: bool) -> Self {
        SidState {
            ttl_model: if is_8580 { BUS_TTL_8580 } else { BUS_TTL_6581 },
            writes: Vec::new(),
            pcs: None,
            sources: None,
            rows: Vec::new(),
            keep_rows: true,
            last: [0; REGS],
            bus: 0,
            ttl: 0,
            clock: 0,
            chip: None,
        }
    }

    /// A state whose `$19-$1C` reads a libresidfp chip of the same model answers.
    pub fn with_chip(is_8580: bool) -> Self {
        SidState {
            chip: Some(Chip::new(is_8580)),
            ..SidState::new(is_8580)
        }
    }

    fn age(&mut self, cycle: i64) {
        let elapsed = cycle - std::mem::replace(&mut self.clock, cycle);
        if self.ttl != 0 {
            self.ttl -= elapsed;
            if self.ttl <= 0 {
                self.bus = 0;
                self.ttl = 0;
            }
        }
    }

    fn drive(&mut self, value: u8) {
        self.bus = value;
        self.ttl = self.ttl_model;
    }

    /// Log a write; `rows` keeps those that change the register (when kept).
    pub fn write(&mut self, cycle: i64, reg: u8, value: u8) {
        self.write_at(cycle, reg, value, -1)
    }

    pub fn clear_writes(&mut self) {
        self.writes.clear();
        if let Some(pcs) = &mut self.pcs {
            pcs.clear();
            if let Some(sources) = &mut self.sources {
                sources.clear();
            }
        }
    }

    pub fn write_at(&mut self, cycle: i64, reg: u8, value: u8, pc: i32) {
        self.write_from(cycle, reg, value, pc, -1)
    }

    pub fn write_from(&mut self, cycle: i64, reg: u8, value: u8, pc: i32, source: i32) {
        if let Some(sources) = &mut self.sources {
            sources.push(source);
        }
        if let Some(pcs) = &mut self.pcs {
            pcs.push(pc);
        }
        self.age(cycle);
        self.drive(value);
        self.writes.push((cycle, reg, value));
        if let Some(chip) = self.chip.as_mut() {
            chip.write(cycle, reg, value);
        }
        let last = &mut self.last[reg as usize % REGS];
        if std::mem::replace(last, value) != value && self.keep_rows {
            self.rows.push((cycle, reg, value));
        }
    }

    /// The bus value for a register the chip does not drive, the chip's value for a readable
    /// one when there is a chip, else `None` (the host answers and [`Self::settle`]s it).
    pub fn peek(&mut self, cycle: i64, reg: u8) -> Option<u8> {
        if readable(reg) {
            let v = self.chip.as_mut()?.read(cycle, reg);
            self.settle(cycle, v);
            return Some(v);
        }
        self.age(cycle);
        self.ttl /= 2;
        Some(self.bus)
    }

    /// What [`Self::peek`] would return, without its effect on the bus value.
    pub fn inspect(&mut self, cycle: i64, reg: u8) -> Option<u8> {
        if readable(reg) {
            return Some(self.chip.as_mut()?.inspect(cycle, reg));
        }
        Some(self.bus_at(cycle).0)
    }

    pub fn is_8580(&self) -> bool {
        self.ttl_model == BUS_TTL_8580
    }

    /// The bus value and its time to live at `cycle`: `(0, 0)` once it has decayed. A value
    /// whose time a read halved to 0 stays.
    pub fn bus_at(&self, cycle: i64) -> (u8, i64) {
        let ttl = self.ttl - (cycle - self.clock);
        if self.ttl == 0 {
            (self.bus, 0)
        } else if ttl <= 0 {
            (0, 0)
        } else {
            (self.bus, ttl)
        }
    }

    /// What a later read of a register other than `$19-$1C` depends on at `cycle`: the
    /// model, the bus value and its time to live.
    pub fn canon_bus(&self, cycle: i64) -> Vec<u8> {
        let (bus, ttl) = self.bus_at(cycle);
        let mut out = vec![self.is_8580() as u8, bus];
        out.extend(ttl.to_le_bytes());
        out
    }

    /// Everything a later read of this SID can depend on at `cycle`, as canonical bytes: the
    /// model, the bus value and its time to live, then the chip's state (when there is one).
    pub fn canon(&mut self, cycle: i64) -> Vec<u8> {
        let mut out = self.canon_bus(cycle);
        if let Some(chip) = self.chip.as_mut() {
            out.extend(chip.canon(cycle));
        }
        out
    }

    /// This state with empty write logs: the bus value and register values carry over.
    pub fn fork(&self) -> Self {
        SidState {
            ttl_model: self.ttl_model,
            writes: Vec::new(),
            rows: Vec::new(),
            sources: self.sources.as_ref().map(|_| Vec::new()),
            pcs: self.pcs.as_ref().map(|_| Vec::new()),
            keep_rows: self.keep_rows,
            last: self.last,
            bus: self.bus,
            ttl: self.ttl,
            clock: self.clock,
            chip: self.chip.clone(),
        }
    }

    /// The bytes [`SidState::save`] writes.
    pub fn save_len(&self) -> usize {
        1 + 8 + 8 + REGS + self.chip.as_ref().map_or(0, |c| c.save_len())
    }

    /// The bus value, its time to live and clock, the last value of each register and the
    /// chip at `cycle`, as bytes (the write logs are not kept).
    pub fn save(&mut self, cycle: i64, out: &mut Vec<u8>) {
        self.bus.put(out);
        self.ttl.put(out);
        self.clock.put(out);
        self.last.put(out);
        if let Some(chip) = self.chip.as_mut() {
            chip.save(cycle, out);
        }
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        self.bus = u8::take(r);
        self.ttl = i64::take(r);
        self.clock = i64::take(r);
        self.last = Wire::take(r);
        if let Some(chip) = self.chip.as_mut() {
            chip.load(r);
        }
    }

    /// The byte the chip drove for a readable register.
    pub fn settle(&mut self, cycle: i64, value: u8) {
        self.age(cycle);
        self.drive(value);
    }
}

/// A [`SidState`] shared between the machine and its Python owner.
pub struct SidShared(UnsafeCell<SidState>);

// SAFETY: callers of `state` serialise all access (the GIL, and the run claim of the
// machine that owns the device).
unsafe impl Sync for SidShared {}
unsafe impl Send for SidShared {}

impl From<SidState> for SidShared {
    fn from(state: SidState) -> Self {
        SidShared(UnsafeCell::new(state))
    }
}

impl SidShared {
    pub fn new(is_8580: bool) -> Self {
        SidState::new(is_8580).into()
    }

    /// # Safety
    /// No other reference to the state may be live or used while the result is.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn state(&self) -> &mut SidState {
        &mut *self.0.get()
    }

    /// # Safety
    /// No mutable reference to the state may be live or used while the result is.
    pub unsafe fn view(&self) -> &SidState {
        &*self.0.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_value_decays_and_halves() {
        let mut s = SidState::new(false);
        s.write(10, 3, 0xAB);
        assert_eq!(s.peek(11, 0), Some(0xAB));
        assert_eq!(s.ttl, BUS_TTL_6581 / 2 - 1);
        assert_eq!(s.peek(10 + BUS_TTL_6581 / 2, 0x1D), Some(0));
        assert_eq!(s.peek(20_000, 4), Some(0));
    }

    #[test]
    fn inspecting_reads_the_bus_without_ageing_it() {
        for (is_8580, at) in [(false, 1), (false, 0x1CFF), (false, 0x1D00), (true, 0x1D00)] {
            let mut s = SidState::with_chip(is_8580);
            s.write(10, 3, 0xAB);
            for reg in 0..REGS as u8 {
                assert_eq!(s.inspect(10 + at, reg), s.fork().peek(10 + at, reg));
            }
            assert_eq!((s.ttl, s.clock), (s.ttl_model, 10));
        }
        assert_eq!(SidState::new(false).inspect(0, 0x1B), None);
    }

    #[test]
    fn a_value_halved_to_no_time_stays() {
        let mut s = SidState::new(false);
        s.write(0, 3, 0xAB);
        let mut t = 0;
        while s.ttl != 0 {
            t += s.ttl - 1;
            s.peek(t, 0);
        }
        assert_eq!(s.bus_at(t + 9), (0xAB, 0));
        assert_eq!(s.inspect(t + 9, 0), s.peek(t + 9, 0));
    }

    #[test]
    fn readable_registers_are_left_to_the_chip() {
        let mut s = SidState::new(true);
        assert_eq!(s.peek(5, 0x1B), None);
        s.settle(5, 0x55);
        assert_eq!(s.peek(6, 0x1F), Some(0x55));
        assert_eq!(s.peek(5 + BUS_TTL_8580, 0), Some(0));
    }

    #[test]
    fn fork_keeps_the_bus_and_drops_the_logs() {
        let mut s = SidState::new(false);
        s.write(10, 3, 0xAB);
        let mut f = s.fork();
        assert!(f.writes.is_empty() && f.rows.is_empty());
        assert_eq!(f.last, s.last);
        assert_eq!(f.peek(11, 0), s.peek(11, 0));
        f.write(12, 3, 0xAC);
        assert_eq!(s.writes.len(), 1);
    }

    #[test]
    fn rows_are_the_changed_writes() {
        let mut s = SidState::new(false);
        for (c, v) in [(1, 0), (2, 5), (3, 5), (4, 0)] {
            s.write(c, 7, v);
        }
        assert_eq!(s.writes.len(), 4);
        assert_eq!(s.rows, vec![(2, 7, 5), (4, 7, 0)]);
    }
}
