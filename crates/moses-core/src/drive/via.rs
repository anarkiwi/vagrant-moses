//! The MOS 6522 VIA: ports A and B with their data direction registers, the CA1/CA2 and
//! CB1/CB2 control lines as the PCR sets them, timers 1 and 2, the shift register's
//! latch, and IFR/IER with the IRQ output.
//!
//! Timers are kept as the cycles of their next events rather than counted per cycle, so a
//! VIA costs nothing between accesses. Writing T1C-H on cycle `w` loads the counter on
//! `w + 1`; it reads `N` there, reaches 0 on `w + N + 1` and shows `$FFFF` (setting the
//! flag) on `w + N + 2`, then reloads from the latch every `N + 2` cycles in both modes.
//! Timer 2 counts on past zero without reloading, flagging once per T2C-H write.

use crate::wire::Wire;

pub const NEVER: u64 = u64::MAX;

pub const IF_CA2: u8 = 0x01;
pub const IF_CA1: u8 = 0x02;
pub const IF_SR: u8 = 0x04;
pub const IF_CB2: u8 = 0x08;
pub const IF_CB1: u8 = 0x10;
pub const IF_T2: u8 = 0x20;
pub const IF_T1: u8 = 0x40;

pub const ORB: u8 = 0;
pub const ORA: u8 = 1;
pub const DDRB: u8 = 2;
pub const DDRA: u8 = 3;
pub const T1CL: u8 = 4;
pub const T1CH: u8 = 5;
pub const T1LL: u8 = 6;
pub const T1LH: u8 = 7;
pub const T2CL: u8 = 8;
pub const T2CH: u8 = 9;
pub const SR: u8 = 10;
pub const ACR: u8 = 11;
pub const PCR: u8 = 12;
pub const IFR: u8 = 13;
pub const IER: u8 = 14;
pub const ORA_NH: u8 = 15;

const ACR_PA_LATCH: u8 = 0x01;
const ACR_PB_LATCH: u8 = 0x02;
const ACR_T2_PULSES: u8 = 0x20;
const ACR_T1_FREE: u8 = 0x40;

/// One 6522.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Via {
    pub orb: u8,
    pub ora: u8,
    pub ddrb: u8,
    pub ddra: u8,
    pub sr: u8,
    pub acr: u8,
    pub pcr: u8,
    pub ifr: u8,
    pub ier: u8,
    t1l: u16,
    /// The next cycle timer 1 shows `$FFFF` on, past the last settle.
    t1u: u64,
    t1_armed: bool,
    t2l: u8,
    /// Timer 2 reads `t2_base - t` while it counts cycles.
    t2_base: u64,
    t2_frozen: u16,
    t2_irq: u64,
    ca1: bool,
    cb1: bool,
    ca2_hs: bool,
    cb2_hs: bool,
    pa_latch: u8,
    pb_latch: u8,
}

impl Via {
    /// A VIA as power-on leaves it at cycle `t`: registers clear, timers free.
    pub fn new(t: u64) -> Self {
        Via {
            orb: 0,
            ora: 0,
            ddrb: 0,
            ddra: 0,
            sr: 0,
            acr: 0,
            pcr: 0,
            ifr: 0,
            ier: 0,
            t1l: 0xFFFF,
            t1u: t + 0x10000,
            t1_armed: false,
            t2l: 0xFF,
            t2_base: t + 0xFFFF,
            t2_frozen: 0xFFFF,
            t2_irq: NEVER,
            ca1: true,
            cb1: true,
            ca2_hs: false,
            cb2_hs: false,
            pa_latch: 0xFF,
            pb_latch: 0xFF,
        }
    }

    /// RES on cycle `t`: every register but the timers' counters and latches and the shift
    /// register clears.
    pub fn reset(&mut self, t: u64) {
        self.settle(t);
        (self.orb, self.ora, self.ddrb, self.ddra) = (0, 0, 0, 0);
        (self.acr, self.pcr, self.ifr, self.ier) = (0, 0, 0, 0);
        self.t1_armed = false;
        self.t2_irq = NEVER;
        (self.ca2_hs, self.cb2_hs) = (false, false);
    }

    fn t1_period(&self) -> u64 {
        self.t1l as u64 + 2
    }

    /// The first cycle from `t` on that timer 1 shows `$FFFF`.
    fn t1_next(&self, t: u64) -> u64 {
        if t <= self.t1u {
            return self.t1u;
        }
        let p = self.t1_period();
        self.t1u + (t - self.t1u).div_ceil(p) * p
    }

    /// Timer 1's counter on cycle `t`.
    pub fn t1(&self, t: u64) -> u16 {
        let u = self.t1_next(t);
        if u == t {
            0xFFFF
        } else {
            (u - 1 - t) as u16
        }
    }

    /// Timer 2's counter on cycle `t`.
    pub fn t2(&self, t: u64) -> u16 {
        if self.acr & ACR_T2_PULSES != 0 {
            self.t2_frozen
        } else {
            self.t2_base.wrapping_sub(t) as u16
        }
    }

    fn t1_irq(&self) -> u64 {
        if self.acr & ACR_T1_FREE != 0 || self.t1_armed {
            self.t1u
        } else {
            NEVER
        }
    }

    /// Set the timer flags of every event up to cycle `t`.
    pub fn settle(&mut self, t: u64) {
        if self.t1_irq() <= t {
            self.ifr |= IF_T1;
            self.t1_armed = false;
        }
        if self.t1u <= t {
            self.t1u = self.t1_next(t + 1);
        }
        if self.t2_irq <= t {
            self.ifr |= IF_T2;
            self.t2_irq = NEVER;
        }
    }

    /// The next cycle a timer sets a flag that IER passes to IRQ.
    pub fn next_event(&self) -> u64 {
        let t1 = if self.ier & IF_T1 != 0 {
            self.t1_irq()
        } else {
            NEVER
        };
        let t2 = if self.ier & IF_T2 != 0 {
            self.t2_irq
        } else {
            NEVER
        };
        t1.min(t2)
    }

    /// The IRQ output: low while a flag IER enables is set.
    #[inline]
    pub fn irq(&self) -> bool {
        self.ifr & self.ier & 0x7F != 0
    }

    /// Port A's output pins: ORA where DDRA drives, pulled high elsewhere.
    pub fn pa_out(&self) -> u8 {
        self.ora | !self.ddra
    }

    /// Port B's output pins.
    pub fn pb_out(&self) -> u8 {
        self.orb | !self.ddrb
    }

    /// CA2's level: an input floats high; handshake mode is low from an ORA access until a
    /// CA1 edge; a pulse is not held.
    pub fn ca2_out(&self) -> bool {
        match self.pcr >> 1 & 7 {
            4 => !self.ca2_hs,
            6 => false,
            _ => true,
        }
    }

    /// CB2's level, as CA2's with ORB writes and CB1.
    pub fn cb2_out(&self) -> bool {
        match self.pcr >> 5 & 7 {
            4 => !self.cb2_hs,
            6 => false,
            _ => true,
        }
    }

    fn ca2_independent(&self) -> bool {
        self.pcr & 0x0A == 0x02
    }

    fn cb2_independent(&self) -> bool {
        self.pcr & 0xA0 == 0x20
    }

    /// CA1 at `level`, `pins` on port A as it changes.
    pub fn set_ca1(&mut self, level: bool, pins: u8) {
        if level == self.ca1 {
            return;
        }
        self.ca1 = level;
        if level == (self.pcr & 0x01 != 0) {
            self.ifr |= IF_CA1;
            self.pa_latch = pins;
            if self.pcr & 0x0E == 0x08 {
                self.ca2_hs = false;
            }
        }
    }

    /// CA1 rests at `level`, no edge seen.
    pub fn init_ca1(&mut self, level: bool) {
        self.ca1 = level;
    }

    /// A short low pulse on CA1: both its edges.
    pub fn pulse_ca1(&mut self, pins: u8) {
        let level = self.ca1;
        self.set_ca1(!level, pins);
        self.set_ca1(level, pins);
    }

    /// CB1 at `level`, `pins` on port B as it changes.
    pub fn set_cb1(&mut self, level: bool, pins: u8) {
        if level == self.cb1 {
            return;
        }
        self.cb1 = level;
        if level == (self.pcr & 0x10 != 0) {
            self.ifr |= IF_CB1;
            self.pb_latch = pins;
            if self.pcr & 0xE0 == 0x80 {
                self.cb2_hs = false;
            }
        }
    }

    fn port_a(&self, pins: u8) -> u8 {
        let p = if self.acr & ACR_PA_LATCH != 0 {
            self.pa_latch
        } else {
            pins
        };
        self.ora & self.ddra | p & !self.ddra
    }

    fn port_b(&self, pins: u8) -> u8 {
        let p = if self.acr & ACR_PB_LATCH != 0 {
            self.pb_latch
        } else {
            pins
        };
        self.orb & self.ddrb | p & !self.ddrb
    }

    fn ora_access(&mut self) {
        self.ifr &= !(IF_CA1 | if self.ca2_independent() { 0 } else { IF_CA2 });
        if self.pcr & 0x0C == 0x08 {
            self.ca2_hs = true;
        }
    }

    fn orb_access(&mut self, write: bool) {
        self.ifr &= !(IF_CB1 | if self.cb2_independent() { 0 } else { IF_CB2 });
        if write && self.pcr & 0xC0 == 0x80 {
            self.cb2_hs = true;
        }
    }

    /// A read of register `reg` on cycle `t`, `pins` the input pins of the port it reads.
    pub fn read(&mut self, reg: u8, t: u64, pins: u8) -> u8 {
        self.settle(t);
        match reg & 15 {
            ORB => {
                self.orb_access(false);
                self.port_b(pins)
            }
            ORA => {
                self.ora_access();
                self.port_a(pins)
            }
            ORA_NH => self.port_a(pins),
            DDRB => self.ddrb,
            DDRA => self.ddra,
            T1CL => {
                self.ifr &= !IF_T1;
                self.t1(t) as u8
            }
            T1CH => (self.t1(t) >> 8) as u8,
            T1LL => self.t1l as u8,
            T1LH => (self.t1l >> 8) as u8,
            T2CL => {
                self.ifr &= !IF_T2;
                self.t2(t) as u8
            }
            T2CH => (self.t2(t) >> 8) as u8,
            SR => {
                self.ifr &= !IF_SR;
                self.sr
            }
            ACR => self.acr,
            PCR => self.pcr,
            IFR => self.ifr | if self.irq() { 0x80 } else { 0 },
            _ => self.ier | 0x80,
        }
    }

    /// What a read of `reg` on cycle `t` would give, changing nothing.
    pub fn peek(&self, reg: u8, t: u64, pins: u8) -> u8 {
        let mut v = self.clone();
        v.read(reg, t, pins)
    }

    /// Timer 1 continues its count with the latch as it is up to cycle `t`.
    fn t1_relatch(&mut self, t: u64) {
        self.t1u = self.t1_next(t);
    }

    /// A write of `v` to register `reg` on cycle `t`.
    pub fn write(&mut self, reg: u8, v: u8, t: u64) {
        self.settle(t);
        match reg & 15 {
            ORB => {
                self.orb = v;
                self.orb_access(true);
            }
            ORA => {
                self.ora = v;
                self.ora_access();
            }
            ORA_NH => self.ora = v,
            DDRB => self.ddrb = v,
            DDRA => self.ddra = v,
            T1CL | T1LL => {
                self.t1_relatch(t);
                self.t1l = self.t1l & 0xFF00 | v as u16;
            }
            T1CH => {
                self.t1l = (v as u16) << 8 | self.t1l & 0xFF;
                self.t1u = t + self.t1_period();
                self.t1_armed = true;
                self.ifr &= !IF_T1;
            }
            T1LH => {
                self.t1_relatch(t);
                self.t1l = (v as u16) << 8 | self.t1l & 0xFF;
                self.ifr &= !IF_T1;
            }
            T2CL => self.t2l = v,
            T2CH => {
                let n = (v as u16) << 8 | self.t2l as u16;
                if self.acr & ACR_T2_PULSES != 0 {
                    self.t2_frozen = n;
                    self.t2_irq = NEVER;
                } else {
                    self.t2_base = t + 1 + n as u64;
                    self.t2_irq = self.t2_base + 1;
                }
                self.ifr &= !IF_T2;
            }
            SR => {
                self.sr = v;
                self.ifr &= !IF_SR;
            }
            ACR => {
                self.t1_relatch(t);
                if (self.acr ^ v) & ACR_T2_PULSES != 0 {
                    if v & ACR_T2_PULSES != 0 {
                        self.t2_frozen = self.t2(t);
                    } else {
                        self.t2_base = t + self.t2_frozen as u64;
                    }
                    self.t2_irq = NEVER;
                }
                self.acr = v;
            }
            PCR => self.pcr = v,
            IFR => self.ifr &= !(v & 0x7F),
            _ => {
                if v & 0x80 != 0 {
                    self.ier |= v & 0x7F;
                } else {
                    self.ier &= !v & 0x7F;
                }
            }
        }
    }

    pub const SAVE_LEN: usize = 9 + 2 + 8 + 1 + 1 + 8 + 2 + 8 + 6;

    pub fn save(&self, out: &mut Vec<u8>) {
        [
            self.orb, self.ora, self.ddrb, self.ddra, self.sr, self.acr, self.pcr, self.ifr,
            self.ier,
        ]
        .put(out);
        self.t1l.put(out);
        self.t1u.put(out);
        self.t1_armed.put(out);
        self.t2l.put(out);
        self.t2_base.put(out);
        self.t2_frozen.put(out);
        self.t2_irq.put(out);
        [self.ca1, self.cb1, self.ca2_hs, self.cb2_hs].put(out);
        [self.pa_latch, self.pb_latch].put(out);
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        [
            self.orb, self.ora, self.ddrb, self.ddra, self.sr, self.acr, self.pcr, self.ifr,
            self.ier,
        ] = Wire::take(r);
        self.t1l = u16::take(r);
        self.t1u = u64::take(r);
        self.t1_armed = bool::take(r);
        self.t2l = u8::take(r);
        self.t2_base = u64::take(r);
        self.t2_frozen = u16::take(r);
        self.t2_irq = u64::take(r);
        [self.ca1, self.cb1, self.ca2_hs, self.cb2_hs] = Wire::take(r);
        [self.pa_latch, self.pb_latch] = Wire::take(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t1_one_shot_counts_and_flags_once() {
        let mut v = Via::new(0);
        v.write(T1CL, 0x10, 100);
        v.write(T1CH, 0x00, 104);
        assert_eq!(v.t1(105), 0x10);
        assert_eq!(v.t1(105 + 0x10), 0);
        assert_eq!(v.t1(106 + 0x10), 0xFFFF);
        v.settle(105 + 0x10);
        assert_eq!(v.ifr & IF_T1, 0);
        v.settle(106 + 0x10);
        assert_ne!(v.ifr & IF_T1, 0);
        assert_eq!(v.read(T1CL, 107 + 0x10, 0), 0x10);
        assert_eq!(v.ifr & IF_T1, 0);
        v.settle(10_000);
        assert_eq!(v.ifr & IF_T1, 0);
    }

    #[test]
    fn t1_free_run_period_is_latch_plus_two() {
        let mut v = Via::new(0);
        v.write(ACR, ACR_T1_FREE, 0);
        v.write(IER, 0x80 | IF_T1, 0);
        v.write(T1CL, 4, 0);
        v.write(T1CH, 0, 1);
        assert_eq!(v.next_event(), 7);
        let seen: Vec<u16> = (2..15).map(|t| v.t1(t)).collect();
        assert_eq!(seen, [4, 3, 2, 1, 0, 0xFFFF, 4, 3, 2, 1, 0, 0xFFFF, 4]);
        v.settle(7);
        assert!(v.irq());
        v.write(IFR, IF_T1, 8);
        assert!(!v.irq());
        assert_eq!(v.next_event(), 13);
        v.write(T1LL, 0, 9);
        assert_eq!(v.t1(10), 2);
        assert_eq!(v.t1(13), 0xFFFF);
        assert_eq!(v.t1(14), 0);
        assert_eq!(v.t1(15), 0xFFFF);
    }

    #[test]
    fn t2_one_shot_and_pulse_mode() {
        let mut v = Via::new(0);
        v.write(T2CL, 3, 0);
        v.write(T2CH, 0, 10);
        assert_eq!(v.t2(11), 3);
        assert_eq!(v.t2(15), 0xFFFF);
        v.settle(14);
        assert_eq!(v.ifr & IF_T2, 0);
        v.settle(15);
        assert_ne!(v.ifr & IF_T2, 0);
        assert_eq!(v.read(T2CL, 16, 0), 0xFE);
        assert_eq!(v.ifr & IF_T2, 0);
        v.write(ACR, ACR_T2_PULSES, 20);
        let frozen = v.t2(20);
        assert_eq!(v.t2(500), frozen);
        v.write(ACR, 0, 500);
        assert_eq!(v.t2(501), frozen.wrapping_sub(1));
    }

    #[test]
    fn ports_ddr_and_flags() {
        let mut v = Via::new(0);
        v.write(DDRB, 0x0F, 0);
        v.write(ORB, 0xA5, 0);
        assert_eq!(v.read(ORB, 1, 0x30), 0x35);
        assert_eq!(v.pb_out(), 0xF5);
        v.write(DDRA, 0xF0, 0);
        v.write(ORA, 0x5A, 0);
        assert_eq!(v.read(ORA_NH, 1, 0x0C), 0x5C);
        v.write(PCR, 0x01, 2);
        v.set_ca1(false, 0);
        assert_eq!(v.ifr, 0);
        v.set_ca1(true, 0x03);
        assert_eq!(v.ifr, IF_CA1);
        v.write(IER, 0x80 | IF_CA1, 3);
        assert!(v.irq());
        assert_eq!(v.read(IFR, 3, 0), 0x80 | IF_CA1);
        assert_eq!(v.read(IER, 3, 0), 0x80 | IF_CA1);
        v.write(ACR, ACR_PA_LATCH, 4);
        assert_eq!(v.read(ORA, 4, 0xFF), 0x53);
        assert!(!v.irq());
        v.write(IER, IF_CA1, 5);
        assert_eq!(v.ier, 0);
    }

    #[test]
    fn control_lines_follow_the_pcr() {
        let mut v = Via::new(0);
        assert!(v.ca2_out() && v.cb2_out());
        v.write(PCR, 0xEE, 0);
        assert!(v.ca2_out() && v.cb2_out());
        v.write(PCR, 0xCC, 0);
        assert!(!v.ca2_out() && !v.cb2_out());
        v.write(PCR, 0x88, 0);
        v.write(ORA, 0, 1);
        v.write(ORB, 0, 1);
        assert!(!v.ca2_out() && !v.cb2_out());
        v.pulse_ca1(0);
        v.set_cb1(false, 0);
        assert!(v.ca2_out() && v.cb2_out());
        assert_eq!(v.ifr & (IF_CA1 | IF_CB1), IF_CA1 | IF_CB1);
        v.read(ORB, 2, 0);
        assert_eq!(v.ifr & IF_CB1, 0);
        v.write(PCR, 0x22, 3);
        v.ifr = IF_CA2 | IF_CB2;
        v.read(ORA, 3, 0);
        v.read(ORB, 3, 0);
        assert_eq!(v.ifr, IF_CA2 | IF_CB2);
    }

    #[test]
    fn save_load_and_reset() {
        let mut v = Via::new(0);
        v.write(T1CL, 9, 0);
        v.write(T1CH, 1, 1);
        v.write(SR, 0x42, 1);
        v.write(IER, 0xFF, 1);
        let mut out = Vec::new();
        v.save(&mut out);
        assert_eq!(out.len(), Via::SAVE_LEN);
        let mut w = Via::new(5);
        w.load(&mut &out[..]);
        assert_eq!(v, w);
        assert_eq!(w.peek(SR, 2, 0), 0x42);
        w.reset(3);
        assert_eq!((w.ier, w.acr, w.sr), (0, 0, 0x42));
    }
}
