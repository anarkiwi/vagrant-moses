//! The 1571's MOS 6526 and the 1581's 8520: timers A and B, the serial port, FLAG and the
//! interrupt control register, in drive cycles (nybulah's `sim.Cia` and `Cia8520`).
//!
//! Timer A counts down from `c0` at cycle `t0` while CRA bit 0 runs it, underflowing every
//! `latch + 1` cycles and reloading (or stopping, in one-shot mode). In output mode an SDR
//! byte starts at the first underflow after it is written (`u1`): CNT falls at
//! `u1 + 2kP` with bit `7 - k` on SP and rises `P` later, the eighth rise setting ICR bit 3.
//! `delay` (nybulah's `Cia.delay`) puts a byte's start at the first underflow after `c +
//! delay` instead, the chip-to-chip spread in the serial port's start latency, for a byte
//! written to an idle shifter or pending when CRA turns output on; a byte following another
//! still starts 16 periods after it. In input mode each rising CNT shifts SP in. FLAG sets
//! ICR bit 4. The ports read their input pins where DDR is 0; TOD only holds what is
//! written.

use crate::wire::Wire;

use super::via::NEVER;

pub const CRA_START: u8 = 0x01;
pub const CRA_ONESHOT: u8 = 0x08;
pub const CRA_LOAD: u8 = 0x10;
pub const CRA_SPOUT: u8 = 0x40;
pub const CRB_INMODE: u8 = 0x60;
pub const ICR_TA: u8 = 0x01;
pub const ICR_TB: u8 = 0x02;
pub const ICR_SP: u8 = 0x08;
pub const ICR_FLAG: u8 = 0x10;
pub const ICR_IR: u8 = 0x80;
const INMODE_TA: u8 = 0x40;

/// One 6526; times are drive cycles, `-1` (as `i64`) where nybulah has none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cia {
    pub regs: [u8; 16],
    pub cra: u8,
    pub crb: u8,
    pub latch: u16,
    t0: u64,
    c0: u16,
    pub mask: u8,
    pub flags: u8,
    ticr: u64,
    pub sdr: u8,
    sr: u8,
    bits: u8,
    u1: i64,
    out: u8,
    pend: i16,
    sp: u8,
    tb_latch: u16,
    tb_t0: u64,
    tb_c0: u16,
    /// Cycles of start latency before the first underflow a byte waits for; kept by reset.
    pub delay: u64,
}

impl Default for Cia {
    fn default() -> Self {
        Cia {
            regs: [0; 16],
            cra: 0,
            crb: 0,
            latch: 0xFFFF,
            t0: 0,
            c0: 0xFFFF,
            mask: 0,
            flags: 0,
            ticr: 0,
            sdr: 0,
            sr: 0,
            bits: 0,
            u1: -1,
            out: 0,
            pend: -1,
            sp: 1,
            tb_latch: 0xFFFF,
            tb_t0: 0,
            tb_c0: 0xFFFF,
            delay: 0,
        }
    }
}

impl Cia {
    /// RES on cycle `t`: timers stopped at `$FFFF`, serial input, no flags.
    pub fn reset(&mut self, t: u64) {
        *self = Cia {
            t0: t,
            ticr: t,
            tb_t0: t,
            delay: self.delay,
            ..Cia::default()
        };
    }

    fn running(&self) -> bool {
        self.cra & CRA_START != 0
    }

    fn period(&self) -> u64 {
        self.latch as u64 + 1
    }

    fn first(&self) -> u64 {
        self.t0 + self.c0 as u64 + 1
    }

    /// The first timer A underflow after cycle `c`, the timer running.
    fn next_uf(&self, c: u64) -> u64 {
        let first = self.first();
        if c < first {
            first
        } else if self.cra & CRA_ONESHOT != 0 {
            NEVER
        } else {
            first + ((c - first) / self.period() + 1) * self.period()
        }
    }

    /// Timer A's count on cycle `c`.
    pub fn counter(&self, c: u64) -> u16 {
        let first = self.first();
        if !self.running() {
            self.c0
        } else if c < first {
            self.c0.wrapping_sub(c.wrapping_sub(self.t0) as u16)
        } else if self.cra & CRA_ONESHOT != 0 {
            self.latch
        } else {
            self.latch - ((c - first) % self.period()) as u16
        }
    }

    fn advance(&self, c: u64) -> (i64, u8, i16, u8, u32) {
        let (mut u1, mut out, mut pend, mut sp, mut done) =
            (self.u1, self.out, self.pend, self.sp, 0);
        let p = self.period() as i64;
        while u1 >= 0 && u1 + 15 * p <= c as i64 {
            sp = out & 1;
            done += 1;
            if pend >= 0 {
                (u1, out, pend) = (u1 + 16 * p, pend as u8, -1);
            } else {
                u1 = -1;
            }
        }
        (u1, out, pend, sp, done)
    }

    /// Run the shifter, the timers and their flags up to cycle `c`.
    pub fn settle(&mut self, c: u64) {
        let (u1, out, pend, sp, done) = self.advance(c);
        (self.u1, self.out, self.pend, self.sp) = (u1, out, pend, sp);
        if done > 0 {
            self.flags |= ICR_SP;
        }
        self.tb_settle(c);
        if self.running() && self.next_uf(self.ticr) <= c {
            self.flags |= ICR_TA;
        }
        if self.running() && self.cra & CRA_ONESHOT != 0 && self.first() <= c {
            self.cra &= !CRA_START;
            (self.t0, self.c0) = (c, self.latch);
        }
        self.ticr = c;
    }

    fn ta_underflows(&self, a: u64, c: u64) -> u64 {
        if !self.running() {
            return 0;
        }
        let first = self.first();
        let upto = |x: u64| {
            if x < first {
                0
            } else if self.cra & CRA_ONESHOT != 0 {
                1
            } else {
                (x - first) / self.period() + 1
            }
        };
        upto(c) - upto(a)
    }

    /// The cycle timer B next underflows on, as [`Cia::tb_settle`] counts it.
    fn tb_next(&self) -> u64 {
        match self.crb & CRB_INMODE {
            0 => self.tb_t0 + self.tb_c0 as u64 + 1,
            INMODE_TA if self.running() => {
                let first = self.first();
                let before = if self.tb_t0 < first {
                    0
                } else if self.cra & CRA_ONESHOT != 0 {
                    1
                } else {
                    (self.tb_t0 - first) / self.period() + 1
                };
                let n = before + self.tb_c0 as u64;
                if self.cra & CRA_ONESHOT != 0 {
                    if n == 0 {
                        first
                    } else {
                        NEVER
                    }
                } else {
                    first + n * self.period()
                }
            }
            _ => NEVER,
        }
    }

    fn tb_settle(&mut self, c: u64) {
        if self.crb & CRA_START != 0 {
            let m = match self.crb & CRB_INMODE {
                0 => c - self.tb_t0,
                INMODE_TA => self.ta_underflows(self.tb_t0, c),
                _ => 0,
            };
            if m > self.tb_c0 as u64 {
                self.flags |= ICR_TB;
                if self.crb & CRA_ONESHOT != 0 {
                    self.crb &= !CRA_START;
                    self.tb_c0 = self.tb_latch;
                } else {
                    let p = self.tb_latch as u64 + 1;
                    self.tb_c0 = self.tb_latch - ((m - self.tb_c0 as u64 - 1) % p) as u16;
                }
            } else {
                self.tb_c0 -= m as u16;
            }
        }
        self.tb_t0 = c;
    }

    /// CNT and SP as the chip drives them on cycle `c`.
    pub fn levels(&self, c: u64) -> (bool, bool) {
        let (u1, out, _, sp, _) = self.advance(c);
        if u1 < 0 || (c as i64) < u1 {
            return (true, sp != 0);
        }
        let k = (c as i64 - u1) / self.period() as i64;
        (k & 1 != 0, out >> (7 - (k >> 1)) & 1 != 0)
    }

    /// Whether the chip drives CNT and SP out (output mode).
    pub fn sending(&self) -> bool {
        self.cra & CRA_SPOUT != 0
    }

    /// The next cycle after `c` that CNT or SP may change on, sending.
    pub fn next_change(&self, c: u64) -> u64 {
        if !self.sending() || self.u1 < 0 {
            return NEVER;
        }
        let (u1, p) = (self.u1 as u64, self.period());
        if c < u1 {
            return u1;
        }
        let m = (c - u1) / p + 1;
        if m <= 15 {
            u1 + m * p
        } else if self.pend >= 0 {
            u1 + 16 * p
        } else {
            NEVER
        }
    }

    /// A rising CNT in input mode, SP at `sp`.
    pub fn edge(&mut self, sp: bool) {
        if self.sending() {
            return;
        }
        self.sr = self.sr << 1 | sp as u8;
        self.bits += 1;
        if self.bits == 8 {
            self.bits = 0;
            self.sdr = self.sr;
            self.flags |= ICR_SP;
        }
    }

    /// Whether the IRQ output is low: a flagged source its mask enables.
    pub fn irq(&self) -> bool {
        self.flags & self.mask & 0x1F != 0
    }

    /// The next cycle a flag the mask enables may be set.
    pub fn next_event(&self) -> u64 {
        let mut e = NEVER;
        if self.mask & ICR_TA != 0 && self.running() {
            e = e.min(self.next_uf(self.ticr));
        }
        if self.mask & ICR_SP != 0 && self.u1 >= 0 {
            e = e.min(self.u1 as u64 + 15 * self.period());
        }
        if self.mask & ICR_TB != 0 && self.crb & CRA_START != 0 {
            e = e.min(self.tb_next());
        }
        e
    }

    fn port(&self, reg: usize) -> u8 {
        self.port_in(reg as u8, 0xFF)
    }

    /// Port `reg` (0 or 1) as read with `pins` on its inputs.
    pub fn port_in(&self, reg: u8, pins: u8) -> u8 {
        let reg = (reg & 1) as usize;
        let ddr = self.regs[reg + 2];
        self.regs[reg] & ddr | pins & !ddr
    }

    /// Port `reg`'s pins: outputs as latched, inputs pulled high.
    pub fn port_pins(&self, reg: u8) -> u8 {
        self.port_in(reg, 0xFF)
    }

    /// A falling FLAG: ICR bit 4.
    pub fn flag(&mut self) {
        self.flags |= ICR_FLAG;
    }

    /// A read of register `reg` on cycle `c`.
    pub fn read(&mut self, reg: u8, c: u64) -> u8 {
        let reg = (reg & 15) as usize;
        match reg {
            0 | 1 => self.port(reg),
            4 | 5 => (self.counter(c) >> (8 * (reg - 4))) as u8,
            6 | 7 => {
                self.tb_settle(c);
                (self.tb_c0 >> (8 * (reg - 6))) as u8
            }
            12 => {
                self.settle(c);
                self.sdr
            }
            13 => {
                self.settle(c);
                let v = self.flags | if self.irq() { ICR_IR } else { 0 };
                self.flags = 0;
                v
            }
            14 => self.cra,
            15 => self.crb,
            _ => self.regs[reg],
        }
    }

    /// What a read of `reg` on cycle `c` would give, changing nothing.
    pub fn peek(&self, reg: u8, c: u64) -> u8 {
        self.clone().read(reg, c)
    }

    /// A write of `v` to register `reg` on cycle `c`.
    pub fn write(&mut self, reg: u8, v: u8, c: u64) {
        let reg = (reg & 15) as usize;
        if (4..=7).contains(&reg) || reg == 15 {
            self.tb_settle(c);
        }
        match reg {
            4 => self.latch = self.latch & 0xFF00 | v as u16,
            5 => {
                self.latch = self.latch & 0xFF | (v as u16) << 8;
                if !self.running() {
                    (self.t0, self.c0) = (c, self.latch);
                }
            }
            6 => self.tb_latch = self.tb_latch & 0xFF00 | v as u16,
            7 => {
                self.tb_latch = self.tb_latch & 0xFF | (v as u16) << 8;
                if self.crb & CRA_START == 0 {
                    self.tb_c0 = self.tb_latch;
                }
            }
            12 => {
                self.settle(c);
                self.sdr = v;
                if self.sending() {
                    self.load_sdr(v, c);
                }
            }
            13 => {
                let m = v & 0x7F;
                self.mask = if v & 0x80 != 0 {
                    self.mask | m
                } else {
                    self.mask & !m
                };
            }
            14 => self.control(v, c),
            15 => {
                if v & CRA_LOAD != 0 {
                    self.tb_c0 = self.tb_latch;
                }
                self.crb = v & !CRA_LOAD;
            }
            _ => self.regs[reg] = v,
        }
    }

    fn load_sdr(&mut self, v: u8, c: u64) {
        if self.u1 > c as i64 {
            self.out = v;
        } else if self.u1 >= 0 || !self.running() {
            self.pend = v as i16;
        } else {
            (self.u1, self.out) = (self.next_uf(c + self.delay) as i64, v);
        }
    }

    fn control(&mut self, v: u8, c: u64) {
        self.settle(c);
        let count = if v & CRA_LOAD != 0 {
            self.latch
        } else {
            self.counter(c)
        };
        if v & CRA_LOAD != 0 || (v ^ self.cra) & CRA_START != 0 || v & CRA_START == 0 {
            (self.t0, self.c0) = (c, count);
        }
        let direction_changed = (v ^ self.cra) & CRA_SPOUT != 0;
        if direction_changed {
            self.bits = 0;
        }
        if direction_changed || v & CRA_START == 0 {
            (self.u1, self.pend) = (-1, -1);
        }
        self.cra = v & !CRA_LOAD;
        if self.sending() && self.u1 < 0 && self.pend >= 0 {
            (self.u1, self.out) = (self.next_uf(c + self.delay) as i64, self.pend as u8);
            self.pend = -1;
        }
    }

    pub const SAVE_LEN: usize = 16 + 2 + 2 + 8 + 2 + 2 + 8 + 3 + 8 + 1 + 2 + 1 + 2 + 8 + 2 + 8;

    pub fn save(&self, out: &mut Vec<u8>) {
        self.regs.put(out);
        [self.cra, self.crb].put(out);
        self.latch.put(out);
        self.t0.put(out);
        self.c0.put(out);
        [self.mask, self.flags].put(out);
        self.ticr.put(out);
        [self.sdr, self.sr, self.bits].put(out);
        self.u1.put(out);
        self.out.put(out);
        (self.pend as u16).put(out);
        self.sp.put(out);
        self.tb_latch.put(out);
        self.tb_t0.put(out);
        self.tb_c0.put(out);
        self.delay.put(out);
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        self.regs = Wire::take(r);
        [self.cra, self.crb] = Wire::take(r);
        self.latch = u16::take(r);
        self.t0 = u64::take(r);
        self.c0 = u16::take(r);
        [self.mask, self.flags] = Wire::take(r);
        self.ticr = u64::take(r);
        [self.sdr, self.sr, self.bits] = Wire::take(r);
        self.u1 = i64::take(r);
        self.out = u8::take(r);
        self.pend = u16::take(r) as i16;
        self.sp = u8::take(r);
        self.tb_latch = u16::take(r);
        self.tb_t0 = u64::take(r);
        self.tb_c0 = u16::take(r);
        self.delay = u64::take(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timer_a_continuous_and_one_shot() {
        let mut c = Cia::default();
        c.write(4, 9, 0);
        c.write(5, 0, 0);
        c.write(13, 0x80 | ICR_TA, 0);
        c.write(14, CRA_START | CRA_LOAD, 10);
        assert_eq!(c.counter(10), 9);
        assert_eq!(c.counter(19), 0);
        assert_eq!(c.counter(20), 9);
        assert_eq!(c.next_event(), 20);
        c.settle(19);
        assert!(!c.irq());
        c.settle(20);
        assert!(c.irq());
        assert_eq!(c.read(13, 21), ICR_IR | ICR_TA);
        assert!(!c.irq());
        c.write(14, CRA_START | CRA_LOAD | CRA_ONESHOT, 30);
        c.settle(45);
        assert_eq!(c.cra & CRA_START, 0);
        assert_eq!(c.counter(50), 9);
        assert_eq!(c.read(13, 50) & ICR_TA, ICR_TA);
    }

    /// The first cycle in `(from, to]` timer B's flag is set on, settling cycle by cycle.
    fn first_tb_flag(c: &Cia, from: u64, to: u64) -> u64 {
        let mut c = c.clone();
        (from + 1..=to)
            .find(|&t| {
                c.settle(t);
                c.flags & ICR_TB != 0
            })
            .unwrap_or(NEVER)
    }

    #[test]
    fn timer_b_counting_timer_a_predicts_its_underflow() {
        for (ta, tb, oneshot_a, oneshot_b, at) in [
            (3u8, 2u8, false, false, 0u64),
            (3, 0, false, false, 5),
            (0, 4, false, true, 2),
            (5, 0, true, false, 1),
            (5, 1, true, false, 1),
            (2, 3, false, false, 11),
        ] {
            let mut c = Cia::default();
            c.write(4, ta, 0);
            c.write(5, 0, 0);
            c.write(6, tb, 0);
            c.write(7, 0, 0);
            c.write(13, 0x80 | ICR_TB, 0);
            let one = |o: bool| if o { CRA_ONESHOT } else { 0 };
            c.write(14, CRA_START | CRA_LOAD | one(oneshot_a), 0);
            c.write(15, CRA_START | CRA_LOAD | INMODE_TA | one(oneshot_b), at);
            c.settle(at);
            let want = first_tb_flag(&c, at, 200);
            assert!(want < 200 || (oneshot_a && tb > 0));
            assert_eq!(
                c.next_event(),
                want,
                "{ta} {tb} {oneshot_a} {oneshot_b} {at}"
            );
        }
    }

    #[test]
    fn direction_change_discards_partial_serial_input() {
        let mut c = Cia::default();
        for _ in 0..4 {
            c.edge(true);
        }
        c.write(14, CRA_SPOUT | CRA_START, 1);
        c.write(14, CRA_START, 2);
        for bit in (0..8).rev() {
            assert_eq!(c.read(13, 3) & ICR_SP, 0);
            c.edge(0xA5 & (1 << bit) != 0);
        }
        assert_eq!(c.read(13, 4) & ICR_SP, ICR_SP);
        assert_eq!(c.read(12, 5), 0xA5);
    }

    #[test]
    fn serial_out_shifts_msb_first_and_flags() {
        let mut c = Cia::default();
        c.write(4, 1, 0);
        c.write(5, 0, 0);
        c.write(14, CRA_START | CRA_LOAD | CRA_SPOUT, 0);
        c.write(13, 0x80 | ICR_SP, 0);
        c.write(12, 0xA5, 1);
        let u1 = c.next_change(1);
        assert_eq!(u1, 2);
        let mut bits = Vec::new();
        for k in 0..8 {
            let (cnt, sp) = c.levels(u1 + 4 * k);
            assert!(!cnt);
            bits.push(sp as u8);
            assert!(c.levels(u1 + 4 * k + 2).0);
        }
        assert_eq!(bits, [1, 0, 1, 0, 0, 1, 0, 1]);
        assert_eq!(c.next_event(), u1 + 30);
        c.settle(u1 + 30);
        assert!(c.irq());
        assert_eq!(c.next_change(u1 + 30), NEVER);
        assert_eq!(c.read(12, u1 + 31), 0xA5);
    }

    #[test]
    fn delay_starts_an_idle_byte_at_a_later_underflow() {
        for (delay, u1) in [(0, 2), (1, 4), (2, 4), (3, 6)] {
            let mut c = Cia {
                delay,
                ..Cia::default()
            };
            c.write(4, 1, 0);
            c.write(5, 0, 0);
            c.write(14, CRA_START | CRA_LOAD | CRA_SPOUT, 0);
            c.write(12, 0xA5, 1);
            assert_eq!(c.next_change(1), u1, "delay {delay}");
            c.write(12, 0x5A, u1);
            c.settle(u1 + 30);
            assert_eq!(c.next_change(u1 + 30), u1 + 32);
            c.reset(50);
            assert_eq!(c.delay, delay);
        }
        for (delay, u1) in [(0, 6), (3, 8)] {
            let mut c = Cia {
                delay,
                ..Cia::default()
            };
            c.write(4, 1, 0);
            c.write(5, 0, 0);
            c.write(14, CRA_LOAD | CRA_SPOUT, 3);
            c.write(12, 0x42, 3);
            assert_eq!(c.next_change(3), NEVER);
            c.write(14, CRA_START | CRA_SPOUT, 4);
            assert_eq!(c.next_change(4), u1, "delay {delay}");
        }
    }

    #[test]
    fn serial_in_and_timer_b() {
        let mut c = Cia::default();
        for b in [1, 0, 0, 1, 1, 0, 1, 0] {
            c.edge(b != 0);
        }
        assert_eq!(c.read(12, 0), 0x9A);
        assert_eq!(c.read(13, 0), ICR_SP);
        c.write(6, 4, 0);
        c.write(7, 0, 0);
        c.write(15, CRA_START | CRA_LOAD, 0);
        assert_eq!(c.read(6, 3), 1);
        c.write(13, 0x80 | ICR_TB, 3);
        assert_eq!(c.next_event(), 5);
        c.settle(5);
        assert!(c.irq());
        c.write(2, 0x0F, 5);
        c.write(0, 0x05, 5);
        assert_eq!(c.read(0, 5), 0xF5);
        let mut out = Vec::new();
        c.save(&mut out);
        assert_eq!(out.len(), Cia::SAVE_LEN);
        let mut d = Cia::default();
        d.load(&mut &out[..]);
        assert_eq!(c, d);
        assert_eq!(d.peek(15, 5), CRA_START);
        d.reset(9);
        assert_eq!(d.crb, 0);
    }
}
