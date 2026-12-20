//! The machine's interrupt lines and the CPU's view of them (`ic`, IRQ pin, NMI, RDY).

use crate::sched::{Sched, E_CLEAR_INT, PHI1};
use crate::wire::Wire;

/// Interrupt-clock sentinel: no interrupt is being delayed.
pub const MAX: i32 = 65536;
pub const NMI: usize = 0;
pub const VIDEO: usize = 1;
pub const CIA: usize = 2;
pub const REU: usize = 3;
const IRQS: [usize; 3] = [VIDEO, CIA, REU];

/// Event names: the sources by index, `rti`, `brk_entry`, then each source's entry.
pub const NAMES: [&str; 10] = [
    "nmi",
    "video_irq",
    "cia_irq",
    "reu_irq",
    "rti",
    "brk_entry",
    "nmi_entry",
    "video_irq_entry",
    "cia_irq_entry",
    "reu_irq_entry",
];
pub const EV_RTI: u8 = 4;
pub const EV_BRK_ENTRY: u8 = 5;
/// The entry event of source `k` is `EV_ENTRY + k`.
pub const EV_ENTRY: u8 = 6;

#[derive(Clone)]
pub struct Lines {
    pub ic: i32,
    pub pin: bool,
    pub nmi: bool,
    pub iflag: bool,
    pub rdy: bool,
    pub cc: i32,
    pub asserted: [bool; 4],
    pub irq_cause: usize,
    irq_count: i32,
    /// CIA 2's interrupt output, one input of the NMI line.
    pub nmi_cia: bool,
    /// RESTORE held, the other input of the NMI line.
    pub restore: bool,
    /// A cartridge holding the NMI line (its canonical bytes are the cartridge's).
    pub nmi_cart: bool,
    pub buf: Vec<(i64, u8)>,
    /// The CPU's stall cycles, counted from any point (wrapping).
    pub stalls: u64,
}

impl Lines {
    pub fn new() -> Self {
        Lines {
            ic: MAX,
            pin: false,
            nmi: false,
            iflag: false,
            rdy: true,
            cc: 6,
            asserted: [false; 4],
            irq_cause: CIA,
            irq_count: 0,
            nmi_cia: false,
            restore: false,
            nmi_cart: false,
            buf: Vec::new(),
            stalls: 0,
        }
    }

    pub fn emit(&mut self, cycle: i64, name: u8) {
        self.buf.push((cycle, name));
    }

    fn mark(&mut self, sched: &Sched, kind: usize) {
        if kind != NMI && !IRQS.iter().any(|&k| self.asserted[k]) {
            self.irq_cause = kind;
        }
        self.asserted[kind] = true;
        self.emit(sched.time(PHI1), kind as u8);
    }

    /// An IRQ source (`VIDEO`, `CIA` or `REU`) changing state.
    pub fn irq(&mut self, sched: &mut Sched, state: bool, kind: usize) {
        if state {
            self.mark(sched, kind);
            if self.irq_count == 0 {
                self.pin = true;
                self.calc();
            }
            self.irq_count += 1;
        } else {
            self.asserted[kind] = false;
            if let Some(&other) = IRQS.iter().find(|&&k| k != kind && self.asserted[k]) {
                self.irq_cause = other;
            }
            self.irq_count -= 1;
            if self.irq_count == 0 {
                self.pin = false;
                sched.schedule(E_CLEAR_INT, 2, PHI1);
            }
        }
    }

    /// The NMI line is CIA 2's output OR RESTORE: the CPU takes an NMI on its rising edge.
    fn nmi_line(&mut self, cia: bool, restore: bool, cycle: i64) {
        let was = self.nmi_cia || self.restore || self.nmi_cart;
        (self.nmi_cia, self.restore) = (cia, restore);
        if !was && (cia || restore) {
            self.nmi_edge(cycle);
        }
    }

    /// A cartridge holds (`state`) or releases the NMI line in cycle `cycle`.
    pub fn cart_nmi(&mut self, state: bool, cycle: i64) {
        let was = self.nmi_cia || self.restore || self.nmi_cart;
        self.nmi_cart = state;
        if !was && state {
            self.nmi_edge(cycle);
        }
    }

    fn nmi_edge(&mut self, cycle: i64) {
        self.asserted[NMI] = true;
        self.emit(cycle, NMI as u8);
        self.nmi = true;
        self.calc();
    }

    pub fn cia_nmi(&mut self, sched: &Sched, state: bool) {
        self.nmi_line(state, self.restore, sched.time(PHI1));
    }

    /// RESTORE pressed (`down`) in cycle `cycle`: a pulse on the NMI line, as VICE's keyboard
    /// gives; a release does nothing.
    pub fn set_restore(&mut self, down: bool, cycle: i64) {
        if down {
            self.nmi_line(self.nmi_cia, true, cycle);
            self.nmi_line(self.nmi_cia, false, cycle);
        }
    }

    /// What the scheduler's events can change of the CPU's view: the IRQ pin, NMI and `ic`.
    #[inline(always)]
    pub fn cpu_view(&self) -> u64 {
        self.ic as u32 as u64 | (self.pin as u64) << 32 | (self.nmi as u64) << 33
    }

    /// The segment profiler's line bits: IRQ pin, NMI, I flag and a pending interrupt.
    pub fn seg_bits(&self) -> u64 {
        self.pin as u64
            | (self.nmi as u64) << 1
            | (self.iflag as u64) << 2
            | ((self.ic != MAX) as u64) << 3
    }

    pub fn save(&self, out: &mut Vec<u8>) {
        self.ic.put(out);
        self.pin.put(out);
        self.nmi.put(out);
        self.iflag.put(out);
        self.rdy.put(out);
        self.cc.put(out);
        self.asserted.put(out);
        (self.irq_cause as u8).put(out);
        self.irq_count.put(out);
        self.nmi_cia.put(out);
        self.restore.put(out);
    }

    pub const SAVE_LEN: usize = 4 + 4 + 4 + 4 + 1 + 4 + 2;

    pub fn load(&mut self, r: &mut &[u8]) {
        self.ic = i32::take(r);
        self.pin = bool::take(r);
        self.nmi = bool::take(r);
        self.iflag = bool::take(r);
        self.rdy = bool::take(r);
        self.cc = i32::take(r);
        self.asserted = Wire::take(r);
        self.irq_cause = u8::take(r) as usize;
        self.irq_count = i32::take(r);
        self.nmi_cia = bool::take(r);
        self.restore = bool::take(r);
    }

    pub fn set_ba(&mut self, state: bool) {
        self.rdy = state;
    }

    #[inline(always)]
    pub fn check(&self) -> bool {
        self.nmi || (self.pin && !self.iflag)
    }

    pub fn calc(&mut self) {
        if self.ic == MAX && self.check() {
            self.ic = self.cc;
        }
    }

    pub fn remove_irq(&mut self) {
        if !self.nmi && self.ic != MAX {
            self.ic = MAX;
        }
    }
}

impl Default for Lines {
    fn default() -> Self {
        Self::new()
    }
}
