//! One libresidfp SID chip (built from pylibresidfp's pinned, patched sources), clocked
//! lazily: writes queue until a read of `$19-$1C` needs the chip at a cycle.
//!
//! The chip powers on at cycle 0 and steps with libresidfp's `clockSilent`, which clocks the
//! three waveform generators and voice 3's envelope: everything a register read can see.

use std::ffi::c_void;
use std::ptr::NonNull;

use crate::sid::Write;

extern "C" {
    fn moses_sid_new(is_8580: i32) -> *mut c_void;
    fn moses_sid_clone(p: *mut c_void) -> *mut c_void;
    fn moses_sid_free(p: *mut c_void);
    fn moses_sid_write(p: *mut c_void, reg: i32, value: u8);
    fn moses_sid_read(p: *mut c_void, reg: i32) -> u8;
    fn moses_sid_peek(p: *mut c_void, reg: i32) -> u8;
    fn moses_sid_clock(p: *mut c_void, cycles: u32);
    fn moses_sid_state_len(p: *mut c_void) -> usize;
    fn moses_sid_save(p: *mut c_void, out: *mut u8);
    fn moses_sid_load(p: *mut c_void, input: *const u8);
    fn moses_sid_canon(p: *mut c_void, out: *mut u8, cap: usize) -> usize;
}

/// Writes queued past this many are clocked into the chip at once.
pub const QUEUE_CAP: usize = 1 << 16;

/// A libresidfp SID at chip cycle `cycle` with the writes it has not taken yet.
pub struct Chip {
    raw: NonNull<c_void>,
    cycle: i64,
    queue: Vec<Write>,
    is_8580: bool,
}

// SAFETY: the chip is owned by one `Chip` and only touched through `&mut self`.
unsafe impl Send for Chip {}
unsafe impl Sync for Chip {}

impl Chip {
    pub fn new(is_8580: bool) -> Self {
        // SAFETY: the shim returns an owned chip or null.
        let raw = unsafe { moses_sid_new(is_8580 as i32) };
        Chip {
            raw: NonNull::new(raw).expect("libresidfp chip allocation failed"),
            cycle: 0,
            queue: Vec::new(),
            is_8580,
        }
    }

    pub fn is_8580(&self) -> bool {
        self.is_8580
    }

    /// The cycle the chip has been clocked to.
    pub fn cycle(&self) -> i64 {
        self.cycle
    }

    /// Writes queued and not yet clocked into the chip.
    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    /// Queue a write of `value` to register `reg` at `cycle`.
    pub fn write(&mut self, cycle: i64, reg: u8, value: u8) {
        self.queue.push((cycle, reg & 0x1F, value));
        if self.queue.len() >= QUEUE_CAP {
            self.flush(cycle);
        }
    }

    fn clock_to(&mut self, cycle: i64) {
        while self.cycle < cycle {
            let step = (cycle - self.cycle).min(u32::MAX as i64);
            // SAFETY: `raw` is a live chip owned by `self`.
            unsafe { moses_sid_clock(self.raw.as_ptr(), step as u32) };
            self.cycle += step;
        }
    }

    /// Clock the chip through every queued write and on to `cycle`, never backwards:
    /// a write or target before the chip's cycle lands on it (pysidtracker `SidReads`).
    pub fn flush(&mut self, cycle: i64) {
        for (at, reg, value) in std::mem::take(&mut self.queue) {
            self.clock_to(at);
            // SAFETY: as in `clock_to`.
            unsafe { moses_sid_write(self.raw.as_ptr(), reg as i32, value) };
        }
        self.clock_to(cycle);
    }

    /// The chip's read of register `reg` at `cycle`.
    pub fn read(&mut self, cycle: i64, reg: u8) -> u8 {
        self.flush(cycle);
        // SAFETY: as in `clock_to`.
        unsafe { moses_sid_read(self.raw.as_ptr(), (reg & 0x1F) as i32) }
    }

    /// What [`Chip::read`] at `cycle` would return, leaving the chip as clocking it there does:
    /// no later read or state depends on when it was clocked.
    pub fn inspect(&mut self, cycle: i64, reg: u8) -> u8 {
        self.flush(cycle);
        // SAFETY: as in `clock_to`.
        unsafe { moses_sid_peek(self.raw.as_ptr(), (reg & 0x1F) as i32) }
    }

    /// The state any later read can see at `cycle` (the chip clocked there), as bytes.
    pub fn canon(&mut self, cycle: i64) -> Vec<u8> {
        self.flush(cycle);
        let mut out = vec![0u8; 512];
        // SAFETY: `out` holds `out.len()` bytes; the shim writes only if they fit.
        let n = unsafe { moses_sid_canon(self.raw.as_ptr(), out.as_mut_ptr(), out.len()) };
        assert!(n <= out.len(), "chip state larger than its buffer");
        out.truncate(n);
        out
    }
}

impl Chip {
    /// The bytes [`Chip::save`] writes.
    pub fn save_len(&self) -> usize {
        // SAFETY: `raw` is live.
        8 + unsafe { moses_sid_state_len(self.raw.as_ptr()) }
    }

    /// The whole chip as bytes, clocked to `cycle` first.
    pub fn save(&mut self, cycle: i64, out: &mut Vec<u8>) {
        self.flush(cycle);
        out.extend_from_slice(&self.cycle.to_le_bytes());
        let n = self.save_len() - 8;
        let at = out.len();
        out.resize(at + n, 0);
        // SAFETY: `out[at..]` holds the chip's state size.
        unsafe { moses_sid_save(self.raw.as_ptr(), out[at..].as_mut_ptr()) };
    }

    /// Put back what [`Chip::save`] wrote.
    pub fn load(&mut self, r: &mut &[u8]) {
        let n = self.save_len();
        let (head, tail) = r.split_at(n);
        *r = tail;
        self.queue.clear();
        self.cycle = i64::from_le_bytes(head[..8].try_into().unwrap());
        // SAFETY: `head[8..]` holds the chip's state size.
        unsafe { moses_sid_load(self.raw.as_ptr(), head[8..].as_ptr()) };
    }
}

impl Clone for Chip {
    fn clone(&self) -> Self {
        // SAFETY: `raw` is live; the shim copies it through libresidfp's state save/restore.
        let raw = unsafe { moses_sid_clone(self.raw.as_ptr()) };
        Chip {
            raw: NonNull::new(raw).expect("libresidfp chip copy failed"),
            cycle: self.cycle,
            queue: self.queue.clone(),
            is_8580: self.is_8580,
        }
    }
}

impl Drop for Chip {
    fn drop(&mut self) {
        // SAFETY: `raw` is owned by `self` and freed once.
        unsafe { moses_sid_free(self.raw.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc3_follows_the_accumulator() {
        let mut c = Chip::new(false);
        c.write(10, 0x0E, 0x00);
        c.write(10, 0x0F, 0x10);
        c.write(10, 0x12, 0x20);
        assert_eq!(c.pending(), 3);
        let a = c.read(1000, 0x1B);
        assert_eq!(c.pending(), 0);
        let b = c.read(2000, 0x1B);
        assert_ne!(a, b);
        assert_eq!(c.cycle(), 2000);
    }

    #[test]
    fn a_clone_reads_as_the_original() {
        for is_8580 in [false, true] {
            let mut c = Chip::new(is_8580);
            c.write(5, 0x0F, 0x33);
            c.write(5, 0x12, 0x81);
            c.write(5, 0x13, 0x11);
            c.write(6, 0x12, 0x41);
            c.read(500, 0x1C);
            c.write(600, 0x0F, 0x07);
            let mut d = c.clone();
            assert_eq!(d.is_8580(), is_8580);
            assert_eq!(c.canon(700), d.canon(700));
            for t in (800..20_000).step_by(997) {
                assert_eq!(c.read(t, 0x1B), d.read(t, 0x1B));
                assert_eq!(c.read(t, 0x1C), d.read(t, 0x1C));
            }
        }
    }

    #[test]
    fn a_full_queue_is_clocked_in() {
        let mut c = Chip::new(true);
        for i in 0..QUEUE_CAP as i64 {
            c.write(i, 0x00, i as u8);
        }
        assert_eq!(c.pending(), 0);
        assert_eq!(c.cycle(), QUEUE_CAP as i64 - 1);
    }

    #[test]
    fn save_and_load_round_trip() {
        let mut c = Chip::new(true);
        c.write(5, 0x0F, 0x33);
        c.write(9, 0x12, 0x81);
        let mut bytes = Vec::new();
        c.save(50, &mut bytes);
        assert_eq!(bytes.len(), c.save_len());
        assert_eq!(c.pending(), 0);
        let mut d = Chip::new(true);
        d.load(&mut &bytes[..]);
        assert_eq!(d.cycle(), 50);
        for t in (100..5000).step_by(331) {
            assert_eq!(c.read(t, 0x1B), d.read(t, 0x1B));
        }
    }

    #[test]
    fn inspecting_leaves_the_saved_chip_alone() {
        for is_8580 in [false, true] {
            let mut c = Chip::new(is_8580);
            c.write(5, 0x0E, 0x77);
            c.write(5, 0x0F, 0x33);
            c.write(6, 0x12, 0x81);
            c.write(7, 0x14, 0xF0);
            c.write(8, 0x08, 0x21);
            let mut d = c.clone();
            for t in (100..40_000).step_by(997) {
                let regs = [0x19, 0x1A, 0x1B, 0x1C];
                let seen = regs.map(|r| c.inspect(t, r));
                assert_eq!(seen, regs.map(|r| c.clone().read(t, r)));
                if t % 3 == 0 {
                    assert_eq!(seen[2], c.read(t, 0x1B));
                    assert_eq!(seen[2], d.read(t, 0x1B));
                }
                c.write(t + 1, 0x12, t as u8 & 0xF7);
                d.write(t + 1, 0x12, t as u8 & 0xF7);
            }
            let (mut a, mut b) = (Vec::new(), Vec::new());
            c.save(50_000, &mut a);
            d.save(50_000, &mut b);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn late_writes_land_on_the_chip_cycle() {
        let mut a = Chip::new(false);
        let mut b = Chip::new(false);
        a.read(100, 0x1B);
        b.read(100, 0x1B);
        a.write(50, 0x0F, 0x40);
        b.write(100, 0x0F, 0x40);
        a.write(60, 0x12, 0x20);
        b.write(100, 0x12, 0x20);
        assert_eq!(a.canon(90), b.canon(90));
        assert_eq!(a.cycle(), 100);
    }
}
