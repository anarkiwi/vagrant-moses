//! The 1571's WD1770 as its DOS sees it with the stepping done through VIA2: the status
//! type, busy, the index pulse and the track, sector and data registers (nybulah's
//! `simwd71`). Type I commands end at once; type II and III find no MFM and stay busy
//! until a Force Interrupt. The index bit shows in type I status only. Accesses by
//! instructions at addresses ending in %00 count as WDTEST violations.

use crate::wire::Wire;

pub const BUSY: u8 = 0x01;
pub const INDEX: u8 = 0x02;
pub const FORCE: u8 = 0xD0;
pub const TYPE2: u8 = 0x80;
pub const SEEK: u8 = 0x10;
/// The part of a revolution the index hole covers its sensor for.
pub const INDEX_FRACTION: f64 = 0.02;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wd {
    pub type1: bool,
    pub busy: bool,
    /// The last command written, if any.
    pub cmd: Option<u8>,
    pub track: u8,
    pub sector: u8,
    pub data: u8,
    pub violations: u32,
}

impl Default for Wd {
    fn default() -> Self {
        Wd {
            type1: true,
            busy: false,
            cmd: None,
            track: 0,
            sector: 0,
            data: 0,
            violations: 0,
        }
    }
}

impl Wd {
    fn access(&mut self, pc: i64) {
        if pc >= 0 && pc & 3 == 0 {
            self.violations += 1;
        }
    }

    /// Register `reg` (0-3) as the instruction at `pc` reads it, `hole` whether the
    /// index sensor sees the hole.
    pub fn read(&mut self, reg: u8, hole: bool, pc: i64) -> u8 {
        self.access(pc);
        self.peek(reg, hole)
    }

    /// Register `reg` (0-3), changing nothing.
    pub fn peek(&self, reg: u8, hole: bool) -> u8 {
        match reg & 3 {
            0 => self.busy as u8 | if self.type1 && hole { INDEX } else { 0 },
            1 => self.track,
            2 => self.sector,
            _ => self.data,
        }
    }

    /// Write `v` to register `reg` by the instruction at `pc`: while busy only Force
    /// Interrupt and data are taken.
    pub fn write(&mut self, reg: u8, v: u8, pc: i64) {
        self.access(pc);
        match reg & 3 {
            0 => {
                self.cmd = Some(v);
                if v & 0xF0 == FORCE {
                    if self.busy {
                        self.busy = false;
                    } else {
                        self.type1 = true;
                    }
                } else if !self.busy {
                    self.type1 = v < TYPE2;
                    self.busy = v >= TYPE2;
                    if v & 0xF0 == SEEK {
                        self.track = self.data;
                    }
                }
            }
            3 => self.data = v,
            1 if !self.busy => self.track = v,
            2 if !self.busy => self.sector = v,
            _ => {}
        }
    }

    pub const SAVE_LEN: usize = 11;

    pub fn save(&self, out: &mut Vec<u8>) {
        [
            self.type1 as u8,
            self.busy as u8,
            self.cmd.is_some() as u8,
            self.cmd.unwrap_or(0),
            self.track,
            self.sector,
            self.data,
        ]
        .put(out);
        self.violations.put(out);
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        let [t1, busy, has, cmd, track, sector, data]: [u8; 7] = Wire::take(r);
        *self = Wd {
            type1: t1 != 0,
            busy: busy != 0,
            cmd: (has != 0).then_some(cmd),
            track,
            sector,
            data,
            violations: u32::take(r),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_type_busy_and_seek() {
        let mut w = Wd::default();
        assert_eq!(w.read(0, true, -1), INDEX);
        w.write(0, 0x80, 0x301);
        assert_eq!(w.read(0, true, -1), BUSY);
        w.write(1, 5, -1);
        assert_eq!(w.read(1, false, -1), 0);
        w.write(0, FORCE, -1);
        assert_eq!(w.read(0, true, -1), 0);
        w.write(0, FORCE, -1);
        assert_eq!(w.read(0, true, -1), INDEX);
        w.write(3, 9, -1);
        w.write(0, 0x18, -1);
        assert_eq!((w.read(1, false, -1), w.read(3, false, -1)), (9, 9));
        w.write(2, 4, -1);
        assert_eq!(w.read(2, false, -1), 4);
        let mut out = Vec::new();
        w.save(&mut out);
        let mut v = Wd::default();
        v.load(&mut &out[..]);
        assert_eq!(v, w);
        assert_eq!(v.cmd, Some(0x18));
        w.write(3, 1, 0x300);
        w.read(0, false, 0x304);
        assert_eq!(w.violations, 2);
    }
}
