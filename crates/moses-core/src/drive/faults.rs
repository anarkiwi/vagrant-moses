//! RAM faults for drive RAM testers (nybulah's `ramtest`): stuck bits, coupling between
//! cells and spans whose high address lines are not decoded. Faults sit on RAM cells, by
//! the address the drive's RAM holds them at, and act on the CPU's data accesses, the
//! host's `peek`/`poke` and the drive's own RAM mirrors. Opcode fetches read the cells as
//! stored.

use jennings_core::{Access, FlatMemory, Hooks};

use crate::wire::Wire;

/// One fault on drive RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Reads of `addr` give the bits of `mask` as in `value`.
    Stuck { addr: u16, mask: u8, value: u8 },
    /// A write raising `bit` at `aggressor` (a bit of it set where none was) sets `bit` at
    /// `victim` once the write has landed.
    Coupling {
        aggressor: u16,
        bit: u8,
        victim: u16,
    },
    /// `[lo, hi)` holds `backing` bytes, repeated: a write lands on every copy.
    Alias { lo: u16, hi: u32, backing: u32 },
}

impl Fault {
    const SAVE_LEN: usize = 1 + 2 + 4 + 4;

    fn kind(&self) -> u8 {
        match self {
            Fault::Stuck { .. } => 0,
            Fault::Coupling { .. } => 1,
            Fault::Alias { .. } => 2,
        }
    }

    fn save(&self, out: &mut Vec<u8>) {
        let (a, b, c) = match *self {
            Fault::Stuck { addr, mask, value } => (addr, mask as u32, value as u32),
            Fault::Coupling {
                aggressor,
                bit,
                victim,
            } => (aggressor, bit as u32, victim as u32),
            Fault::Alias { lo, hi, backing } => (lo, hi, backing),
        };
        self.kind().put(out);
        a.put(out);
        [b, c].put(out);
    }

    fn load(r: &mut &[u8]) -> Result<Self, &'static str> {
        if r.len() < Self::SAVE_LEN {
            return Err("a drive state cut short");
        }
        let kind = u8::take(r);
        let a = u16::take(r);
        let [b, c]: [u32; 2] = Wire::take(r);
        Ok(match kind {
            0 => Fault::Stuck {
                addr: a,
                mask: b as u8,
                value: c as u8,
            },
            1 => Fault::Coupling {
                aggressor: a,
                bit: b as u8,
                victim: c as u16,
            },
            2 => Fault::Alias {
                lo: a,
                hi: b,
                backing: c,
            },
            _ => return Err("a drive state with an unknown fault"),
        })
    }
}

/// A drive's faults: those added, and the mirrors of expansion spans built with fewer bytes
/// than they cover, which clearing keeps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Faults {
    pub list: Vec<Fault>,
    pub mirrors: Vec<Fault>,
}

impl Faults {
    fn all(&self) -> impl Iterator<Item = &Fault> {
        self.mirrors.iter().chain(&self.list)
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty() && self.mirrors.is_empty()
    }

    /// The byte RAM cell `a` reads as.
    pub fn read(&self, mem: &FlatMemory, a: u16) -> u8 {
        self.all().fold(mem.ram(a), |v, f| match *f {
            Fault::Stuck { addr, mask, value } if addr == a => v & !mask | value & mask,
            _ => v,
        })
    }

    /// Store `v` in RAM cell `a` and each alias copy, then set the bits of the cells it
    /// couples to where it raised the aggressor's bits.
    pub fn write(&self, mem: &FlatMemory, a: u16, v: u8) {
        let old = mem.ram(a);
        self.store(mem, a, v);
        for f in self.all() {
            if let Fault::Coupling {
                aggressor,
                bit,
                victim,
            } = *f
            {
                if aggressor == a && v & bit != 0 && old & bit == 0 {
                    self.store(mem, victim, mem.ram(victim) | bit);
                }
            }
        }
    }

    fn store(&self, mem: &FlatMemory, a: u16, v: u8) {
        mem.set_ram(a, v);
        for f in self.all() {
            if let Fault::Alias { lo, hi, backing } = *f {
                let a = a as u32;
                if (lo as u32..hi).contains(&a) {
                    let first = lo as u32 + (a - lo as u32) % backing;
                    for copy in (first..hi).step_by(backing as usize) {
                        mem.set_ram(copy as u16, v);
                    }
                }
            }
        }
    }

    /// Bring every alias span's copies in line with its first `backing` bytes.
    pub fn settle(&self, mem: &FlatMemory) {
        for f in self.all() {
            if let Fault::Alias { lo, hi, backing } = *f {
                for a in lo as u32 + backing..hi {
                    let from = lo as u32 + (a - lo as u32) % backing;
                    mem.set_ram(a as u16, mem.ram(from as u16));
                }
            }
        }
    }

    /// Watch the cells the faults act on in `mem`, `on` or off.
    pub fn watch(&self, mem: &FlatMemory, on: bool) {
        for f in self.all() {
            match *f {
                Fault::Stuck { addr, .. } => mem.watch_read(addr, on),
                Fault::Coupling { aggressor, .. } => mem.watch_write(aggressor, on),
                Fault::Alias { lo, hi, .. } => {
                    (lo as u32..hi).for_each(|a| mem.watch_write(a as u16, on))
                }
            }
        }
    }

    pub fn save(&self, out: &mut Vec<u8>) {
        (self.list.len() as u32).put(out);
        self.list.iter().for_each(|f| f.save(out));
    }

    /// The added faults of a [`Faults::save`].
    pub fn load(r: &mut &[u8]) -> Result<Vec<Fault>, &'static str> {
        if r.len() < 4 {
            return Err("a drive state cut short");
        }
        (0..u32::take(r)).map(|_| Fault::load(r)).collect()
    }
}

/// [`Hooks`] applying a drive's faults to the accesses of the cells they watch.
pub struct FaultHooks(pub *const Faults);

impl FaultHooks {
    fn faults(&self) -> &Faults {
        // SAFETY: the drive owns the faults, outliving each bus over them, and keeps them.
        unsafe { &*self.0 }
    }
}

impl Hooks for FaultHooks {
    fn read_hit(&mut self, mem: &FlatMemory, addr: u16, _access: Access) -> Option<u8> {
        Some(self.faults().read(mem, addr))
    }

    fn write_hit(&mut self, mem: &FlatMemory, addr: u16, v: u8, _access: Access) -> u8 {
        self.faults().write(mem, addr, v);
        mem.ram(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stuck_coupled_and_aliased_cells() {
        let mem = FlatMemory::new();
        let f = Faults {
            list: vec![
                Fault::Stuck {
                    addr: 0x642,
                    mask: 0x08,
                    value: 0x08,
                },
                Fault::Coupling {
                    aggressor: 0x510,
                    bit: 0x01,
                    victim: 0x511,
                },
                Fault::Alias {
                    lo: 0x8000,
                    hi: 0xA000,
                    backing: 0x1000,
                },
            ],
            mirrors: Vec::new(),
        };
        f.write(&mem, 0x642, 0x00);
        assert_eq!((mem.ram(0x642), f.read(&mem, 0x642)), (0x00, 0x08));
        f.write(&mem, 0x510, 0x01);
        assert_eq!(mem.ram(0x511), 0x01);
        f.write(&mem, 0x511, 0x00);
        f.write(&mem, 0x510, 0x03);
        assert_eq!(mem.ram(0x511), 0x00);
        f.write(&mem, 0x510, 0x00);
        f.write(&mem, 0x510, 0xFE);
        assert_eq!(mem.ram(0x511), 0x00);
        f.write(&mem, 0x9123, 0x5A);
        assert_eq!((mem.ram(0x8123), mem.ram(0x9123)), (0x5A, 0x5A));
        mem.set_ram(0x9000, 0x77);
        f.settle(&mem);
        assert_eq!(mem.ram(0x9000), mem.ram(0x8000));
        let mut out = Vec::new();
        f.save(&mut out);
        assert_eq!(Faults::load(&mut &out[..]), Ok(f.list.clone()));
        assert!(Faults::load(&mut &out[..out.len() - 1]).is_err());
        out[4] = 9;
        assert!(Faults::load(&mut &out[..]).is_err());
        assert!(Faults::default().is_empty() && !f.is_empty());
    }
}
