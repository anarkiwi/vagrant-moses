//! Expansion-port cartridges (`vagrant_moses.cartridge`): ROML/ROMH banks, cartridge RAM,
//! the I/O1/I/O2 registers and the EXROM/GAME lines they drive through the PLA
//! (`docs/devices.md`, Cartridges).

use std::sync::Arc;

use crate::digest::hash;
use crate::sys::{BASIC, CHARGEN, IO, KERNAL, RAM};
use crate::wire::Wire;

/// Map kinds past the ROMs: the cartridge's windows (ROML at `$8000`, ROMH at `$A000` or
/// `$E000`), and the pages Ultimax leaves unconnected. Each is a whole-address-space image
/// ([`crate::sys::Sys::rom`]); the cartridge's is kept filled with what it maps
/// ([`Cart::fill`]).
pub const CART: u8 = 4;
pub const OPEN: u8 = 5;

/// CRT hardware types.
pub const NORMAL: u16 = 0;
pub const ACTION_REPLAY: u16 = 1;
pub const OCEAN: u16 = 5;
pub const MAGIC_DESK: u16 = 19;
pub const EASYFLASH: u16 = 32;
pub const TYPES: [u16; 5] = [NORMAL, ACTION_REPLAY, OCEAN, MAGIC_DESK, EASYFLASH];

const BANK: usize = 0x2000;
/// The most banks a type's register selects.
const MAX_BANKS: usize = 128;
/// EasyFlash `$DE02` mode bits 0-2 (jumper in boot position) to `(exrom, game)` asserted.
const EF_MODES: [(bool, bool); 8] = [
    (false, true),
    (false, true),
    (true, true),
    (true, true),
    (false, false),
    (false, true),
    (true, false),
    (true, true),
];

/// The PLA's 16 pages for the port's effective bits `bits` (LORAM, HIRAM, CHAREN) and the
/// expansion port's EXROM and GAME lines, `true` when asserted (low).
pub fn pla(bits: u8, exrom: bool, game: bool) -> [u8; 16] {
    let mut map = [RAM as u8; 16];
    if game && !exrom {
        map[1..8].fill(OPEN);
        map[8] = CART;
        map[9] = CART;
        map[0xA..0xD].fill(OPEN);
        map[0xD] = IO;
        map[0xE] = CART;
        map[0xF] = CART;
        return map;
    }
    let (loram, hiram, charen) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
    let pick = |on: bool, k: usize| if on { k as u8 } else { RAM as u8 };
    if loram && hiram && exrom {
        map[8] = CART;
        map[9] = CART;
    }
    map[0xA] = if game {
        if hiram {
            CART
        } else {
            RAM as u8
        }
    } else {
        pick(loram && hiram, BASIC)
    };
    map[0xB] = map[0xA];
    map[0xD] = if (loram || hiram) && charen {
        IO
    } else {
        pick(!charen && (hiram || (loram && !game)), CHARGEN)
    };
    map[0xE] = pick(hiram, KERNAL);
    map[0xF] = map[0xE];
    map
}

/// `n` banks of one window, `$FF` where `pieces` leave them.
fn banks(n: usize, pieces: &[(usize, Vec<u8>)]) -> Arc<[u8]> {
    let mut out = vec![0xFF; n * BANK];
    for (bank, data) in pieces {
        out[bank * BANK..][..BANK].copy_from_slice(data);
    }
    out.into()
}

/// A cartridge on the expansion port.
#[derive(Clone)]
pub struct Cart {
    pub hw: u16,
    lo: Arc<[u8]>,
    hi: Arc<[u8]>,
    /// The ROM's digest, standing in for its bytes in the canonical state.
    rom_hash: u128,
    /// The lines a normal cartridge's header asks for, asserted when `true`.
    fixed: (bool, bool),
    /// The bank both windows show.
    pub bank: u16,
    /// The last `$DE00` write (Action Replay, Ocean, Magic Desk, EasyFlash bank).
    pub reg: u8,
    /// The last EasyFlash `$DE02` write.
    pub ctrl: u8,
    /// EXROM and GAME, asserted when `true`.
    pub exrom: bool,
    pub game: bool,
    /// The cartridge RAM answers at ROML and I/O2 (Action Replay).
    pub ram_on: bool,
    /// Action Replay: the register still answers; Magic Desk: the ROM is mapped.
    pub enabled: bool,
    /// The freeze button was pressed: the cartridge takes over at the next three pushes.
    pub freezing: bool,
    pub ram: Vec<u8>,
}

impl Cart {
    pub(crate) fn checkpoint(
        &mut self,
        io: &mut crate::machine::checkpoint::Codec,
    ) -> crate::machine::checkpoint::Result<()> {
        io.expect(self.hw)?;
        io.expect(self.rom_hash)?;
        io.expect([self.fixed.0, self.fixed.1])?;
        crate::machine::checkpoint::fields!(
            io, self, bank, reg, ctrl, exrom, game, ram_on, enabled, freezing
        );
        io.bytes(&mut self.ram)?;
        Ok(())
    }

    /// A cartridge of CRT hardware type `hw` from its header's EXROM and GAME lines (`true`
    /// asserted) and its ROM chips `(bank, load address, bytes)`.
    pub fn new(
        hw: u16,
        exrom: bool,
        game: bool,
        chips: &[(u16, u16, Vec<u8>)],
    ) -> Result<Cart, String> {
        if !TYPES.contains(&hw) {
            return Err(format!("cartridge hardware type {hw} is not supported"));
        }
        let shared = matches!(hw, ACTION_REPLAY | OCEAN | MAGIC_DESK);
        let (mut lo, mut hi) = (Vec::new(), Vec::new());
        let mut total = 0;
        for (bank, addr, data) in chips {
            let (bank, n) = (*bank as usize, data.len());
            if n == 0
                || (n < BANK && !BANK.is_multiple_of(n))
                || (n > BANK && !n.is_multiple_of(BANK))
            {
                return Err(format!("a chip of {n} bytes"));
            }
            if !matches!(addr, 0x8000 | 0xA000 | 0xE000 | 0xF000) {
                return Err(format!("a chip at ${addr:04X}"));
            }
            total += n;
            let pieces: Vec<Vec<u8>> = if n < BANK {
                vec![data.repeat(BANK / n)]
            } else {
                data.chunks(BANK).map(<[u8]>::to_vec).collect()
            };
            for (i, piece) in pieces.into_iter().enumerate() {
                let at = if shared { bank + i } else { bank };
                if at >= MAX_BANKS {
                    return Err(format!("bank {at}"));
                }
                if shared || (*addr == 0x8000 && i == 0) {
                    lo.push((at, piece));
                } else if i < 2 {
                    hi.push((at, piece));
                } else {
                    return Err(format!("a chip of {n} bytes at ${addr:04X}"));
                }
            }
        }
        if lo.is_empty() && hi.is_empty() {
            return Err("no ROM chips".into());
        }
        let n = lo.iter().chain(&hi).map(|p| p.0 + 1).max().unwrap_or(1);
        let n = n.next_power_of_two();
        let lo = banks(n, &lo);
        let hi = if shared {
            Arc::clone(&lo)
        } else {
            banks(n, &hi)
        };
        let mut digest = Vec::with_capacity(lo.len() + hi.len());
        digest.extend_from_slice(&lo);
        digest.extend_from_slice(&hi);
        let fixed = match hw {
            OCEAN => (true, total != 0x80000),
            _ => (exrom, game),
        };
        let ram = match hw {
            ACTION_REPLAY => vec![0; BANK],
            EASYFLASH => vec![0; 0x100],
            _ => Vec::new(),
        };
        let mut c = Cart {
            hw,
            lo,
            hi,
            rom_hash: hash(&digest),
            fixed,
            bank: 0,
            reg: 0,
            ctrl: 0,
            exrom: false,
            game: false,
            ram_on: false,
            enabled: true,
            freezing: false,
            ram,
        };
        c.reset();
        Ok(c)
    }

    /// The state the reset line leaves; cartridge RAM keeps its bytes.
    pub fn reset(&mut self) {
        (self.bank, self.reg, self.ctrl) = (0, 0, 0);
        (self.ram_on, self.enabled, self.freezing) = (false, true, false);
        (self.exrom, self.game) = match self.hw {
            ACTION_REPLAY | MAGIC_DESK => (true, false),
            EASYFLASH => EF_MODES[0],
            _ => self.fixed,
        };
    }

    /// The number of banks each window selects from.
    pub fn banks(&self) -> usize {
        self.lo.len() / BANK
    }

    fn mask(&self, bank: usize) -> u16 {
        (bank & (self.banks() - 1)) as u16
    }

    /// Bank `bank` of ROML (`high` false) or ROMH.
    pub fn bank_rom(&self, high: bool, bank: usize) -> Option<&[u8]> {
        let rom = if high { &self.hi } else { &self.lo };
        rom.get(bank * BANK..(bank + 1) * BANK)
    }

    /// `(exrom, game)` asserted.
    #[inline]
    pub fn lines(&self) -> (bool, bool) {
        (self.exrom, self.game)
    }

    /// Whether the lines select Ultimax.
    pub fn ultimax(&self) -> bool {
        self.game && !self.exrom
    }

    /// Put what the lines map into `img`, the [`CART`] pages' image: ROML (the bank, or the
    /// RAM when mapped) at `$8000`, ROMH at `$A000` in 16K or `$E000` in Ultimax.
    pub fn fill(&self, img: &mut [u8; 0x10000]) {
        let (exrom, game) = self.lines();
        let base = self.bank as usize * BANK;
        if exrom || game {
            let lo = if self.ram_on {
                &self.ram[..BANK]
            } else {
                &self.lo[base..base + BANK]
            };
            img[0x8000..0xA000].copy_from_slice(lo);
        }
        if game {
            let at = if exrom { 0xA000 } else { 0xE000 };
            img[at..at + BANK].copy_from_slice(&self.hi[base..base + BANK]);
        }
    }

    /// A CPU write of `addr` in ROML: whether the cartridge RAM took it.
    pub fn store(&mut self, addr: u16, value: u8) -> bool {
        if self.ram_on {
            self.ram[addr as usize & (BANK - 1)] = value;
        }
        self.ram_on
    }

    /// The byte the cartridge drives for a read of I/O1 or I/O2 `addr`, if it drives one.
    pub fn io_read(&self, addr: u16) -> Option<u8> {
        let low = (addr & 0xFF) as usize;
        let io2 = addr >> 8 == 0xDF;
        match self.hw {
            ACTION_REPLAY if io2 && self.enabled => Some(if self.ram_on {
                self.ram[0x1F00 | low]
            } else {
                self.lo[self.bank as usize * BANK + 0x1F00 + low]
            }),
            EASYFLASH if io2 => Some(self.ram[low]),
            _ => None,
        }
    }

    /// What the windows show: the lines, the bank and whether the RAM is at ROML.
    fn view(&self) -> (bool, bool, u16, bool) {
        (self.exrom, self.game, self.bank, self.ram_on)
    }

    /// A write of I/O1 or I/O2 `addr`: `(decoded, the view changed, NMI released)`.
    pub fn io_write(&mut self, addr: u16, value: u8) -> (bool, bool, bool) {
        let io2 = addr >> 8 == 0xDF;
        let view = self.view();
        let mut release = false;
        let decoded = match self.hw {
            ACTION_REPLAY if !self.enabled => false,
            ACTION_REPLAY if io2 => {
                if self.ram_on {
                    self.ram[0x1F00 | (addr & 0xFF) as usize] = value;
                }
                true
            }
            ACTION_REPLAY => {
                self.reg = value;
                self.bank = self.mask((value as usize >> 3) & 3);
                self.ram_on = value & 0x20 != 0;
                (self.exrom, self.game) = if value & 0x23 == 0x22 {
                    (true, false)
                } else {
                    (value & 2 == 0, value & 1 != 0)
                };
                release = value & 0x40 != 0;
                self.enabled = value & 4 == 0;
                true
            }
            OCEAN | MAGIC_DESK if io2 => false,
            OCEAN => {
                self.reg = value;
                self.bank = self.mask(value as usize & 0x3F);
                true
            }
            MAGIC_DESK => {
                self.reg = value;
                self.bank = self.mask(value as usize & 0x7F);
                self.enabled = value & 0x80 == 0;
                self.exrom = self.enabled;
                true
            }
            EASYFLASH if io2 => {
                self.ram[(addr & 0xFF) as usize] = value;
                true
            }
            EASYFLASH if addr & 2 == 0 => {
                self.reg = value;
                self.bank = self.mask(value as usize & 0x3F);
                true
            }
            EASYFLASH => {
                self.ctrl = value;
                (self.exrom, self.game) = EF_MODES[(value & 7) as usize];
                true
            }
            _ => false,
        };
        (decoded, self.view() != view, release)
    }

    /// The freeze button: whether this cartridge has one (the Action Replay's).
    pub fn press_freeze(&mut self) -> bool {
        if self.hw != ACTION_REPLAY {
            return false;
        }
        self.enabled = true;
        self.freezing = true;
        true
    }

    /// The interrupt sequence's three pushes after a freeze: Ultimax, bank 0, RAM at ROML.
    pub fn frozen(&mut self) {
        self.freezing = false;
        (self.exrom, self.game) = (false, true);
        self.bank = 0;
        self.ram_on = true;
    }

    /// Canonical bytes (`docs/native.md`, Digest).
    pub fn canon(&self, out: &mut Vec<u8>) {
        self.hw.put(out);
        self.rom_hash.put(out);
        self.bank.put(out);
        [self.reg, self.ctrl].put(out);
        [
            self.exrom,
            self.game,
            self.ram_on,
            self.enabled,
            self.freezing,
        ]
        .put(out);
        (self.ram.len() as u32).put(out);
        out.extend_from_slice(&self.ram);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::banking;

    fn rd(c: &Cart, addr: u16) -> u8 {
        let mut img = Box::new([0xEE; 0x10000]);
        c.fill(&mut img);
        img[addr as usize]
    }

    fn chip(bank: u16, addr: u16, n: usize, seed: u8) -> (u16, u16, Vec<u8>) {
        (bank, addr, (0..n).map(|i| seed ^ (i >> 8) as u8).collect())
    }

    #[test]
    fn pla_without_lines_is_the_port_banking() {
        for bits in 0..8u8 {
            let map = pla(bits, false, false);
            let (basic, kernal, chars, io) = banking(bits);
            let pick = |on: bool, k: usize| if on { k as u8 } else { RAM as u8 };
            assert_eq!(map[0xA], pick(basic, BASIC));
            assert_eq!(map[0xE], pick(kernal, KERNAL));
            let d = if io { IO } else { pick(chars, CHARGEN) };
            assert_eq!(map[0xD], d, "bits {bits}");
            assert!(map[..0xA].iter().all(|&k| k == RAM as u8));
            assert_eq!(map[0xC], RAM as u8);
        }
    }

    #[test]
    fn pla_cartridge_modes() {
        let m8 = pla(7, true, false);
        assert_eq!(
            (m8[8], m8[0xA], m8[0xD], m8[0xE]),
            (CART, BASIC as u8, IO, KERNAL as u8)
        );
        assert_eq!(pla(6, true, false)[8], RAM as u8);
        let m16 = pla(7, true, true);
        assert_eq!((m16[8], m16[0xA], m16[0xB]), (CART, CART, CART));
        let m16 = pla(6, true, true);
        assert_eq!((m16[8], m16[0xA], m16[0xD]), (RAM as u8, CART, IO));
        let m16 = pla(5, true, true);
        assert_eq!(
            (m16[8], m16[0xA], m16[0xD], m16[0xE]),
            (RAM as u8, RAM as u8, IO, RAM as u8)
        );
        assert_eq!(pla(1, true, true)[0xD], RAM as u8);
        assert_eq!(pla(3, true, true)[0xD], CHARGEN as u8);
        let u = pla(0, false, true);
        assert_eq!(u[0], RAM as u8);
        assert!(u[1..8].iter().chain(&u[0xA..0xD]).all(|&k| k == OPEN));
        assert_eq!((u[8], u[0xD], u[0xE], u[0xF]), (CART, IO, CART, CART));
    }

    #[test]
    fn rejects_bad_images() {
        assert!(Cart::new(99, true, false, &[chip(0, 0x8000, BANK, 0)]).is_err());
        assert!(Cart::new(0, true, false, &[]).is_err());
        assert!(Cart::new(0, true, false, &[chip(0, 0x9000, BANK, 0)]).is_err());
        assert!(Cart::new(0, true, false, &[chip(0, 0x8000, 3000, 0)]).is_err());
        assert!(Cart::new(0, true, false, &[chip(0, 0xA000, 3 * BANK, 0)]).is_err());
        assert!(Cart::new(5, true, false, &[chip(200, 0x8000, BANK, 0)]).is_err());
    }

    #[test]
    fn normal_16k_splits_and_4k_mirrors() {
        let c = Cart::new(0, true, true, &[chip(0, 0x8000, 2 * BANK, 1)]).unwrap();
        assert_eq!(c.lines(), (true, true));
        assert_eq!(rd(&c, 0x8000), 1);
        assert_eq!(rd(&c, 0xA000), 1 ^ 0x20);
        let u = Cart::new(0, false, true, &[chip(0, 0xF000, 0x1000, 7)]).unwrap();
        assert!(u.ultimax());
        assert_eq!(rd(&u, 0xE005), rd(&u, 0xF005));
        assert_eq!(rd(&u, 0x8000), 0xFF);
        assert_eq!(u.banks(), 1);
        assert!(u.bank_rom(true, 0).is_some() && u.bank_rom(true, 1).is_none());
    }

    #[test]
    fn ocean_banks_by_number_and_mode_by_size() {
        let chips: Vec<_> = (0..4)
            .map(|b| chip(b, if b < 2 { 0x8000 } else { 0xA000 }, BANK, b as u8))
            .collect();
        let mut c = Cart::new(OCEAN, true, false, &chips).unwrap();
        assert_eq!(c.lines(), (true, true));
        assert_eq!(c.io_write(0xDE00, 0x83), (true, true, false));
        assert_eq!(c.io_write(0xDE00, 0x03), (true, false, false));
        assert_eq!((c.bank, rd(&c, 0x8000), rd(&c, 0xA000)), (3, 3, 3));
        assert!(!c.io_write(0xDF00, 1).0);
        assert_eq!(c.io_read(0xDE00), None);
        let big: Vec<_> = (0..64).map(|b| chip(b, 0x8000, BANK, 0)).collect();
        assert_eq!(
            Cart::new(OCEAN, true, true, &big).unwrap().lines(),
            (true, false)
        );
    }

    #[test]
    fn magic_desk_disables_with_bit_7() {
        let chips: Vec<_> = (0..8).map(|b| chip(b, 0x8000, BANK, b as u8)).collect();
        let mut c = Cart::new(MAGIC_DESK, true, false, &chips).unwrap();
        assert_eq!(c.io_write(0xDE00, 5), (true, true, false));
        assert_eq!(rd(&c, 0x8000), 5);
        assert_eq!(c.io_write(0xDE00, 0x80), (true, true, false));
        assert_eq!((c.lines(), c.enabled), ((false, false), false));
        c.reset();
        assert_eq!((c.lines(), c.bank), ((true, false), 0));
    }

    #[test]
    fn easyflash_modes_bank_and_ram() {
        let mut chips: Vec<_> = (0..4).map(|b| chip(b, 0x8000, BANK, b as u8)).collect();
        chips.extend((0..4).map(|b| chip(b, 0xA000, BANK, 0x10 | b as u8)));
        let mut c = Cart::new(EASYFLASH, false, true, &chips).unwrap();
        assert!(c.ultimax());
        c.io_write(0xDE00, 2);
        assert_eq!((rd(&c, 0x8000), rd(&c, 0xE000)), (2, 0x12));
        for (v, lines) in [
            (4, (false, false)),
            (5, (false, true)),
            (6, (true, false)),
            (7, (true, true)),
            (2, (true, true)),
        ] {
            c.io_write(0xDE02, v);
            assert_eq!(c.lines(), lines, "mode {v}");
        }
        assert_eq!(c.io_write(0xDF42, 0x99), (true, false, false));
        assert_eq!(c.io_read(0xDF42), Some(0x99));
        assert_eq!(c.io_read(0xDE00), None);
    }

    #[test]
    fn action_replay_register_ram_and_freeze() {
        let rom: Vec<u8> = (0..4 * BANK).map(|i| (i >> 13) as u8 | 0x40).collect();
        let mut c = Cart::new(ACTION_REPLAY, true, false, &[(0, 0x8000, rom)]).unwrap();
        assert_eq!((c.lines(), c.banks()), ((true, false), 4));
        assert_eq!(c.io_read(0xDF00), Some(0x40));
        c.io_write(0xDE00, 0x18 | 0x01);
        assert_eq!((c.bank, c.lines()), (3, (true, true)));
        assert_eq!(rd(&c, 0xA000), 0x43);
        c.io_write(0xDE00, 0x20 | 0x03);
        assert!(c.ultimax() && c.ram_on);
        c.store(0x8010, 0x55);
        assert_eq!(rd(&c, 0x8010), 0x55);
        c.io_write(0xDF10, 0x66);
        assert_eq!((c.ram[0x1F10], c.io_read(0xDF10)), (0x66, Some(0x66)));
        assert_eq!(c.io_write(0xDE00, 0x22), (true, true, false));
        assert_eq!(c.lines(), (true, false));
        assert!(c.io_write(0xDE00, 0x46).2);
        assert!(!c.enabled && c.lines() == (false, false));
        assert_eq!(c.io_write(0xDE00, 0), (false, false, false));
        assert_eq!(c.io_read(0xDF00), None);
        assert!(c.press_freeze() && c.enabled && c.freezing);
        c.frozen();
        assert!(c.ultimax() && c.ram_on && c.bank == 0 && !c.freezing);
        let mut a = Vec::new();
        c.canon(&mut a);
        let mut b = Vec::new();
        c.clone().canon(&mut b);
        assert_eq!(a, b);
        c.bank = 1;
        b.clear();
        c.canon(&mut b);
        assert_ne!(a, b);
        assert!(!Cart::new(0, true, false, &[chip(0, 0x8000, BANK, 0)])
            .unwrap()
            .press_freeze());
    }
}
