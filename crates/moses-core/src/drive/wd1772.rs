//! The 1581's WD1772 and mechanism holding an MFM disk, nybulah's `simwd` state machine
//! step for step: type I to IV commands, the status bits and their delays, the motor,
//! spin-up, the index pulse, /RDY and /DISK CHNG, in 2 MHz CPU cycles.
//!
//! Byte `j` of an `n`-byte track passes in rotation units `[jP/n, (j+1)P/n)` of the
//! period `P`, the index first; the spindle turns while CIA port A's PA2 runs the motor.
//! Events run lazily, up to each access.

use std::collections::BTreeMap;

use crate::wire::{take_bytes, Wire};

pub const CPU_HZ: i64 = 2_000_000;
pub const MFM_BPS: i64 = 250_000;
pub const INDEX_FRACTION: f64 = 0.02;
pub const NEVER: i64 = 1 << 62;
pub const MARK: u8 = 1;
pub const WEAK: u8 = 2;

const IDLE: i64 = 0;
const STEP: i64 = 1;
const DELAY: i64 = 2;
const SPIN: i64 = 3;
const RTWAIT: i64 = 4;
const WTWAIT: i64 = 5;
const IDSRCH: i64 = 6;
const IDFLD: i64 = 7;
const DAMSRCH: i64 = 8;
const RDATA: i64 = 9;
const RTDATA: i64 = 10;
const WGAP: i64 = 11;
const WDATA: i64 = 12;
const WTFIRST: i64 = 13;
const WTDATA: i64 = 14;

pub const BUSY: i64 = 0x01;
pub const DRQ: i64 = 0x02;
pub const LD: i64 = 0x04;
pub const CRCE: i64 = 0x08;
pub const RNF: i64 = 0x10;
pub const RT: i64 = 0x20;
pub const WPROT: i64 = 0x40;
pub const MO: i64 = 0x80;
pub const IP: i64 = DRQ;
pub const T0: i64 = LD;
pub const SU: i64 = RT;
pub const H_FLAG: i64 = 0x08;
pub const V_FLAG: i64 = 0x04;
pub const E_FLAG: i64 = 0x04;
pub const U_FLAG: i64 = 0x10;
pub const M_FLAG: i64 = 0x10;
pub const T0_OK: i64 = 0;
pub const T0_NEVER: i64 = 1;
pub const T0_ALWAYS: i64 = 2;
const STEP_MS: [[i64; 4]; 2] = [[6, 12, 2, 3], [6, 12, 20, 30]];
/// Cycles between step pulses by chip (WD1772, WD1770) and the command's rate bits.
pub const STEP_CYCLES: [[i64; 4]; 2] = {
    let mut out = STEP_MS;
    let mut i = 0;
    while i < 8 {
        out[i / 4][i % 4] *= CPU_HZ / 1000;
        i += 1;
    }
    out
};
pub const SETTLE: i64 = 15 * CPU_HZ / 1000;
pub const IP_LIMIT: i64 = 6;
pub const SPINUP_IP: i64 = 6;
pub const MO_IDLE_IP: i64 = 9;
pub const DAM_WINDOW: i64 = 43;
pub const WSEC_DRQ: i64 = 2;
pub const WSEC_GAP: i64 = 22;
/// Cycles a read byte waits in the data register before it is lost.
pub const DRQ_WINDOW: i64 = 41;
pub const WSEC_LD: i64 = WSEC_DRQ + 9;
pub const WT_FIRST: i64 = 3;
pub const BUSY_VALID: i64 = 24 * CPU_HZ / 1_000_000;
pub const STATUS_VALID: i64 = 32 * CPU_HZ / 1_000_000;
pub const EARLY: i64 = 16 * CPU_HZ / 1_000_000;
pub const FORCE_GAP: i64 = EARLY;
pub const DIR_SETUP: i64 = 24 * CPU_HZ / 1_000_000;
/// The DOS polls for BUSY after each command and a type I command that steps nowhere ends
/// as BUSY becomes valid; BUSY reads set this long after that so the DOS sees it.
pub const BUSY_MIN: i64 = STATUS_VALID - BUSY_VALID;
/// The DOS's Read Address loop tests BUSY before DRQ, so BUSY outlasts the last byte's DRQ
/// by a byte time.
pub const RA_TAIL: i64 = 8 * CPU_HZ / MFM_BPS * 8;
const IDAM_MIN: i64 = 0xFC;
const DAM_FIRST: i64 = 0xF8;
const DAM_LAST: i64 = 0xFB;
const DAM_NORMAL: i64 = 0xFA;
const SYNC: i64 = 0xA1;
pub const PA_SIDE: u8 = 0x01;
pub const PA_RDY: u8 = 0x02;
pub const PA_MOTOR: u8 = 0x04;
pub const PA_CHNG: u8 = 0x80;
pub const OUTER_STOP: i64 = -1;
pub const INNER_STOP: i64 = 83;
pub const CYLINDERS: i64 = INNER_STOP + 1;
const SYNC_BYTE_CELLS: i64 = 7;

/// The integer constants by nybulah's `simwd` names, in its units (cycles at [`CPU_HZ`]).
pub const NAMED: &[(&str, i64)] = &[
    ("CPU_HZ", CPU_HZ),
    ("MFM_BPS", MFM_BPS),
    ("NEVER", NEVER),
    ("MARK", MARK as i64),
    ("WEAK", WEAK as i64),
    ("BUSY", BUSY),
    ("DRQ", DRQ),
    ("LD", LD),
    ("CRCE", CRCE),
    ("RNF", RNF),
    ("RT", RT),
    ("WPROT", WPROT),
    ("MO", MO),
    ("IP", IP),
    ("T0", T0),
    ("SU", SU),
    ("H_FLAG", H_FLAG),
    ("V_FLAG", V_FLAG),
    ("E_FLAG", E_FLAG),
    ("U_FLAG", U_FLAG),
    ("M_FLAG", M_FLAG),
    ("T0_OK", T0_OK),
    ("T0_NEVER", T0_NEVER),
    ("T0_ALWAYS", T0_ALWAYS),
    ("SETTLE", SETTLE),
    ("IP_LIMIT", IP_LIMIT),
    ("SPINUP_IP", SPINUP_IP),
    ("MO_IDLE_IP", MO_IDLE_IP),
    ("DAM_WINDOW", DAM_WINDOW),
    ("WSEC_DRQ", WSEC_DRQ),
    ("WSEC_GAP", WSEC_GAP),
    ("DRQ_WINDOW", DRQ_WINDOW),
    ("WSEC_LD", WSEC_LD),
    ("WT_FIRST", WT_FIRST),
    ("BUSY_VALID", BUSY_VALID),
    ("STATUS_VALID", STATUS_VALID),
    ("EARLY", EARLY),
    ("FORCE_GAP", FORCE_GAP),
    ("DIR_SETUP", DIR_SETUP),
    ("PA_SIDE", PA_SIDE as i64),
    ("PA_RDY", PA_RDY as i64),
    ("PA_MOTOR", PA_MOTOR as i64),
    ("PA_CHNG", PA_CHNG as i64),
    ("OUTER_STOP", OUTER_STOP),
    ("INNER_STOP", INNER_STOP),
    ("CYLINDERS", CYLINDERS),
    ("BUSY_MIN", BUSY_MIN),
    ("RA_TAIL", RA_TAIL),
];
const SYNC_CELLS: [i64; 2] = [0x4489, 0x5224];

const fn crc_table() -> [u16; 256] {
    let mut t = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ 0x1021
            } else {
                c << 1
            } & 0xFFFF;
            k += 1;
        }
        t[i] = c as u16;
        i += 1;
    }
    t
}

const TABLE: [u16; 256] = crc_table();

/// CRC-16-CCITT of one more byte.
pub const fn crc(c: i64, v: i64) -> i64 {
    (c << 8 & 0xFFFF) ^ TABLE[((c >> 8 ^ v) & 0xFF) as usize] as i64
}

const SYNC3: i64 = crc(crc(crc(0xFFFF_i64, SYNC), SYNC), SYNC);

/// The 16 MFM cells of byte `v` after data bit `prev`; a marked A1 or C2 misses a clock.
pub fn mfm_word(v: i64, mut prev: i64, mark: bool) -> i64 {
    let mut x = 0;
    for i in (0..8).rev() {
        let d = v >> i & 1;
        x = x << 2 | (1 - (prev | d)) << 1 | d;
        prev = d;
    }
    if mark && (v == 0xA1 || v == 0xC2) {
        x &= !(1 << (15 - if v == 0xC2 { 8 } else { 10 }));
    }
    x
}

fn data_bits(x: i64) -> i64 {
    (0..8).rev().fold(0, |v, i| v << 1 | x >> (2 * i) & 1)
}

fn is_sync(x: i64) -> bool {
    SYNC_CELLS.contains(&x)
}

/// One track: its bytes and flags (capacity long) and its length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MfmSurface {
    pub data: Vec<u8>,
    pub flags: Vec<u8>,
    pub len: usize,
}

/// The tunables nybulah's `Wd` takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WdConfig {
    /// 0 for the WD1772's step rates, 1 for the WD1770's.
    pub chip: i64,
    pub spinup: i64,
    pub force_busy: i64,
    pub drq_lead: i64,
    /// Extra read deadline in cycles. Zero disables it, -1 applies DRQ_WINDOW
    /// only outside Read Sector, where the next byte sets the deadline.
    pub drq_window: i64,
    pub tr00: i64,
    pub stops: (i64, i64),
    /// Cycles from `BUSY_VALID` after a command write during which BUSY reads set,
    /// though the command has ended (0: nybulah's model).
    pub busy_min: i64,
    /// Cycles BUSY stays set after Read Address delivers its last byte (0: nybulah's
    /// model, where it clears with that byte's DRQ).
    pub ra_tail: i64,
}

impl Default for WdConfig {
    fn default() -> Self {
        WdConfig {
            chip: 0,
            spinup: 0,
            force_busy: 0,
            drq_lead: 0,
            drq_window: -1,
            tr00: T0_OK,
            stops: (OUTER_STOP, INNER_STOP),
            busy_min: BUSY_MIN,
            ra_tail: RA_TAIL,
        }
    }
}

/// A track's bytes and their [`MARK`]/[`WEAK`] flags.
pub type MfmBytes = (Vec<u8>, Vec<u8>);

/// An MFM disk as the drive takes it.
#[derive(Clone, Debug, PartialEq)]
pub struct MfmDisk {
    /// `((cylinder, head), (data, flags))`.
    pub tracks: Vec<((u8, u8), MfmBytes)>,
    pub rpm: f64,
    pub index_fraction: f64,
    pub seed: u64,
    pub write_protect: bool,
}

impl Default for MfmDisk {
    fn default() -> Self {
        MfmDisk {
            tracks: Vec::new(),
            rpm: 300.0,
            index_fraction: INDEX_FRACTION,
            seed: 0,
            write_protect: false,
        }
    }
}

macro_rules! fields {
    ($name:ident { $($f:ident),* $(,)? }) => {
        /// The controller's and mechanism's registers, as nybulah's state vector has them.
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub struct $name { $(pub $f: i64,)* pub id: [i64; 6], pub lw: [i64; 4] }

        impl $name {
            const COUNT: usize = [$(stringify!($f)),*].len() + 10;

            fn put(&self, out: &mut Vec<u8>) {
                $(self.$f.put(out);)*
                self.id.put(out);
                self.lw.put(out);
            }

            fn take(r: &mut &[u8]) -> Self {
                let mut s = $name::default();
                $(s.$f = i64::take(r);)*
                s.id = Wire::take(r);
                s.lw = Wire::take(r);
                s
            }
        }
    };
}

fields!(Regs {
    cmd,
    stat,
    trk,
    sec,
    dat,
    typ,
    mo,
    su,
    ph,
    t,
    b,
    n,
    ip,
    syn,
    crc,
    len,
    crcn,
    after,
    idle,
    dir,
    cyl,
    head,
    motor,
    spc,
    spr,
    bumps,
    inner,
    outer,
    istop,
    t0mode,
    wp,
    disk,
    chg,
    pulses,
    per,
    idx,
    spin,
    wlen,
    nt,
    cap,
    chip,
    viol,
    early,
    rng,
    fi,
    cw,
    old,
    fib,
    fbusy,
    live,
    lead,
    slack,
    drqt,
    win,
    wait,
    frame,
    rpm_bits,
    frac_bits,
    seed,
    acc,
    busymin,
    ratail,
});

/// The WD1772 and the mechanism with its disk.
#[derive(Clone, Debug, PartialEq)]
pub struct Wd {
    pub w: Regs,
    pub tracks: BTreeMap<i64, MfmSurface>,
    /// Changes to the tracks so far: an insert, a track set and a byte written each move
    /// it on.
    pub media: u64,
}

impl Wd {
    pub fn new(cfg: WdConfig, disk: Option<MfmDisk>, changed: bool) -> Result<Self, String> {
        let mut w = Regs {
            chip: cfg.chip,
            spin: cfg.spinup,
            fbusy: cfg.force_busy,
            lead: cfg.drq_lead,
            win: cfg.drq_window,
            t0mode: cfg.tr00,
            outer: cfg.stops.0,
            istop: cfg.stops.1,
            busymin: cfg.busy_min,
            ratail: cfg.ra_tail,
            dir: 1,
            typ: 1,
            head: 1,
            fi: -NEVER,
            cw: -NEVER,
            drqt: NEVER,
            slack: NEVER,
            lw: [-NEVER; 4],
            ..Regs::default()
        };
        w.wp = disk.as_ref().is_some_and(|d| d.write_protect) as i64;
        let mut wd = Wd {
            w,
            tracks: BTreeMap::new(),
            media: 0,
        };
        wd.insert(disk, 0, changed)?;
        Ok(wd)
    }

    /// Put `disk` (or none) in at cycle `c`; /DISK CHNG latches when `changed`.
    pub fn insert(&mut self, disk: Option<MfmDisk>, c: i64, changed: bool) -> Result<(), String> {
        let mut tracks = BTreeMap::new();
        if let Some(d) = &disk {
            super::mech::check_speed(d.rpm, (0.0, 1.0))?;
            super::mech::check_index(d.index_fraction)?;
            let wlen = Self::write_len(d.rpm);
            let cap = d
                .tracks
                .iter()
                .map(|(_, (data, _))| data.len() as i64)
                .fold(wlen, i64::max);
            for ((cyl, head), (data, flags)) in &d.tracks {
                if *cyl as i64 >= CYLINDERS || *head > 1 || data.len() != flags.len() {
                    return Err(format!("no track {cyl}/{head} of {} bytes", data.len()));
                }
                let mut s = MfmSurface {
                    data: vec![0; cap as usize],
                    flags: vec![WEAK; cap as usize],
                    len: data.len(),
                };
                s.data[..data.len()].copy_from_slice(data);
                s.flags[..data.len()].copy_from_slice(flags);
                tracks.insert(2 * *cyl as i64 + *head as i64, s);
            }
        }
        self.sync(c);
        let w = &mut self.w;
        w.disk = disk.is_some() as i64;
        w.chg = changed as i64;
        match &disk {
            Some(d) => {
                let per = (CPU_HZ as f64 * 60.0 / d.rpm).round_ties_even() as i64;
                w.per = per;
                w.wlen = Self::write_len(d.rpm);
                w.idx = (d.index_fraction * per as f64).round_ties_even() as i64;
                w.nt = 2 * CYLINDERS;
                w.cap = tracks
                    .values()
                    .map(|s| s.data.len() as i64)
                    .fold(w.wlen, i64::max);
                w.rpm_bits = d.rpm.to_bits() as i64;
                w.frac_bits = d.index_fraction.to_bits() as i64;
                w.seed = d.seed as i64;
                w.rng = (d.seed & 0x7FFF_FFFF) as i64;
                w.wp = d.write_protect as i64;
            }
            None => {
                w.per = (CPU_HZ as f64 * 60.0 / 300.0).round_ties_even() as i64;
                w.wlen = 1;
            }
        }
        self.tracks = tracks;
        self.media += 1;
        if self.w.ph >= SPIN {
            let index = self.w.ph <= WTWAIT;
            self.cursor(c, index);
        }
        Ok(())
    }

    /// Replace track `(cylinder, head)` at cycle `c` with `data` and its `flags`, no longer
    /// than the longest track; over that track the head reads on from the byte under it.
    pub fn set_track(
        &mut self,
        c: i64,
        (cyl, head): (u8, u8),
        data: &[u8],
        flags: &[u8],
    ) -> Result<(), String> {
        if self.w.disk == 0 {
            return Err("no disk is in".into());
        }
        let cap = self.w.cap as usize;
        if cyl as i64 >= CYLINDERS || head > 1 {
            return Err(format!("no track {cyl}/{head}"));
        }
        if data.is_empty() || data.len() > cap || data.len() != flags.len() {
            return Err(format!(
                "a track of {} bytes and {} flags, at most {cap}",
                data.len(),
                flags.len()
            ));
        }
        self.sync(c);
        let mut s = MfmSurface {
            data: vec![0; cap],
            flags: vec![WEAK; cap],
            len: data.len(),
        };
        s.data[..data.len()].copy_from_slice(data);
        s.flags[..data.len()].copy_from_slice(flags);
        let key = 2 * cyl as i64 + head as i64;
        let was = self.tlen(key);
        self.tracks.insert(key, s);
        self.media += 1;
        if self.w.ph >= SPIN && self.tkey() == key && self.tlen(key) != was {
            let index = self.w.ph <= WTWAIT;
            self.cursor(c, index);
        }
        Ok(())
    }

    /// Why a loaded state with `tracks` cannot run, if it cannot: the disk's speed and
    /// index, and the track size its writes allocate.
    pub fn check(&self, tracks: &BTreeMap<i64, MfmSurface>) -> Result<(), String> {
        let w = &self.w;
        if w.disk == 0 {
            return Ok(());
        }
        let rpm = f64::from_bits(w.rpm_bits as u64);
        super::mech::check_speed(rpm, (0.0, 1.0))?;
        super::mech::check_index(f64::from_bits(w.frac_bits as u64))?;
        let longest = tracks
            .values()
            .map(|s| s.data.len() as i64)
            .fold(w.wlen, i64::max);
        if w.wlen != Self::write_len(rpm) || !(w.wlen..=longest).contains(&w.cap) {
            return Err(format!("tracks of {} and {} bytes", w.wlen, w.cap));
        }
        Ok(())
    }

    fn write_len(rpm: f64) -> i64 {
        (MFM_BPS as f64 / 8.0 * 60.0 / rpm).round_ties_even() as i64
    }

    /// The disk in the drive as it now is: the tracks given and those written.
    pub fn disk(&self) -> Option<MfmDisk> {
        if self.w.disk == 0 {
            return None;
        }
        Some(MfmDisk {
            tracks: self
                .tracks
                .iter()
                .map(|(&k, s)| {
                    (
                        ((k / 2) as u8, (k % 2) as u8),
                        (s.data[..s.len].to_vec(), s.flags[..s.len].to_vec()),
                    )
                })
                .collect(),
            rpm: f64::from_bits(self.w.rpm_bits as u64),
            index_fraction: f64::from_bits(self.w.frac_bits as u64),
            seed: self.w.seed as u64,
            write_protect: self.w.wp != 0,
        })
    }

    fn rot(&self, c: i64) -> i64 {
        if self.w.motor == 0 {
            return self.w.spr;
        }
        self.w.spr + (c - self.w.spc).max(0)
    }

    fn tkey(&self) -> i64 {
        let cyl = self.w.cyl;
        if self.w.disk == 0 || cyl < 0 || 2 * cyl >= self.w.nt {
            return -1;
        }
        2 * cyl + self.w.head
    }

    fn tlen(&self, t: i64) -> i64 {
        if t < 0 {
            return self.w.wlen;
        }
        self.tracks.get(&t).map_or(self.w.wlen, |s| s.len as i64)
    }

    fn at(&self, b: i64, n: i64) -> i64 {
        if self.w.motor == 0 || self.w.disk == 0 {
            return NEVER;
        }
        let p = self.w.per;
        self.w.spc + b.div_euclid(n) * p + (b.rem_euclid(n) * p + n - 1).div_euclid(n) - self.w.spr
    }

    fn cursor(&mut self, c: i64, index: bool) {
        let (n, r, p) = (self.tlen(self.tkey()), self.rot(c), self.w.per);
        self.w.b = if index {
            (r / p + 1) * n
        } else {
            r / p * n + r % p * n / p + 1
        };
    }

    fn rnd(&mut self) -> i64 {
        self.w.rng = (self.w.rng * 1103515245 + 12345) & 0x7FFF_FFFF;
        self.w.rng >> 16 & 0xFF
    }

    fn raw(&self, j: i64) -> (i64, i64) {
        let t = self.tkey();
        if t < 0 {
            return (0, WEAK as i64);
        }
        match self.tracks.get(&t) {
            Some(s) => (s.data[j as usize] as i64, s.flags[j as usize] as i64),
            None => (0, WEAK as i64),
        }
    }

    fn get(&mut self, j: i64) -> (i64, bool) {
        let (v, f) = self.raw(j);
        if f & WEAK as i64 != 0 {
            (self.rnd(), false)
        } else {
            (v, f & MARK as i64 != 0)
        }
    }

    fn cells3(&self, n: i64, j: i64) -> (i64, i64) {
        let (mut p, _) = self.raw((j - 1).rem_euclid(n));
        let (mut x, mut weak) = (0i64, 0i64);
        for k in 0..3 {
            let (v, f) = self.raw((j + k).rem_euclid(n));
            x = x << 16 | mfm_word(v, p & 1, f & MARK as i64 != 0);
            p = v;
            weak |= ((f & WEAK as i64 != 0) as i64) << k;
        }
        (x, weak)
    }

    fn word(x: i64, weak: i64, j: i64, e: i64) -> i64 {
        let s = e - 16 - 16 * j;
        if weak >> (s / 16) & 1 != 0 || weak >> ((s + 15) / 16) & 1 != 0 {
            return -1;
        }
        x >> (32 - s) & 0xFFFF
    }

    fn put_byte(&mut self, j: i64, v: i64, mark: i64) {
        let t = self.tkey();
        if t < 0 {
            return;
        }
        let (cap, wlen) = (self.w.cap as usize, self.w.wlen as usize);
        self.media += 1;
        let s = self.tracks.entry(t).or_insert_with(|| MfmSurface {
            data: vec![0; cap],
            flags: vec![WEAK; cap],
            len: wlen,
        });
        s.data[j as usize] = v as u8;
        s.flags[j as usize] = mark as u8;
    }

    fn tr00(&self) -> bool {
        let mode = self.w.t0mode;
        mode == T0_ALWAYS || mode == T0_OK && self.w.cyl == 0
    }

    fn index_pulse(&self, c: i64) -> bool {
        self.w.disk != 0 && self.rot(c) % self.w.per < self.w.idx
    }

    fn pulse(&mut self, d: i64) {
        let w = &mut self.w;
        w.dir = d;
        w.pulses += 1;
        let pos = w.cyl + d;
        if pos < w.outer {
            w.bumps += 1;
        } else if pos > w.istop {
            w.inner += 1;
        } else {
            w.cyl = pos;
        }
        if w.disk != 0 {
            w.chg = 0;
        }
    }

    fn done(&mut self, c: i64) {
        let idle = self.rot(c);
        let w = &mut self.w;
        (w.ph, w.crcn, w.idle) = (IDLE, 0, idle);
        w.stat &= !BUSY;
    }

    fn expire(&mut self, t: i64) {
        let w = &mut self.w;
        let window = match w.win {
            -1 if w.cmd & 0xE0 == 0x80 => 0,
            -1 => DRQ_WINDOW,
            cycles => cycles,
        };
        if window != 0 && w.stat & DRQ != 0 && t - w.drqt > window {
            w.stat = w.stat & !DRQ | LD;
        }
    }

    fn deliver(&mut self, v: i64, t: i64) {
        self.expire(t);
        let w = &mut self.w;
        if w.stat & DRQ != 0 {
            w.stat |= LD;
        }
        (w.dat, w.drqt) = (v, t);
        w.stat |= DRQ;
    }

    fn loaded(&mut self, t: i64) -> bool {
        let w = &mut self.w;
        let slack = t - w.lw[3];
        if w.stat & DRQ != 0 || slack < w.lead {
            return false;
        }
        w.slack = w.slack.min(slack);
        true
    }

    fn take(&mut self, t: i64) -> i64 {
        if !self.loaded(t) {
            self.w.stat |= LD;
            return 0;
        }
        self.w.dat
    }

    fn mo_idle(&mut self, c: i64) {
        let w = &self.w;
        if w.mo != 0
            && w.ph == IDLE
            && w.disk != 0
            && self.rot(c) / w.per - w.idle / w.per >= MO_IDLE_IP
        {
            (self.w.mo, self.w.su) = (0, 0);
        }
    }

    fn start(&mut self, c: i64) {
        let cmd = self.w.cmd;
        self.mo_idle(c);
        let w = &mut self.w;
        w.typ = if cmd < 0x80 {
            1
        } else if cmd < 0xC0 {
            2
        } else {
            3
        };
        w.live = (w.typ == 1) as i64;
        w.stat = BUSY;
        (w.n, w.ip, w.syn, w.crcn) = (0, 0, 0, 0);
        w.drqt = NEVER;
        let spin = cmd & H_FLAG == 0 && w.mo == 0;
        w.mo = 1;
        if !spin {
            w.su = 1;
            self.go(c);
        } else {
            w.ph = SPIN;
            self.cursor(c, true);
        }
    }

    fn go(&mut self, c: i64) {
        if self.w.typ > 1 && self.w.cmd & E_FLAG != 0 {
            (self.w.ph, self.w.t, self.w.after) = (DELAY, c + SETTLE, 0);
        } else {
            self.main(c);
        }
    }

    fn main(&mut self, c: i64) {
        let cmd = self.w.cmd;
        if self.w.typ == 1 {
            if cmd < 0x10 {
                (self.w.trk, self.w.dat) = (0xFF, 0);
            }
            (self.w.ph, self.w.t, self.w.n) = (STEP, c + DIR_SETUP, 0);
            return;
        }
        if ((cmd & 0xE0) == 0xA0 || cmd >= 0xF0) && self.w.wp != 0 {
            self.w.stat |= WPROT;
            self.done(c);
        } else if (cmd & 0xF0) == 0xE0 {
            self.w.ph = RTWAIT;
            self.cursor(c, true);
        } else if cmd >= 0xF0 {
            let (n, r, p) = (self.tlen(self.tkey()), self.rot(c), self.w.per);
            let b = r / p * n + r % p * n / p;
            let first = self.at(b, n) + BUSY_VALID;
            let t = self.at(b + WT_FIRST, n) + BUSY_VALID;
            (self.w.ph, self.w.n, self.w.t) = (WTFIRST, first, t);
            self.w.stat |= DRQ;
        } else {
            self.w.ph = IDSRCH;
            self.cursor(c, false);
        }
    }

    fn t1_end(&mut self, t: i64) {
        if self.w.cmd & V_FLAG != 0 {
            (self.w.ph, self.w.t, self.w.after) = (DELAY, t + SETTLE, 1);
        } else {
            self.done(t);
        }
    }

    fn step_event(&mut self, t: i64) {
        let cmd = self.w.cmd;
        let rate = STEP_CYCLES[self.w.chip as usize][(cmd & 3) as usize];
        if cmd >= 0x20 {
            if self.w.n != 0 {
                self.t1_end(t);
                return;
            }
            let d = if cmd < 0x40 {
                self.w.dir
            } else if cmd < 0x60 {
                1
            } else {
                -1
            };
            if cmd & U_FLAG != 0 {
                self.w.trk = (self.w.trk + d) & 0xFF;
            }
            self.pulse(d);
            (self.w.n, self.w.t) = (1, t + rate);
            return;
        }
        if self.w.trk == self.w.dat {
            self.t1_end(t);
            return;
        }
        let d = if self.w.dat > self.w.trk { 1 } else { -1 };
        (self.w.dir, self.w.trk) = (d, (self.w.trk + d) & 0xFF);
        if d < 0 && self.tr00() {
            self.w.trk = 0;
            self.t1_end(t);
            return;
        }
        self.pulse(d);
        self.w.t = t + rate;
    }

    fn delay_event(&mut self, t: i64) {
        if self.w.after == 2 {
            self.done(t);
        } else if self.w.after != 0 {
            (self.w.ph, self.w.ip, self.w.syn) = (IDSRCH, 0, 0);
            self.cursor(t, false);
        } else {
            self.main(t);
        }
    }

    fn track_slot(&mut self, j: i64, t: i64) {
        if self.w.crcn != 0 {
            self.w.crcn = 0;
            self.put_byte(j, self.w.crc & 0xFF, 0);
            return;
        }
        let v = self.take(t);
        self.w.stat |= DRQ;
        match v {
            0xF5 => {
                self.put_byte(j, SYNC, MARK as i64);
                self.w.crc = SYNC3;
            }
            0xF6 => {
                self.put_byte(j, 0xC2, MARK as i64);
                self.w.crc = crc(self.w.crc, 0xC2);
            }
            0xF7 => {
                self.put_byte(j, self.w.crc >> 8, 0);
                self.w.crcn = 1;
            }
            _ => {
                self.put_byte(j, v, 0);
                self.w.crc = crc(self.w.crc, v);
            }
        }
    }

    fn index_event(&mut self, b: i64, n: i64, t: i64) {
        let ph = self.w.ph;
        if ph == SPIN {
            (self.w.b, self.w.n) = (b + n, self.w.n + 1);
            if self.w.n >= SPINUP_IP {
                (self.w.su, self.w.n) = (1, 0);
                self.go(t);
            }
        } else if ph == RTWAIT {
            self.w.frame = 16 * b;
            self.rt_event(16 * b, n, t);
        } else {
            let (key, size) = (self.tkey(), self.w.wlen);
            if key >= 0 {
                let cap = self.w.cap as usize;
                self.media += 1;
                self.tracks
                    .entry(key)
                    .or_insert_with(|| MfmSurface {
                        data: vec![0; cap],
                        flags: vec![WEAK; cap],
                        len: 0,
                    })
                    .len = size as usize;
            }
            (self.w.ph, self.w.n, self.w.b) = (WTDATA, 0, b / n * size + 1);
            self.track_slot(0, t);
        }
    }

    fn rt_event(&mut self, e: i64, n: i64, t: i64) {
        let j = (e - 17).div_euclid(16);
        let (x, weak) = self.cells3(n, j);
        let b = e - self.w.frame;
        let v = Self::word(x, weak, j, e);
        if b == 16 || b >= SYNC_BYTE_CELLS && is_sync(v) {
            let v = Self::word(x, weak, j, e - (b & 1));
            let byte = if v < 0 { self.rnd() } else { data_bits(v) };
            self.deliver(byte, t);
        }
        if self.w.ph == RTWAIT {
            self.w.ph = RTDATA;
        } else if e % (16 * n) == 0 {
            self.done(t);
            return;
        }
        let mut k = 1;
        while k < 16 && !is_sync(Self::word(x, weak, j, e + k)) {
            k += 1;
        }
        self.w.frame = e;
        self.w.b = (e + k).min((e / (16 * n) + 1) * 16 * n);
    }

    fn search(&mut self, v: i64, mk: bool) {
        if mk && v == SYNC {
            self.w.syn += 1;
            return;
        }
        if self.w.syn == 3 && !mk && v >= IDAM_MIN {
            (self.w.ph, self.w.n, self.w.crc) = (IDFLD, 0, crc(SYNC3, v));
        }
        self.w.syn = 0;
    }

    fn id_byte(&mut self, v: i64, t: i64) {
        self.w.id[self.w.n as usize] = v;
        (self.w.crc, self.w.n) = (crc(self.w.crc, v), self.w.n + 1);
        let cmd = self.w.cmd;
        let ra = (cmd & 0xF0) == 0xC0;
        if ra {
            self.deliver(v, t);
        }
        if self.w.n < 6 {
            return;
        }
        let ok = self.w.crc == 0;
        (self.w.ph, self.w.syn) = (IDSRCH, 0);
        if ra {
            if !ok {
                self.w.stat |= CRCE;
            }
            self.w.sec = self.w.id[0];
            if self.w.ratail > 0 {
                (self.w.ph, self.w.t, self.w.after) = (DELAY, t + self.w.ratail, 2);
            } else {
                self.done(t);
            }
            return;
        }
        if self.w.id[0] != self.w.trk || self.w.typ == 2 && self.w.id[2] != self.w.sec {
            return;
        }
        if !ok {
            self.w.stat |= CRCE;
            return;
        }
        self.w.stat &= !CRCE;
        if self.w.typ == 1 {
            self.done(t);
            return;
        }
        (self.w.len, self.w.n) = (128 << (self.w.id[3] & 3), 0);
        self.w.ph = if cmd & 0x20 != 0 { WGAP } else { DAMSRCH };
    }

    fn dam_byte(&mut self, v: i64, mk: bool) {
        self.w.n += 1;
        if mk && v == SYNC {
            self.w.syn += 1;
        } else if self.w.syn >= 3 && !mk && (DAM_FIRST..=DAM_LAST).contains(&v) {
            self.w.stat = self.w.stat & !RT | if v < DAM_NORMAL { RT } else { 0 };
            (self.w.crc, self.w.ph, self.w.n) = (crc(SYNC3, v), RDATA, 0);
            return;
        } else {
            self.w.syn = 0;
        }
        if self.w.n >= DAM_WINDOW {
            (self.w.ph, self.w.syn) = (IDSRCH, 0);
        }
    }

    fn data_byte(&mut self, v: i64, t: i64) {
        self.w.crc = crc(self.w.crc, v);
        if self.w.n < self.w.len {
            self.deliver(v, t);
        }
        self.w.n += 1;
        if self.w.n < self.w.len + 2 {
            return;
        }
        if self.w.crc != 0 {
            self.w.stat |= CRCE;
            self.done(t);
        } else if self.w.cmd & M_FLAG != 0 {
            self.w.sec = (self.w.sec + 1) & 0xFF;
            (self.w.ph, self.w.ip, self.w.syn) = (IDSRCH, 0, 0);
        } else {
            self.done(t);
        }
    }

    fn read_event(&mut self, b: i64, n: i64, t: i64) {
        let (v, mk) = self.get((b - 1).rem_euclid(n));
        let ph = self.w.ph;
        if ph == RDATA {
            self.data_byte(v, t);
            return;
        }
        if b % n == 0 {
            self.w.ip += 1;
        }
        if ph == IDSRCH {
            self.search(v, mk);
        } else if ph == IDFLD {
            self.id_byte(v, t);
        } else {
            self.dam_byte(v, mk);
        }
        if self.w.ph == IDSRCH && self.w.ip >= IP_LIMIT {
            self.w.stat |= RNF;
            self.done(t);
        }
    }

    fn sector_slot(&mut self, j: i64, t: i64) {
        let (k, size) = (self.w.n, self.w.len);
        self.w.n = k + 1;
        if k < 12 {
            self.put_byte(j, 0, 0);
        } else if k < 15 {
            self.put_byte(j, SYNC, MARK as i64);
        } else if k == 15 {
            let v = if self.w.cmd & 1 != 0 {
                DAM_FIRST
            } else {
                DAM_LAST
            };
            self.w.crc = crc(SYNC3, v);
            self.put_byte(j, v, 0);
        } else if k < 16 + size {
            let v = self.take(t);
            if k < 15 + size {
                self.w.stat |= DRQ;
            }
            self.w.crc = crc(self.w.crc, v);
            self.put_byte(j, v, 0);
        } else if k < 18 + size {
            let v = if k == 16 + size {
                self.w.crc >> 8
            } else {
                self.w.crc & 0xFF
            };
            self.put_byte(j, v, 0);
        } else if k == 18 + size {
            self.put_byte(j, 0xFF, 0);
        } else {
            self.done(t);
        }
    }

    fn first_event(&mut self, t: i64) {
        if !self.loaded(t) || self.w.lw[3] < self.w.n {
            self.w.stat |= LD;
            self.done(t);
            return;
        }
        self.w.ph = WTWAIT;
        self.cursor(t, true);
    }

    fn write_event(&mut self, b: i64, n: i64, t: i64) {
        let (ph, j) = (self.w.ph, b % n);
        if ph == WTDATA {
            if j == 0 {
                self.done(t);
            } else {
                self.track_slot(j, t);
            }
        } else if ph == WGAP {
            self.w.n += 1;
            if self.w.n == WSEC_DRQ {
                self.w.stat |= DRQ;
            }
            if self.w.n == WSEC_LD && !self.loaded(t) {
                self.w.stat |= LD;
                self.done(t);
                return;
            }
            if self.w.n < WSEC_GAP {
                return;
            }
            (self.w.ph, self.w.n) = (WDATA, 0);
            self.sector_slot(j, t);
        } else {
            self.sector_slot(j, t);
        }
    }

    /// The cycle of the controller's next event.
    pub fn due(&self) -> i64 {
        let ph = self.w.ph;
        if ph == IDLE {
            return NEVER;
        }
        if ph <= DELAY || ph == WTFIRST {
            return self.w.t;
        }
        let n = self.tlen(self.tkey());
        if ph == RTDATA {
            self.at(self.w.b, 16 * n)
        } else {
            self.at(self.w.b, n)
        }
    }

    fn event(&mut self, t: i64) {
        let ph = self.w.ph;
        if ph == STEP {
            self.step_event(t);
        } else if ph == DELAY {
            self.delay_event(t);
        } else if ph == WTFIRST {
            self.first_event(t);
        } else {
            let (b, n) = (self.w.b, self.tlen(self.tkey()));
            self.w.b = b + 1;
            if ph == RTDATA {
                self.rt_event(b, n, t);
            } else if ph <= WTWAIT {
                self.index_event(b, n, t);
            } else if ph < RTDATA {
                self.read_event(b, n, t);
            } else {
                self.write_event(b, n, t);
            }
        }
    }

    /// Run every controller event up to cycle `c`.
    pub fn sync(&mut self, c: i64) {
        let mut t = self.due();
        while t <= c {
            self.event(t);
            t = self.due();
        }
    }

    fn access(&mut self, pc: i64) {
        if pc >= 0 && pc & 3 == 0 {
            self.w.viol += 1;
        }
    }

    fn status(&mut self, c: i64) -> i64 {
        self.mo_idle(c);
        let w = &self.w;
        let mo = if w.mo != 0 { MO } else { 0 };
        if c < w.fib {
            return BUSY | mo;
        }
        if w.typ != 1 {
            return w.stat & !MO | mo;
        }
        let mut v = w.stat & (BUSY | CRCE | RNF) | mo | if w.su != 0 { SU } else { 0 };
        if w.live != 0 {
            v |= if self.tr00() { T0 } else { 0 } | if self.index_pulse(c) { IP } else { 0 };
        }
        v | if w.wp != 0 { WPROT } else { 0 }
    }

    fn visible(&mut self, c: i64, count: i64) -> i64 {
        let v = self.status(c);
        let dt = c - self.w.cw;
        if dt >= STATUS_VALID {
            return v;
        }
        self.w.early += count;
        if dt < BUSY_VALID {
            return self.w.old;
        }
        let held = if self.w.acc != 0 && dt < BUSY_VALID + self.w.busymin {
            BUSY
        } else {
            0
        };
        (v | held) & BUSY | self.w.old & !BUSY
    }

    /// A read of register `reg` at cycle `c` by the instruction at `pc` (-1: none).
    pub fn read(&mut self, reg: u8, c: i64, pc: i64) -> u8 {
        self.sync(c);
        self.access(pc);
        self.expire(c);
        let reg = (reg & 3) as usize;
        if reg == 0 {
            return self.visible(c, 1) as u8;
        }
        if c - self.w.lw[reg] < EARLY {
            self.w.early += 1;
        }
        match reg {
            1 => self.w.trk as u8,
            2 => self.w.sec as u8,
            _ => {
                if self.w.stat & DRQ != 0 {
                    self.w.wait = self.w.wait.max(c - self.w.drqt);
                }
                self.w.stat &= !DRQ;
                self.w.dat as u8
            }
        }
    }

    /// What a read of `reg` at cycle `c` would give, changing nothing.
    pub fn peek(&self, reg: u8, c: i64) -> u8 {
        self.clone().read(reg, c, -1)
    }

    fn force(&mut self, c: i64) {
        self.w.fi = c;
        if self.w.stat & BUSY != 0 {
            self.done(c);
        } else {
            let w = &mut self.w;
            (w.typ, w.stat, w.su, w.fib) = (1, 0, 0, c + w.fbusy);
            w.live = 0;
        }
    }

    /// A write of `v` to register `reg` at cycle `c` by the instruction at `pc`.
    pub fn write(&mut self, reg: u8, v: u8, c: i64, pc: i64) {
        self.sync(c);
        self.access(pc);
        let v = v as i64;
        let busy = self.w.stat & BUSY != 0 || c < self.w.fib;
        let reg = (reg & 3) as usize;
        match reg {
            0 => {
                self.w.old = self.visible(c, 0);
                self.w.cw = c;
                self.w.acc = 0;
                if v & 0xF0 == 0xD0 {
                    self.force(c);
                } else if !busy {
                    self.w.acc = 1;
                    if c - self.w.fi < FORCE_GAP {
                        self.w.early += 1;
                    }
                    self.w.cmd = v;
                    self.start(c);
                }
            }
            3 => {
                self.w.dat = v;
                self.w.stat &= !DRQ;
            }
            1 if !busy => self.w.trk = v,
            2 if !busy => self.w.sec = v,
            _ => {}
        }
        self.w.lw[reg] = c;
    }

    /// CIA port A's output pins at cycle `c`: PA2 low runs the motor, PA0 low selects
    /// physical head 1.
    pub fn control(&mut self, c: i64, pa: u8) {
        self.sync(c);
        let motor = (pa & PA_MOTOR == 0) as i64;
        let head = (pa & PA_SIDE == 0) as i64;
        if motor != self.w.motor {
            if motor != 0 {
                self.w.spc = c + self.w.spin;
            } else {
                self.w.spr = self.rot(c);
            }
            self.w.motor = motor;
        }
        if head != self.w.head {
            self.w.head = head;
            if self.w.ph >= SPIN {
                let index = self.w.ph <= WTWAIT;
                self.cursor(c, index);
            }
        }
    }

    /// Port A's input pins `pa` with /RDY (a disk in and up to speed) and /DISK CHNG.
    pub fn inputs(&mut self, c: i64, mut pa: u8) -> u8 {
        self.sync(c);
        if self.w.disk != 0 && self.w.motor != 0 && c >= self.w.spc {
            pa &= !PA_RDY;
        }
        if self.w.chg != 0 {
            pa &= !PA_CHNG;
        }
        pa
    }

    /// Port A's input pins as they would read, changing nothing.
    pub fn peek_inputs(&self, c: i64, pa: u8) -> u8 {
        self.clone().inputs(c, pa)
    }

    pub const SAVE_LEN: usize = Regs::COUNT * 8;

    /// The fixed-size state; the tracks are saved apart.
    pub fn save(&self, out: &mut Vec<u8>) {
        self.w.put(out);
    }

    pub fn load(&mut self, r: &mut &[u8]) {
        self.w = Regs::take(r);
    }

    pub fn save_tracks(&self, out: &mut Vec<u8>) {
        (self.tracks.len() as u32).put(out);
        for (&k, s) in &self.tracks {
            k.put(out);
            (s.len as u32).put(out);
            (s.data.len() as u32).put(out);
            out.extend(&s.data);
            out.extend(&s.flags);
        }
    }

    pub fn load_tracks(r: &mut &[u8]) -> Result<BTreeMap<i64, MfmSurface>, &'static str> {
        let short = "a WD1772 state cut short";
        if r.len() < 4 {
            return Err(short);
        }
        let mut tracks = BTreeMap::new();
        for _ in 0..u32::take(r) {
            if r.len() < 16 {
                return Err(short);
            }
            let k = i64::take(r);
            let len = u32::take(r) as usize;
            let cap = u32::take(r) as usize;
            if r.len() < 2 * cap || len > cap {
                return Err(short);
            }
            let data = take_bytes(r, cap).to_vec();
            let flags = take_bytes(r, cap).to_vec();
            tracks.insert(k, MfmSurface { data, flags, len });
        }
        Ok(tracks)
    }
}

#[cfg(test)]
mod tests;
