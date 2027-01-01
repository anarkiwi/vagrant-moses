//! Everything the 6510 sees besides itself: banked memory, the I/O page and the chips.

use std::collections::VecDeque;
use std::sync::Arc;

use jennings_core::Bus;
use retrochipmap::c64::{self, region, Region};

use crate::cart::{self, Cart, CART};
use crate::cia::Cia;
use crate::copies::Copies;
use crate::inputs::Inputs;
use crate::lines::{Lines, REU};
use crate::profile::Profiler;
use crate::reu::{Port, Reu};
use crate::sched::{Sched, E_BADLINE, E_CLEAR_INT, E_EDGE, E_VIC, PHI1};
use crate::seg::{Segs, END_IO};
use crate::sid::{SidShared, OSC3};
use crate::smc::Recorder;
use crate::tape::{Tape, SENSE};
use crate::trace::Tracer;
use crate::vic::Vic;
use crate::wp::{self, Watchpoints};

pub const IO: u8 = 255;
pub const RAM: usize = 0;
pub const BASIC: usize = 1;
pub const CHARGEN: usize = 2;
pub const KERNAL: usize = 3;
/// The images of [`Sys::rom`] past the ROMs: the cartridge's windows and the open bus.
const CART_IMAGE: usize = CART as usize - 1;
/// The first I/O page of each chip after the VIC-II, and of the expansion port.
pub(crate) const SID_PAGE: u16 = (c64::SID_BASE >> 8) as u16;
pub(crate) const COLOUR_PAGE: u16 = (c64::COLOUR_RAM_BASE >> 8) as u16;
pub(crate) const CIA1_PAGE: u16 = (c64::CIA1_BASE >> 8) as u16;
pub(crate) const CIA2_PAGE: u16 = (c64::CIA2_BASE >> 8) as u16;
pub(crate) const PORT_PAGE: u16 = (c64::CIA2_END >> 8) as u16;

/// What answers at a SID base: a host device, or a logging device that asks the host
/// (with the host index) only for the registers a chip drives.
pub enum SidDev {
    Host(usize),
    Logged(Arc<SidShared>, usize),
}

/// The Python side of the machine: SID devices, the event sink and the hooks.
pub trait Host {
    /// Execute the decoded instruction on this machine’s bus at its scheduled cycle.
    fn execute(&mut self, cpu: &mut jennings_core::Cpu, s: &mut Sys)
    where
        Self: Sized,
    {
        cpu.step(&mut BusRef { s, h: self });
    }
    /// The run feeds the segment profiler ([`crate::seg::Profiled`]).
    const SEG: bool = false;
    /// The run checks the CPU's accesses against the watchpoints and tracks copy provenance
    /// ([`crate::wp::Watched`]).
    const WATCH: bool = false;
    fn sid_read(&mut self, dev: usize, cycle: i64, reg: u8) -> u8;
    fn sid_write(&mut self, dev: usize, cycle: i64, reg: u8, value: u8);
    fn event(&mut self, cycle: i64, name: u8);
    fn trap(&mut self, core: &mut crate::Core) -> bool;
    fn decode(&mut self, core: &mut crate::Core);
    fn port_write(&mut self, core: &mut crate::Core);
    /// The trap may change the machine (a driver program's only counts and stops).
    fn trap_writes(&self) -> bool {
        true
    }
    /// An I/O access the CPU or a DMA made: `value` read from or written to `addr`.
    fn io(&mut self, _addr: u16, _value: u8, _write: bool) {}
    /// RAM is the host's ([`Host::ext_read`], [`Host::ext_write`]) rather than the machine's
    /// own, which then only shadows it.
    const EXT: bool = false;
    /// A RAM read when [`Host::EXT`].
    fn ext_read(&mut self, _addr: u16) -> u8 {
        0
    }
    /// A RAM write when [`Host::EXT`] (I/O writes excepted).
    fn ext_write(&mut self, _addr: u16, _value: u8) {}
    /// A callback failed: the run ends at the next cycle.
    fn failed(&self) -> bool {
        false
    }
}

/// The 6510 port `$01` as read: output bits as written, inputs as the C64 pulls.
pub fn port_read(ddr: u8, data: u8) -> u8 {
    let pins = 0x3F & !ddr | data & ddr;
    let mut value = (data | !ddr) & (pins | 0x17);
    if ddr & 0x20 == 0 {
        value &= !0x20;
    }
    value & !(!ddr & 0xC0)
}

/// `(basic, kernal, chargen, io)` mapped for the port's effective low bits.
pub const fn banking(bits: u8) -> (bool, bool, bool, bool) {
    let io = region(bits, c64::IO_BASE as u16);
    (
        matches!(region(bits, c64::BASIC_BASE as u16), Region::Basic),
        matches!(region(bits, c64::KERNAL_BASE as u16), Region::Kernal),
        matches!(io, Region::Chargen),
        matches!(io, Region::Io),
    )
}

/// Fire every event of the chips due at or before half-cycle `limit`, in order.
pub fn run_chips(sched: &mut Sched, vic: &mut Vic, cia: &mut [Cia; 2], ln: &mut Lines, limit: i64) {
    while let Some(ev) = sched.pop_due(limit) {
        match ev {
            E_VIC | E_BADLINE | E_EDGE => vic.fire(ev, sched, ln),
            E_CLEAR_INT => ln.remove_irq(),
            _ => {
                let i = if cia[0].owns(ev) { 0 } else { 1 };
                cia[i].fire(ev, sched, ln);
            }
        }
    }
}

pub struct Sys {
    pub sched: Sched,
    pub vic: Vic,
    pub cia: [Cia; 2],
    pub ln: Lines,
    pub ram: Box<[u8; 0x10000]>,
    /// BASIC, CHARGEN and KERNAL, then the cartridge's windows ([`cart::CART`]) and the
    /// unconnected Ultimax pages ([`cart::OPEN`]), shared between forks until one is written
    /// (see [`Sys::rom_mut`]).
    pub rom: [Arc<[u8; 0x10000]>; 5],
    /// A ROM's memory was handed out mutably: forks copy the ROMs instead of sharing them.
    pub rom_pinned: bool,
    pub map: [u8; 16],
    pub colour: Box<[u8; 0x400]>,
    pub port_dir: u8,
    pub port_data: u8,
    pub bits: i32,
    pub io: bool,
    pub pending: VecDeque<(u16, u8)>,
    pub last_read: u8,
    pub last_load: i32,
    pub seed: u32,
    /// SID device bases (as keyed by the caller) and their host index.
    pub sids: Vec<(u32, SidDev)>,
    pub events: Vec<(i64, u8)>,
    pub custom_sink: bool,
    pub port_dirty: bool,
    /// The REU at `$DF00`, out of its slot while it runs a DMA cycle.
    pub reu: Option<Box<Reu>>,
    /// A DMA is pending or running: the CPU halts at its next read cycle.
    pub dma: bool,
    /// The instruction being executed is a read-modify-write.
    pub rmw: bool,
    /// The SMC recorder, when armed.
    pub rec: Option<Box<Recorder>>,
    /// The segment profiler, when armed.
    pub seg: Option<Box<Segs>>,
    /// Inputs the run loop applies at their cycles.
    pub inputs: Inputs,
    /// The serial bus's wires, while a [`crate::bus::Bus`] runs the machine.
    pub iec: Option<crate::bus::Iec>,
    /// The data watchpoints, once one was set.
    pub wp: Option<Box<Watchpoints>>,
    /// The copy provenance recorder, when armed.
    pub cp: Option<Box<Copies>>,
    /// The datasette, once a tape is inserted.
    pub tape: Option<Box<Tape>>,
    /// The cartridge on the expansion port, if any.
    pub cart: Option<Box<Cart>>,
    /// The call-stack profiler, when armed.
    pub pf: Option<Box<Profiler>>,
}

impl Sys {
    /// Read an I/O register without acknowledging interrupts or advancing a chip.
    pub fn io_peek(&self, addr: u16) -> u8 {
        if let Some(value) = crate::prog::peek_io(self, addr) {
            return value;
        }
        if let Some(reu) = self.reu.as_ref().filter(|r| addr >> 8 == 0xDF && !r.busy) {
            let v = reu.peek(addr as u8);
            return if addr & 31 == 6 { v | 0xF8 } else { v };
        }
        match Self::sid(&self.sids, addr) {
            Some(SidDev::Logged(state, _)) => {
                // SAFETY: serialised by the machine's run claim.
                unsafe { state.state() }
                    .inspect(self.sched.time(PHI1), (addr & 31) as u8)
                    .unwrap_or(0xFF)
            }
            _ => 0xFF,
        }
    }

    /// Clock every native SID chip up to the current cycle; reads and saved states do not
    /// depend on when a chip is clocked.
    pub fn clock_sids(&self) {
        for (_, dev) in &self.sids {
            if let SidDev::Logged(state, _) = dev {
                // SAFETY: serialised by the machine's run claim.
                unsafe { state.state() }.inspect(self.sched.time(PHI1), OSC3);
            }
        }
    }

    pub fn monitor_page(&self, bank: u16, addr: u16) -> u8 {
        match (bank, addr >> 12) {
            (0, page) => self.map[page as usize],
            (2 | 3, 10 | 11) => BASIC as u8,
            (2, 13) => CHARGEN as u8,
            (3, 13) => IO,
            (2 | 3, 14 | 15) => KERNAL as u8,
            _ => RAM as u8,
        }
    }

    /// Port bits, EXROM, GAME, cartridge RAM, presence and the selected bank.
    pub fn mapping(&self) -> u16 {
        self.cart.as_deref().map_or(0, |c| {
            (self.bits as u16 & 7)
                | (u16::from(c.exrom) << 3)
                | (u16::from(c.game) << 4)
                | (u16::from(c.ram_on) << 5)
                | 64
                | c.bank << 7
        })
    }

    /// An independent copy while no SMC recorder is armed (else `None`). Each logged SID's
    /// state is copied with empty write logs; host devices keep their index. A segment
    /// profiler is armed afresh with the same boundaries; watchpoints are not copied; a
    /// call-stack profiler is copied with its counts.
    pub fn fork(&self) -> Option<Sys> {
        let Sys {
            sched,
            vic,
            cia,
            ln,
            ram,
            rom,
            rom_pinned,
            map,
            colour,
            port_dir,
            port_data,
            bits,
            io,
            pending,
            last_read,
            last_load,
            seed,
            sids,
            events,
            custom_sink,
            port_dirty,
            reu,
            dma,
            rmw,
            rec,
            seg,
            inputs,
            iec: _,
            wp: _,
            cp,
            tape,
            cart,
            pf,
        } = self;
        if rec.is_some() {
            return None;
        }
        let rom = if *rom_pinned {
            rom.each_ref().map(|r| Arc::new(**r))
        } else {
            rom.clone()
        };
        let sids = sids
            .iter()
            .map(|(base, dev)| {
                let dev = match dev {
                    SidDev::Host(i) => SidDev::Host(*i),
                    // SAFETY: serialised by the machine's run claim; no reference outlives
                    // the copy.
                    SidDev::Logged(state, i) => {
                        SidDev::Logged(Arc::new(unsafe { state.view() }.fork().into()), *i)
                    }
                };
                (*base, dev)
            })
            .collect();
        Some(Sys {
            sched: sched.clone(),
            vic: vic.clone(),
            cia: cia.clone(),
            ln: ln.clone(),
            ram: ram.clone(),
            rom,
            rom_pinned: false,
            map: *map,
            colour: colour.clone(),
            port_dir: *port_dir,
            port_data: *port_data,
            bits: *bits,
            io: *io,
            pending: pending.clone(),
            last_read: *last_read,
            last_load: *last_load,
            seed: *seed,
            sids,
            events: events.clone(),
            custom_sink: *custom_sink,
            port_dirty: *port_dirty,
            reu: reu.clone(),
            dma: *dma,
            rmw: *rmw,
            rec: None,
            seg: seg.as_ref().map(|g| Box::new(g.spawn())),
            inputs: inputs.clone(),
            iec: None,
            wp: None,
            cp: cp.clone(),
            tape: tape.clone(),
            cart: cart.clone(),
            pf: pf.clone(),
        })
    }

    /// Image `k` of the map (not [`IO`]): RAM, a ROM or the cartridge's.
    #[inline(always)]
    pub fn image(&self, k: u8) -> &[u8; 0x10000] {
        if k == RAM as u8 {
            &self.ram
        } else {
            &self.rom[k as usize - 1]
        }
    }

    /// The images past the ROMs with nothing mapped: every byte `$FF`, one copy shared.
    pub fn blank() -> Arc<[u8; 0x10000]> {
        static BLANK: std::sync::OnceLock<Arc<[u8; 0x10000]>> = std::sync::OnceLock::new();
        Arc::clone(BLANK.get_or_init(|| Arc::new([0xFF; 0x10000])))
    }

    /// ROM `k` (1-3) for writing: unshared first, and pinned so forks copy it.
    pub fn rom_mut(&mut self, k: usize) -> &mut [u8; 0x10000] {
        self.rom_pinned = true;
        Arc::make_mut(&mut self.rom[k - 1])
    }

    pub fn remap(&mut self) {
        let bits = ((self.port_data | !self.port_dir) & 7) as i32;
        if bits == self.bits {
            return;
        }
        self.bits = bits;
        let (exrom, game) = self.cart.as_deref().map_or((false, false), Cart::lines);
        self.map = cart::pla(bits as u8, exrom, game);
        self.io = self.map[0xD] == IO;
    }

    /// The cartridge changed what it maps: the PLA maps afresh and the cartridge's image
    /// holds its windows.
    pub fn cart_changed(&mut self) {
        self.bits = -1;
        self.remap();
        if let Some(c) = self.cart.as_deref() {
            c.fill(Arc::make_mut(&mut self.rom[CART_IMAGE]));
        }
    }

    /// The cartridge's answer to a read of I/O1 or I/O2 `addr`, if it drives one.
    #[cold]
    #[inline(never)]
    fn cart_io_read(&self, addr: u16) -> Option<u8> {
        self.cart.as_deref()?.io_read(addr)
    }

    /// A write of I/O1 or I/O2 `addr` the cartridge decodes: true when it took it.
    #[cold]
    #[inline(never)]
    fn cart_io_write(&mut self, addr: u16, value: u8) -> bool {
        let Some(c) = self.cart.as_deref_mut() else {
            return false;
        };
        let (decoded, changed, release) = c.io_write(addr, value);
        let ram = c.ram_on && addr >> 8 == 0xDF && c.hw == cart::ACTION_REPLAY;
        if release {
            self.ln.cart_nmi(false, self.sched.time(PHI1));
        }
        if changed {
            self.cart_changed();
        } else if decoded && ram {
            Arc::make_mut(&mut self.rom[CART_IMAGE])[0x9F00 | (addr & 0xFF) as usize] = value;
        }
        decoded
    }

    /// A CPU write to a cartridge page (map kind `k`): whether the RAM below takes it too.
    #[cold]
    #[inline(never)]
    fn cart_store(&mut self, k: u8, addr: u16, value: u8) -> bool {
        let Some(c) = self.cart.as_deref_mut() else {
            return true;
        };
        if k == CART && addr < 0xA000 && c.store(addr, value) {
            Arc::make_mut(&mut self.rom[CART_IMAGE])[addr as usize] = value;
        }
        !c.ultimax()
    }

    /// Hand the events the chips buffered to the sink, in order.
    pub fn flush<H: Host>(&mut self, h: &mut H) {
        if self.ln.buf.is_empty() {
            return;
        }
        if self.custom_sink {
            for (cycle, name) in std::mem::take(&mut self.ln.buf) {
                h.event(cycle, name);
            }
        } else {
            self.events.append(&mut self.ln.buf);
        }
    }

    /// Fire every event due at or before half-cycle `limit`, in order.
    pub fn run_sched(&mut self, limit: i64) {
        run_chips(
            &mut self.sched,
            &mut self.vic,
            &mut self.cia,
            &mut self.ln,
            limit,
        );
    }

    /// The SMC recorder's trace, when both are armed.
    pub fn tracer(&mut self) -> Option<&mut Tracer> {
        self.rec.as_deref_mut()?.tracer.as_deref_mut()
    }

    /// Hand an I/O access the CPU or a DMA made to the recorder's trace and the host.
    fn observe<H: Host>(&mut self, h: &mut H, addr: u16, value: u8, write: bool) {
        let now = self.sched.now >> 1;
        if let Some(t) = self.tracer() {
            t.access(addr, value, write, now);
        }
        self.flush(h);
        h.io(addr, value, write);
    }

    pub fn sid(sids: &[(u32, SidDev)], addr: u16) -> Option<&SidDev> {
        let find = |base: u32| sids.iter().find(|s| s.0 == base).map(|s| &s.1);
        find((addr & 0xFFE0) as u32).or_else(|| {
            if c64::SID_WINDOW.contains(addr) {
                find(c64::SID_BASE)
            } else {
                None
            }
        })
    }

    /// Pass the REU's IRQ line on to the interrupt lines when it changed.
    pub fn reu_line(&mut self) {
        if let Some(r) = self.reu.as_mut() {
            if r.line != r.signalled {
                r.signalled = r.line;
                self.ln.irq(&mut self.sched, r.line, REU);
            }
        }
    }

    fn reu_read(&mut self, addr: u16) -> Option<u8> {
        if addr >> 8 != 0xDF {
            return None;
        }
        let v = self.reu.as_mut()?.read(addr);
        self.reu_line();
        v
    }

    /// One DMA cycle of the REU with BA `ba`; true when the CPU runs this cycle.
    pub fn reu_step<H: Host>(&mut self, h: &mut H, ba: bool) -> bool {
        let Some(mut reu) = self.reu.take() else {
            return true;
        };
        let go = reu.step(ba, &mut BusRef { s: self, h });
        self.reu = Some(reu);
        self.reu_line();
        go
    }

    /// A CPU or DMA read of the I/O byte `addr`, observed.
    pub fn io_read<H: Host>(&mut self, h: &mut H, addr: u16) -> u8 {
        let v = self.io_get(h, addr);
        self.observe(h, addr, v, false);
        v
    }

    pub(crate) fn cpu_write<H: Host>(&mut self, h: &mut H, addr: u16, value: u8, pc: u16) {
        if self.rec.as_ref().is_some_and(|r| r.watching(addr)) {
            let old = crate::prog::peek_io(self, addr).unwrap_or(self.ram[addr as usize]);
            if let Some(r) = self.rec.as_deref_mut() {
                r.transfer(self.sched.now >> 1, addr, value, old, true, false);
            }
        }
        self.observe(h, addr, value, true);
        self.io_put_at(h, addr, value, i32::from(pc));
    }

    /// A CPU or DMA write of the I/O byte `addr`, observed.
    pub fn io_write<H: Host>(&mut self, h: &mut H, addr: u16, value: u8) {
        self.observe(h, addr, value, true);
        self.io_put(h, addr, value);
    }

    /// A read of the I/O byte `addr` as the chips answer it.
    pub fn io_get<H: Host>(&mut self, h: &mut H, addr: u16) -> u8 {
        let page = addr >> 8;
        let value = if let Some(v) = self.reu_read(addr) {
            v
        } else if page < SID_PAGE {
            self.vic.read(addr, &mut self.sched, &mut self.ln)
        } else if let Some(v) = (page >= PORT_PAGE && self.cart.is_some())
            .then(|| self.cart_io_read(addr))
            .flatten()
        {
            v
        } else if !(COLOUR_PAGE..PORT_PAGE).contains(&page) {
            let (cycle, reg) = (self.sched.time(PHI1), (addr & 0x1F) as u8);
            match Self::sid(&self.sids, addr) {
                None => {
                    self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    self.seed as u8
                }
                Some(&SidDev::Host(dev)) => {
                    self.flush(h);
                    h.sid_read(dev, cycle, reg)
                }
                Some(SidDev::Logged(state, dev)) => {
                    // SAFETY: serialised by the machine's run claim; no reference outlives the call.
                    let peeked = unsafe { state.state() }.peek(cycle, reg);
                    match peeked {
                        Some(v) => v,
                        None => {
                            let (state, dev) = (Arc::clone(state), *dev);
                            self.flush(h);
                            let v = h.sid_read(dev, cycle, reg);
                            // SAFETY: as above; the host call has returned.
                            unsafe { state.state() }.settle(cycle, v);
                            v
                        }
                    }
                }
            }
        } else if page < CIA1_PAGE {
            self.colour[(addr & 0x3FF) as usize]
        } else if page == CIA1_PAGE {
            if addr & 0x0F == 0x0D {
                self.srq_poll();
            }
            self.cia[0].read(addr, &mut self.sched, &mut self.ln)
        } else {
            let v = self.cia[1].read(addr, &mut self.sched, &mut self.ln);
            if addr & 0x0F == 0 {
                v & 0x3F | self.serial_in()
            } else {
                v
            }
        };
        self.last_read = value;
        value
    }

    /// A write of the I/O byte `addr` as the chips take it.
    pub fn io_put<H: Host>(&mut self, h: &mut H, addr: u16, value: u8) {
        self.io_put_at(h, addr, value, -1)
    }
    fn io_put_at<H: Host>(&mut self, h: &mut H, addr: u16, value: u8, pc: i32) {
        let page = addr >> 8;
        if page == 0xDF && (self.reu.is_some() || self.dma) {
            if let Some(r) = self.reu.as_mut() {
                self.dma |= r.write(addr, value);
                self.reu_line();
            }
        } else if page < SID_PAGE {
            self.vic.write(addr, value, &mut self.sched, &mut self.ln);
        } else if page >= PORT_PAGE && self.cart.is_some() && self.cart_io_write(addr, value) {
        } else if !(COLOUR_PAGE..PORT_PAGE).contains(&page) {
            let (cycle, reg) = (self.sched.time(PHI1), (addr & 0x1F) as u8);
            match Self::sid(&self.sids, addr) {
                None => {}
                Some(&SidDev::Host(dev)) => {
                    self.flush(h);
                    h.sid_write(dev, cycle, reg, value);
                }
                // SAFETY: serialised by the machine's run claim; no reference outlives the call.
                Some(SidDev::Logged(state, _)) => unsafe { state.state() }.write_from(
                    cycle,
                    reg,
                    value,
                    pc,
                    if pc < 0 { -1 } else { self.last_load },
                ),
            }
        } else if page < CIA1_PAGE {
            self.colour[(addr & 0x3FF) as usize] = value & 0x0F;
        } else {
            let cia = &mut self.cia[(page != CIA1_PAGE) as usize];
            cia.write(addr, value, &mut self.sched, &mut self.ln);
            if page == CIA2_PAGE && addr & 0x0D == 0 {
                let (out, t) = (self.cia[1].pa_pins(), self.sched.now >> 1);
                if let Some(iec) = self.iec.as_mut() {
                    iec.drive(out, t);
                }
            }
        }
    }

    /// CIA 2's PA6 (CLK) and PA7 (DATA) as the bus sets them now.
    pub fn serial_in(&self) -> u8 {
        match &self.iec {
            Some(iec) => iec.read(self.sched.now >> 1),
            None => crate::bus::loopback(self.cia[1].pa_pins()),
        }
    }

    /// Sample SRQ into CIA 1's FLAG.
    pub fn srq_poll(&mut self) {
        let t = self.sched.now >> 1;
        if let Some(iec) = self.iec.as_mut() {
            if iec.srq_fell(t) {
                self.cia[0].flag(&mut self.sched, &mut self.ln);
            }
        }
    }

    /// A read as the CPU makes it, I/O observed.
    #[inline(always)]
    pub fn rd<H: Host>(&mut self, h: &mut H, addr: u16) -> u8 {
        self.read::<H, true>(h, addr)
    }

    /// A read as the CPU would make it, unobserved: the host's and the decode's look.
    #[inline(always)]
    pub fn look<H: Host>(&mut self, h: &mut H, addr: u16) -> u8 {
        self.read::<H, false>(h, addr)
    }

    #[inline(always)]
    fn read<H: Host, const OBS: bool>(&mut self, h: &mut H, addr: u16) -> u8 {
        let v = if addr > 1 {
            let k = self.map[(addr >> 12) as usize];
            if k == IO {
                self.seg_cut::<H>(END_IO);
                if OBS {
                    self.io_read(h, addr)
                } else {
                    self.io_get(h, addr)
                }
            } else if H::EXT && k == RAM as u8 {
                h.ext_read(addr)
            } else {
                self.image(k)[addr as usize]
            }
        } else {
            self.seg_cut::<H>(END_IO);
            if addr != 0 {
                self.port_in()
            } else {
                self.port_dir
            }
        };
        if H::SEG {
            if let Some(g) = self.seg.as_deref_mut() {
                g.read(addr, v);
            }
        }
        v
    }

    /// End the open segment for `why` (an `END_*`) when the run feeds the profiler.
    #[inline(always)]
    pub(crate) fn seg_cut<H: Host>(&mut self, why: usize) {
        if H::SEG {
            if let Some(g) = self.seg.as_deref_mut() {
                g.cut(why);
            }
        }
    }

    /// Whether `addr` is in the I/O page as the CPU maps it now.
    #[inline(always)]
    fn io_mapped(&self, addr: u16) -> bool {
        self.io && addr >> 12 == 0xD
    }

    /// A CPU write the profiler hashes, cut when it reaches I/O, the port or the REU's
    /// `$FF00` trigger.
    #[inline(always)]
    pub fn seg_write(&mut self, addr: u16, value: u8) {
        let io = self.io_mapped(addr) || addr < 2 || addr == 0xFF00 && self.reu.is_some();
        if let Some(g) = self.seg.as_deref_mut() {
            g.write(addr, value);
            if io {
                g.cut(END_IO);
            }
        }
    }

    /// A write as the CPU makes it: I/O writes queue until a write cycle.
    #[inline(always)]
    pub fn wr(&mut self, addr: u16, value: u8) {
        let k = self.map[(addr >> 12) as usize];
        if k >= CART {
            if k == IO {
                self.pending.push_back((addr, value));
                return;
            }
            if !self.cart_store(k, addr, value) {
                return;
            }
        }
        let mut value = value;
        if addr == 0xFF00 && self.reu.as_ref().is_some_and(|r| r.armed) {
            if self.rmw {
                value = self.image(self.map[0xF])[0xFF00];
            }
            self.dma |= self.reu.as_mut().is_some_and(|r| r.ff00());
        }
        if let Some(r) = self.rec.as_deref_mut() {
            let t = (self.sched.now >> 1) + 1;
            let old = self.ram[addr as usize];
            if self.rmw {
                r.transfer(t, addr, self.last_read, old, false, false);
            }
            r.transfer(t + self.rmw as i64, addr, value, old, false, false);
        }
        self.ram[addr as usize] = value;
        if addr < 2 {
            if addr != 0 {
                self.port_data = value;
            } else {
                self.port_dir = value;
            }
            self.remap();
            self.port_dirty = true;
            if let Some(tape) = self.tape.as_deref_mut() {
                let t = (self.sched.now >> 1) + 1 + self.rmw as i64;
                tape.port(self.port_dir, self.port_data, t, &mut self.inputs);
            }
        }
    }

    /// `$01` as the CPU reads it: [`port_read`], the cassette sense low while a key is held.
    pub fn port_in(&self) -> u8 {
        let v = port_read(self.port_dir, self.port_data);
        match &self.tape {
            Some(t) if t.button != crate::tape::Button::Stop && self.port_dir & SENSE == 0 => {
                v & !SENSE
            }
            _ => v,
        }
    }

    /// The tape's edge due at cycle `t` passes the head, falling on FLAG while playing.
    #[cold]
    pub fn tape_edge(&mut self, t: i64) {
        if let Some(tape) = self.tape.as_deref_mut() {
            if tape.edge(t, &mut self.inputs) {
                self.cia[0].flag(&mut self.sched, &mut self.ln);
            }
        }
    }
}

impl<H: Host> Port for BusRef<'_, H> {
    fn dma_cycle(&self) -> i64 {
        self.s.sched.now >> 1
    }

    fn dma_read(&mut self, addr: u16) -> u8 {
        if addr < 2 {
            self.s.ram[addr as usize]
        } else {
            self.s.rd(self.h, addr)
        }
    }

    fn dma_write(&mut self, addr: u16, value: u8) {
        if self.s.io_mapped(addr) {
            self.s.io_write(self.h, addr, value);
        } else {
            let s = &mut *self.s;
            let old = std::mem::replace(&mut s.ram[addr as usize], value);
            if let Some(r) = s.rec.as_deref_mut() {
                r.dma(addr, old, value, s.bits, s.sched.now >> 1);
            }
        }
    }
}

/// The 6510's bus: [`Sys`] and the [`Host`] its devices live on.
pub struct BusRef<'a, H: Host> {
    pub s: &'a mut Sys,
    pub h: &'a mut H,
}

impl<H: Host> Bus for BusRef<'_, H> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        let v = self.s.rd(self.h, addr);
        if H::WATCH && self.s.wp.as_deref().is_some_and(|w| w.reads(addr)) {
            wp::stepped(self.s, addr, v, None);
        }
        v
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        let v = self.s.rd(self.h, addr);
        if let Some(ops) = self.s.tracer().and_then(|t| t.operands.as_mut()) {
            ops.fetch(addr, v);
        }
        v
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.noted(addr, false);
        self.put(addr, v)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.s.last_load = i32::from(addr);
        if H::WATCH {
            if let Some(c) = self.s.cp.as_deref_mut() {
                c.notes.load = Some(addr);
            }
        }
        let v = self.read(addr);
        if let Some(ops) = self.s.tracer().and_then(|t| t.operands.as_mut()) {
            ops.data(addr, v, false);
        }
        v
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        if let Some(ops) = self.s.tracer().and_then(|t| t.operands.as_mut()) {
            ops.data(addr, v, true);
        }
        self.noted(addr, true);
        self.put(addr, v)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        if H::WATCH {
            if let Some(c) = self.s.cp.as_deref_mut() {
                c.notes.pull = Some(addr);
            }
        }
        self.read(addr)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.noted(addr, true);
        self.put(addr, v)
    }
}

impl<H: Host> BusRef<'_, H> {
    /// A CPU write the copy provenance recorder notes: `data` a store or push of a register.
    #[inline(always)]
    fn noted(&mut self, addr: u16, data: bool) {
        if H::WATCH {
            if let Some(c) = self.s.cp.as_deref_mut() {
                c.notes.write(addr, data);
            }
        }
    }

    #[inline(always)]
    fn put(&mut self, addr: u16, v: u8) {
        let s = &mut *self.s;
        if H::WATCH && !s.io_mapped(addr) && s.wp.as_deref().is_some_and(|w| w.writes(addr)) {
            let old = s.ram[addr as usize];
            wp::stepped(s, addr, v, Some(old));
        }
        let io = (s.rec.is_some() && s.io_mapped(addr)).then(|| {
            let before = crate::prog::peek_io(s, addr).unwrap_or(s.ram[addr as usize]);
            (v, before)
        });
        if let Some(r) = s.rec.as_deref_mut() {
            r.note(addr, s.ram[addr as usize], false, io);
        }
        if H::SEG {
            s.seg_write(addr, v);
        }
        if H::EXT && !s.io_mapped(addr) {
            self.h.ext_write(addr, v);
        }
        s.wr(addr, v)
    }
}
