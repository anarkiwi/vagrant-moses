//! Native continuation state. Decode only into an unpublished fork of the same hardware.
use super::Core;
use crate::{bus::Bus, digest::hash, sched::PHI1, sys::SidDev, wire::Wire};
use jennings_core::{CPU_STATE, LINES_STATE};

const MAGIC: &[u8] = b"MOSSTATE\x01";
pub(crate) type Result<T> = std::result::Result<T, &'static str>;

pub(crate) enum Codec<'a> {
    Save(Vec<u8>),
    Load(&'a [u8]),
}

macro_rules! fields {
    ($io:expr, $obj:expr, $($name:ident),+ $(,)?) => {$( $io.field(&mut $obj.$name)?; )+};
}
pub(crate) use fields;

impl Codec<'_> {
    fn take<'a>(r: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
        let (head, rest) = r.split_at_checked(n).ok_or("truncated checkpoint")?;
        *r = rest;
        Ok(head)
    }
    pub(crate) fn field<T: Wire>(&mut self, v: &mut T) -> Result<()> {
        match self {
            Self::Save(out) => v.put(out),
            Self::Load(r) => *v = T::take(&mut Self::take(r, T::LEN)?),
        }
        Ok(())
    }
    pub(crate) fn expect<T: Wire + PartialEq + Copy>(&mut self, v: T) -> Result<()> {
        let mut found = v;
        self.field(&mut found)?;
        if found != v {
            return Err("checkpoint hardware mismatch");
        }
        Ok(())
    }
    pub(crate) fn bytes(&mut self, v: &mut [u8]) -> Result<()> {
        match self {
            Self::Save(out) => out.extend_from_slice(v),
            Self::Load(r) => v.copy_from_slice(Self::take(r, v.len())?),
        }
        Ok(())
    }
    pub(crate) fn data(&mut self, save: impl FnOnce() -> Vec<u8>) -> Result<Option<&[u8]>> {
        match self {
            Self::Save(out) => {
                let v = save();
                (v.len() as u64).put(out);
                out.extend(v);
                Ok(None)
            }
            Self::Load(r) => {
                let n = u64::take(&mut Self::take(r, 8)?);
                Ok(Some(Self::take(r, n as usize)?))
            }
        }
    }
    pub(crate) fn option<T: Wire + Default>(&mut self, v: &mut Option<T>) -> Result<()> {
        let mut present = v.is_some();
        self.field(&mut present)?;
        if present {
            self.field(v.get_or_insert_with(T::default))?;
        } else {
            *v = None;
        }
        Ok(())
    }
    pub(crate) fn pairs<A: Wire + Default, B: Wire + Default, C>(
        &mut self,
        rows: &mut C,
    ) -> Result<()>
    where
        for<'b> &'b C: IntoIterator<Item = &'b (A, B)>,
        C: FromIterator<(A, B)>,
    {
        match self {
            Self::Save(out) => {
                let offset = out.len();
                0u64.put(out);
                for (a, b) in &*rows {
                    a.put(out);
                    b.put(out);
                }
                let n = (out.len() - offset - 8) as u64;
                out[offset..offset + 8].copy_from_slice(&n.to_le_bytes());
            }
            Self::Load(r) => {
                let n = u64::take(&mut Self::take(r, 8)?) as usize;
                if !n.is_multiple_of(A::LEN + B::LEN) {
                    return Err("invalid checkpoint list");
                }
                *rows = Self::take(r, n)?
                    .chunks_exact(A::LEN + B::LEN)
                    .map(|mut p| (A::take(&mut p), B::take(&mut p)))
                    .collect();
            }
        }
        Ok(())
    }
}

macro_rules! device {
    ($io:expr,$dev:expr,$len:expr$(,$at:expr)?) => {{
        match $io {
            Codec::Save(out) => $dev.save($($at,)? out),
            Codec::Load(r) => {
                let mut bytes = Codec::take(r, $len)?;
                $dev.load(&mut bytes);
                if !bytes.is_empty() {
                    return Err("bad device state length");
                }
            }
        }
    }};
}

fn transfer(c: &mut Core, bus: Option<&mut Bus>, io: &mut Codec) -> Result<()> {
    io.expect(c.ntsc)?;
    match io {
        Codec::Save(out) => {
            out.extend(c.cpu.save_state());
            out.extend(c.cpu.save_lines());
        }
        Codec::Load(r) => {
            c.cpu.load_state(Codec::take(r, CPU_STATE)?)?;
            c.cpu.load_lines(Codec::take(r, LINES_STATE)?)?;
        }
    }
    fields!(io, c.cpu, op, magic, jam_halts, i_was);
    io.option(&mut c.cpu.jam_pc)?;
    let mut layout = c.layout as u32;
    io.field(&mut layout)?;
    c.layout = layout as usize;
    if c.layout >= c.layouts.len() {
        return Err("invalid checkpoint CPU layout");
    }
    fields!(
        io, c, idx, base, exec_at, rmw, taken, cross, op_pc, dummy, vec_addr, target, d1x1, ikind,
        t, jammed, stop, armed, parked, redecode
    );
    io.option(&mut c.arm_pc)?;
    let s = &mut c.s;
    fields!(
        io, s, map, port_dir, port_data, bits, io, last_read, last_load, seed, port_dirty, dma, rmw
    );
    io.pairs(&mut s.pending)?;
    io.pairs(&mut s.events)?;
    io.bytes(&mut s.ram[..])?;
    io.bytes(&mut s.colour[..])?;
    for rom in &s.rom[..3] {
        io.expect(hash(&rom[..]))?;
    }
    for rom in &mut s.rom[3..] {
        io.bytes(&mut std::sync::Arc::make_mut(rom)[..])?;
    }
    device!(io, s.sched, crate::sched::Sched::SAVE_LEN);
    device!(io, s.ln, crate::lines::Lines::SAVE_LEN);
    device!(io, s.vic, crate::vic::Vic::SAVE_LEN);
    for cia in &mut s.cia {
        io.expect(cia.new_model())?;
        device!(io, cia, crate::cia::Cia::SAVE_LEN);
    }
    io.expect(s.sids.len() as u32)?;
    for (addr, dev) in &s.sids {
        io.expect(*addr)?;
        let SidDev::Logged(state, _) = dev else {
            return Err("checkpoint requires native SID devices");
        };
        // SAFETY: the fork owns independent SID states and is not yet exposed.
        let sid = unsafe { state.state() };
        io.expect(sid.is_8580())?;
        io.expect(sid.save_len() as u64)?;
        device!(io, sid, sid.save_len(), s.sched.time(PHI1));
    }
    s.inputs.checkpoint(io)?;
    io.expect(s.reu.is_some())?;
    if let Some(reu) = &mut s.reu {
        reu.checkpoint(io)?;
    }
    io.expect(s.cart.is_some())?;
    if let Some(cart) = &mut s.cart {
        cart.checkpoint(io)?;
    }
    io.expect(s.tape.is_some())?;
    if let Some(tape) = &mut s.tape {
        tape.checkpoint(io)?;
    }
    io.expect(bus.is_some())?;
    if let Some(bus) = bus {
        bus.checkpoint(io)?;
    }
    Ok(())
}

pub fn save(core: &mut Core, bus: Option<&mut Bus>) -> Result<Vec<u8>> {
    let mut io = Codec::Save(MAGIC.to_vec());
    transfer(core, bus, &mut io)?;
    let Codec::Save(mut out) = io else {
        unreachable!()
    };
    hash(&out).put(&mut out);
    Ok(out)
}

pub fn load(core: &mut Core, bus: Option<&mut Bus>, data: &[u8]) -> Result<()> {
    let (payload, mut check) = data.split_at(data.len().saturating_sub(16));
    if !payload.starts_with(MAGIC) || hash(payload) != u128::take(&mut check) {
        return Err("invalid checkpoint version or checksum");
    }
    let mut io = Codec::Load(&payload[MAGIC.len()..]);
    transfer(core, bus, &mut io)?;
    if !matches!(io, Codec::Load([])) {
        return Err("trailing checkpoint data");
    }
    Ok(())
}
