//! The machine's whole state as canonical bytes and their digest (`docs/native.md`, Digest).
//!
//! The layout is `vagrant_moses.digest`'s, which builds the same bytes from the Python
//! machine. Times are relative to the CPU's cycle; the cycle itself is left out. A
//! machine with a serial bus adds the bus's canonical bytes ([`Bus::canon`]) after its
//! memories, their times absolute; then a cartridge's ([`crate::cart::Cart::canon`]) and
//! then a tape's, each tagged and only when present.

use jennings_core::flat::Digest;

use crate::bus::Bus;
use crate::inputs::Input;
use crate::machine::Core;
use crate::sched::PHI1;
use crate::sys::SidDev;
use crate::wire::Wire;

/// The layout's version, its first byte.
pub const VERSION: u8 = 1;

/// jennings' `FlatMemory::digest` hash of `bytes`, taken as one span.
pub fn hash(bytes: &[u8]) -> u128 {
    let mut h = Digest::new();
    h.bytes(bytes);
    h.finish(bytes.len() as u64)
}

/// The fixed-size and small parts of `core`'s canonical bytes, zero-padded to a 16-byte
/// boundary: everything but the REU's RAM, the colour RAM and the RAM, which follow.
/// The chips are settled on copies first, as a CPU access would settle them, so the
/// machine itself is not changed.
pub fn head(core: &Core, out: &mut Vec<u8>) {
    let s = &core.s;
    let (mut sched, mut vic, mut cia, mut ln) =
        (s.sched.clone(), s.vic.clone(), s.cia.clone(), s.ln.clone());
    vic.sync(&mut sched, &mut ln);
    for c in cia.iter_mut() {
        c.settle(&mut sched, &mut ln);
    }
    let at = out.len();
    VERSION.put(out);
    core.ntsc.put(out);
    core.canon_cpu(out);
    [s.port_dir, s.port_data, s.last_read].put(out);
    s.seed.put(out);
    s.dma.put(out);
    (s.pending.len() as u16).put(out);
    for &(addr, value) in &s.pending {
        addr.put(out);
        value.put(out);
    }
    ln.save(out);
    vic.canon(&sched, ln.rdy, out);
    for c in &cia {
        c.canon(&sched, true, out);
        c.regs.put(out);
        c.keys.put(out);
        c.joy.put(out);
    }
    sched.put_queue(out);
    let pending: Vec<_> = s.inputs.pending().collect();
    (pending.len() as u32).put(out);
    for &&(cycle, input) in &pending {
        (cycle - core.t).max(0).put(out);
        let fields = match input {
            Input::Key { row, col, down } => [0, row, col, down as u8],
            Input::Joy { port, bits } => [1, port, bits, 0],
            Input::Restore(down) => [2, down as u8, 0, 0],
            Input::Freeze => [3, 0, 0, 0],
            Input::Tape(button) => [4, button as u8, 0, 0],
            Input::Seek(_) => [5, 0, 0, 0],
        };
        fields.put(out);
        if let Input::Seek(pulse) = input {
            (pulse as u64).put(out);
        }
    }
    match &s.reu {
        Some(r) => {
            true.put(out);
            r.canon(out);
        }
        None => false.put(out),
    }
    let mut sids: Vec<&(u32, SidDev)> = s.sids.iter().collect();
    sids.sort_by_key(|(base, _)| *base);
    (sids.len() as u8).put(out);
    for (base, dev) in sids {
        base.put(out);
        match dev {
            SidDev::Logged(state, _) => {
                // SAFETY: the machine is claimed by the caller; no reference is held.
                let bytes = unsafe { state.state() }.canon(sched.time(PHI1));
                true.put(out);
                (bytes.len() as u32).put(out);
                out.extend_from_slice(&bytes);
            }
            SidDev::Host(_) => false.put(out),
        }
    }
    out.resize(at + (out.len() - at).next_multiple_of(16), 0);
}

/// The memories after [`head`]: the REU's RAM (if any), the colour RAM and the RAM.
fn bodies(core: &Core) -> [&[u8]; 3] {
    let s = &core.s;
    let reu = s.reu.as_ref().map_or(&[][..], |r| &r.ram[..]);
    [reu, &s.colour[..], &s.ram[..]]
}

/// `bus`'s canonical bytes, then the cartridge's, then the tape's, each zero-padded to a
/// 16-byte boundary; none without a bus, a cartridge or a tape.
fn tail(core: &Core, bus: Option<&mut Bus>) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(b) = bus {
        b.canon(core, &mut out);
        out.resize(out.len().next_multiple_of(16), 0);
    }
    if let Some(c) = core.s.cart.as_deref() {
        out.extend_from_slice(CART);
        c.canon(&mut out);
        core.s.ln.nmi_cart.put(&mut out);
        out.resize(out.len().next_multiple_of(16), 0);
    }
    if let Some(t) = core.s.tape.as_deref() {
        out.extend_from_slice(TAPE);
        t.canon(core.t, &mut out);
        out.resize(out.len().next_multiple_of(16), 0);
    }
    out
}

/// The tag that starts the cartridge's canonical bytes.
pub const CART: &[u8; 4] = b"CART";

/// The tag that starts the tape's canonical bytes.
pub const TAPE: &[u8; 4] = b"TAPE";

/// The canonical bytes of `core` and its serial bus, if any (see the module docs):
/// [`head`], the memories, then the bus's, the cartridge's and the tape's.
pub fn canonical(core: &Core, bus: Option<&mut Bus>, out: &mut Vec<u8>) {
    head(core, out);
    for body in bodies(core) {
        out.extend_from_slice(body);
    }
    out.extend(tail(core, bus));
}

/// [`hash`] of [`canonical`]`(core, bus)`, the memories hashed where they lie.
pub fn digest(core: &Core, bus: Option<&mut Bus>) -> u128 {
    let mut first = Vec::with_capacity(1024);
    head(core, &mut first);
    let last = tail(core, bus);
    let mut h = Digest::new();
    let mut n = 0u64;
    let parts = std::iter::once(&first[..]).chain(bodies(core));
    for part in parts.chain(std::iter::once(&last[..])) {
        let (blocks, rest) = part.as_chunks::<16>();
        debug_assert!(rest.is_empty());
        for b in blocks {
            h.block(b, 0);
        }
        n += part.len() as u64;
    }
    h.block(&[0; 16], 0);
    h.finish(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_marks_the_length() {
        assert_ne!(hash(&[]), hash(&[0]));
        assert_ne!(hash(&[0; 16]), hash(&[0; 17]));
        assert_eq!(hash(b"same"), hash(b"same"));
    }
}
