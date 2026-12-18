//! The serial bus lines as numbered on jennings' shared wires.

pub const ATN: u32 = 0;
pub const CLK: u32 = 1;
pub const DATA: u32 = 2;
pub const SRQ: u32 = 3;
pub const RESET: u32 = 4;

/// Drives on one bus, each with its own private lines.
pub const SLOTS: u32 = 4;
/// The first private line: per slot, a copy of the CLK, DATA and SRQ the drive itself holds
/// and its halt line, for runs that stop on what one drive drives. Nothing reads them.
pub const OWN: u32 = 8;
/// Per slot, held low by the host while ATN is released and by a 1581 while its ATNA is
/// clear: the 1581's acknowledge gate holds DATA while it is high.
pub const ACK: u32 = OWN + 4 * SLOTS;
/// The private lines the host holds: every slot's [`ACK`].
pub const ACK_MASK: u32 = ((1 << SLOTS) - 1) << ACK;

/// Slot `slot`'s copy of `line` (CLK, DATA or SRQ).
pub const fn own(slot: u32, line: u32) -> u32 {
    OWN + 4 * slot + line - CLK
}

/// Slot `slot`'s halt line, flipped each time its drive halts (resuming leaves it be).
pub const fn halt(slot: u32) -> u32 {
    OWN + 4 * slot + 3
}

/// Slot `slot`'s copies of the lines in `mask` (CLK, DATA and SRQ) and its halt line.
pub fn own_mask(slot: u32, mask: u32) -> u32 {
    [CLK, DATA, SRQ]
        .iter()
        .filter(|&&l| mask >> l & 1 != 0)
        .fold(1 << halt(slot), |m, &l| m | 1 << own(slot, l))
}

/// A standalone host's copies of the CLK, DATA and SRQ it holds, from this line on.
pub const HOST: u32 = ACK + SLOTS;

/// The C64's private stop line, flipped each time the C64 stops at a decode (a trap, a
/// hook or a watch), so a bus run ends there. Nothing reads it.
pub const STOP: u32 = HOST + 3;
/// The host's copy of `line` (CLK, DATA or SRQ).
pub const fn host(line: u32) -> u32 {
    HOST + line - CLK
}
