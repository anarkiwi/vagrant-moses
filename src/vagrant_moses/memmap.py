"""The C64 memory map: chip register windows, CPU port, vectors and video timing.

The C64's facts under the names this package uses; their values are retrochipmap's. The SID
appears here as an I/O window (where its registers decode); what those registers mean is the
SID host's concern.
"""

from __future__ import annotations

import numpy as np
from retrochipmap import Video, c64, labels, machine

# --- 6510 CPU port ----------------------------------------------------------
CPU_DDR, CPU_PORT = c64.CPU_DDR, c64.CPU_PORT
DDR_DEFAULT, BANK_DEFAULT = c64.DDR_RESET, c64.PORT_RESET
LORAM, HIRAM, CHAREN = 0x01, 0x02, 0x04

# --- ROM and I/O windows ----------------------------------------------------
BASIC_BASE, CHARGEN_BASE, KERNAL_BASE = (
    c64.BASIC_BASE,
    c64.CHARGEN_BASE,
    c64.KERNAL_BASE,
)
IO_BASE, IO_LAST = c64.IO_BASE, c64.IO_END - 1
# The registers once, and the distance between their mirrors.
VIC_BASE, VIC_LAST, VIC_STRIDE = c64.VIC_BASE, c64.VIC_SP7COL, c64.VIC_SIZE
# The whole mirrored window.
SID_BASE, SID_LAST, SID_STRIDE = c64.SID_BASE, c64.SID_END - 1, c64.SID_SIZE
SID_REGS = c64.SID_WRITABLE  # the writable registers from $D400 of each mirror
COLOUR_RAM, COLOUR_LAST = c64.COLOUR_RAM_BASE, c64.COLOUR_RAM_END - 1  # 4-bit nybbles
CIA1_BASE, CIA1_LAST, CIA_STRIDE = c64.CIA1_BASE, c64.CIA1_CRB, c64.CIA1_SIZE
CIA2_BASE, CIA2_LAST = c64.CIA2_BASE, c64.CIA2_CRB
IO1_BASE, IO2_BASE = c64.CIA2_END, c64.CIA2_END + 0x100  # expansion-port I/O pages
#: The I/O window ``[lo, hi)``: its accesses are device accesses, kept in order, and none
#: of it is data.
VOLATILE = ((IO_BASE, IO_LAST + 1),)

# --- VIC-II registers ---------------------------------------------------------
VIC_CONTROL_1 = c64.VIC_SCROLY  # bit 7: raster bit 8 (compare on write, beam on read)
VIC_RASTER = c64.VIC_RASTER
VIC_IRQ_STATUS, VIC_IRQ_ENABLE = c64.VIC_VICIRQ, c64.VIC_IRQMSK
VIC_LIGHTPEN_X, VIC_LIGHTPEN_Y = c64.VIC_LPENX, c64.VIC_LPENY
VIC_SPRITE_SPRITE, VIC_SPRITE_DATA = c64.VIC_SPSPCL, c64.VIC_SPBGCL  # cleared on read

# --- SID read-only registers ----------------------------------------------------
SID_POTX, SID_POTY = c64.SID_POTX, c64.SID_POTY
SID_OSC3, SID_ENV3 = c64.SID_OSC3, c64.SID_ENV3

# --- CIA registers: offsets, then the absolute addresses of both chips --------
PRA, PRB = c64.CIA1_PRA - CIA1_BASE, c64.CIA1_PRB - CIA1_BASE
TA_LO, TA_HI = c64.CIA1_TALO - CIA1_BASE, c64.CIA1_TAHI - CIA1_BASE
TB_LO, TB_HI = c64.CIA1_TBLO - CIA1_BASE, c64.CIA1_TBHI - CIA1_BASE
TOD_10THS, TOD_SEC = c64.CIA1_TOD10 - CIA1_BASE, c64.CIA1_TODSEC - CIA1_BASE
TOD_MIN, TOD_HR = c64.CIA1_TODMIN - CIA1_BASE, c64.CIA1_TODHR - CIA1_BASE
SDR, ICR = c64.CIA1_SDR - CIA1_BASE, c64.CIA1_ICR - CIA1_BASE
CRA, CRB = c64.CIA1_CRA - CIA1_BASE, c64.CIA1_CRB - CIA1_BASE
CIA1_TIMER_A_LO, CIA1_TIMER_A_HI = c64.CIA1_TALO, c64.CIA1_TAHI
CIA1_TIMER_B_LO, CIA1_TIMER_B_HI = c64.CIA1_TBLO, c64.CIA1_TBHI
CIA1_ICR, CIA1_CRA, CIA1_CRB = c64.CIA1_ICR, c64.CIA1_CRA, c64.CIA1_CRB
CIA2_TIMER_A_LO, CIA2_TIMER_A_HI = c64.CIA2_TALO, c64.CIA2_TAHI
CIA2_TIMER_B_LO, CIA2_TIMER_B_HI = c64.CIA2_TBLO, c64.CIA2_TBHI
CIA2_ICR, CIA2_CRA, CIA2_CRB = c64.CIA2_ICR, c64.CIA2_CRA, c64.CIA2_CRB

# --- KERNAL and BASIC RAM -------------------------------------------------------
_RAM = labels("c64", "ram")

#: ``{name: low byte address}`` of the BASIC and KERNAL RAM vectors at ``$0300-$0333``, by
#: their Commodore names. ``USRADD`` is the operand of the ``JMP`` at ``$0310``.
RAM_VECTORS = {
    name: addr
    for name, (addr, size) in _RAM.items()
    if 0x0300 <= addr < 0x0334 and size == 2
}

#: ``{name: (first address, size)}`` of BASIC's and the KERNAL's variables, by the labels
#: of their Commodore sources, one label per cell where routines share it. The KERNAL's
#: ``MEMSIZ`` is ``KERNAL_MEMSIZ``, BASIC having one too. ``LINZk`` is line ``k`` of the
#: default text screen, line 0 being ``SCREEN_RAM``.
RAM_CELLS = {name: cell for name, cell in _RAM.items() if name not in RAM_VECTORS}

# BASIC program pointers, KERNAL LOAD/SAVE start and end pointers, the KERNAL's video
# standard flag (1 PAL, 0 NTSC) and its default text screen.
TXTTAB, VARTAB, ARYTAB, STREND, SAL, EAL, PALNTS, SCREEN_RAM = (
    RAM_CELLS[name][0]
    for name in "TXTTAB VARTAB ARYTAB STREND SAL EAL PALNTS SCREEN_RAM".split()
)

# --- interrupt vectors --------------------------------------------------------
RAM_IRQ_VECTOR_LO, RAM_IRQ_VECTOR_HI = RAM_VECTORS["CINV"], RAM_VECTORS["CINV"] + 1
RAM_BRK_VECTOR_LO, RAM_BRK_VECTOR_HI = RAM_VECTORS["CBINV"], RAM_VECTORS["CBINV"] + 1
RAM_NMI_VECTOR_LO, RAM_NMI_VECTOR_HI = RAM_VECTORS["NMINV"], RAM_VECTORS["NMINV"] + 1
CPU_NMI_VECTOR, CPU_RESET_VECTOR, CPU_IRQ_VECTOR = (
    c64.CPU_NMI_VECTOR,
    c64.CPU_RESET_VECTOR,
    c64.CPU_IRQ_VECTOR,
)

#: ``{name: low byte address}`` of the 6510's hardware vectors.
CPU_VECTORS = {"NMI": CPU_NMI_VECTOR, "RESET": CPU_RESET_VECTOR, "IRQ": CPU_IRQ_VECTOR}
VECTORS = (
    RAM_IRQ_VECTOR_LO,
    RAM_IRQ_VECTOR_HI,
    RAM_NMI_VECTOR_LO,
    RAM_NMI_VECTOR_HI,
    CPU_NMI_VECTOR,
    CPU_NMI_VECTOR + 1,
    CPU_IRQ_VECTOR,
    CPU_IRQ_VECTOR + 1,
)


PAL, NTSC = c64.PAL, c64.NTSC


def video(ntsc: bool) -> Video:
    """The :data:`NTSC` or :data:`PAL` timing."""
    return NTSC if ntsc else PAL


#: Region names by the codes :func:`region` returns.
REGIONS = ("ram", "basic", "kernal", "chargen", "io")
RAM, BASIC, KERNAL, CHARGEN, IO = range(len(REGIONS))
ROM_RANGES = (
    (c64.BASIC_BASE, c64.BASIC_END),
    (c64.CHARGEN_BASE, c64.CHARGEN_END),
    (c64.KERNAL_BASE, c64.KERNAL_END),
)

_BANKING = machine("c64").banking
#: The region code of each page of a 16-page map, by the port's low bits.
_PAGES = np.array(
    [
        [REGIONS.index(_BANKING.region(page << 12, bits)) for page in range(16)]
        for bits in range(_BANKING.mask + 1)
    ],
    np.uint8,
)
_MAPPED = tuple(
    tuple(code in row for code in (BASIC, KERNAL, CHARGEN, IO))
    for row in _PAGES.tolist()
)


def banking(bits: int):
    """``(basic, kernal, chargen, io)`` mapped for the port's effective low bits."""
    return _MAPPED[bits & _BANKING.mask]


def region(addr, port: int = BANK_DEFAULT):
    """The region code (an index of :data:`REGIONS`) a CPU read of ``addr`` reaches with
    ``$01`` holding ``port``: uint8, of ``addr``'s shape, ``addr`` a scalar or an array of
    addresses. A write to a ROM region reaches the RAM under it."""
    a = np.asarray(addr, np.int64)
    return _PAGES[port & _BANKING.mask][(a & 0xFFFF) >> 12]


def rom_ranges(port: int) -> list[tuple[int, int]]:
    """Half-open ``(lo, hi)`` ROM ranges CPU port value ``port`` maps, in address order."""
    return [(lo, hi) for lo, hi, name in _BANKING.ranges(port) if name != "io"]


def raster_compare(d011: int, d012: int) -> int:
    """The 9-bit raster compare line written as ``$D011`` bit 7 and ``$D012``."""
    return (d011 & 0x80) << 1 | d012


def io_register(addr: int) -> int:
    """The unmirrored chip register an I/O-window ``addr`` decodes to.

    The VIC-II repeats every ``$40`` to ``$D3FF``, the SID every ``$20`` to ``$D7FF``,
    each CIA every ``$10`` over its page; colour RAM and I/O 1/2 are not mirrored."""
    if addr < SID_BASE:
        return VIC_BASE | addr % VIC_STRIDE
    if addr <= SID_LAST:
        return SID_BASE | addr % SID_STRIDE
    if CIA1_BASE <= addr < IO1_BASE:
        return addr & 0xFF00 | addr % CIA_STRIDE
    return addr


def is_vic_reg(addr: int) -> bool:
    """``addr`` is a VIC-II register (unmirrored window)."""
    return VIC_BASE <= addr <= VIC_LAST


def is_cia1_reg(addr: int) -> bool:
    """``addr`` is a CIA #1 register (unmirrored window)."""
    return CIA1_BASE <= addr <= CIA1_LAST


def is_cia2_reg(addr: int) -> bool:
    """``addr`` is a CIA #2 register (unmirrored window)."""
    return CIA2_BASE <= addr <= CIA2_LAST


def is_cia_timer(addr: int) -> bool:
    """``addr`` is a timer latch/counter byte of either CIA."""
    return (is_cia1_reg(addr) or is_cia2_reg(addr)) and TA_LO <= addr & 0xF <= TB_HI


def is_irq_vector(addr: int) -> bool:
    """``addr`` is a byte of the RAM IRQ vector CINV."""
    return addr in (RAM_IRQ_VECTOR_LO, RAM_IRQ_VECTOR_HI)


def is_nmi_vector(addr: int) -> bool:
    """``addr`` is a byte of the RAM NMI vector NMINV."""
    return addr in (RAM_NMI_VECTOR_LO, RAM_NMI_VECTOR_HI)


def is_cpu_vector(addr: int) -> bool:
    """``addr`` is a byte of the 6510 vector table ``$FFFA-$FFFF``."""
    return CPU_NMI_VECTOR <= addr <= 0xFFFF
