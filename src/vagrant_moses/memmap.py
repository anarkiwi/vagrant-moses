"""The C64 memory map: chip register windows, CPU port, vectors and video timing.

Documented hardware facts only. The SID appears here as an I/O window (where its
registers decode); what those registers mean is the SID host's concern.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# --- 6510 CPU port ----------------------------------------------------------
CPU_DDR, CPU_PORT = 0x0000, 0x0001
DDR_DEFAULT, BANK_DEFAULT = 0x2F, 0x37  # BASIC + KERNAL + I/O in, CHARGEN out
LORAM, HIRAM, CHAREN = 0x01, 0x02, 0x04

# --- ROM and I/O windows ----------------------------------------------------
BASIC_BASE, CHARGEN_BASE, KERNAL_BASE = 0xA000, 0xD000, 0xE000
IO_BASE, IO_LAST = 0xD000, 0xDFFF
VIC_BASE, VIC_LAST, VIC_STRIDE = 0xD000, 0xD02E, 0x40  # mirrored every $40 to $D3FF
SID_BASE, SID_LAST, SID_STRIDE = 0xD400, 0xD7FF, 0x20  # mirrored every $20
SID_REGS = 25  # the writable registers $D400-$D418 of each $20 mirror
COLOUR_RAM, COLOUR_LAST = 0xD800, 0xDBFF  # 4-bit nybbles
CIA1_BASE, CIA1_LAST, CIA_STRIDE = 0xDC00, 0xDC0F, 0x10  # mirrored every $10
CIA2_BASE, CIA2_LAST = 0xDD00, 0xDD0F
IO1_BASE, IO2_BASE = 0xDE00, 0xDF00  # expansion-port I/O pages
#: The I/O window ``[lo, hi)``: its accesses are device accesses, kept in order, and none
#: of it is data.
VOLATILE = ((IO_BASE, IO_LAST + 1),)
SCREEN_RAM = 0x0400  # KERNAL default text screen

# --- VIC-II registers ---------------------------------------------------------
VIC_CONTROL_1 = 0xD011  # bit 7: raster bit 8 (compare on write, beam on read)
VIC_RASTER = 0xD012
VIC_IRQ_STATUS = 0xD019
VIC_IRQ_ENABLE = 0xD01A
VIC_LIGHTPEN_X, VIC_LIGHTPEN_Y = 0xD013, 0xD014
VIC_SPRITE_SPRITE, VIC_SPRITE_DATA = 0xD01E, 0xD01F  # collisions, cleared on read

# --- SID read-only registers ----------------------------------------------------
SID_POTX, SID_POTY, SID_OSC3, SID_ENV3 = 0xD419, 0xD41A, 0xD41B, 0xD41C

# --- CIA registers: offsets, then the absolute addresses of both chips --------
PRA, PRB, TA_LO, TA_HI, TB_LO, TB_HI = 0, 1, 4, 5, 6, 7
TOD_10THS, TOD_SEC, TOD_MIN, TOD_HR, SDR, ICR, CRA, CRB = range(8, 0x10)
CIA1_TIMER_A_LO, CIA1_TIMER_A_HI = CIA1_BASE + TA_LO, CIA1_BASE + TA_HI
CIA1_TIMER_B_LO, CIA1_TIMER_B_HI = CIA1_BASE + TB_LO, CIA1_BASE + TB_HI
CIA1_ICR, CIA1_CRA, CIA1_CRB = CIA1_BASE + ICR, CIA1_BASE + CRA, CIA1_BASE + CRB
CIA2_TIMER_A_LO, CIA2_TIMER_A_HI = CIA2_BASE + TA_LO, CIA2_BASE + TA_HI
CIA2_TIMER_B_LO, CIA2_TIMER_B_HI = CIA2_BASE + TB_LO, CIA2_BASE + TB_HI
CIA2_ICR, CIA2_CRA, CIA2_CRB = CIA2_BASE + ICR, CIA2_BASE + CRA, CIA2_BASE + CRB

# --- KERNAL and BASIC RAM -------------------------------------------------------
TXTTAB, VARTAB, ARYTAB, STREND = 0x2B, 0x2D, 0x2F, 0x31  # BASIC program pointers
SAL, EAL = 0xAC, 0xAE  # KERNAL LOAD/SAVE start and end pointers
PALNTS = 0x02A6  # KERNAL video standard flag: 1 PAL, 0 NTSC


def _cells(runs) -> dict[str, tuple[int, int]]:
    """``{name: (addr, size)}`` of runs ``(addr, "NAME NAME:size ...")`` without gaps."""
    out = {}
    for addr, names in runs:
        for name, _, size in (n.partition(":") for n in names.split()):
            out[name] = addr, int(size or 1)
            addr += out[name][1]
    return out


#: ``{name: (first address, size)}`` of BASIC's and the KERNAL's variables, by the labels
#: of their Commodore sources, one label per cell where routines share it. The KERNAL's
#: ``MEMSIZ`` is ``KERNAL_MEMSIZ``, BASIC having one too. ``LINZk`` is line ``k`` of the
#: default text screen, line 0 being ``SCREEN_RAM``.
RAM_CELLS = _cells(
    (
        (0x0003, "ADRAY1:2 ADRAY2:2 CHARAC ENDCHR TRMPOS"),
        (
            0x000B,
            "COUNT DIMFLG VALTYP INTFLG GARBFL SUBFLG INPFLG TANSGN CHANNL LINNUM:2 "
            "TEMPPT LASTPT:2 TEMPST:9 INDEX1:2 INDEX2:2 RESHO RESMOH RESMO RESLO",
        ),
        (
            0x002B,
            "TXTTAB:2 VARTAB:2 ARYTAB:2 STREND:2 FRETOP:2 FRESPC:2 MEMSIZ:2 CURLIN:2 "
            "OLDLIN:2 OLDTXT:2 DATLIN:2 DATPTR:2 INPPTR:2 VARNAM:2 VARPNT:2 FORPNT:2 "
            "OPPTR:2 OPMASK DEFPNT:2 DSCPNT:3 FOUR6 JMPER:3 TEMPF1:5 TEMPF2:5 FACEXP "
            "FACHO FACMOH FACMO FACLO FACSGN SGNFLG BITS ARGEXP ARGHO ARGMOH ARGMO "
            "ARGLO ARGSGN ARISGN FACOV FBUFPT:2 CHRGET:6 CHRGOT TXTPTR:2",
        ),
        (
            0x008B,
            "RNDX:5 STATUS STKEY SVXT VERCK C3P0 BSOUR SYNO XSAV LDTND DFLTN DFLTO "
            "PRTY DPSW MSGFLG PTR1 PTR2 TIME:3 R2D2 BSOUR1 CNTDN BUFPT INBIT BITCI "
            "RINONE RIDATA RIPRTY SAL SAH EAL EAH CMP0 TEMP TAPE1:2 BITTS NXTBIT "
            "RODATA FNLEN LA SA FA FNADR:2 ROPRTY FSBLK MYCH CAS1 STAL STAH MEMUSS:2 "
            "LSTX NDX RVS INDX LSXP LSTP SFDX BLNSW BLNCT GDBLN BLNON CRSW PNT:2 PNTR "
            "QTSW LNMX TBLX DATA INSRT LDTB1:26 USER:2 KEYTAB:2 RIBUF:2 ROBUF:2 "
            "FREKZP:4 BASZPT",
        ),
        (0x0100, "BAD:63"),
        (
            0x0200,
            "BUF:89 LAT:10 FAT:10 SAT:10 KEYD:10 MEMSTR:2 KERNAL_MEMSIZ:2 TIMOUT COLOR "
            "GDCOL HIBASE XMAX RPTFLG KOUNT DELAY SHFLAG LSTSHF KEYLOG:2 MODE AUTODN "
            "M51CTR M51CDR M51AJB:2 RSSTAT BITNUM BAUDOF:2 RIDBE RIDBS RODBS RODBE "
            "IRQTMP:2 ENABL CASTON KIKA26 STUPID LINTMP PALNTS",
        ),
        (0x030C, "SAREG SXREG SYREG SPREG USRPOK"),
        (0x033C, "TBUFFR:192"),
        (SCREEN_RAM, "SCREEN_RAM:40 " + " ".join(f"LINZ{k}:40" for k in range(1, 25))),
    )
)

# --- interrupt vectors --------------------------------------------------------
RAM_IRQ_VECTOR_LO, RAM_IRQ_VECTOR_HI = 0x0314, 0x0315  # CINV
RAM_BRK_VECTOR_LO, RAM_BRK_VECTOR_HI = 0x0316, 0x0317  # CBINV
RAM_NMI_VECTOR_LO, RAM_NMI_VECTOR_HI = 0x0318, 0x0319  # NMINV
CPU_NMI_VECTOR, CPU_RESET_VECTOR, CPU_IRQ_VECTOR = 0xFFFA, 0xFFFC, 0xFFFE

#: ``{name: low byte address}`` of the BASIC and KERNAL RAM vectors at ``$0300-$0333``, by
#: their Commodore names. ``USRADD`` is the operand of the ``JMP`` at ``$0310``.
RAM_VECTORS = {
    "IERROR": 0x0300,
    "IMAIN": 0x0302,
    "ICRNCH": 0x0304,
    "IQPLOP": 0x0306,
    "IGONE": 0x0308,
    "IEVAL": 0x030A,
    "USRADD": 0x0311,
    "CINV": RAM_IRQ_VECTOR_LO,
    "CBINV": RAM_BRK_VECTOR_LO,
    "NMINV": RAM_NMI_VECTOR_LO,
    "IOPEN": 0x031A,
    "ICLOSE": 0x031C,
    "ICHKIN": 0x031E,
    "ICKOUT": 0x0320,
    "ICLRCH": 0x0322,
    "IBASIN": 0x0324,
    "IBSOUT": 0x0326,
    "ISTOP": 0x0328,
    "IGETIN": 0x032A,
    "ICLALL": 0x032C,
    "USRCMD": 0x032E,
    "ILOAD": 0x0330,
    "ISAVE": 0x0332,
}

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


class Video(NamedTuple):
    """One video standard's CPU timing.

    ``kernal_latch`` is the CIA #1 Timer A latch the KERNAL leaves for its
    60 Hz IRQ on this standard.
    """

    clock_hz: int
    lines: int
    cycles_per_line: int
    kernal_latch: int

    @property
    def cycles_per_frame(self) -> int:
        """CPU cycles in one video frame."""
        return self.lines * self.cycles_per_line

    @property
    def geometry(self):
        """``(lines, cycles_per_line)``, the :class:`~vagrant_moses.vicii.Vic` form."""
        return (self.lines, self.cycles_per_line)


PAL = Video(985248, 312, 63, 0x4025)
NTSC = Video(1022727, 263, 65, 0x4295)


def video(ntsc: bool) -> Video:
    """The :data:`NTSC` or :data:`PAL` timing."""
    return NTSC if ntsc else PAL


def banking(bits: int):
    """``(basic, kernal, chargen, io)`` mapped for the port's effective low bits."""
    loram, hiram, charen = bits & LORAM, bits & HIRAM, bits & CHAREN
    return (
        bool(loram and hiram),
        bool(hiram),
        bool(not charen and (loram or hiram)),
        bool(charen and (loram or hiram)),
    )


ROM_RANGES = ((BASIC_BASE, 0xC000), (CHARGEN_BASE, 0xE000), (KERNAL_BASE, 0x10000))


#: Region names by the codes :func:`region` returns.
REGIONS = ("ram", "basic", "kernal", "chargen", "io")
RAM, BASIC, KERNAL, CHARGEN, IO = range(len(REGIONS))


def _pages(port: int) -> np.ndarray:
    """The region code of each page of a 16-page map under ``port``."""
    basic, kernal, chargen, io = banking(port)
    out = np.full(16, RAM, np.uint8)
    if basic:
        out[0xA:0xC] = BASIC
    if kernal:
        out[0xE:0x10] = KERNAL
    out[0xD] = IO if io else CHARGEN if chargen else RAM
    return out


_PAGES = np.stack([_pages(bits) for bits in range(8)])


def region(addr, port: int = BANK_DEFAULT):
    """The region code (an index of :data:`REGIONS`) a CPU read of ``addr`` reaches with
    ``$01`` holding ``port``: uint8, of ``addr``'s shape, ``addr`` a scalar or an array of
    addresses. A write to a ROM region reaches the RAM under it."""
    a = np.asarray(addr, np.int64)
    return _PAGES[port & 7][(a & 0xFFFF) >> 12]


def rom_ranges(port: int) -> list[tuple[int, int]]:
    """Half-open ``(lo, hi)`` ROM ranges CPU port value ``port`` maps, in address order."""
    basic, kernal, chargen, _ = banking(port)
    return [r for r, on in zip(ROM_RANGES, (basic, chargen, kernal)) if on]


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
