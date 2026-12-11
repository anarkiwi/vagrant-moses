"""The C64 as a deity-informant SMC machine description (``docs/lift.md``, *Scenarios*).

The 6510 port and PLA page BASIC, KERNAL, CHARGEN and I/O over RAM; CIA and VIC-II interrupts
and the NMI push frames; an REU writes RAM by DMA and owns its command registers; KERNAL code
reads its RAM vectors.
"""

from __future__ import annotations

from functools import lru_cache

from deity_informant.smc.machines import ANY, CPU_ROLES, Machine

from .. import memmap as mm

__all__ = ["C64", "view", "WINDOWS", "ROLES"]

_BASIC = (mm.ROM_RANGES[0][0], mm.ROM_RANGES[0][1] - 1)
_KERNAL = (mm.KERNAL_BASE, 0xFFFF)
_IO = (mm.IO_BASE, mm.IO_LAST)

#: The roles a fetch or a control read plays, each with the region its byte lives in.
ROLES = {
    **CPU_ROLES,
    "kernal_vector": (mm.RAM_IRQ_VECTOR_LO, mm.RAM_NMI_VECTOR_HI),
    "bank_reg": (mm.CPU_DDR, mm.CPU_PORT),
    "reu_reg": (mm.IO2_BASE, mm.IO2_BASE + 0x1F),
}

#: The windows a mapping needs the fetched byte in.
WINDOWS = {
    "flat": (ANY,),
    "ram_under_rom": (_BASIC, _KERNAL),
    "ram_under_io": (_IO,),
    "rom_vs_ram": (_BASIC, _IO, _KERNAL),
}


@lru_cache(maxsize=None)
def _page_view(bits, page):
    basic, kernal, chargen, io = mm.banking(bits)
    if page in (0xA, 0xB):
        return "rom" if basic else "ram"
    if page == 0xD:
        return "io" if io else "rom" if chargen else "ram"
    if page >= 0xE:
        return "rom" if kernal else "ram"
    return "ram"


def view(bits, addr):
    """What the CPU sees at ``addr`` under effective port bits ``bits``: ``ram``, ``rom`` or
    ``io``; ``$00``/``$01`` are the port's registers, read as a device."""
    return "io" if addr < 2 else _page_view(bits, addr >> 12)


#: The C64 with its REU.
C64 = Machine(
    "c64",
    roles=ROLES,
    windows=WINDOWS,
    interrupts=("irq", "nmi"),
    port=(mm.CPU_DDR, mm.CPU_PORT),
    io=_IO,
    view=view,
    devices={"reu_dma": "dma"},
    device_roles=("reu_reg",),
    rom_vectors={"kernal_vector": ROLES["kernal_vector"]},
)
