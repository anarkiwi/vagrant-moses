"""Hardware register names per device model, as pure data, and an address lookup.

Each :class:`Device` lists single registers, per-voice groups and mirror windows.
Names carry the device prefix (``SID_``, ``VIC_``, ``CIA1_``, ``CIA2_``) so they never clash;
:data:`DRIVES` names each disk drive's VIAs, CIA, WD1770 and DOS job queue the same way.
"""

from __future__ import annotations

from typing import Iterable, Mapping, NamedTuple

from retrochipmap import ValuePart, labels, machine
from retrochipmap.machines import spans

from . import memmap as mm
from .kernal import JUMP_TABLE
from .roms import BASIC_ROUTINES, DEFAULT_ROMS, KERNAL_ROUTINES


class Entry(NamedTuple):
    """One register: absolute ``addr``, ``name`` and ``width`` in bytes."""

    addr: int
    name: str
    width: int


class Group(NamedTuple):
    """Repeated registers: field ``i`` of item ``k`` is at ``base + k * stride + i``.

    ``fields`` are full names (``SID_V_CTRL``), printed as ``NAME(k)``.
    """

    base: int
    stride: int
    count: int
    fields: tuple[str, ...]


class Mirror(NamedTuple):
    """Addresses ``lo..hi`` repeat the ``stride`` registers at ``base``."""

    lo: int
    hi: int
    base: int
    stride: int


class Device(NamedTuple):
    """A device model's register table."""

    name: str
    entries: tuple[Entry, ...]
    groups: tuple[Group, ...]
    mirrors: tuple[Mirror, ...]


class Register(NamedTuple):
    """A resolved address: ``name``, group ``index`` (None outside groups), canonical ``addr``."""

    name: str
    index: int | None
    canonical: int


class BitField(NamedTuple):
    """A named subset of bits in a register byte, in bus position."""

    name: str
    mask: int


def _registers(model: str, chip: str):
    """Chip ``chip`` of machine ``model``: its :class:`retrochipmap.Window` and the
    :class:`retrochipmap.Named` of each of its registers, unmirrored."""
    described = machine(model)
    window = described.chips[chip][1]
    name = described.spaces["memory"].model.names
    span = range(window.base, window.base + window.size)
    return window, [reg for reg in map(name, span) if reg is not None]


def _chip(model: str, chip: str) -> Device:
    """Chip ``chip`` of machine ``model`` as a :class:`Device`."""
    window, regs = _registers(model, chip)
    items = [reg for reg in regs if reg.index is not None]
    groups = ()
    if items:
        fields = tuple(reg.name for reg in items if reg.index == 0)
        first, count = items[0], items[-1].index + 1
        groups = (Group(first.base, first.stride, count, fields),)
    return Device(
        chip,
        tuple(Entry(reg.addr, reg.name, 1) for reg in regs if reg.index is None),
        groups,
        tuple(Mirror(lo, hi - 1, window.base, window.size) for lo, hi in window.spans),
    )


def _job_queue() -> Device:
    """The cells the DOS of the 1541 and 1571 names in drive RAM."""
    cells = labels("cbm1541", "ram")
    runs = spans((addr, addr + size) for addr, size in cells.values())
    return Device(
        "DOS",
        tuple(Entry(addr, name, size) for name, (addr, size) in cells.items()),
        (),
        tuple(Mirror(lo, hi - 1, lo, hi - lo) for lo, hi in runs),
    )


SID, VIC, CIA1, CIA2 = (_chip("c64", chip) for chip in ("SID", "VIC", "CIA1", "CIA2"))
DEVICES = {d.name: d for d in (SID, VIC, CIA1, CIA2)}

_SID_REGISTERS = _registers("c64", "SID")[1]
_VALUE_PARTS = {reg.name: reg.part for reg in _SID_REGISTERS if reg.part}
_BIT_FIELDS = {
    reg.name: tuple(BitField(*field) for field in reg.fields)
    for reg in _SID_REGISTERS
    if reg.fields
}

#: The DOS job queue in drive RAM: job codes ``JOB0-5``, their ``TRACKk``/``SECTORk``
#: pairs and the five buffers ``BUF0-4`` a job works on.
DOS = _job_queue()

#: ``{model: devices}`` of each Commodore disk drive, mirrors included: the 1541's VIAs, the
#: 1571's VIAs, WD1770 and CIA, the 1581's CIA and WD1772, and the DOS job queue of the 1541
#: and 1571.
DRIVES = {
    "1541": (_chip("cbm1541", "VIA1"), _chip("cbm1541", "VIA2"), DOS),
    "1571": (
        *(_chip("cbm1571", chip) for chip in ("VIA1", "VIA2", "WD", "CIA")),
        DOS,
    ),
    "1581": (_chip("cbm1581", "CIA"), _chip("cbm1581", "WD")),
}


def _names(device: Device) -> str:
    """The names of ``device``'s single registers without its prefix, in address order."""
    return " ".join(e.name.removeprefix(device.name + "_") for e in device.entries)


SID_VOICE_FIELDS = SID.groups[0].fields
VIC_NAMES = " ".join(e.name for e in VIC.entries)
CIA_NAMES = _names(CIA1)
VIA_NAMES = _names(DRIVES["1541"][0])
WD1770_NAMES = _names(DRIVES["1581"][1])


def device_names(device: Device) -> list[str]:
    """Every name ``device`` defines: its entries, then its group fields."""
    return [e.name for e in device.entries] + [
        f for g in device.groups for f in g.fields
    ]


def _canonical(device: Device, addr: int) -> int | None:
    for m in device.mirrors:
        if m.lo <= addr <= m.hi:
            return m.base + (addr - m.lo) % m.stride
    return None


def _resolve(device: Device, canon: int) -> Register | None:
    for e in device.entries:
        if e.addr <= canon < e.addr + e.width:
            return Register(e.name, None, e.addr)
    for g in device.groups:
        k, field = divmod(canon - g.base, g.stride)
        if 0 <= k < g.count and field < len(g.fields):
            return Register(g.fields[field], k, canon)
    return None


def lookup(addr: int, drive: str | None = None) -> Register | None:
    """The named register ``addr`` decodes to, mirrors resolved; None if unnamed.

    ``lookup(0xD5E4)`` is ``Register("SID_V_CTRL", 0, 0xD404)``, the canonical
    address being the unmirrored register. ``drive`` (a key of :data:`DRIVES`) looks
    ``addr`` up in that drive's address space instead of the C64's.
    """
    for device in DEVICES.values() if drive is None else DRIVES[drive]:
        canon = _canonical(device, addr)
        if canon is not None:
            return _resolve(device, canon)
    return None


def value_part(addr: int) -> ValuePart | None:
    """Resolve a SID byte or mirror to its logical field and bit width.

    The shift gives bit significance, independent of bus order. Other bytes
    return None. Use :func:`lookup` for the voice index and canonical address.
    """
    reg = lookup(addr)
    return _VALUE_PARTS.get(reg.name) if reg else None


def bit_fields(addr: int) -> tuple[BitField, ...]:
    """Disjoint fields of a packed SID register or mirror, empty for other bytes."""
    reg = lookup(addr)
    return _BIT_FIELDS.get(reg.name, ()) if reg else ()


def symbols(drive: str | None = None) -> dict[str, int]:
    """``{name: address}`` of every register the C64 (or ``drive``) names; a grouped
    register as ``NAMEk`` per item ``k``."""
    devices = DEVICES.values() if drive is None else DRIVES[drive]
    out = {e.name: e.addr for d in devices for e in d.entries}
    for d in devices:
        for g in d.groups:
            for k in range(g.count):
                out |= {
                    f"{f}{k}": g.base + k * g.stride + i for i, f in enumerate(g.fields)
                }
    return out


def names(
    roms: Iterable[str] = DEFAULT_ROMS, sids: Mapping[int, str] | None = None
) -> dict[int, str]:
    """``{address: name}`` of what a C64 gives a program, one unique identifier each.

    That is the chips' registers (as :func:`symbols` names them), the CPU port, colour RAM,
    ``memmap.RAM_CELLS`` and the RAM and CPU vectors, a two-byte cell's high byte as
    ``NAME_HI`` and any other cell at its first address only; and of the ``roms`` named,
    ``"kernal"``: the jump table by its names and the other routines as ``KERNAL_NAME``,
    ``"basic"``: ``BASIC_NAME``. A ROM's names hold only where it is banked in.

    ``sids`` maps each SID's base to the prefix of its names, ``{0xD400: "SID"}`` unless
    given: with ``0xD500: "SID2"`` added, ``$D504`` is ``SID2_V_CTRL0``."""
    sids = {mm.SID_BASE: SID.name} if sids is None else sids
    out = {mm.CPU_DDR: "CPU_DDR", mm.CPU_PORT: "CPU_PORT", mm.COLOUR_RAM: "COLOUR_RAM"}
    for name, addr in symbols().items():
        if _canonical(SID, addr) is None:
            out[addr] = name
            continue
        for base, prefix in sids.items():
            out[base + addr - mm.SID_BASE] = prefix + name.removeprefix(SID.name)
    pointers = mm.RAM_VECTORS | {
        f"CPU_{n}_VECTOR": a for n, a in mm.CPU_VECTORS.items()
    }
    cells = mm.RAM_CELLS | {name: (addr, 2) for name, addr in pointers.items()}
    for name, (addr, size) in cells.items():
        out[addr] = name
        if size == 2:
            out[addr + 1] = f"{name}_HI"
    if "kernal" in roms:
        out |= {addr: f"KERNAL_{name}" for addr, name in KERNAL_ROUTINES.items()}
        out |= {addr: name for name, addr in JUMP_TABLE.items()}
    if "basic" in roms:
        out |= {addr: f"BASIC_{name}" for addr, name in BASIC_ROUTINES.items()}
    return dict(sorted(out.items()))


def _choices(names: str, sep: str, none: str = "", prefix: str = "") -> tuple[str, ...]:
    """The text of every value of a field of flags ``names``, bit 0 first."""
    flags = names.split(",")
    return tuple(
        prefix + (sep.join(n for i, n in enumerate(flags) if v >> i & 1) or none)
        for v in range(1 << len(flags))
    )


def _numbers(text: str, count: int, scale: int = 1) -> tuple[str, ...]:
    """``text`` formatted with each multiple of ``scale`` a field can hold."""
    return tuple(text.format(n * scale) for n in range(count))


class _Text(NamedTuple):
    """How to say a register's value: the text of each field ``(mask, texts)``, indexed
    by the field's bits, joined by ``sep``; an empty text is left out."""

    fields: tuple[tuple[int, tuple[str, ...]], ...]
    sep: str = ", "


_VIC_IRQS = "raster,sprite-bg coll,sprite-sprite coll,light pen"
_TIMER_B = ("count φ2", "count CNT", "count TA underflow", "count TA underflow & CNT")
_RUN_MODE = (0x08, ("continuous", "one-shot"))
_FORCE_LOAD = (0x10, ("", "force load"))
_VIC_IRQ = _Text(((0x0F, _choices(_VIC_IRQS, "/", "none", "enable ")),))
_CIA_TEXTS = {
    "ICR": _Text(
        (
            (0x80, ("disable", "enable")),
            (0x1F, _choices("TA,TB,TOD,SP,FLAG", "/", "(no sources)")),
        ),
        " ",
    ),
    "CRA": _Text(
        (
            (0x01, ("stop TA", "start TA")),
            (0x02, ("", "PB6 out")),
            _RUN_MODE,
            _FORCE_LOAD,
            (0x20, _TIMER_B[:2]),
            (0x40, ("", "SP out")),
            (0x80, ("TOD 60Hz", "TOD 50Hz")),
        )
    ),
    "CRB": _Text(
        (
            (0x01, ("stop TB", "start TB")),
            (0x02, ("", "PB7 out")),
            _RUN_MODE,
            _FORCE_LOAD,
            (0x60, _TIMER_B),
            (0x80, ("", "TOD-alarm-set mode")),
        )
    ),
}
_CPU_PORT = _Text(
    (
        (mm.LORAM, ("BASIC out", "BASIC in")),
        (mm.HIRAM, ("KERNAL out", "KERNAL in")),
        (mm.CHAREN, ("char ROM in", "I/O in")),
        (0x20, ("", "cas motor off")),
    )
)
_TEXTS = {
    "VIC_SCROLY": _Text(
        (
            (0x80, ("", "RST8")),
            (0x40, ("ECM off", "ECM")),
            (0x20, ("text", "BMM")),
            (0x10, ("blank", "DEN")),
            (0x08, ("24 rows", "25 rows")),
            (0x07, _numbers("yscroll={}", 8)),
        )
    ),
    "VIC_SPENA": _Text(
        ((0xFF, _choices("0,1,2,3,4,5,6,7", "/", "none", "sprites on: ")),)
    ),
    "VIC_SCROLX": _Text(
        (
            (0x20, ("", "RES")),
            (0x10, ("MCM off", "MCM")),
            (0x08, ("38 cols", "40 cols")),
            (0x07, _numbers("xscroll={}", 8)),
        )
    ),
    "VIC_VMCSB": _Text(
        (
            (0xF0, _numbers("matrix=${:04X}", 16, 0x400)),
            (0x0E, _numbers("char=${:04X}", 8, 0x800)),
        )
    ),
    "VIC_VICIRQ": _VIC_IRQ,
    "VIC_IRQMSK": _VIC_IRQ,
    "SID_V_CTRL": _Text(
        (
            (0xF0, _choices("TRI,SAW,PUL,NOI", "+", "wave off")),
            (0x0F, _choices("GATE,SYNC,RING,TEST", " ")),
        ),
        " ",
    ),
    "SID_MODE_VOL": _Text(
        ((0x0F, _numbers("vol={}", 16)), (0xF0, _choices("LP,BP,HP,V3 mute", ", ")))
    ),
} | {f"{cia}_{r}": text for cia in ("CIA1", "CIA2") for r, text in _CIA_TEXTS.items()}


def describe(addr: int, value: int) -> str | None:
    """What writing the byte ``value`` to C64 register ``addr`` sets, in words, mirrors
    resolved; None for a register without a description.

    ``describe(0xD5E4, 0x21)`` is ``"SAW GATE"``. ``$0001`` is the CPU port, as if the
    data direction register made every bit an output.
    """
    if addr == mm.CPU_PORT:
        text = _CPU_PORT
    else:
        reg = lookup(addr)
        text = _TEXTS.get(reg.name) if reg else None
    if text is None:
        return None
    said = (texts[(value & mask) // (mask & -mask)] for mask, texts in text.fields)
    return text.sep.join(filter(None, said))
