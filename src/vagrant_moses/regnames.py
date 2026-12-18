"""Hardware register names per device model, as pure data, and an address lookup.

Each :class:`Device` lists single registers, per-voice groups and mirror windows.
Names carry the device prefix (``SID_``, ``VIC_``, ``CIA1_``, ``CIA2_``) so they never clash;
:data:`DRIVES` names each disk drive's VIAs, CIA, WD1770 and DOS job queue the same way.
"""

from __future__ import annotations

from typing import NamedTuple

from . import memmap as mm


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


def _entries(base: int, names: str, width: int = 1) -> tuple[Entry, ...]:
    return tuple(Entry(base + i, n, width) for i, n in enumerate(names.split()))


SID_VOICE_FIELDS = tuple(
    "SID_V_" + f for f in "FREQ_LO FREQ_HI PW_LO PW_HI CTRL AD SR".split()
)

SID = Device(
    "SID",
    _entries(mm.SID_BASE + 21, "SID_FC_LO SID_FC_HI SID_RES_FILT SID_MODE_VOL")
    + _entries(mm.SID_POTX, "SID_POTX SID_POTY SID_OSC3 SID_ENV3"),
    (Group(mm.SID_BASE, 7, 3, SID_VOICE_FIELDS),),
    (Mirror(mm.SID_BASE, mm.SID_LAST, mm.SID_BASE, mm.SID_STRIDE),),
)

VIC_NAMES = (
    " ".join(f"VIC_SP{i}{a}" for i in range(8) for a in "XY")
    + " VIC_MSIGX VIC_SCROLY VIC_RASTER VIC_LPENX VIC_LPENY VIC_SPENA VIC_SCROLX"
    " VIC_YXPAND VIC_VMCSB VIC_VICIRQ VIC_IRQMSK VIC_SPBGPR VIC_SPMC VIC_XXPAND"
    " VIC_SPSPCL VIC_SPBGCL VIC_EXTCOL VIC_BGCOL0 VIC_BGCOL1 VIC_BGCOL2 VIC_BGCOL3"
    " VIC_SPMC0 VIC_SPMC1 " + " ".join(f"VIC_SP{i}COL" for i in range(8))
)

VIC = Device(
    "VIC",
    _entries(mm.VIC_BASE, VIC_NAMES),
    (),
    (Mirror(mm.VIC_BASE, 0xD3FF, mm.VIC_BASE, mm.VIC_STRIDE),),
)


CIA_NAMES = (
    "PRA PRB DDRA DDRB TALO TAHI TBLO TBHI TOD10 TODSEC TODMIN TODHR SDR ICR CRA CRB"
)
VIA_NAMES = "PB PA DDRB DDRA T1CL T1CH T1LL T1LH T2CL T2CH SR ACR PCR IFR IER PANH"
WD1770_NAMES = "STATUS TRACK SECTOR DATA"


def _chip(name: str, base: int, names: str, last: int | None = None) -> Device:
    """Device ``name`` with registers ``names`` from ``base``, repeating through ``last``
    (default: the registers once)."""
    n = len(names.split())
    return Device(
        name,
        _entries(base, " ".join(f"{name}_{r}" for r in names.split())),
        (),
        (Mirror(base, base + n - 1 if last is None else last, base, n),),
    )


CIA1 = _chip("CIA1", mm.CIA1_BASE, CIA_NAMES, mm.CIA1_BASE + 0xFF)
CIA2 = _chip("CIA2", mm.CIA2_BASE, CIA_NAMES, mm.CIA2_BASE + 0xFF)

DEVICES = {d.name: d for d in (SID, VIC, CIA1, CIA2)}

#: The DOS job queue in drive RAM: job codes ``JOB0-5``, their ``TRACKk``/``SECTORk``
#: pairs and the five buffers ``BUF0-4`` a job works on.
DOS = Device(
    "DOS",
    _entries(0, " ".join(f"JOB{k}" for k in range(6)))
    + _entries(6, " ".join(f"TRACK{k} SECTOR{k}" for k in range(6)))
    + tuple(Entry(0x300 + 0x100 * k, f"BUF{k}", 0x100) for k in range(5)),
    (),
    (Mirror(0, 0x11, 0, 0x12), Mirror(0x300, 0x7FF, 0x300, 0x500)),
)


def _windows(device: Device, *bases: int) -> Device:
    """``device`` also decoded at each of ``bases``, its first window repeated there."""
    m = device.mirrors[0]
    extra = tuple(Mirror(b, b + m.hi - m.lo, m.base, m.stride) for b in bases)
    return device._replace(mirrors=device.mirrors + extra)


#: ``{model: devices}`` of each Commodore disk drive: the 1541's VIAs (repeating every
#: 16 bytes through 1 KiB windows at ``$1800``/``$1C00`` and again every ``$2000`` below
#: ``$8000``), the 1571's VIAs, WD1770 (every 4 bytes to ``$3FFF``) and CIA, the 1581's CIA
#: and WD1770, and the DOS job queue of the 1541 and 1571.
DRIVES = {
    "1541": (
        _windows(_chip("VIA1", 0x1800, VIA_NAMES, 0x1BFF), 0x3800, 0x5800, 0x7800),
        _windows(_chip("VIA2", 0x1C00, VIA_NAMES, 0x1FFF), 0x3C00, 0x5C00, 0x7C00),
        DOS,
    ),
    "1571": (
        _chip("VIA1", 0x1800, VIA_NAMES, 0x1BFF),
        _chip("VIA2", 0x1C00, VIA_NAMES, 0x1FFF),
        _chip("WD", 0x2000, WD1770_NAMES, 0x3FFF),
        _chip("CIA", 0x4000, CIA_NAMES),
        DOS,
    ),
    "1581": (_chip("CIA", 0x4000, CIA_NAMES), _chip("WD", 0x6000, WD1770_NAMES)),
}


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
