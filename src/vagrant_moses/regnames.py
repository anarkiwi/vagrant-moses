"""Hardware register names per device model, as pure data, and an address lookup.

Each :class:`Device` lists single registers, per-voice groups and mirror windows.
Names carry the device prefix (``SID_``, ``VIC_``, ``CIA1_``, ``CIA2_``) so they never clash.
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


def _cia(number: int, base: int) -> Device:
    prefix = f"CIA{number}_"
    names = "PRA PRB DDRA DDRB TALO TAHI TBLO TBHI TOD10 TODSEC TODMIN TODHR SDR ICR CRA CRB"
    return Device(
        prefix.rstrip("_"),
        _entries(base, " ".join(prefix + n for n in names.split())),
        (),
        (Mirror(base, base + 0xFF, base, mm.CIA_STRIDE),),
    )


CIA1, CIA2 = _cia(1, mm.CIA1_BASE), _cia(2, mm.CIA2_BASE)

DEVICES = {d.name: d for d in (SID, VIC, CIA1, CIA2)}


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


def lookup(addr: int) -> Register | None:
    """The named register ``addr`` decodes to, mirrors resolved; None if unnamed.

    ``lookup(0xD5E4)`` is ``Register("SID_V_CTRL", 0, 0xD404)``, the canonical
    address being the unmirrored register.
    """
    for device in DEVICES.values():
        canon = _canonical(device, addr)
        if canon is not None:
            return _resolve(device, canon)
    return None
