"""Expansion-port cartridges: the CCS64 ``.crt`` format and attaching one to the native machine.

:func:`read_crt` parses a CRT image into a :class:`Cartridge`; :func:`write_crt` builds one.
``Machine.attach_cartridge`` takes either (``docs/devices.md``, Cartridges).
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple, Union

import numpy as np
from retrochipformat import crt as _crt
from retrochipformat.crt import Cartridge, Chip
from retrochipformat.layout import FormatError as CrtError

from . import memmap

SIGNATURE = _crt.MAGICS[0]
ROM, RAM, FLASH, EEPROM = (_crt.KINDS[k] for k in ("rom", "ram", "flash", "eeprom"))
"""CHIP packet types."""

NORMAL, ACTION_REPLAY, OCEAN, MAGIC_DESK, EASYFLASH = (
    _crt.HW_TYPES[k]
    for k in ("generic", "action_replay", "ocean", "magic_desk", "easyflash")
)
HW_TYPES = {
    NORMAL: "normal",
    ACTION_REPLAY: "action_replay",
    OCEAN: "ocean",
    MAGIC_DESK: "magic_desk",
    EASYFLASH: "easyflash",
}
"""The hardware types the native machine runs, by CRT number."""


class Mapping(NamedTuple):
    """Cartridge selection and effective CPU port bits at an access or decode."""

    port: int
    bank: int
    exrom: bool
    game: bool
    ram_on: bool


def mapping(value: int) -> Mapping | None:
    """Decode a trace bank, copy mapping or segment mapping. None without a cartridge."""
    if not value & 64:
        return None
    return Mapping(
        value & 7, value >> 7, bool(value & 8), bool(value & 16), bool(value & 32)
    )


def _selection(value):
    return value if value is None or isinstance(value, Mapping) else mapping(value)


def chip_at(
    addr: int, port: int, mapping: Mapping | int | None = None
) -> tuple[str, int | None]:
    """CPU read target and cartridge bank for an effective $01 and trace mapping.

    Accept a decoded Mapping, its packed integer or None. The supplied port
    overrides the recorded port. I/O is reported at the PLA level.
    """
    addr = int(addr) & 0xFFFF
    if addr < 2:
        return "port", None
    cart = _selection(mapping)
    if cart is not None:
        ultimax = cart.game and not cart.exrom
        if 0x8000 <= addr < 0xA000 and (ultimax or (cart.exrom and port & 3 == 3)):
            return ("cart_ram", 0) if cart.ram_on else ("roml", cart.bank)
        if ultimax:
            if addr >= 0xE000:
                return "romh", cart.bank
            if 0xD000 <= addr < 0xE000:
                return "io", None
            return ("ram" if addr < 0x1000 else "open"), None
        if cart.game:
            if 0xA000 <= addr < 0xC000 and port & memmap.HIRAM:
                return "romh", cart.bank
            if 0xD000 <= addr < 0xE000 and port & 7 == memmap.LORAM:
                return "ram", None
    return memmap.REGIONS[memmap.region(addr, port)], None


_IO_PAGES = (
    ("vic",) * 4 + ("sid",) * 4 + ("colour",) * 4 + ("cia1", "cia2", "io1", "io2")
)


@cache
def _chip_table() -> tuple[int, np.ndarray]:
    """The code of ``port``, and :func:`chips_at`'s uint8 codes from ``$0002`` by a
    mapping's bits below the bank and an address's page."""
    # pylint: disable-next=import-outside-toplevel
    from .machine import ACCESS_CHIPS

    code = {name: i for i, name in enumerate(ACCESS_CHIPS)}
    code |= {"cart_ram": code["roml"], "io": len(code)}
    blocks = [
        [code[chip_at(top << 12 | 0xFFF, value, value)[0]] for top in range(16)]
        for value in range(128)
    ]
    pages = np.repeat(np.array(blocks, np.uint8), 16, axis=1)
    devices = np.tile(np.array([code[name] for name in _IO_PAGES], np.uint8), 16)
    return code["port"], np.where(pages == code["io"], devices, pages)


def chips_at(addr, mapping) -> np.ndarray:
    """The chip each CPU read of ``addr`` under trace mapping ``mapping`` reaches, as
    uint8 indices of ``machine.ACCESS_CHIPS`` (native builds): :func:`chip_at` over arrays
    such as the ``pc`` or ``addr`` and ``mapping`` columns of recorded rows.

    The I/O window resolves to its device, and cartridge RAM is ``roml``, the window it
    answers in, as in the ``chip`` column of ``Machine.access_array``.
    """
    port, table = _chip_table()
    addr, mapping = np.asarray(addr, np.int64) & 0xFFFF, np.asarray(mapping, np.int64)
    return np.where(addr < 2, port, table[mapping & 0x7F, addr >> 8]).astype(np.uint8)


def read_crt(data) -> Cartridge:
    """The C64 :class:`Cartridge` CRT image ``data`` holds, RAM chips without bytes;
    :class:`CrtError` if damaged."""
    data = bytes(data)
    if not data.startswith(SIGNATURE):
        raise CrtError("not a CRT image")
    cart = _crt.read(data)
    chips = (c._replace(data=b"") if c.kind == RAM else c for c in cart.chips)
    return cart._replace(chips=tuple(chips))


write_crt = _crt.write


def cartridge_of(crt: Union[Cartridge, bytes, bytearray, memoryview]) -> Cartridge:
    """``crt`` as a :class:`Cartridge`: one already, or CRT bytes parsed."""
    return crt if isinstance(crt, Cartridge) else read_crt(crt)


def attach(machine, crt) -> Cartridge:
    """Put ``crt`` (CRT bytes or a :class:`Cartridge`) on native ``machine``'s expansion
    port; the :class:`Cartridge`. :class:`CrtError` for a hardware type not in
    :data:`HW_TYPES`."""
    cart = cartridge_of(crt)
    if cart.hw_type not in HW_TYPES:
        raise CrtError(f"cartridge hardware type {cart.hw_type} is not supported")
    chips = [
        (c.bank, c.addr, bytes(c.data)) for c in cart.chips if c.kind != RAM and c.data
    ]
    # pylint: disable-next=protected-access
    machine._attach_cartridge(cart.hw_type, cart.exrom == 0, cart.game == 0, chips)
    return cart


__all__ = [
    "ACTION_REPLAY",
    "EASYFLASH",
    "EEPROM",
    "FLASH",
    "HW_TYPES",
    "MAGIC_DESK",
    "NORMAL",
    "OCEAN",
    "RAM",
    "ROM",
    "Cartridge",
    "Chip",
    "CrtError",
    "Mapping",
    "mapping",
    "attach",
    "cartridge_of",
    "chip_at",
    "chips_at",
    "read_crt",
    "write_crt",
]
