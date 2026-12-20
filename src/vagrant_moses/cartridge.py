"""Expansion-port cartridges: the CCS64 ``.crt`` format and attaching one to the native machine.

:func:`read_crt` parses a CRT image into a :class:`Cartridge`; :func:`write_crt` builds one.
``Machine.attach_cartridge`` takes either (``docs/devices.md``, Cartridges).
"""

from __future__ import annotations

import struct
from typing import NamedTuple, Tuple, Union

from . import memmap

SIGNATURE = b"C64 CARTRIDGE   "
CHIP_SIGNATURE = b"CHIP"
HEADER_LEN = 0x40
CHIP_HEADER_LEN = 0x10
ROM, RAM, FLASH, EEPROM = range(4)
"""CHIP packet types."""

NORMAL, ACTION_REPLAY, OCEAN, MAGIC_DESK, EASYFLASH = 0, 1, 5, 19, 32
HW_TYPES = {
    NORMAL: "normal",
    ACTION_REPLAY: "action_replay",
    OCEAN: "ocean",
    MAGIC_DESK: "magic_desk",
    EASYFLASH: "easyflash",
}
"""The hardware types the native machine runs, by CRT number."""

_HEADER = struct.Struct(">16sIHHBBB5x32s")
_CHIP = struct.Struct(">4sIHHHH")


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


class CrtError(ValueError):
    """A damaged or unsupported CRT image."""


class Chip(NamedTuple):
    """A CHIP packet: ``kind`` (:data:`ROM`, :data:`RAM`, :data:`FLASH` or :data:`EEPROM`),
    its ``bank``, load ``addr`` and bytes (empty for RAM)."""

    kind: int
    bank: int
    addr: int
    data: bytes


class Cartridge(NamedTuple):
    """A CRT image: hardware type, the EXROM and GAME lines as its header sets them
    (``0`` active, low), name and chips."""

    hw_type: int
    exrom: int
    game: int
    name: str
    chips: Tuple[Chip, ...]
    version: int = 0x0100
    subtype: int = 0


def read_crt(data) -> Cartridge:
    """The :class:`Cartridge` CRT image ``data`` holds; :class:`CrtError` if damaged."""
    data = bytes(data)
    if len(data) < HEADER_LEN or not data.startswith(SIGNATURE):
        raise CrtError("not a CRT image")
    _, hlen, version, hw, exrom, game, subtype, name = _HEADER.unpack_from(data)
    if hlen < HEADER_LEN or hlen > len(data):
        raise CrtError(f"a header of {hlen} bytes")
    chips, at = [], hlen
    while at < len(data):
        if len(data) - at < CHIP_HEADER_LEN:
            raise CrtError(f"a truncated CHIP header at {at}")
        sig, plen, kind, bank, addr, size = _CHIP.unpack_from(data, at)
        if sig != CHIP_SIGNATURE:
            raise CrtError(f"no CHIP packet at {at}")
        if plen < CHIP_HEADER_LEN or at + CHIP_HEADER_LEN + size > len(data):
            raise CrtError(f"a truncated CHIP packet at {at}")
        body = data[at + CHIP_HEADER_LEN : at + CHIP_HEADER_LEN + size]
        chips.append(Chip(kind, bank, addr, b"" if kind == RAM else body))
        at += max(plen, CHIP_HEADER_LEN + size)
    text = name.split(b"\0", 1)[0].decode("latin-1")
    return Cartridge(hw, exrom, game, text, tuple(chips), version, subtype)


def write_crt(cart: Cartridge) -> bytes:
    """``cart`` as a CRT image."""
    name = cart.name.encode("latin-1")[:32]
    out = bytearray(
        _HEADER.pack(
            SIGNATURE,
            HEADER_LEN,
            cart.version,
            cart.hw_type,
            cart.exrom,
            cart.game,
            cart.subtype,
            name,
        )
    )
    for chip in cart.chips:
        size = len(chip.data)
        plen = CHIP_HEADER_LEN + size
        out += _CHIP.pack(CHIP_SIGNATURE, plen, chip.kind, chip.bank, chip.addr, size)
        out += chip.data
    return bytes(out)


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
    "read_crt",
    "write_crt",
]
