"""Original cartridge images for tests: banks filled with a marker byte, code assembled in."""

from __future__ import annotations

from vagrant_moses.cartridge import ROM, Cartridge, Chip, write_crt

from asm import assemble

BANK = 0x2000
CBM80 = bytes([0xC3, 0xC2, 0xCD, 0x38, 0x30])


def bank(fill: int, size: int = BANK, at: int = 0, code: bytes = b"") -> bytearray:
    """``size`` bytes of ``fill`` with ``code`` at offset ``at``."""
    out = bytearray([fill]) * size
    out[at : at + len(code)] = code
    return out


def vectors(rom: bytearray, nmi: int, reset: int, irq: int) -> bytearray:
    """``rom`` (the top of the address space) with the CPU vectors at its end."""
    rom[-6:] = bytes(
        [nmi & 0xFF, nmi >> 8, reset & 0xFF, reset >> 8, irq & 0xFF, irq >> 8]
    )
    return rom


def cbm80(src: str, size: int = BANK) -> bytearray:
    """A ROM at ``$8000`` with the KERNAL's autostart signature running ``src``."""
    start = 0x8009
    code, _ = assemble(src, start)
    head = bytes([start & 0xFF, start >> 8] * 2) + CBM80
    return bank(0xFF, size, 0, head + code)


def crt(hw: int, chips, exrom: int = 0, game: int = 1, name: str = "TEST") -> bytes:
    """A CRT image of ROM ``chips`` ``(bank, addr, bytes)``."""
    packets = tuple(Chip(ROM, b, addr, bytes(data)) for b, addr, data in chips)
    return write_crt(Cartridge(hw, exrom, game, name, packets))
