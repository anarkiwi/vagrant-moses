"""Synthetic 1541 ROMs for the drive tests and tools."""

from __future__ import annotations


def rom(code: bytes) -> bytes:
    """A 1541 ROM whose reset runs ``code`` at ``$C000``, the rest ``NOP``s."""
    image = bytearray([0xEA] * 0x4000)
    image[: len(code)] = code
    image[-4:] = bytes([0x00, 0xC0, 0x00, 0xC0])
    return bytes(image)


def counter(store: int) -> bytes:
    """A ROM looping ``INC store`` (6 cycles), ``JMP $C000`` (3)."""
    return rom(bytes([0xEE, store & 0xFF, store >> 8, 0x4C, 0x00, 0xC0]))
