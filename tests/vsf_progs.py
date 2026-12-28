"""Self-built x64sc snapshots (VSF) for resuming with chip state: a header and the CIA1, CIA2
and VIC-II modules in the layouts ``vagrant_moses.vsf`` parses (CIA 2.5, VIC-II 1.3)."""

from __future__ import annotations

import struct

from vagrant_moses import vsf

__all__ = ["module", "snapshot"]

_VIC_HEAD = "<B64sIIIBBIB"
_VIC_TAIL = "<40s40sBi520sIBBBBiiiiiiBBiiiQBiIBBBBBBBBB1024s"
_SPRITE = "<IBBBBi"
_CIA_SIZE = 77


def module(name, major, minor, body):
    """A snapshot module's bytes: its header, then ``body``."""
    head = name.encode().ljust(16, b"\0") + bytes((major, minor))
    return head + struct.pack("<I", len(body) + 22) + body


def _vic(regs, line, cycle, compare, colour):
    head = struct.pack(_VIC_HEAD, 0, bytes(regs), cycle, 0, line, 0, 0, compare, 0)
    tail = [b"", b"", 0, 0, b"", 0, 1] + [0] * 27 + [bytes(colour)]
    sprites = b"".join(struct.pack(_SPRITE, 0, 0, 0, 0, 0, 0) for _ in range(8))
    return head + struct.pack(_VIC_TAIL, *tail) + sprites


def snapshot(vic_regs, line=0x10, cycle=5, compare=0x80, colour=bytes(1024)):
    """A PAL x64sc snapshot whose VIC-II holds ``vic_regs`` (``$D000-$D03F``; ``$D01A`` the
    interrupt mask) with the beam at ``line``, ``cycle`` and the raster compare at
    ``compare``, and whose CIAs are quiet: timers stopped, every interrupt masked."""
    out = vsf.MAGIC + bytes((2, 0)) + b"C64SC".ljust(16, b"\0")
    out += vsf.VERSION_MAGIC + bytes((3, 10, 0, 0, 0, 0, 0, 0))
    out += module("CIA1", 2, 5, bytes(_CIA_SIZE)) + module(
        "CIA2", 2, 5, bytes(_CIA_SIZE)
    )
    return out + module("VIC-II", 1, 3, _vic(vic_regs, line, cycle, compare, colour))
