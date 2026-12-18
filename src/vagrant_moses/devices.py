"""A ``jennings.device.v1`` capsule seen from Python: its parts, and instances to drive.

The capsule comes from :meth:`vagrant_moses.machine.Machine.device`; this view calls its C
ABI through ``ctypes`` exactly as jennings does, for tests and diagnostics (docs/devices.md).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import List, Tuple

CAPSULE = b"jennings.device.v1"
ABI = 3
DUMMY = 1
STEALS = 1
SCHEDULES = 2
WRITES_MEMORY = 1

_U32P = ctypes.POINTER(ctypes.c_uint32)
_U8P = ctypes.POINTER(ctypes.c_uint8)


class _Part(ctypes.Structure):
    _fields_ = [
        ("ranges", _U32P),
        ("nranges", ctypes.c_uint32),
        ("inputs", _U32P),
        ("ninputs", ctypes.c_uint32),
        ("controls", _U32P),
        ("ncontrols", ctypes.c_uint32),
        ("canon_len", ctypes.c_uint32),
        ("deps", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("banks", ctypes.c_uint32),
    ]


_CTX = ctypes.c_void_p
_U64 = ctypes.c_uint64
_MEM_READ = ctypes.CFUNCTYPE(ctypes.c_uint8, _CTX, ctypes.c_uint16)
_MEM_WRITE = ctypes.CFUNCTYPE(None, _CTX, ctypes.c_uint16, ctypes.c_uint8)


class _Mem(ctypes.Structure):
    _fields_ = [("ctx", _CTX), ("read", _MEM_READ), ("write", _MEM_WRITE)]


class _Ops(ctypes.Structure):
    _fields_ = [
        ("clone", ctypes.CFUNCTYPE(_CTX, _CTX)),
        ("drop", ctypes.CFUNCTYPE(None, _CTX)),
        (
            "read",
            ctypes.CFUNCTYPE(
                ctypes.c_uint8, _CTX, ctypes.c_uint16, _U64, ctypes.c_uint32
            ),
        ),
        (
            "write",
            ctypes.CFUNCTYPE(
                None, _CTX, ctypes.c_uint16, ctypes.c_uint8, _U64, ctypes.c_uint32
            ),
        ),
        ("ready", ctypes.CFUNCTYPE(_U64, _CTX, _U64)),
        ("busy", ctypes.CFUNCTYPE(_U64, _CTX, _U64)),
        ("steal_bound", ctypes.CFUNCTYPE(_U64, _CTX, _U64)),
        ("enter", ctypes.CFUNCTYPE(None, _CTX, _U64)),
        ("canon", ctypes.CFUNCTYPE(None, _CTX, ctypes.c_uint32, _U64, _U8P)),
        ("save", ctypes.CFUNCTYPE(None, _CTX, _U8P)),
        ("load", ctypes.CFUNCTYPE(None, _CTX, _U8P)),
        ("leave", ctypes.CFUNCTYPE(None, _CTX, _U64, ctypes.POINTER(_Mem))),
        ("next_entry", ctypes.CFUNCTYPE(_U64, _CTX, _U64)),
        ("entry_regs", ctypes.CFUNCTYPE(None, _CTX, _U64, _U8P)),
        ("lines", ctypes.CFUNCTYPE(ctypes.c_uint32, _CTX, _U64)),
        ("attach", ctypes.CFUNCTYPE(None, _CTX, _CTX, ctypes.c_uint32)),
    ]


class _Device(ctypes.Structure):
    _fields_ = [
        ("abi", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("ops", ctypes.POINTER(_Ops)),
        ("ctx", _CTX),
        ("parts", ctypes.POINTER(_Part)),
        ("nparts", ctypes.c_uint32),
        ("save_len", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


Spans = List[Tuple[int, int]]


@dataclass(frozen=True)
class Part:
    """A part as the capsule declares it."""

    ranges: Spans
    inputs: Spans
    controls: Spans
    canon_len: int
    deps: int
    steals: bool
    banks: int
    schedules: bool = False


def _spans(ptr, n: int) -> Spans:
    return [(ptr[2 * k], ptr[2 * k + 1]) for k in range(n)]


def _pointer(capsule) -> int:
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return get(capsule, CAPSULE)


class Device:
    """The template of a capsule: its parts, and fresh instances (:meth:`instance`)."""

    def __init__(self, capsule):
        self.capsule = capsule
        self._dev = _Device.from_address(_pointer(capsule))
        if self._dev.abi != ABI or self._dev.size != ctypes.sizeof(_Device):
            raise ValueError("not a jennings.device.v1 device of this layout")
        self.ops = self._dev.ops.contents
        self.save_len = self._dev.save_len
        self.writes_memory = bool(self._dev.flags & WRITES_MEMORY)
        self.parts = [
            Part(
                _spans(p.ranges, p.nranges),
                _spans(p.inputs, p.ninputs),
                _spans(p.controls, p.ncontrols),
                p.canon_len,
                p.deps,
                bool(p.flags & STEALS),
                p.banks,
                bool(p.flags & SCHEDULES),
            )
            for p in (self._dev.parts[k] for k in range(self._dev.nparts))
        ]

    @property
    def schedules(self) -> bool:
        """Whether the device's ``next_entry`` schedules the calls."""
        return bool(self.ops.next_entry)

    def steal_bound(self, n: int) -> int:
        """The template's bound on the cycles stolen over ``n`` CPU cycles."""
        return self.ops.steal_bound(self._dev.ctx, n)

    def instance(self) -> "Instance":
        """A clone of the template."""
        return Instance(self, self.ops.clone(self._dev.ctx))

    def jennings_parts(self) -> list:
        """:attr:`parts` as ``jennings.machine.Part``, for a jennings Python device."""
        from jennings.machine import (
            Part as JPart,
        )  # pylint: disable=import-outside-toplevel

        return [
            JPart(
                p.ranges,
                p.canon_len,
                inputs=p.inputs,
                deps=p.deps,
                steals=p.steals,
                controls=p.controls,
                banks=p.banks,
                schedules=p.schedules,
            )
            for p in self.parts
        ]

    def part_at(self, addr: int) -> int:
        """The index of the part answering ``addr``, or -1."""
        for k, part in enumerate(self.parts):
            if any(lo <= addr < hi for lo, hi in part.ranges):
                return k
        return -1


class Instance:
    """One instance of a device, dropped with this object."""

    def __init__(self, device: Device, ctx: int):
        self.device, self.ops, self.ctx = device, device.ops, ctx

    def __del__(self):
        if self.ctx:
            self.ops.drop(self.ctx)
            self.ctx = None

    def read(self, addr: int, t: int, flags: int = 0) -> int:
        """The byte read from ``addr`` on cycle ``t``."""
        return self.ops.read(self.ctx, addr, t, flags)

    def write(self, addr: int, value: int, t: int, flags: int = 0) -> None:
        """Write ``value`` to ``addr`` on cycle ``t``."""
        self.ops.write(self.ctx, addr, value, t, flags)

    def ready(self, t: int) -> int:
        """The first cycle at or after ``t`` with RDY high."""
        return self.ops.ready(self.ctx, t)

    def busy(self, t: int) -> int:
        """The first cycle at or after ``t`` on which RDY may be low."""
        return self.ops.busy(self.ctx, t)

    def enter(self, t: int) -> None:
        """A call starts on cycle ``t``."""
        self.ops.enter(self.ctx, t)

    def leave(self, t: int, mem) -> None:
        """A call returned on cycle ``t``; ``mem`` is the proof's memory: a 64 KiB
        ``bytearray``, or an object with ``read(addr)`` and ``write(addr, value)``."""
        if isinstance(mem, bytearray):
            buf = mem
            read = _MEM_READ(lambda _ctx, addr: buf[addr])
            write = _MEM_WRITE(lambda _ctx, addr, v: buf.__setitem__(addr, v))
        else:
            read = _MEM_READ(lambda _ctx, addr: mem.read(addr))
            write = _MEM_WRITE(lambda _ctx, addr, v: mem.write(addr, v))
        view = _Mem(None, read, write)
        self.ops.leave(self.ctx, t, ctypes.byref(view))

    def next_entry(self, t: int) -> int:
        """The next call's entry cycle after the return on ``t``."""
        return self.ops.next_entry(self.ctx, t)

    def entry_regs(self, t: int) -> Tuple[int, int, int, int]:
        """``(a, x, y, p)`` play is entered with on cycle ``t``."""
        buf = (ctypes.c_uint8 * 4)()
        self.ops.entry_regs(self.ctx, t, buf)
        return tuple(buf)

    def canon(self, part: int, t: int) -> bytes:
        """Part ``part``'s canonical state at ``t``."""
        buf = (ctypes.c_uint8 * self.device.parts[part].canon_len)()
        self.ops.canon(self.ctx, part, t, buf)
        return bytes(buf)

    def save(self) -> bytes:
        """The whole state."""
        buf = (ctypes.c_uint8 * self.device.save_len)()
        self.ops.save(self.ctx, buf)
        return bytes(buf)

    def load(self, state: bytes) -> None:
        """Put back a state :meth:`save` gave."""
        buf = (ctypes.c_uint8 * self.device.save_len).from_buffer_copy(state)
        self.ops.load(self.ctx, buf)

    def clone(self) -> "Instance":
        """An independent copy."""
        return Instance(self.device, self.ops.clone(self.ctx))


__all__ = ["Device", "Instance", "Part", "CAPSULE", "DUMMY"]
