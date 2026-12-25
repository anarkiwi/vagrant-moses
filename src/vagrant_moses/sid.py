"""A SID as the bus sees it: its write log, the data-bus value of unreadable registers, a chip.

Pure-Python twin of ``vagrant_moses._core.NativeSid``; ``$19-$1C`` are answered by ``on_read``
or, without one, by a lazily clocked pylibresidfp chip (:class:`ResidChip`). Bus value rule and constants: libresidfp ``SID.cpp`` (``BUS_TTL_6581``,
``BUS_TTL_8580``, ``SID::read``, ``SID::write``) and ``SID.h`` (``ageBusValue``). A write,
and a read of a readable register (``$19-$1C``), set the value and its time to live;
reading any other register halves the time left; the value becomes 0 once it has run out.
"""

from __future__ import annotations

import copy
import itertools
import struct
from typing import Callable, Dict, List, Optional, Tuple

from . import memmap as mm

BUS_TTL = {"6581": 0x01D00, "8580": 0xA2000}
READABLE = range(0x19, 0x1D)

Write = Tuple[int, int, int]


def sid_at(sids: Dict[int, object], addr: int):
    """The device answering ``addr``, as sidplayfp maps SIDs; ``None`` if none does.

    A device answers the 32 bytes at its base; the one at ``$D400`` also answers the rest of
    ``$D400-$D7FF`` that no other device takes (libsidplayfp ``ExtraSidBank``)."""
    dev = sids.get(addr & 0xFFE0)
    if dev is None and mm.SID_BASE <= addr <= mm.SID_LAST:
        dev = sids.get(mm.SID_BASE)
    return dev


def sid_addresses(sids: Dict[int, object]) -> List[int]:
    """Every I/O address some device of ``sids`` answers (see :func:`sid_at`)."""
    space = range(mm.SID_BASE, mm.IO2_BASE + 0x100)
    return [a for a in space if not 0xD800 <= a < mm.IO1_BASE and sid_at(sids, a)]


class ResidChip:
    """A pylibresidfp chip powered on at cycle 0, its writes queued until a read needs it."""

    def __init__(self, model: str = "6581"):
        from pylibresidfp import SID  # pylint: disable=import-outside-toplevel

        self._sid = SID(model, clock_hz=985248.0, sampling_hz=8000.0)
        self.queue: List[Write] = []

    def write(self, cycle: int, reg: int, value: int) -> None:
        """Queue a write of ``value`` to ``reg`` at ``cycle``."""
        self.queue.append((cycle, reg & 0x1F, value))

    def _drain(self, cycle: int):
        """Clamp late writes and reads to the chip clock in issue order."""
        now, writes = self._sid.cycle, []
        for at, r, v in self.queue:
            now = max(now, at)
            writes.append((now, r, v))
        self.queue = []
        return writes, max(now, cycle)

    def pending(self) -> int:
        """Writes queued since the last read or flush."""
        return len(self.queue)

    def flush(self, cycle: int) -> None:
        """Advance the chip to a CPU cycle without sampling a register."""
        self._sid.run(*self._drain(cycle))

    def read(self, cycle: int, reg: int) -> int:
        """The chip value at the given CPU cycle."""
        return self._sid.serve(*self._drain(cycle), reg & 0x1F)


class PyNativeSid:
    """Logs writes, models the bus value and asks ``on_read(cycle, reg)`` (or a chip) for ``$19-$1C``."""

    def __init__(
        self,
        model: str,
        on_read: Optional[Callable[[int, int], int]] = None,
        rows: bool = True,
        pc: bool = False,
    ):
        if model not in BUS_TTL:
            raise ValueError("model must be '6581' or '8580'")
        self._chip = None if on_read is not None else ResidChip(model)
        if on_read is None:
            on_read = self._chip_read
        self.model, self.on_read, self._keep_rows = model, on_read, rows
        self._ttl_model = BUS_TTL[model]
        self._pc = pc
        self._writes: list[Write | tuple[int, int, int, int]] = []
        self._rows: List[Write] = []
        self._last = bytearray(32)
        self._bus = self._ttl = self._clock = 0

    def _age(self, cycle: int) -> None:
        elapsed, self._clock = cycle - self._clock, cycle
        if self._ttl:
            self._ttl -= elapsed
            if self._ttl <= 0:
                self._bus = self._ttl = 0

    def _drive(self, value: int) -> None:
        self._bus, self._ttl = value, self._ttl_model

    def write(self, cycle: int, reg: int, value: int, pc: int = -1) -> None:
        """Log a write; ``drain_rows`` keeps those that change the register (``rows``)."""
        if not 0 <= value <= 0xFF:
            raise ValueError("byte must be in range(0, 256)")
        reg &= 0x1F
        self._age(cycle)
        self._drive(value)
        self._writes.append(
            (cycle, reg, value, pc) if self._pc else (cycle, reg, value)
        )
        if self._chip is not None:
            self._chip.write(cycle, reg, value)
        if self._last[reg] != value:
            self._last[reg] = value
            if self._keep_rows:
                self._rows.append((cycle, reg, value))

    def read(self, cycle: int, reg: int) -> int:
        """``on_read`` for ``$19-$1C``, the decaying bus value for the rest."""
        reg &= 0x1F
        if reg not in READABLE:
            self._age(cycle)
            self._ttl //= 2
            return self._bus
        value = self.on_read(cycle, reg)
        if not 0 <= value <= 0xFF:
            raise ValueError("byte must be in range(0, 256)")
        self._age(cycle)
        self._drive(value)
        return value

    def _chip_read(self, cycle: int, reg: int) -> int:
        return self._chip.read(cycle, reg)

    @property
    def chip(self) -> bool:
        """Whether a pylibresidfp chip answers ``$19-$1C`` (no ``on_read`` was given)."""
        return self._chip is not None

    @property
    def pending(self) -> int:
        """Writes the chip has queued and not yet clocked in (0 without a chip)."""
        return len(self._chip.queue) if self._chip is not None else 0

    def bus_at(self, cycle: int) -> Tuple[int, int]:
        """The bus value and its time to live at ``cycle``: ``(0, 0)`` once decayed. A
        value whose time a read halved to 0 stays."""
        if not self._ttl:
            return self._bus, 0
        ttl = self._ttl - (cycle - self._clock)
        return (self._bus, ttl) if ttl > 0 else (0, 0)

    def state_bytes(self, cycle: int) -> bytes:
        """The model, bus value and time to live at ``cycle``, as ``NativeSid`` gives them.

        Without a chip; a chip's state is the native core's (``NativeSid.state_bytes``).
        """
        if self._chip is not None:
            raise NotImplementedError(
                "a chip's canonical state needs the native NativeSid"
            )
        bus, ttl = self.bus_at(cycle)
        return bytes((self.model == "8580", bus)) + struct.pack("<q", ttl)

    def fork(self) -> "PyNativeSid":
        """A copy with empty write logs: the bus value, registers and chip carry over."""
        out = copy.copy(self)
        out._writes, out._rows, out._last = [], [], bytearray(self._last)
        if self._chip is not None:
            out._chip = ResidChip(self.model)
            out._chip.queue = list(self._chip.queue)
            out._chip._sid.restore_state(self._chip._sid.save_state())
            out.on_read = out._chip_read
        return out

    def drain_writes(self) -> list[Write | tuple[int, int, int, int]]:
        """Every write since the last drain as ``(cycle, reg, value)``, plus PC with ``pc=True``."""
        out, self._writes = self._writes, []
        return out

    def drain_packed(self) -> bytes:
        """:meth:`drain_writes` as little-endian int64 fields."""
        out = self.drain_writes()
        return struct.pack(
            f"<{(4 if self._pc else 3) * len(out)}q",
            *itertools.chain.from_iterable(out),
        )

    def drain_rows(self) -> List[Write]:
        """The writes since the last drain that changed their register."""
        out, self._rows = self._rows, []
        return out

    @property
    def last(self) -> bytes:
        """The last value written to each register."""
        return bytes(self._last)
