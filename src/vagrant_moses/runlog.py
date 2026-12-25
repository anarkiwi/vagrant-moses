"""What a native machine's C64 code did, from its history and access rings.

A :class:`RunLog` is an ``EmuMon.on_run`` callback; ``docs/binmon.md`` (Recording a run)
has its use.
"""

from __future__ import annotations

import copy

import numpy as np

from .cartridge import chips_at
from .machine import ACCESS_CHIPS
from .smc import opcode_table

INSTRUCTION_DTYPE = np.dtype([("pc", "<u2"), ("bytes", "u1", (3,))])
"""An executed instruction, the bytes past its length zero."""

_JSR, _JMP = 0x20, 0x4C


def _lengths(ops) -> np.ndarray:
    return (np.frombuffer(opcode_table(), np.uint8)[ops] & 3).astype(np.int64)


def _keys(pc, code) -> np.ndarray:
    """Each instruction as an integer: ``pc`` above the bytes of ``code`` [n, 3] it has."""
    unused = 8 * (3 - _lengths(code[:, 0]))
    packed = code.astype(np.int64) @ (1 << 16, 1 << 8, 1)
    return pc.astype(np.int64) << 24 | packed >> unused << unused


class RunLog:
    """The instructions a machine ran from RAM since the log began; call it with the
    machine after each run, before its rings overflow.

    ``executed`` (bool [65536]) marks the addresses of the instructions. With ``writers``,
    ``writer`` (int64 [65536], else ``None``) is the pc of the instruction that last stored
    to each byte of RAM, -1 for none; an interrupt's pushes count as the interrupted
    instruction's. Host and DMA writes are not seen."""

    def __init__(self, writers: bool = False):
        self.executed = np.zeros(0x10000, bool)
        self.writer = np.full(0x10000, -1) if writers else None
        self._ram = ACCESS_CHIPS.index("ram")
        self._latest = np.full(0x10000, -1)  # the last key at each pc
        self._seen = np.empty(0, np.int64)  # sorted, distinct
        self._fresh, self._pending = [], 0  # keys to merge into it, and how many

    def clone(self) -> RunLog:
        """An independent log that goes on from here."""
        return copy.deepcopy(self)

    def __call__(self, machine) -> None:
        """Drain ``machine``'s rings; :class:`RuntimeError` if one is not armed or the
        access ring overflowed."""
        if not machine.history_armed:
            raise RuntimeError("the instruction history is not armed")
        if self.writer is not None:
            self._stores(machine)
        rows = machine.history_array()
        rows = rows[chips_at(rows["pc"], rows["mapping"]) == self._ram]
        pc = rows["pc"]
        self.executed[pc] = True
        keys = _keys(pc, rows["bytes"])
        fresh = keys != self._latest[pc]
        if fresh.any():
            self._latest[pc[fresh]] = keys[fresh]
            self._fresh.append(keys[fresh])
            self._pending += self._fresh[-1].size
            if self._pending > self._seen.size:
                self._merge()

    def _merge(self) -> None:
        self._seen = np.unique(np.concatenate((self._seen, *self._fresh)))
        self._fresh, self._pending = [], 0

    def _stores(self, machine) -> None:
        if not machine.access_armed:
            raise RuntimeError("the access capture is not armed")
        rows, dropped = machine.access_array()
        if dropped:
            raise RuntimeError(f"{dropped} accesses were not recorded")
        rows = rows[rows["write"] & ~rows["dummy"] & (rows["chip"] == self._ram)]
        self.writer[rows["addr"]] = rows["pc"]

    def take(self, lo: int = 0, hi: int = 0x10000) -> np.ndarray:
        """The addresses in [``lo``, ``hi``) that ``executed`` marks, ascending; clears all
        of it."""
        pcs = np.flatnonzero(self.executed[lo:hi]) + lo
        self.executed[:] = False
        return pcs

    @property
    def instructions(self) -> np.ndarray:
        """The distinct instructions executed (:data:`INSTRUCTION_DTYPE`), by pc."""
        self._merge()
        out = np.empty(self._seen.size, INSTRUCTION_DTYPE)
        out["pc"] = self._seen >> 24
        out["bytes"] = self._seen[:, None] >> (16, 8, 0) & 0xFF
        return out

    def patched(self, image) -> np.ndarray:
        """The :attr:`instructions` that are not what ``image``, the whole memory, holds there."""
        rows, nth = self.instructions, np.arange(3)
        at = rows["pc"][:, None].astype(np.int64) + nth & 0xFFFF
        own = nth < _lengths(rows["bytes"][:, 0])[:, None]
        differs = rows["bytes"] != np.frombuffer(image, np.uint8)[at]
        return rows[np.any(differs & own, axis=1)]

    def dispatched(self, image, lo: int = 0, hi: int = 0x10000) -> dict[int, set[int]]:
        """``{pc: targets}`` of the ``JSR`` and absolute ``JMP`` in [``lo``, ``hi``) among
        the :meth:`patched` instructions."""
        rows, found = self.patched(image), {}
        rows = rows[(rows["pc"] >= lo) & (rows["pc"] < hi)]
        rows = rows[np.isin(rows["bytes"][:, 0], (_JSR, _JMP))]
        targets = rows["bytes"][:, 1:].astype(np.int64) @ (1, 1 << 8)
        for pc, target in zip(rows["pc"].tolist(), targets.tolist()):
            found.setdefault(pc, set()).add(target)
        return found


__all__ = ["INSTRUCTION_DTYPE", "RunLog"]
