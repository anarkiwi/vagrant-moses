"""The native machine's call-stack profile (``docs/native.md``, Call-stack profile): the C64
CPU's cycles per routine, a ``JSR`` target or an interrupt handler's entry, self and
inclusive, with calls, caller to callee edges, stalls and raster lines."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

KINDS = ("root", "jsr", "irq", "nmi", "brk")
"""Routine kinds: the routine running when the profiler was armed, a ``JSR`` target, and
an IRQ, NMI or ``BRK`` handler."""

ROUTINE = np.dtype(
    [
        ("entry", "<i4"),
        ("kind", "U4"),
        ("calls", "<u8"),
        ("self_cycles", "<u8"),
        ("total_cycles", "<u8"),
        ("stall_cycles", "<u8"),
    ]
)
"""A routine's row: ``entry`` -1 for the root."""

EDGE = np.dtype([("caller", "<i4"), ("callee", "<i4"), ("calls", "<u8")])
"""A caller to callee edge: rows of ``Profile.routines`` and the frames the callee opened
over the caller."""

_EDGE_RAW = np.dtype([("caller", "<u4"), ("callee", "<u4"), ("calls", "<u8")])


class Profile(NamedTuple):
    """A call-stack profile: ``cycles`` counted; ``routines`` (:data:`ROUTINE`), each row the
    same routine in every later profile of the arming; ``edges`` (:data:`EDGE`); ``raster``
    the cycles on each raster line; ``routine_raster[i, line]`` routine ``i``'s self cycles
    on ``line``; ``stack`` the routines on the shadow stack, the root first."""

    cycles: int
    routines: np.ndarray
    edges: np.ndarray
    raster: np.ndarray
    routine_raster: np.ndarray
    stack: np.ndarray

    def index(self, entry: int, kind: str = "jsr") -> int:
        """The row of the routine entered at ``entry`` as ``kind`` (``-1``, ``"root"`` for
        the root); ``KeyError`` when it never ran."""
        r = self.routines
        hit = np.flatnonzero((r["entry"] == entry) & (r["kind"] == kind))
        if not len(hit):
            raise KeyError((entry, kind))
        return int(hit[0])

    def row(self, entry: int, kind: str = "jsr"):
        """The routine entered at ``entry`` as ``kind``'s row (:meth:`index`)."""
        return self.routines[self.index(entry, kind)]


def build(cycles, columns, edges, raster, by_line, stack) -> Profile:
    """A :class:`Profile` from the native machine's little-endian columns."""
    entries, kinds, calls, own, total, stalls = columns
    n = len(entries) // 4
    routines = np.zeros(n, ROUTINE)
    routines["entry"] = np.frombuffer(entries, "<i4")
    routines["kind"] = np.asarray(KINDS)[np.frombuffer(kinds, np.uint8)]
    for name, raw in (
        ("calls", calls),
        ("self_cycles", own),
        ("total_cycles", total),
        ("stall_cycles", stalls),
    ):
        routines[name] = np.frombuffer(raw, "<u8")
    raster = np.frombuffer(raster, "<u8").copy()
    return Profile(
        int(cycles),
        routines,
        np.frombuffer(edges, _EDGE_RAW).astype(EDGE),
        raster,
        np.frombuffer(by_line, "<u8").reshape(n, len(raster)).copy(),
        np.frombuffer(stack, "<u4").astype(np.int32),
    )


__all__ = ["EDGE", "KINDS", "Profile", "ROUTINE", "build"]
