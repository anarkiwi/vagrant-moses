"""Host bus programs: one byte's timed line operations, run ``n`` times beside the drives natively.

The ops and their operands are in docs/drives.md (Host programs). Masks number lines as
:data:`vagrant_moses.drive.LINES`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

WAIT, AT, MARK, OUT, PUT, GET, EXPECT, IDLE, STOP = range(9)
CONT = 1 << 31
OP_DTYPE = np.dtype(
    [("op", "u1"), ("a", "<u4"), ("b", "<u4"), ("c", "<u4"), ("d", "<u4")]
)
REASONS = (
    "done",
    "halted",
    "budget",
    "cut",
    "limit",
    "timeout",
    "late",
    "expect",
    "match",
)
FOREVER = 1 << 62
CLOCK_HZ = 16_000_000


def wait(
    mask: int, low: int, first: int = 0, period: int = 1, polls: int = 0, cont=False
):
    """A :data:`WAIT` row: poll ``mask`` for ``low`` from ``mark + first`` every ``period``."""
    return (WAIT, mask | low << 8, first, period, polls | (CONT if cont else 0))


def stop(mask: int, *values: int):
    """A :data:`STOP` row: stop after the byte if ``acc & mask`` is one of 1 to 3 ``values``."""
    if not 1 <= len(values) <= 3:
        raise ValueError(f"{len(values)} values to stop on, 1 to 3 taken")
    values = tuple(values) + (values[0],) * (3 - len(values))
    return (STOP, mask, *values)


def expect(mask: int, low: int):
    """An :data:`EXPECT` row."""
    return (EXPECT, mask | low << 8, 0, 0, 0)


@dataclass(frozen=True)
class HostResult:
    """How a program stopped (``why``, one of :data:`REASONS`) and where it stands.

    Pass it as ``resume`` to go on after ``"limit"``, or as ``after`` to run the next
    table from its time; field meanings are in docs/drives.md.
    """

    why: str
    data: bytes
    words: np.ndarray
    cut_ops: int
    host_low: int
    releases: Tuple[int, ...]
    cycle: int
    h_us: float
    mark_us: float
    stamps: Optional[np.ndarray]
    marks_us: Optional[np.ndarray]
    state: object

    @property
    def done(self) -> int:
        """Whole bytes completed."""
        return len(self.data)


class Program(tuple):
    """A table already in rows of five ints: :func:`run` passes it on as it is."""


def prepare(ops) -> Program:
    """``ops`` normalised once, for a table run many times."""
    return Program(table(ops))


def table(ops):
    """``ops`` (an :data:`OP_DTYPE` array or rows of 1 to 5 ints, missing ones 0) as rows."""
    if isinstance(ops, Program):
        return ops
    if isinstance(ops, np.ndarray):
        ops = ops.astype(OP_DTYPE, copy=False)
        return list(zip(*(ops[f].tolist() for f in OP_DTYPE.names)))
    return [tuple(int(v) for v in row) + (0,) * (5 - len(row)) for row in ops]


def run(
    core,
    ops,
    n: int,
    data: Optional[bytes] = None,
    *,
    budget: int = FOREVER,
    limit: int = FOREVER,
    cut: Optional[Tuple[int, int]] = None,
    follow: Optional[Sequence[Tuple[int, int]]] = None,
    stamps: bool = False,
    clock_hz: int = CLOCK_HZ,
    sync: int = 0,
    resume: Optional[HostResult] = None,
    after: Optional[HostResult] = None,
    at_us: Optional[float] = None,
) -> HostResult:
    """Run ``ops`` until ``n`` bytes are done on the bus of the native drive ``core``, leading."""
    if data is not None and len(data) < n:
        raise ValueError(f"{n} bytes to send, {len(data)} given")
    why, state, low, cycle = core.run_host(
        table(ops),
        int(n),
        None if data is None else bytes(data),
        int(budget),
        int(limit),
        None if cut is None else (int(cut[0]), int(cut[1])),
        [(int(a), int(b)) for a, b in follow or ()],
        bool(stamps),
        int(clock_hz),
        int(sync),
        None if resume is None else resume.state,
        None if after is None else after.state,
        None if at_us is None else float(at_us),
    )
    return HostResult(
        why=why,
        data=bytes(state.data),
        words=np.array(state.words, dtype=np.uint16),
        cut_ops=state.cut_ops,
        host_low=low,
        releases=tuple(state.releases),
        cycle=cycle,
        h_us=state.h_us,
        mark_us=state.mark_us,
        stamps=np.array(state.stamps, dtype=np.uint64) if stamps else None,
        marks_us=np.array(state.marks_us) if stamps else None,
        state=state,
    )
