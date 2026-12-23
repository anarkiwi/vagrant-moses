"""Timed SID writes, audio rendering and sidtrace interchange."""

import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .memmap import PAL

_FIELDS = (
    "cycle",
    "cycle_since_nmi",
    "cycle_since_video_irq",
    "cycle_since_cia_irq",
    "chip",
    "reg",
    "value",
)


def write_trace(path, raw):
    """Stream chronological host rows to a new CSV, compressed for .zst paths."""
    from .sidhost import timed_rows

    path = Path(path)
    with ExitStack() as stack:
        if path.suffix == ".zst":
            import zstandard

            output = stack.enter_context(
                zstandard.open(stack.enter_context(path.open("xb")), "wt", newline="")
            )
        else:
            output = stack.enter_context(path.open("x", encoding="ascii", newline=""))
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(_FIELDS)
        writer.writerows(timed_rows(raw))


def new_sid(model, sampling_frequency=44100, clock_frequency=PAL.clock_hz):
    """Create a reset reSIDfp synthesizer at the machine clock."""
    from pylibresidfp import SID

    return SID(
        model,
        clock_hz=clock_frequency,
        sampling_hz=sampling_frequency,
        method="resample",
    )


def render(chip, writes, until):
    """Advance one synthesizer using absolute (cycle, register, value) rows."""
    rows = np.asarray(writes, dtype=np.int64)
    if not rows.size:
        rows = rows.reshape(0, 3)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("expected (cycle, register, value) rows")
    if until < chip.cycle:
        raise ValueError("end precedes current cycle")
    if rows.size:
        cycles = rows[:, 0]
        if (
            cycles[0] < chip.cycle
            or cycles[-1] > until
            or (cycles[1:] < cycles[:-1]).any()
        ):
            raise ValueError("writes outside ordered playback interval")
        if (
            (rows[:, 1:] < 0).any()
            or (rows[:, 1] > 31).any()
            or (rows[:, 2] > 255).any()
        ):
            raise ValueError("invalid SID register or value")
    return chip.run(rows, until)
