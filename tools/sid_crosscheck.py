#!/usr/bin/env python3
"""Cross-check NativeSid's chip against pysidtracker's SidReads path, read for read.

Replays write/read schedules on both and compares every read; ``--hvsc`` replays the
write logs of HVSC sidtrace captures (``<Tune>.<song>.csv.zst``) on both chip models,
reading ``$1B``/``$1C`` and a write-only register around the writes.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from array import array
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

Step = Tuple[str, int, int, Optional[int]]


class SidReadsCopy:
    """pysidtracker ``emu.SidReads``, line for line, for when pysidtracker is not installed."""

    def __init__(self, model: str):
        import numpy as np  # pylint: disable=import-outside-toplevel
        from pylibresidfp import SID  # pylint: disable=import-outside-toplevel

        self._np = np
        self._sid = SID(model, clock_hz=985248.0, sampling_hz=8000.0)
        self.queue = array("Q")

    def _drain(self, cycle: int):
        np = self._np
        words = np.frombuffer(self.queue, dtype=np.uint64).astype(np.int64)
        cycles = np.maximum.accumulate(np.maximum(words >> 16, self._sid.cycle))
        del self.queue[:]
        writes = np.column_stack([cycles, (words >> 8) & 0xFF, words & 0xFF])
        return writes, max(cycle, self._sid.cycle, *cycles[-1:])

    def write(self, cycle: int, register: int, value: int) -> None:
        """Queue a write."""
        self.queue.append(cycle << 16 | register << 8 | value)

    def read(self, cycle: int, register: int) -> int:
        """The chip's value of ``register`` at ``cycle``."""
        writes, until = self._drain(cycle)
        return self._sid.serve(writes, until, register)


def reference(model: str):
    """pysidtracker's ``SidReads`` when installed, else :class:`SidReadsCopy`."""
    try:
        from pysidtracker.emu import SidReads  # pylint: disable=import-outside-toplevel
    except ImportError:
        return SidReadsCopy(model)
    return SidReads(model)


def replay(dev, schedule: Iterable[Step]) -> List[int]:
    """Run ``("w", cycle, reg, value)`` and ``("r", cycle, reg, None)`` steps; the reads."""
    out = []
    for kind, cycle, reg, value in schedule:
        if kind == "w":
            dev.write(cycle, reg, value)
        else:
            out.append(dev.read(cycle, reg))
    return out


def capture_writes(path: Path) -> dict:
    """``{chip: [(cycle, reg, value), ...]}`` from a sidtrace capture."""
    import zstandard  # pylint: disable=import-outside-toplevel

    with open(path, "rb") as fh:
        text = zstandard.ZstdDecompressor().stream_reader(fh).read().decode()
    chips: dict = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["chip"] and row["reg"]:
            chips.setdefault(int(row["chip"]), []).append(
                (int(row["cycle"]), int(row["reg"]), int(row["value"]))
            )
    return chips


def tune_schedule(writes: Sequence[Tuple[int, int, int]], every: int) -> List[Step]:
    """The writes, with reads of ``$1B``, ``$1C`` and ``$1D`` after every ``every``-th one."""
    out: List[Step] = []
    for k, (cycle, reg, value) in enumerate(writes):
        out.append(("w", cycle, reg & 0x1F, value))
        if k % every == 0:
            out += [
                ("r", cycle + d, r, None) for d, r in ((1, 0x1B), (2, 0x1C), (3, 0x1D))
            ]
    return out


def check_file(path: Path, every: int, native: bool) -> Tuple[int, int]:
    """``(reads, mismatches)`` over every chip of a capture and both models."""
    from vagrant_moses import machine as vm  # pylint: disable=import-outside-toplevel
    from vagrant_moses.sid import PyNativeSid  # pylint: disable=import-outside-toplevel

    cls = vm.NativeSid if native else PyNativeSid
    reads = bad = 0
    for writes in capture_writes(path).values():
        schedule = tune_schedule(writes, every)
        for model in ("6581", "8580"):
            got = replay(cls(model), schedule)
            want = replay(reference(model), schedule)
            reads += len(got)
            bad += sum(g != w for g, w in zip(got, want))
    return reads, bad


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: check a sample of HVSC captures, or the given ones."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--hvsc", type=Path, help="HVSC root holding the captures")
    parser.add_argument("-n", type=int, default=20, help="captures sampled from --hvsc")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--every", type=int, default=4, help="read after every Nth write"
    )
    parser.add_argument("--python", action="store_true", help="check PyNativeSid")
    args = parser.parse_args(argv)
    files = list(args.files)
    if args.hvsc:
        pool = sorted(args.hvsc.rglob("*.csv.zst"))
        files += random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    total = failed = 0
    bar = tqdm(files, unit="capture")
    for path in bar:
        reads, bad = check_file(path, args.every, not args.python)
        total += reads
        if bad:
            failed += 1
            tqdm.write(f"MISMATCH {bad}/{reads} {path}")
        bar.set_postfix(reads=total, failed=failed)
    print(f"{len(files)} captures, {total} reads, {failed} with mismatches")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
