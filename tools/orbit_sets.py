#!/usr/bin/env python3
"""Each PSID's plain orbit on ``pysidtracker.psid``'s machine: its end and access/edge sets.

``orbit_sets.py LIST OUT [--limit N] [--jobs N]`` writes per path the end, the calls, and the
SHA-256 of the access and edge bitmaps ``deity_informant_evidence.native.MPU.orbit`` gives, so two builds' runs compare
set for set (``--compare A B`` lists the paths whose sets differ).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Sequence

MAX_CYCLES = 2_000_000


def sets(path: str, limit: int) -> dict:
    """One path's record."""
    # pylint: disable=import-outside-toplevel
    from pysidtracker.psid import psid_machine, psid_states
    from deity_informant_evidence.native import mpu_of

    rec: dict = {"path": path}
    try:
        psid = Path(path).read_bytes()
        play, states = psid_states(psid)
        machine = psid_machine(psid, play)
        mpu = states[0]
        end, calls, acc, edges = mpu_of(mpu).orbit(
            play, mpu.a, MAX_CYCLES, limit, volatile=machine.volatile(), machine=machine
        )
        rec.update(end=end, calls=int(calls))
        rec["accesses"] = hashlib.sha256(bytes(acc)).hexdigest()
        rec["edges"] = hashlib.sha256(bytes(edges)).hexdigest()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def compare(a: Path, b: Path) -> int:
    """Print the paths in both files whose access or edge sets differ; their count."""
    load = lambda p: {r["path"]: r for r in map(json.loads, p.read_text().splitlines())}
    ra, rb = load(a), load(b)
    differ = 0
    for path in sorted(ra.keys() & rb.keys()):
        x, y = ra[path], rb[path]
        if (x.get("accesses"), x.get("edges")) != (y.get("accesses"), y.get("edges")):
            differ += 1
            print(x.get("end"), x.get("calls"), y.get("end"), y.get("calls"), path)
    print(f"{len(ra.keys() & rb.keys())} compared, {differ} differ")
    return differ


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("list", type=Path, nargs="?")
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--limit", type=int, default=100_000)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--compare", type=Path, nargs=2)
    args = ap.parse_args(argv)
    if args.compare:
        return int(compare(*args.compare) > 0)
    paths = args.list.read_text().split()
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        open(args.out, "w", encoding="utf-8") as out,
    ):
        futures = [pool.submit(sets, p, args.limit) for p in paths]
        for fut in tqdm(as_completed(futures), total=len(futures), unit="tune"):
            out.write(json.dumps(fut.result()) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
