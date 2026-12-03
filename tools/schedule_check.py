#!/usr/bin/env python3
"""A driven device's schedule and entry registers against pysidtracker's InterruptHost.

For each tune, the device made at play's first entry (``Machine.device(driver=...)``) is fed
play's own I/O accesses from the reference run, call by call; after each return its
``next_entry`` must be the machine's next entry cycle and its ``entry_regs`` the registers
the machine enters play with. The driver runs on play's RAM at its first entry, which play's
calls are taken not to change where the driver reads it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from device_proofs import survey_tunes

from vagrant_moses.psid import driven, reference


def check(path: Path, calls: int, budget: int) -> dict:
    """One tune's record: calls checked, and the first that differs."""
    # pylint: disable=import-outside-toplevel
    from pysidtracker.image import SidImage
    from vagrant_moses.devices import Device

    image = SidImage.from_bytes(path.read_bytes())
    song = image.header.start_song - 1
    run, log, driver = reference(image, song, calls, budget)
    entries, returns, regs = run["entries"], run["returns"], run["entry_regs"]
    rec = {"path": str(path), "calls": 0}
    if len(entries) < 2:
        return {**rec, "verdict": "too few calls"}
    inst = Device(driven(image, song, run)).instance()
    mem = bytearray(run["ram"])
    rows = iter(sorted((c, a, v, w) for c, a, v, w, pc in log if pc not in driver))
    row = next(rows, None)
    for k in range(min(len(returns), len(entries) - 1)):
        inst.enter(entries[k])
        if inst.entry_regs(entries[k]) != tuple(regs[k]):
            rec["first_diff"] = {
                "call": k,
                "regs": [inst.entry_regs(entries[k]), regs[k]],
            }
            break
        while row is not None and row[0] < returns[k]:
            c, a, v, w = row
            if c >= entries[k]:
                if w:
                    inst.write(a, v, c)
                else:
                    inst.read(a, c)
            row = next(rows, None)
        inst.leave(returns[k], mem)
        nxt = inst.next_entry(returns[k])
        if nxt != entries[k + 1]:
            rec["first_diff"] = {"call": k, "entry": [nxt, entries[k + 1]]}
            break
        rec["calls"] += 1
    rec["verdict"] = "DIFFER" if "first_diff" in rec else "equal"
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: check the given tunes, or a survey sample."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--players", type=Path)
    parser.add_argument("--per", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calls", type=int, default=300)
    parser.add_argument(
        "--budget", type=int, default=0, help="machine cycles, 0: by calls"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    files = list(args.files)
    if args.survey:
        files += survey_tunes(args.survey, args.players, args.per, args.seed)
    budget = args.budget or 400_000 + 70_000 * args.calls
    bad = calls = 0
    with open(args.out, "w") if args.out else open("/dev/null", "w") as out:
        bar = tqdm(files, unit="tune")
        for path in bar:
            rec = check(path, args.calls, budget)
            out.write(json.dumps(rec) + "\n")
            calls += rec["calls"]
            bad += rec["verdict"] != "equal"
            tqdm.write(f"{rec['verdict']:7} {rec['calls']:5} {path.name}")
            bar.set_postfix(calls=calls, bad=bad)
    print(f"{len(files)} tunes, {calls} calls, {bad} not equal")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
