#!/usr/bin/env python3
"""Which device parts keep a PSID's proof from closing, and which canonical bytes vary.

Runs the closure on ``pysidtracker.psid.psid_machine`` recording every part's canonical
bytes at each entry, then again with each relevant part's bytes held constant in turn.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from device_proxy import Proxy, Scheduling

from pysidtracker.psid import psid_machine, psid_states


class Recorder(Scheduling, Proxy):
    """A :class:`Proxy` recording each part's ``canon``, or masking it."""

    def __init__(self, inst, parts, seen: Dict[int, List[bytes]], mask: Optional[int]):
        super().__init__(inst, parts)
        self.seen, self.mask = seen, mask

    # pylint: disable=missing-function-docstring
    def canon(self, part, t):
        got = bytes(self.inst.canon(part, t))
        self.seen.setdefault(part, []).append(got)
        return bytes(len(got)) if self.mask in (part, -1) else got

    def clone(self):
        return Recorder(self.inst.clone(), self.parts, self.seen, self.mask)


def _orbit(psid: bytes, calls: int, mask: Optional[int]):
    """``(end, states, seen)`` of the closure with part ``mask``'s bytes held constant."""
    # pylint: disable=import-outside-toplevel
    from deity_informant_evidence.native import mpu_of
    from jennings.machine import Machine

    from vagrant_moses.devices import Device

    play, states = psid_states(psid)
    machine = psid_machine(psid, play)
    dev = Device(machine.devices[0])
    seen: Dict[int, List[bytes]] = {}
    rec = Recorder(dev.instance(), dev.jennings_parts(), seen, mask)
    wrapped = Machine([rec], machine.period, machine.entry)
    mpu = states[0]
    end, n, _, _ = mpu_of(mpu).orbit(
        play, mpu.a, 2_000_000, calls, volatile=wrapped.volatile(), machine=wrapped
    )
    return end, int(n), seen


def varying(rows: List[bytes]) -> List[int]:
    """The offsets whose byte takes more than one value over ``rows``."""
    return [k for k in range(len(rows[0])) if len({r[k] for r in rows}) > 1]


def check(path: Path, calls: int, show_bytes: bool) -> dict:
    """One tune's record: the plain end, and per relevant part its repeats and masked end."""
    psid = path.read_bytes()
    end, n, seen = _orbit(psid, calls, None)
    rec = {"path": str(path), "end": end, "calls": n, "parts": {}}
    if end == "open":
        rec["masked_end"], rec["masked_calls"], _ = _orbit(psid, calls, -1)
    for part, rows in sorted(seen.items()):
        first: Dict[bytes, int] = {}
        repeat = next(
            (k for k, r in enumerate(rows) if first.setdefault(r, k) != k), None
        )
        info = {"len": len(rows[0]), "distinct": len(set(rows)), "first_repeat": repeat}
        if show_bytes:
            info["varying"] = varying(rows)
        if end == "open":
            info["masked_end"], info["masked_calls"], _ = _orbit(psid, calls, part)
        rec["parts"][part] = info
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: the tunes listed in ``--list`` or given."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--list", type=Path, help="a file of PSID paths")
    ap.add_argument("--calls", type=int, default=3000)
    ap.add_argument(
        "--bytes", action="store_true", help="list each part's varying offsets"
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    files = list(args.files)
    if args.list:
        files += [Path(p) for p in args.list.read_text().split()]
    tally: collections.Counter = collections.Counter()
    with open(args.out or "/dev/null", "w", encoding="utf-8") as out:
        for path in tqdm(files, unit="tune"):
            try:
                rec = check(path, args.calls, args.bytes)
            except (ValueError, RuntimeError) as exc:
                rec = {"path": str(path), "end": f"error {exc}"}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            closes = [
                p
                for p, i in rec.get("parts", {}).items()
                if i.get("masked_end") == "closed"
            ]
            tally[(rec["end"], rec.get("masked_end"), tuple(closes))] += 1
            tqdm.write(
                f"{rec['end']:8} all-masked={rec.get('masked_end')}@{rec.get('masked_calls')}"
                f" masked-closes={closes} {path.name}"
            )
    for key, n in tally.most_common():
        print(n, key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
