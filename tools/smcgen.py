"""Regenerate the C64's SMC witness corpus and expectation table.

``python tools/smcgen.py [--fuzz N] [--seed S] [--out-dir tests/data]`` writes
``smc_c64_corpus.json`` and ``smc_c64_expect.json`` (:mod:`vagrant_moses.lift.scenarios`);
deterministic, progress-reported, and refused without the native machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vagrant_moses.lift import oracle, scenarios

DATA = Path(__file__).resolve().parent.parent / "tests" / "data"
CORPUS, EXPECT = "smc_c64_corpus.json", "smc_c64_expect.json"


def main(argv=None):
    """Write the corpus and the table; print their summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fuzz", type=int, default=400)
    ap.add_argument("--out-dir", default=str(DATA))
    args = ap.parse_args(argv)
    if not oracle.core():
        sys.exit("the native machine is required to label the C64 witnesses")
    corpus, expect = scenarios.build(args.seed, args.fuzz)
    out = Path(args.out_dir)
    (out / CORPUS).write_text(json.dumps(corpus, indent=1) + "\n", encoding="utf-8")
    (out / EXPECT).write_text(json.dumps(expect, indent=1) + "\n", encoding="utf-8")
    exact = sum(1 for v in expect.values() if v["lift"] in scenarios.EXACT)
    summary = {
        "programs": len(corpus),
        "feasible": len(expect),
        "witnessed": sum(1 for v in expect.values() if v["witnessed"]),
        "lift_exact": exact,
        "lift_gaps": len(expect) - exact,
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
