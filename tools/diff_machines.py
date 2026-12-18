"""Run random programs on the Python and native machines and report any divergence, on
each machine a clone taken halfway that does not end as the original, canonical states
(``digest``) that differ between the machines, and random driver programs run alone and as
forks (``run_forks``) that differ between the machines.

python tools/diff_machines.py --programs 500 --cycles 2000000 --jobs 24 [--sid logged]
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import machine_diff  # pylint: disable=wrong-import-position


def _one(args):
    seed, cycles, logged, drive = args
    why = machine_diff.compare(seed, cycles, logged)
    for backend in ("python", "native"):
        clone = machine_diff.clone_divergence(seed, cycles, backend, logged)
        why = why or (clone and f"{backend} clone: {clone}")
    digest = machine_diff.digest_divergence(seed, cycles, logged)
    why = why or (digest and f"canonical state: {digest}")
    if drive:
        drove = machine_diff.program_divergence(seed, cycles)
        why = why or (drove and f"driver program: {drove}")
    return f"{seed}{' (logged)' if logged else ''}", why


def main():
    """Compare ``--programs`` seeds from ``--first``; exit 1 on any divergence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--programs", type=int, default=500)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--cycles", type=int, default=2_000_000)
    parser.add_argument(
        "--sid",
        choices=("device", "logged", "both"),
        default="both",
        help="SID as a Python device, as a NativeSid, or each",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    kinds = {"device": (False,), "logged": (True,), "both": (False, True)}[args.sid]
    seeds = [
        (s, args.cycles, logged, logged == kinds[0])
        for s in range(args.first, args.first + args.programs)
        for logged in kinds
    ]
    bad = []
    with Pool(args.jobs) as pool:
        for seed, why in tqdm(pool.imap_unordered(_one, seeds), total=len(seeds)):
            if why:
                bad.append(seed)
                tqdm.write(f"seed {seed}: {why}")
    print(f"{len(seeds) - len(bad)}/{len(seeds)} programs agree")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
