"""Time the native call-stack profile against the Python decode-hook profile (``profref``)
on ``bench_machine``'s ``play`` workload, and check that they agree.

    python tools/bench_profile.py --seconds 10
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

# pylint: disable=wrong-import-position
from vagrant_moses import memmap as mm
from vagrant_moses.machine import Machine, boot_cycle

import profref
from asm import place
from bench_machine import HANDLER, IRQ, ORG, SOURCE, TABLE


def machine():
    """The ``play`` workload parked at its first boundary."""
    m = Machine(backend="native")
    place(m.ram, SOURCE, ORG)
    place(m.ram, HANDLER, IRQ)
    m.ram[TABLE : TABLE + 256] = bytes(range(256))
    m.reset(ORG, boot_cycle(False))
    m.run(m.cycle + 1, boundary=True)
    return m


def timed(name, cycles, run):
    """``run(progress)``'s result and wall seconds, its progress shown."""
    with tqdm(total=cycles, desc=name, unit="cyc", unit_scale=True) as bar:
        began = time.perf_counter()
        out = run(bar.update)
        return out, time.perf_counter() - began


def slices(m, end, progress, step=100_000):
    """Run ``m`` to the first boundary at or after ``end`` in steps."""
    while m.cycle < end:
        before = m.cycle
        m.run(min(end, before + step), boundary=True)
        progress(m.cycle - before)


def main():
    """Print the speeds of a plain run, the native profile and the decode-hook profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    plain, native, hooked = machine(), machine(), machine()
    cycles = int(args.seconds * mm.PAL.clock_hz)
    end = plain.cycle + cycles
    _, t_plain = timed("plain", cycles, lambda p: slices(plain, end, p))
    native.profile_arm()
    _, t_native = timed("native", cycles, lambda p: slices(native, end, p))
    got = native.profile()
    want, t_hook = timed("hook", cycles, lambda p: profref.run(hooked, end, p))
    same = got.cycles == want.cycles and all(
        np.array_equal(got.routines[f], want.routines[f])
        for f in ("entry", "kind", "calls", "self_cycles", "total_cycles")
    )
    same = same and np.array_equal(got.raster, want.raster)
    same = same and np.array_equal(got.routine_raster, want.routine_raster)
    same = same and np.array_equal(got.edges, want.edges)
    print("| run | Mcycles/s | x plain |")
    print("|---|---:|---:|")
    for name, took in (
        ("plain", t_plain),
        ("native profile", t_native),
        ("hook", t_hook),
    ):
        print(f"| {name} | {cycles / took / 1e6:.2f} | {took / t_plain:.2f} |")
    print(f"routines {len(got.routines)}, profiles agree: {same}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
