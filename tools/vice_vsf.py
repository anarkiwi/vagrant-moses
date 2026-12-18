"""Resume VICE snapshots of the generated raster/timer programs on the model and compare.

python tools/vice_vsf.py --programs 24 [--image vagrant-moses-vice:3.10] [--write-fixture]
x64sc dumps a snapshot at ``snap`` and RAM at ``done``; the model resumes the snapshot to
``done``. VICE output is cached in ``.vsf-cache``; ``--write-fixture`` fills ``tests/data``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import vsfgen  # pylint: disable=wrong-import-position
from vagrant_moses import memmap as mm  # pylint: disable=wrong-import-position
from vagrant_moses.roms import rom_less  # pylint: disable=wrong-import-position

IMAGE = "anarkiwi/headlessvice:latest"
CACHE = ROOT / ".vsf-cache"
FIXTURE = ROOT / "tests" / "data" / "vsf_vice.json"
SNAPSHOTS = ROOT / "tests" / "data" / "vsf"
LIMIT_CYCLES = 20_000_000

_SNAP = 'dump "/w/s.vsf"\nx\n'
_DUMP = 'bank ram\nbsave "/w/ram.bin" 0 0000 ffff\nbank io\nbsave "/w/col.bin" 0 d800 dbff\nquit\n'


def _monitor(program: vsfgen.Program) -> str:
    return (
        f'l "/w/t.prg" 0\nr pc = {vsfgen.CODE:04x}\n'
        f'break exec {program.snap:04x}\ncommand 1 "playback \\"/w/snap.txt\\""\n'
        f'break exec {program.done:04x}\ncommand 2 "playback \\"/w/dump.txt\\""\nx\n'
    )


def vice(
    program: vsfgen.Program,
    emulator: str = "x64sc",
    image: str = IMAGE,
    timeout: int = 120,
):
    """``(snapshot, Observation)`` of ``program`` on VICE (cached by its key)."""
    cached = CACHE / emulator / f"{program.key}.npz"
    if cached.exists():
        with np.load(cached) as dump:
            obs = vsfgen.Observation(dump["ram"], dump["colour"])
            return dump["vsf"].tobytes(), obs
    work = CACHE / "work" / program.key
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    (work / "t.prg").write_bytes(program.prg)
    (work / "mon.txt").write_text(_monitor(program))
    (work / "snap.txt").write_text(_SNAP)
    (work / "dump.txt").write_text(_DUMP)
    roms = rom_less()
    for name, base in (
        ("kernal", mm.KERNAL_BASE),
        ("basic", mm.BASIC_BASE),
        ("chargen", mm.CHARGEN_BASE),
    ):
        (work / f"{name}.bin").write_bytes(roms[base])
    name = f"vice-vsf-{program.key}"
    args = ["docker", "run", "--rm", "--name", name, "-v", f"{work}:/w"]
    args += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/w", image]
    args += [emulator, "-default", "-silent", "-sounddev", "dummy"]
    args += ["-ntsc" if program.ntsc else "-pal", "-initbreak", "reset"]
    args += ["-kernal", "/w/kernal.bin", "-basic", "/w/basic.bin"]
    args += ["-chargen", "/w/chargen.bin"]
    if program.reu_kb:
        args += ["-reu", "-reusize", str(program.reu_kb)]
    args += ["-limitcycles", str(LIMIT_CYCLES), "-moncommands", "/w/mon.txt"]
    try:
        subprocess.run(args, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
        raise RuntimeError(f"{program.name}: VICE timed out") from exc
    for part in ("s.vsf", "ram.bin"):
        if not (work / part).exists():
            raise RuntimeError(f"{program.name}: VICE left no {part}")
    snapshot = (work / "s.vsf").read_bytes()
    obs = vsfgen.Observation.of(
        (work / "ram.bin").read_bytes(), (work / "col.bin").read_bytes()
    )
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cached,
        ram=obs.ram,
        colour=obs.colour,
        vsf=np.frombuffer(snapshot, np.uint8),
    )
    shutil.rmtree(work)
    return snapshot, obs


def describe(program: vsfgen.Program, model, ref) -> str:
    """Where two observations of ``program`` first differ."""
    out = []
    for part, base in (("ram", 0), ("colour", 0xD800)):
        got, want = getattr(model, part), getattr(ref, part)
        diff = np.flatnonzero(got != want)
        if diff.size:
            at = diff[0]
            out.append(
                f"{part}: {diff.size} bytes differ from ${base + at:04X}: model "
                f"{got[at:at + 8].tolist()} vice {want[at:at + 8].tolist()}"
            )
    head = f"{program.name} ({program.trigger}, ntsc={program.ntsc}): "
    return head + "; ".join(out)


def main():
    """Run VICE and the model over the corpus; exit 1 on any difference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--programs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=6526)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--emulator", default="x64sc")
    parser.add_argument("--image", default=IMAGE, help="a VICE image (tools/vice)")
    parser.add_argument("--write-fixture", action="store_true")
    args = parser.parse_args()
    programs = vsfgen.corpus(args.programs, args.seed)
    with ThreadPoolExecutor(args.jobs) as pool:
        refs = list(
            tqdm(
                pool.map(lambda p: vice(p, args.emulator, args.image), programs),
                total=len(programs),
                desc=args.emulator,
            )
        )
    bad = 0
    for program, (snapshot, ref) in tqdm(list(zip(programs, refs)), desc="model"):
        model = vsfgen.run(snapshot, program.done, args.backend)
        if model.digest() != ref.digest():
            bad += 1
            tqdm.write(describe(program, model, ref))
    print(f"{len(programs) - bad}/{len(programs)} programs agree with {args.emulator}")
    if args.write_fixture:
        SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        entries = {}
        for program, (snapshot, ref) in zip(programs, refs):
            path = SNAPSHOTS / f"{program.name}.vsf.gz"
            path.write_bytes(gzip.compress(snapshot, mtime=0))
            entries[program.name] = {"key": program.key, **ref.digest()}
        corpus = {"count": args.programs, "seed": args.seed}
        doc = {"emulator": args.emulator, "corpus": corpus, "programs": entries}
        FIXTURE.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
