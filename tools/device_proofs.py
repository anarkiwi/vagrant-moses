#!/usr/bin/env python3
"""A proof's device accesses against the cycle-exact machine's, on real tunes.

``device_proofs.py --survey SURVEY.jsonl --players players.tsv [--per N]`` or ``TUNE.sid ...``;
the method is in docs/devices.md (Proofs against the machine).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

#: Players whose tunes a survey found reading I/O, by players.tsv name.
PLAYERS = ("MoN/FutureComposer", "Master_Composer", "Soundmonitor", "CyberTracker")
Access = Tuple[int, int, int, bool]


class Logged:
    """A jennings Python device over a capsule instance, logging each access it is asked."""

    def __init__(self, inst, parts, log: List[Access]):
        self.inst, self.parts, self.log = inst, parts, log
        self.writes_memory = inst.device.writes_memory

    # pylint: disable=missing-function-docstring
    def read(self, addr, t, flags):
        v = self.inst.read(addr, t, flags)
        self.log.append((t, addr, v, False))
        return v

    def write(self, addr, v, t, flags):
        self.log.append((t, addr, v, True))
        self.inst.write(addr, v, t, flags)

    def ready(self, t):
        return self.inst.ready(t)

    def busy(self, t):
        return self.inst.busy(t)

    def steal_bound(self, n):
        return self.inst.device.steal_bound(n)

    def enter(self, t):
        self.inst.enter(t)

    def leave(self, t, mem):
        self.inst.leave(t, mem)

    def canon(self, part, t):
        return self.inst.canon(part, t)

    def save(self):
        return self.inst.save()

    def load(self, state):
        self.inst.load(state)

    def clone(self):
        return type(self)(self.inst.clone(), self.parts, self.log)


class LoggedScheduled(Logged):
    """:class:`Logged` over a capsule whose ``next_entry`` schedules the calls."""

    # pylint: disable=missing-function-docstring
    def next_entry(self, t):
        return self.inst.next_entry(t)

    def entry_regs(self, t):
        return bytes(self.inst.entry_regs(t))


def _irqhost(chip):
    """pysidtracker's ``irqhost`` with SID devices from ``chip(model)``."""
    from pysidtracker import irqhost  # pylint: disable=import-outside-toplevel

    irqhost._chip = chip  # pylint: disable=protected-access
    return irqhost


def _driver_span(image) -> range:
    # pylint: disable=import-outside-toplevel
    from jennings.assembler import Assembler
    from jennings.devices.mpu6502 import MPU
    from pysidtracker import irqhost
    from pysidtracker.cadence import _driver_base

    base = _driver_base(image)
    code, _ = Assembler(MPU()).assemble_program(
        irqhost._DRIVER, base  # pylint: disable=protected-access
    )
    return range(base, base + len(code))


def reference(image, song: int, calls: int, budget: int):
    """The Python machine's run: play's entry and return cycles, the driver's return address,
    play's state at its first entry, and the I/O log ``(cycle, addr, value, write, pc)``.
    """
    from vagrant_moses.sid import PyNativeSid  # pylint: disable=import-outside-toplevel

    play, driver = image.header.play_address, _driver_span(image)
    run = {
        "entries": [],
        "entry_regs": [],
        "returns": [],
        "ret_pc": None,
        "inside": False,
    }
    log: List[Tuple[int, int, int, bool, int]] = []

    def trap(machine):
        machine.watch = frozenset(driver) | {play}
        pc = machine.mpu.pc
        if pc == play:
            if not run["entries"]:
                mpu = machine.mpu
                run["ram"] = bytes(machine.ram)
                run["regs"] = (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p)
            run["entries"].append(machine.t)
            mpu = machine.mpu
            run["entry_regs"].append((mpu.a, mpu.x, mpu.y, mpu.p))
            run["inside"] = True
        elif run["inside"] and pc in driver:
            run["inside"] = False
            run["returns"].append(machine.t)
            run["ret_pc"] = run["ret_pc"] or pc
            machine.stop = len(run["returns"]) > calls
        return False

    host = _irqhost(PyNativeSid).InterruptHost(image, song, trap=trap, backend="python")
    m = host.machine
    m.on_io = lambda a, v, w: log.append((m.sched.now >> 1, a, v, w, m.op_pc))
    while len(run["returns"]) <= calls and m.t < budget and not m.jammed:
        m.stop = False
        m.run(min(budget, m.t + 200_000))
    return run, log, driver


def driven(image, song: int, run):
    """The capsule of the native machine's I/O chips at play's first entry, its CPU running
    the driver between calls (``next_entry``)."""
    from vagrant_moses.machine import (
        NativeSid,
    )  # pylint: disable=import-outside-toplevel

    host = _irqhost(NativeSid).InterruptHost(image, song)
    host.machine.run(run["entries"][0])
    play = image.header.play_address
    return host.machine.device(driver=(run["ret_pc"], play, run["regs"]))


def play_accesses(log, run, driver: range, calls: int) -> List[Access]:
    """The I/O accesses play makes in its first ``calls`` calls, in order."""
    spans = list(zip(run["entries"], run["returns"]))[:calls]
    return [
        (c, a, v, w)
        for c, a, v, w, pc in log
        if pc not in driver and any(lo <= c < hi for lo, hi in spans)
    ]


def _proofs(dev, capsule, run, play, got):
    """``orbit`` of the calls with the device behind :class:`Logged`, then directly; the
    calls are those the reference ran, at the entries the device schedules."""
    # pylint: disable=import-outside-toplevel
    from jennings.devices.mpu6502 import MPU
    from jennings.machine import Machine as JMachine
    from jennings.machine import Part
    from jennings.memory import NativeMemory

    parts = [
        Part(
            p.ranges,
            p.canon_len,
            inputs=p.inputs,
            steals=p.steals,
            controls=p.controls,
            banks=p.banks,
            schedules=p.schedules,
        )
        for p in dev.parts
    ]
    entries = run["entries"]
    period = tuple(b - a for a, b in zip(entries, entries[1:]))
    a, x, y, sp, p = run["regs"]
    out = []
    logged = LoggedScheduled if dev.schedules else Logged
    for device in (logged(dev.instance(), parts, got), capsule):
        mpu = MPU(memory=NativeMemory(bytes(run["ram"])))
        mpu.x, mpu.y, mpu.sp, mpu.p = x, y, sp, p
        machine = JMachine([device], period, entry=entries[0])
        end, states, acc, edges = mpu.orbit(
            play,
            a,
            2_000_000,
            len(period),
            volatile=machine.volatile(),
            machine=machine,
        )
        out.append((end, states, bytes(acc), bytes(edges)))
    return out


_RUNS: dict = {}


def _psid_run(psid: bytes):
    """``(image, run)`` of the PSID's first song to its second entry, the last one kept."""
    from pysidtracker.image import SidImage  # pylint: disable=import-outside-toplevel

    key = hashlib.sha256(psid).digest()
    if key not in _RUNS:
        image = SidImage.from_bytes(psid)
        run, _, _ = reference(image, 0, 1, 2_000_000)
        if len(run["entries"]) < 2:
            raise ValueError("play was entered fewer than twice")
        _RUNS.clear()
        _RUNS[key] = (image, run)
    return _RUNS[key]


def psid_states(psid: bytes):
    """``(play, [mpu])``: a ``NativeMPU`` holding the PSID's first song's RAM and registers
    at play's first entry under sidplayfp's driver, the state :func:`psid_machine`'s devices
    belong to (the stack pointer keeps play's frame below the driver's)."""
    # pylint: disable=import-outside-toplevel
    from jennings.devices.mpu6502 import MPU
    from jennings.memory import NativeMemory

    image, run = _psid_run(psid)
    mpu = MPU(memory=NativeMemory(bytes(run["ram"])))
    mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p = run["regs"]
    return image.header.play_address, [mpu]


def psid_machine(psid: bytes, play: int):
    """A ``jennings.machine.Machine`` of the PSID's first song after init, as sidplayfp's
    driver runs it: the devices at play's first entry, whose CPU runs the driver between
    calls and schedules each next entry (``next_entry``)."""
    from jennings.machine import (
        Machine as JMachine,
    )  # pylint: disable=import-outside-toplevel

    image, run = _psid_run(psid)
    if image.header.play_address != play:
        raise ValueError("play is not the header's play address")
    entries = run["entries"]
    return JMachine([driven(image, 0, run)], [entries[1] - entries[0]], entries[0])


def psid_play_p(psid: bytes, song: int) -> int:
    """The P sidplayfp's driver enters play with on song ``song`` (0-based), as the 6510's
    status reads (B and the unused bit set): the driven device's ``entry_regs`` at the second
    entry it schedules."""
    # pylint: disable=import-outside-toplevel
    from pysidtracker.image import SidImage
    from vagrant_moses.devices import Device

    image = SidImage.from_bytes(psid)
    run, _, _ = reference(image, song, 1, 2_000_000)
    if len(run["returns"]) < 1:
        raise ValueError("play did not return from its first call")
    inst = Device(driven(image, song, run)).instance()
    inst.enter(run["entries"][0])
    inst.leave(run["returns"][0], bytearray(run["ram"]))
    entry = inst.next_entry(run["returns"][0])
    inst.enter(entry)
    return inst.entry_regs(entry)[3]


def check(path: Path, calls: int, budget: int) -> dict:
    """One tune's comparison record."""
    # pylint: disable=import-outside-toplevel
    from pysidtracker.image import SidImage
    from vagrant_moses.devices import Device

    image = SidImage.from_bytes(path.read_bytes())
    song = image.header.start_song - 1
    run, log, driver = reference(image, song, calls, budget)
    play = image.header.play_address
    rec = {"path": str(path), "song": song, "play": play, "calls": len(run["returns"])}
    if len(run["returns"]) < 2:
        return {**rec, "verdict": "too few calls"}
    want = play_accesses(log, run, driver, len(run["entries"]) - 1)
    capsule = driven(image, song, run)
    got: List[Access] = []
    results = _proofs(Device(capsule), capsule, run, play, got)
    n = min(len(got), len(want))
    diff = next((k for k in range(n) if got[k] != want[k]), None)
    rec.update(
        machine_io=len(want),
        reads=sorted({f"{a:04X}" for _, a, _, w in want if not w}),
        proof_io=len(got),
        end=results[0][0],
        states=results[0][1],
        same_proofs=results[0] == results[1],
    )
    if diff is not None:
        rec["first_diff"] = {"index": diff, "proof": got[diff], "machine": want[diff]}
    complete = len(got) == len(want) or results[0][0] in ("closed", "volatile")
    rec["verdict"] = (
        "equal" if diff is None and rec["same_proofs"] and complete else "DIFFER"
    )
    return rec


def survey_tunes(survey: Path, players: Path, per: int, seed: int) -> List[Path]:
    """Up to ``per`` survey tunes of each of :data:`PLAYERS` and of the other oscillator 3
    and envelope 3 readers, seeded."""
    who = dict(line.rstrip("\n").split("\t", 1) for line in players.open())
    groups: Dict[str, List[str]] = {}
    for line in survey.open():
        row = json.loads(line)
        if row.get("stage") != "done":
            continue
        regs = {a & 0x1F for _, a in row.get("loads", []) if 0xD400 <= a < 0xD800}
        if who.get(row["path"]) in PLAYERS:
            groups.setdefault(who[row["path"]], []).append(row["path"])
        elif regs & {0x1B, 0x1C}:
            groups.setdefault("osc3/env3", []).append(row["path"])
    rng = random.Random(seed)
    out = []
    for name in sorted(groups):
        pool = sorted(set(groups[name]))
        out += [Path(p) for p in rng.sample(pool, min(per, len(pool)))]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tunes", nargs="*", type=Path)
    ap.add_argument("--survey", type=Path)
    ap.add_argument("--players", type=Path)
    ap.add_argument("--per", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calls", type=int, default=12)
    ap.add_argument(
        "--budget", type=int, default=60_000_000, help="cycles to boot and play"
    )
    ap.add_argument("--out", type=Path, help="JSON lines of the records")
    args = ap.parse_args(argv)
    tunes = list(args.tunes)
    if args.survey:
        tunes += survey_tunes(args.survey, args.players, args.per, args.seed)
    bad = 0
    out = args.out.open("w") if args.out else None
    for path in tqdm(tunes, unit="tune"):
        try:
            rec = check(path, args.calls, args.budget)
        except Exception as exc:  # pylint: disable=broad-except
            rec = {"path": str(path), "verdict": f"error {type(exc).__name__}: {exc}"}
        bad += rec["verdict"] not in ("equal", "too few calls")
        tqdm.write(f"{rec['verdict']:8s} {rec.get('machine_io', '-')} {path.name}")
        if out:
            out.write(json.dumps(rec) + "\n")
            out.flush()
    print(f"{len(tunes)} tunes, {bad} not equal")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
