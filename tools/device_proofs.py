#!/usr/bin/env python3
"""A proof's device accesses against the cycle-exact machine's, on real tunes.

``device_proofs.py --survey SURVEY.jsonl --players players.tsv [--per N]`` or ``TUNE.sid ...``;
the method is in docs/devices.md (Proofs against the machine).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import os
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

    def leave(self, t):
        self.inst.leave(t)

    def canon(self, part, t):
        return self.inst.canon(part, t)

    def save(self):
        return self.inst.save()

    def load(self, state):
        self.inst.load(state)

    def clone(self):
        return Logged(self.inst.clone(), self.parts, self.log)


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
    run = {"entries": [], "returns": [], "ret_pc": None, "inside": False}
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


def _act(log_rows):
    """Host accesses as ``(dt, addr, act)``, a write right after a read of the same address
    and value, then another write, folded into a read-modify-write."""
    out, k = [], 0
    while k < len(log_rows):
        dt, a, v, w = log_rows[k]
        nxt = log_rows[k + 1 : k + 3]
        if not w and len(nxt) == 2 and all(r[1] == a and r[3] for r in nxt):
            old, new = nxt[0][2], nxt[1][2]
            kind = {
                (old + 1) & 0xFF: "inc",
                (old - 1) & 0xFF: "dec",
                (old << 1) & 0xFF: "asl",
                old >> 1: "lsr",
            }.get(new)
            if old == v and kind:
                out.append((dt, a, kind))
                k += 3
                continue
        out.append((dt, a, v if w else None))
        k += 1
    return tuple(out)


_LENGTH = {"impl": 1, "abs": 3, "absx": 3, "absy": 3, "ind": 3}


def host_kinds(ram: bytes, pc: int, cycles: int) -> str:
    """The bus cycles (``R``/``W``) of the straight-line code at ``pc``, at least ``cycles``."""
    # pylint: disable=import-outside-toplevel
    from jennings.machine import timing
    from jennings.opcodes import OPCODES

    out = ""
    while len(out) < cycles:
        op = ram[pc]
        tm = timing(op)
        out += "".join("W" if tm.writes >> i & 1 else "R" for i in range(tm.n))
        pc += _LENGTH.get(OPCODES[op][1], 2)
    return out


def host_ops(run, log, driver: range):
    """``(entry, leave)``: the driver's I/O accesses before each entry as ``(dt, addr, act)``,
    and its code after each return as ``(kinds, ops)``; the pattern most calls share."""
    entries, returns, ret_pc = run["entries"], run["returns"], run["ret_pc"]
    pats = collections.Counter()
    for k in range(1, min(len(entries), len(returns) + 1)):
        lo, hi, ret = returns[k - 1], entries[k], returns[k - 1]
        rows = [
            (c, a, v, w, pc) for c, a, v, w, pc in log if lo <= c < hi and pc in driver
        ]
        leave = _act([(c - ret, a, v, w) for c, a, v, w, pc in rows if pc >= ret_pc])
        entry = _act([(c - hi, a, v, w) for c, a, v, w, pc in rows if pc < ret_pc])
        pats[(entry, leave)] += 1
    (entry, leave), _ = pats.most_common(1)[0]
    end = max(
        (dt + (3 if isinstance(act, str) else 1) for dt, _, act in leave), default=0
    )
    return entry, (host_kinds(run["ram"], ret_pc, end)[:end], leave)


def play_accesses(log, run, driver: range, calls: int) -> List[Access]:
    """The I/O accesses play makes in its first ``calls`` calls, in order."""
    spans = list(zip(run["entries"], run["returns"]))[:calls]
    return [
        (c, a, v, w)
        for c, a, v, w, pc in log
        if pc not in driver and any(lo <= c < hi for lo, hi in spans)
    ]


def _proofs(dev, capsule, run, play, got):
    """``orbit`` of the calls with the device behind :class:`Logged`, then directly."""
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
        )
        for p in dev.parts
    ]
    entries = run["entries"]
    period = tuple(b - a for a, b in zip(entries, entries[1:]))
    a, x, y, sp, p = run["regs"]
    out = []
    for device in (Logged(dev.instance(), parts, got), capsule):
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


def _psid_run(psid: bytes, calls: int):
    """``(image, run, log, driver)`` of the PSID's first song, the last one kept."""
    from pysidtracker.image import SidImage  # pylint: disable=import-outside-toplevel

    key = (hashlib.sha256(psid).digest(), calls)
    if key not in _RUNS:
        image = SidImage.from_bytes(psid)
        run, log, driver = reference(image, 0, calls, 25_000 * (calls + 30))
        if len(run["entries"]) < 2:
            raise ValueError("play was entered fewer than twice")
        _RUNS.clear()
        _RUNS[key] = (image, run, log, driver)
    return _RUNS[key]


def _calls() -> int:
    return int(os.environ.get("DEVICE_PROOFS_CALLS", "64"))


def psid_states(psid: bytes):
    """``(play, [ram])``: the PSID's first song's RAM at play's first entry under sidplayfp's
    driver, the state :func:`psid_machine`'s devices belong to."""
    image, run, _, _ = _psid_run(psid, _calls())
    return image.header.play_address, [run["ram"]]


def psid_machine(psid: bytes, play: int):
    """A ``jennings.machine.Machine`` of the PSID's first song after init, as sidplayfp's
    driver runs it: the devices at play's first entry, the driver's accesses as ``entry`` and
    ``leave``, and the periods between the first ``DEVICE_PROOFS_CALLS`` entries in turn.
    """
    # pylint: disable=import-outside-toplevel
    from jennings.machine import Machine as JMachine
    from vagrant_moses.machine import NativeSid

    image, run, log, driver = _psid_run(psid, _calls())
    if image.header.play_address != play:
        raise ValueError("play is not the header's play address")
    entry, leave = host_ops(run, log, driver)
    host = _irqhost(NativeSid).InterruptHost(image, 0)
    host.machine.run(run["entries"][0] + min((dt for dt, _, _ in entry), default=0))
    capsule = host.machine.device(offset=0, entry=list(entry), leave=leave)
    entries = run["entries"]
    return JMachine(
        [capsule], [b - a for a, b in zip(entries, entries[1:])], entries[0]
    )


def check(path: Path, calls: int, budget: int) -> dict:
    """One tune's comparison record."""
    # pylint: disable=import-outside-toplevel
    from pysidtracker.image import SidImage
    from vagrant_moses.devices import Device
    from vagrant_moses.machine import NativeSid

    image = SidImage.from_bytes(path.read_bytes())
    song = image.header.start_song - 1
    run, log, driver = reference(image, song, calls, budget)
    play = image.header.play_address
    rec = {"path": str(path), "song": song, "play": play, "calls": len(run["returns"])}
    if len(run["returns"]) < 2:
        return {**rec, "verdict": "too few calls"}
    entry, leave = host_ops(run, log, driver)
    want = play_accesses(log, run, driver, len(run["entries"]) - 1)
    native = _irqhost(NativeSid).InterruptHost(image, song)
    native.machine.run(run["entries"][0] + min((dt for dt, _, _ in entry), default=0))
    capsule = native.machine.device(offset=0, entry=list(entry), leave=leave)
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
