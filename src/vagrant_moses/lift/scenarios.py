"""The C64's SMC scenario corpus and expectation table (``docs/lift.md``, *Scenarios*).

deity-informant's CPU witnesses and the C64 witnesses of :mod:`.witnesses`, each classified
(a C64 witness through :func:`.host.lift_check`), map every feasible cell of
:data:`.machine.C64` to its lift outcome or gap; ``tools/smcgen.py`` writes them.
"""

from __future__ import annotations

from deity_informant.smc import generate as dgen
from deity_informant.smc import outcomes
from deity_informant.smc.expect import feasible_sids, gap_reason, lift_reason
from deity_informant.smc.space import cells
from tqdm import tqdm

from . import host
from .machine import C64
from .witnesses import witnesses

__all__ = [
    "EXACT",
    "MachineProgram",
    "machine_programs",
    "generate",
    "classify",
    "table",
    "build",
]

EXACT = ("exact_nodeopt", "exact_deopt")


class MachineProgram:
    """A C64 witness (:class:`.witnesses.MachineWitness`) and the machine oracle's label."""

    oracle = "c64"

    def __init__(self, wit):
        self.wit = wit
        self.name = "c64.%s" % wit.name
        run = wit.run()
        self.cells = run.cells if run.returned else set()
        self.returned = run.returned

    @property
    def sids(self):
        """The scenario ids of the cells the run exhibits."""
        return {c.sid for c in self.cells}

    def to_dict(self):
        """The corpus record of the program, without its outcome."""
        return {
            "name": self.name,
            "oracle": self.oracle,
            "source": self.wit.source,
            "cells": sorted(self.sids),
        }


def machine_programs(progress=False):
    """The C64 witnesses whose run returns, labelled by the machine oracle."""
    out = []
    for wit in tqdm(witnesses(), disable=not progress, desc="c64"):
        prog = MachineProgram(wit)
        if prog.returned:
            out.append(prog)
    return out


def generate(seed=0, fuzz_rounds=400, progress=False):
    """deity-informant's CPU witnesses and the C64 witnesses to a coverage fixpoint: the kept
    programs, the sids they cover and the C64's feasible sids."""
    feasible = feasible_sids(C64)
    pool = (
        dgen.synthesized(progress)
        + dgen.targeted(progress)
        + dgen.fuzz(seed, fuzz_rounds, progress=progress)
        + machine_programs(progress)
    )
    covered, kept = set(), []
    for prog in pool:
        if prog.sids - covered:
            covered |= prog.sids
            kept.append(prog)
    return kept, covered, feasible


def _machine_outcome(prog, max_cycles):
    reasons = {lift_reason(C64, outcomes.parse_cell(sid)) for sid in prog.sids} - {None}
    if reasons:
        return next(r for r in ("lift-no-dma", "lift-no-interrupts") if r in reasons), 0
    wit = prog.wit
    image, labels = wit.image()
    entry = labels[wit.entry]
    calls = [(entry, c[-1] if len(c) > 1 else 0) for c in wit.calls]
    res = host.lift_check(image, entry, calls, calls, max_cycles=max_cycles)
    deopts = sum(res.prog.deopts.values())
    if res.bad is not None:
        out = {"halted": "not_runnable", "interrupt": "lift-no-interrupts"}
        return out.get(res.bad[1], "inexact"), deopts
    return ("exact_deopt" if deopts else "exact_nodeopt"), deopts


def classify(prog, max_cycles=2_000_000):
    """``(outcome, deopts)`` of ``prog``: a C64 witness's lift checked against the machine, a
    CPU witness's as deity-informant classifies it."""
    if prog.oracle == MachineProgram.oracle:
        return _machine_outcome(prog, max_cycles)
    return outcomes.classify(prog, max_cycles)


def _merge(outs):
    """Any inexact witness wins, then any exact one; a gap only when no witness lifts."""
    return next(
        (o for o in ("inexact", "exact_deopt", "exact_nodeopt") if o in outs), min(outs)
    )


def table(kept, outs):
    """The C64's expectation table from the ``kept`` programs and their outcomes ``outs``:
    each feasible sid's witness, lift outcome and gap."""
    seen, oracle = {}, {}
    for prog, outcome in zip(kept, outs):
        for sid in prog.sids:
            seen.setdefault(sid, set()).add(outcome)
            oracle[sid] = prog.oracle
    by_sid = {c.sid: c for c in cells(C64)}
    expect = {}
    for sid in sorted(feasible_sids(C64)):
        cell = by_sid[sid]
        lift = lift_reason(C64, cell)
        entry = {"witnessed": sid in seen, "oracle": oracle.get(sid)}
        if lift is None:
            entry["lift"] = (
                _merge(seen[sid]) if sid in seen else "placement-not-synthesized"
            )
        else:
            entry["lift"] = lift
        entry["gap"] = gap_reason(C64, cell, sid in seen)
        expect[sid] = entry
    return expect


def build(seed=0, fuzz_rounds=400, progress=True):
    """``(corpus, expect)``: the kept programs with their outcomes, and :func:`table`."""
    kept, _, _ = generate(seed, fuzz_rounds, progress=progress)
    corpus, outs = [], []
    for prog in tqdm(kept, desc="classify", unit="prog", disable=not progress):
        outcome, deopts = classify(prog)
        corpus.append({**prog.to_dict(), "outcome": outcome, "deopts": deopts})
        outs.append(outcome)
    return corpus, table(kept, outs)
