"""The C64's SMC scenarios: its machine description, witnesses, oracle and expectation table."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("deity_informant")

# pylint: disable=wrong-import-position
from deity_informant import NATIVE  # noqa: E402
from deity_informant.smc import feasible, space  # noqa: E402
from deity_informant.smc.expect import (  # noqa: E402
    GAP_REASONS,
    LIFT_REASONS,
    feasible_sids,
    gap_reason,
    lift_reason,
)

from vagrant_moses.lift import oracle, scenarios  # noqa: E402
from vagrant_moses.lift.machine import C64, view  # noqa: E402
from vagrant_moses.lift.witnesses import witnesses  # noqa: E402

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import smcgen  # noqa: E402 pylint: disable=wrong-import-order

DATA = Path(smcgen.DATA)
CORPUS = json.loads((DATA / smcgen.CORPUS).read_text(encoding="utf-8"))
EXPECT = json.loads((DATA / smcgen.EXPECT).read_text(encoding="utf-8"))
BYSID = {c.sid: c for c in space.cells(C64)}
EXACT = scenarios.EXACT
MACHINE_CORPUS = {r["name"]: r["cells"] for r in CORPUS if r["oracle"] == "c64"}

native = pytest.mark.skipif(
    not NATIVE, reason="needs deity-informant's native extension"
)
has_machine = pytest.mark.skipif(not oracle.core(), reason="needs the native machine")


def _covered():
    out = {}
    for rec in CORPUS:
        for sid in rec["cells"]:
            out.setdefault(sid, set()).add(rec["outcome"])
    return out


COVERED = _covered()
COVERED_EXACT = {sid for sid, outs in COVERED.items() if outs <= set(EXACT)}


def test_writers_roles_and_windows():
    writers = {w for w, _, _ in space.writer_channels(C64)}
    assert {"cpu", "cpu_port", "irq_push", "nmi_push", "brk_push", "reu_dma"} <= writers
    assert {"kernal_vector", "bank_reg", "reu_reg", "hw_vector"} <= set(C64.roles)
    assert C64.mappings == ("flat", "ram_under_rom", "ram_under_io", "rom_vs_ram")
    assert C64.pushers == {"irq_push", "nmi_push"} and C64.io == (0xD000, 0xDFFF)


def test_every_cell_decided_with_proof():
    for c in space.cells(C64):
        v = feasible.decide(C64, c)
        assert v.feasible or v.rule
    rules = {rule for _, rule in feasible.refuted_cells(C64, space.cells(C64))}
    want = {
        "disjoint-address",
        "unbankable-role",
        "interrupt-is-async",
        "device-reg-cpu-only",
    }
    assert want <= rules


def test_expectation_table_matches_space():
    assert set(EXPECT) == feasible_sids(C64)


def test_feasible_cells_witnessed_or_explained():
    bad = []
    for sid in feasible_sids(C64):
        rec, cell = EXPECT[sid], BYSID[sid]
        reason = lift_reason(C64, cell)
        if reason is not None:
            if rec["lift"] != reason:
                bad.append((sid, "lift", rec["lift"], reason))
        elif rec["witnessed"]:
            if rec["lift"] not in EXACT + LIFT_REASONS:
                bad.append((sid, "witnessed-not-exact", rec["lift"]))
        elif rec["lift"] != "placement-not-synthesized":
            bad.append((sid, "unwitnessed-flat", rec["lift"]))
        if not rec["witnessed"] and gap_reason(C64, cell, False) not in GAP_REASONS:
            bad.append((sid, "gap", rec["gap"]))
    assert not bad, bad[:10]


def test_witnessed_cells_have_a_corpus_program():
    for sid, rec in EXPECT.items():
        if rec["witnessed"]:
            assert sid in COVERED, sid


@has_machine
@native
def test_machine_programs_lift_or_classify_to_gap():
    progs = scenarios.machine_programs()
    assert progs
    for prog in progs:
        assert prog.oracle == "c64" and prog.sids
        outcome, _ = scenarios.classify(prog)
        reasons = {lift_reason(C64, BYSID[s]) for s in prog.sids} - {None}
        assert outcome in (LIFT_REASONS if reasons else EXACT), (prog.name, outcome)


@has_machine
def test_machine_oracle_sees_banking_and_interrupts():
    covered = set()
    for prog in scenarios.machine_programs():
        covered |= {
            (BYSID[s].mapping, BYSID[s].writer, BYSID[s].timing) for s in prog.sids
        }
    mappings = {m for m, _, _ in covered}
    assert {"ram_under_rom", "rom_vs_ram"} <= mappings
    assert any(w in ("irq_push", "nmi_push") for _, w, _ in covered)
    assert any(t == "async" for _, _, t in covered)


@has_machine
def test_machine_witnesses_reproduce():
    feas = feasible_sids(C64)
    for wit in witnesses():
        run = wit.run()
        assert run.returned, wit.name
        assert not run.unclassified, (wit.name, run.unclassified[:3])
        assert {c.sid for c in run.cells} <= feas, wit.name
        assert sorted(c.sid for c in run.cells) == MACHINE_CORPUS["c64." + wit.name]


@has_machine
@native
def test_tables_regenerate():
    """The corpus and table are what the generator writes."""
    corpus, expect = json.loads(json.dumps(scenarios.build(progress=False)))
    assert corpus == CORPUS and expect == EXPECT


def _gap_params():
    params = []
    for sid in sorted(feasible_sids(C64)):
        rec = EXPECT[sid]
        if rec["lift"] in EXACT:
            params.append(sid)
        else:
            mark = pytest.mark.xfail(strict=True, reason=rec["lift"])
            params.append(pytest.param(sid, marks=mark))
    return params


@pytest.mark.parametrize("sid", _gap_params())
def test_cell_lifts_exactly(sid):
    assert sid in COVERED_EXACT


def test_view_banking():
    assert view(0x37, 0xE010) == "rom" and view(0x35, 0xE010) == "ram"
    assert view(0x37, 0xD010) == "io" and view(0x33, 0xD010) == "rom"
    assert view(0x37, 0x1000) == "ram" and view(0x37, 0x0001) == "io"
    assert C64.page_view(0x37, 0xA000) == "rom" and C64.page_view(0x36, 0xA000) == "ram"


def test_machine_mem_overlay_and_core_lookup():
    ram = bytearray(0x10000)
    ram[0x2000] = 0x11
    mem = oracle._Mem(
        0x1000, [0xA9, 0x42, 0xEA], ram
    )  # pylint: disable=protected-access
    assert mem[0x1000] == 0xA9 and mem[0x1001] == 0x42 and mem[0x2000] == 0x11
    assert isinstance(oracle.core(), bool)


def test_back_to_back_interrupt_frames_stack():
    frames = oracle._frames  # pylint: disable=protected-access
    assert frames(["cia_irq", "cia_irq_entry", "nmi_entry"], 0xF0) == [
        ("irq", 0xF3),
        ("nmi", 0xF0),
    ]
    assert frames(["rti"], 0xF0) == []


def test_smcgen_refuses_without_machine(monkeypatch, tmp_path):
    """Regenerating without the machine oracle would silently drop its witnesses."""
    monkeypatch.setattr(smcgen.oracle, "core", lambda: False)
    with pytest.raises(SystemExit):
        smcgen.main(["--out-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


@has_machine
@native
def test_smcgen_writes_the_corpus_and_table(tmp_path, capsys):
    assert smcgen.main(["--fuzz", "20", "--out-dir", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    expect = json.loads((tmp_path / smcgen.EXPECT).read_text(encoding="utf-8"))
    corpus = json.loads((tmp_path / smcgen.CORPUS).read_text(encoding="utf-8"))
    assert summary["feasible"] == len(expect) == len(EXPECT)
    assert (
        summary["programs"] == len(corpus)
        and summary["lift_exact"] <= summary["witnessed"]
    )
