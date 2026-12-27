"""The opcode coverage recorder against the first of each pair the instruction history lists."""

import numpy as np
import pytest

from vagrant_moses.machine import Machine, NATIVE

from asm import place
from test_profile import _interrupts

pytestmark = pytest.mark.skipif(not NATIVE, reason="native recorder required")

ORG = 0x1000

#: A loop that turns its `NOP` into each opcode of a table, then jams.
REWRITES = """
  LDX #$02
loop: LDA table,X
  STA site
site: NOP
  DEX
  BPL loop
  JMP jam
"""
TABLE, JAM = (0xC8, 0xEA, 0x18), 0x02


def _rewrites():
    m = Machine(backend="native")
    _place(m)
    m.reset(ORG, cycle=0)
    return m


def _place(m):
    source = REWRITES.replace("table", "$1100").replace("jam", "$1200")
    place(m.ram, source, ORG)
    m.ram[0x1100:0x1103] = bytes(TABLE)
    m.ram[0x1200] = JAM


def _first(rows):
    """``[(cycle, pc, opcode)]`` of the first of each pair among the history's `rows`."""
    _, at = np.unique(
        rows["pc"].astype(int) << 8 | rows["bytes"][:, 0], return_index=True
    )
    rows = rows[np.sort(at)]
    return list(
        zip(*(c.tolist() for c in (rows["cycle"], rows["pc"], rows["bytes"].T[0])))
    )


def _pair(m):
    """`m` with coverage armed and a clone of it with the history armed."""
    ref = m.clone()
    m.coverage_arm()
    ref.history_arm(1 << 18)
    return m, ref


def test_python_machine_has_no_recorder():
    m = Machine(backend="python")
    with pytest.raises(NotImplementedError):
        m.coverage_arm()
    m.coverage_disarm()
    assert not m.coverage_armed and not m.coverage_array().size


@pytest.mark.parametrize("make", [_rewrites, lambda: _interrupts()[0]])
def test_every_end_cuts_as_the_history_does(make):
    m, ref = _pair(make())
    begin, span = m.cycle, 4000
    for machine in (m, ref):
        machine.run(begin + span)
    got, want = m.coverage_array(), ref.history_array()
    assert m.jammed == ref.jammed and m.digest() == ref.digest()
    assert got.tolist() == _first(want)
    for end in range(begin - 1, begin + span + 1):
        kept = got[got["cycle"] < end]
        assert kept.tolist() == _first(want[want["cycle"] < end])


@pytest.mark.parametrize("make", [_rewrites, lambda: _interrupts()[0]])
def test_runs_stopped_at_every_cycle(make):
    m, ref = _pair(make())
    for _ in range(3000):
        for machine in (m, ref):
            machine.run(machine.cycle + 1)
        rows = ref.history_array(take=False)
        assert m.coverage_array(take=False).tolist() == _first(rows)


def test_interrupts_and_stalls_with_other_recorders():
    m, labels = _interrupts()
    m, ref = _pair(m)
    end = m.cycle + 60000
    m.history_arm(1 << 18)
    m.profile_segments()
    for machine in (m, ref):
        machine.run(end)
    rows = m.coverage_array()
    assert rows.tolist() == _first(ref.history_array()) == _first(m.history_array())
    assert {labels["irq"], labels["nmi"], labels["leaf"]} <= set(rows["pc"].tolist())
    assert labels["brk"] not in rows["pc"]


def test_rewritten_code_and_a_jam():
    m = _rewrites()
    m.coverage_arm()
    m.run(1000)
    assert m.jammed
    rows = m.coverage_array()
    site = int(rows["pc"][3])
    assert set(rows["opcode"][rows["pc"] == site].tolist()) == set(TABLE)
    assert rows[-1].tolist()[1:] == (0x1200, JAM)


def test_breakpoint_and_moved_pc():
    m, ref = _pair(_rewrites())
    stop = 0x1005
    for machine in (m, ref):
        machine.breakpoint(stop)
        machine.run(100)
        assert machine.last_stop.pc == stop
    assert stop not in m.coverage_array(take=False)["pc"]
    for machine in (m, ref):
        machine.mpu.pc = 0x1200
        machine.run(200)
    rows = m.coverage_array()
    assert rows.tolist() == _first(ref.history_array())
    assert stop not in rows["pc"] and rows["pc"][-1] == 0x1200


def test_take_rearm_reset_clone_and_disarm():
    m = _rewrites()
    assert not m.coverage_armed and not m.coverage_array().size
    m.coverage_arm()
    m.run(1000)
    kept = m.coverage_array(take=False)
    assert not kept.flags.writeable and np.array_equal(m.coverage_array(), kept)
    assert m.coverage_armed and not m.coverage_array().size
    assert not m.clone().coverage_armed
    _place(m)
    m.reset(ORG, cycle=5000)
    m.run(6000)
    again = m.coverage_array(take=False)
    assert again[["pc", "opcode"]].tolist() == kept[["pc", "opcode"]].tolist()
    assert (again["cycle"] == kept["cycle"] + 5000).all()
    m.coverage_arm()
    assert not m.coverage_array().size
    m.coverage_disarm()
    m.reset(ORG, cycle=7000)
    m.run(8000)
    assert not m.coverage_armed and not m.coverage_array().size
