"""The C64 instruction history, compared at every decode with a hook on a clone."""

import pytest

from vagrant_moses import kernal, memmap
from vagrant_moses.machine import Machine, NATIVE

from test_profile import _interrupts

pytestmark = pytest.mark.skipif(not NATIVE, reason="native history required")


def test_python_machine_is_disarmed():
    m = Machine(backend="python")
    with pytest.raises(NotImplementedError):
        m.history_arm()
    m.history_disarm()
    assert not m.history_armed and m.history(take=True) == []


def test_ring_and_resume():
    m = Machine(backend="native")
    m.ram[0x1000:0x1004] = bytes.fromhex("e8 4c 00 10")
    m.reset(0x1000, cycle=0)
    assert not m.history_armed and not m.history()
    with pytest.raises(ValueError):
        m.history_arm(0)
    m.history_arm(3)
    assert m.history_armed
    m.breakpoint(0x1000)
    m.run(20)
    assert not m.history()
    m.run(20)
    m.run(20)
    rows = m.history()
    assert [(r.cycle, r.pc, r.x) for r in rows] == [
        (2, 0x1001, 1),
        (5, 0x1000, 1),
        (7, 0x1001, 2),
    ]
    assert not m.clone().history_armed
    assert m.history(take=True) == rows and m.history() == []
    m.run(20)
    assert len(m.history()) == 2
    m.history_arm()
    assert not m.history()
    m.run(20)
    m.history_disarm()
    assert not m.history_armed and not m.history()


def _compare(m, duration):
    ref = m.clone()
    rows = []

    def record(machine, cycle):
        r = machine.mpu
        data = bytes(machine[(r.pc + i) & 0xFFFF] for i in range(3))
        rows.append((cycle, r.pc, r.a, r.x, r.y, r.sp, r.p, data))

    record(ref, ref.cycle - 1)
    ref.set_decode_hook(lambda mc: record(mc, mc.t))
    end = m.cycle + duration
    m.history_arm(duration)
    ref.run(end, boundary=True)
    m.run(end, boundary=True)
    assert m.digest() == ref.digest()
    got = m.history()
    assert [r[:-1] for r in got] == rows[:-1]
    return [(r.pc, r.interrupt) for r in got if r.interrupt]


def test_interrupts():
    m, labels = _interrupts()
    entries = _compare(m, 50000)
    assert set(entries) == {(labels["irq"], "IRQ"), (labels["nmi"], "NMI")}


def test_brk():
    m = Machine(backend="native")
    m.ram[0x1000:0x1003] = bytes.fromhex("00 ea 02")
    m.ram[0x2000] = 0x40
    m.ram[0xFFFE:] = bytes.fromhex("00 20")
    m.reset(0x1000, cycle=0)
    m[1] = 0x35
    m.history_arm()
    m.run(20)
    assert [(r.pc, r.interrupt) for r in m.history()] == [
        (0x1000, None),
        (0x2000, "BRK"),
        (0x1002, None),
    ]


@pytest.mark.roms
def test_banked_kernal(real):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.run(m.cycle + 1, boundary=True)
    entries = _compare(m, 3 * memmap.PAL.cycles_per_frame)
    assert len(entries) >= 2 and set(entries) == {(0xFF48, "IRQ")}
