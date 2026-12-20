"""Standalone drives on jennings' timed wires: rise time, read jitter, the ATN acknowledge
gate, SRQ pulses into the serial port, nanosecond host edges, several drives in lockstep
and their state."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from asm import assemble
from test_drive import CODE, drive, nop_rom
from test_drive1581 import drive81
from vagrant_moses.drive import Drive, Drives

READS = 16
BUF = 0x0400
READER = (
    "".join(f"  LDA $1800\n  STA ${BUF + k:04X}\n" for k in range(READS)) + "  RTS\n"
)


def reader(**kw) -> Drive:
    """A 1541 about to read VIA1 port B :data:`READS` times into :data:`BUF`."""
    d = drive(**kw)
    d.write(CODE, assemble(READER, CODE)[0])
    d.call(CODE)
    return d


def read_times() -> np.ndarray:
    """The microsecond each port B read of :func:`reader` samples the bus at."""
    d = reader(trace=True)
    assert d.run_until_halted(10_000)
    acc = d.take_trace()["access"]
    cycles = acc["cycle"][(acc["addr"] == 0x1800) & (acc["write"] == 0)]
    assert len(cycles) == READS
    return cycles.astype(np.float64) + 0.5


def data_reads(d: Drive) -> np.ndarray:
    """Run :func:`reader`'s code: whether each read saw DATA low."""
    assert d.run_until_halted(10_000)
    return np.frombuffer(d.read(BUF, READS), np.uint8) & 1


def pulses(at: np.ndarray, lo: float, hi: float) -> list:
    """Host DATA held low from ``at + lo`` to ``at + hi`` around each time."""
    return [c for t in at for c in ((t + lo, "data"), (t + hi, ()))]


def test_a_release_reads_low_for_the_rise_time():
    d = drive(rise_us=1.0)
    assert d.rise_us == 1.0
    t = d.now_us
    d.set_lines(data=True)
    d.set_lines(at_us=t + 5.0, data=False)
    assert not d.lines_at(t + 5.999)["data"] and d.lines_at(t + 6.0)["data"]
    assert d.lines_at(t + 4.0)["data"] is False
    d.rise_us = 0.0
    assert d.lines_at(t + 5.0)["data"]
    at = read_times()
    for rise, seen in ((1.0, 1), (0.0, 0)):
        d = reader(rise_us=rise)
        d.schedule_lines(pulses(at, -3.0, -0.5))
        assert (data_reads(d) == seen).all()


def test_the_drive_own_release_rises_too():
    d = drive(rise_us=0.75)
    d.poke(0x1800, 0x02)
    t = d.now_us
    assert not d.lines["data"]
    d.poke(0x1800, 0x00)
    assert not d.lines_at(t + 0.5 + 0.749)["data"]
    assert d.lines_at(t + 0.5 + 0.75)["data"]


def test_port_b_reads_jitter_within_the_bound_and_the_seed_reproduces():
    at = read_times()
    runs = {}
    for seed in (1, 2):
        d = reader(jitter_us=0.5, seed=seed)
        assert d.jitter_us == 0.5
        d.schedule_lines(pulses(at, 0.0, 0.6))
        runs[seed] = data_reads(d)
    assert 0 < runs[1].sum() < READS
    assert not np.array_equal(runs[1], runs[2])
    d = reader(jitter_us=0.5, seed=1)
    d.schedule_lines(pulses(at, 0.0, 0.6))
    assert np.array_equal(data_reads(d), runs[1])
    for lo, hi, seen in ((-0.5, 0.501, 1), (0.501, 0.9, 0), (-0.9, -0.501, 0)):
        d = reader(jitter_us=0.5, seed=3)
        d.schedule_lines(pulses(at, lo, hi))
        assert (data_reads(d) == seen).all(), (lo, hi)
    d = reader()
    d.set_jitter(0.0, 0)
    d.schedule_lines(pulses(at, 0.0, 0.6))
    assert (data_reads(d) == 1).all()


@pytest.mark.parametrize("busy", [False, True])
def test_data_follows_atn_at_its_edge_through_the_acknowledge_gate(busy):
    d = drive(rise_us=0.5)
    if busy:
        d.write(CODE, assemble("l: JMP l\n", CODE)[0])
        d.pc = CODE
    else:
        d.halted = True
    t = d.now_us
    d.set_lines(at_us=t + 3.25, atn=True)
    d.set_lines(at_us=t + 9.5, atn=False)
    assert d.lines_at(t + 3.249)["data"] and not d.lines_at(t + 3.25)["data"]
    assert not d.lines_at(t + 9.999)["data"] and d.lines_at(t + 10.0)["data"]
    d.run(20)
    assert d.halted != busy and not d.drive_lines["data"]
    d.poke(0x1800, 0x10)
    assert not d.lines["data"]
    d.set_lines(atn=True)
    assert d.lines_at(d.now_us + 1.5)["data"]
    d.set_lines(at_us=d.now_us + 2.0, atn=False)
    assert not d.lines_at(d.now_us + 2.0)["data"]


def test_the_1581_acknowledge_needs_atna_and_atn():
    d = drive81()
    d.poke(0x4003, 0x3A)
    d.poke(0x4001, 0x00)
    d.halted = True
    t = d.now_us
    d.set_lines(at_us=t + 2.0, atn=True)
    assert d.lines_at(t + 2.5)["data"]
    d.poke(0x4001, 0x10)
    assert d.lines_at(t + 1.999)["data"] and not d.lines_at(t + 2.0)["data"]
    d.set_lines(at_us=t + 5.0, atn=False)
    assert not d.lines_at(t + 4.999)["data"] and d.lines_at(t + 5.0)["data"]
    d.set_lines(at_us=t + 7.0, atn=True)
    d.run(20)
    assert not d.lines["data"] and d.drive_lines["data"]
    d.poke(0x4001, 0x00)
    assert d.lines["data"] and not d.lines["atn"]


def cia_1571() -> Drive:
    """A 1571 idling with its 6526's serial port an input (FSDIR clear)."""
    d = drive("1571")
    d.poke(0x1803, 0x26)
    d.poke(0x1801, 0x00)
    return d


@pytest.mark.parametrize("model", ["1571", "1581"])
def test_srq_pulses_between_cia_accesses_shift_in(model):
    if model == "1571":
        d, cyc = cia_1571(), 1.0
    else:
        d, cyc = drive81(), 0.5
        d.poke(0x400E, 0x00)
    d.run(10)
    base = d.now_us + 10 * cyc
    changes = [(base + 0.6 * cyc, "srq"), (base + 1.4 * cyc, ())]
    for k, bit in enumerate((1, 0, 0, 1, 0, 1, 1, 0)):
        t = base + (4 * k + 3) * cyc
        data = () if bit else ("data",)
        changes += [(t - 0.7 * cyc, data), (t + 0.3 * cyc, ("srq",) + data)]
        changes += [(t + cyc, data)]
    d.schedule_lines(changes)
    d.run(int(40 + 4 * 10))
    assert d.peek(0x400C) == 0x96 and d.peek(0x400D) & 0x08


def test_host_edges_keep_nanoseconds():
    d = drive()
    t = d.now_us
    d.set_lines(at_us=t + 10.001, data=True)
    assert d.lines_at(t + 10.0)["data"] and not d.lines_at(t + 10.001)["data"]
    d.schedule_lines(
        [(t + 20.0006, ("clk", "data")), (t + 20.0016, "data")], after_us=t + 15.0
    )
    assert d.lines_at(t + 20.0)["clk"] and not d.lines_at(t + 20.001)["clk"]
    assert d.lines_at(t + 20.002)["clk"]
    d.run(30)
    assert d.host_lines["data"] and not d.host_lines["clk"]
    with pytest.raises(ValueError):
        d.set_lines(at_us=-1.0, atn=True)


TOGGLE = """
  LDY #$20
w: DEY
  BNE w
  LDA #$02
  STA $1800
  LDY #$20
v: DEY
  BNE v
  LDA #$00
  STA $1800
  RTS
"""


def pair() -> Drives:
    """An idle 1541 leading a 1571 that pulses DATA, on one bus."""
    a, b = drive(), drive("1571", unit=9)
    b.write(CODE, assemble(TOGGLE, CODE)[0])
    b.call(CODE)
    return Drives([a, b])


def test_drives_run_in_lockstep_and_stop_on_any_drive_change():
    bus = pair()
    a, b = bus[0], bus[1]
    assert len(bus) == 2 and bus.rise_us == 0.0
    why, cycle, lines = bus.run_until("data", 10_000)
    assert why == "changed" and not lines["data"] and b.drive_lines["data"]
    assert b.pc == CODE + 10 and abs(cycle - b.cycles) <= 8
    assert why == "changed" and 160 < cycle < 200
    assert a.run_until("data", 50)[0] == "limit"
    why, _, lines = b.run_until("data")
    assert why == "changed" and lines["data"]
    assert bus.run_until("data", 100_000)[0] == "halted"
    assert bus.run_until("data", 100)[0] == "limit"
    bus.set_lines(atn=True)
    assert bus.host_lines["atn"] and not bus.lines["data"]
    bus.run(100)
    assert abs(a.cycles - b.cycles) <= 8 and abs(bus.now_us - a.now_us) < 1e-9
    bus.rise_us = 0.25
    assert b.rise_us == 0.25


def test_joined_drives_transfer_between_threads():
    with ThreadPoolExecutor(max_workers=1) as worker:
        bus = worker.submit(pair).result()
        assert bus.run_until("data", 10_000)[0] == "changed"
        assert bus[1].drive_lines["data"]
        assert worker.submit(bus[1].run_until, "data").result()[0] == "changed"
        assert not bus[1].drive_lines["data"]


def test_joining_refuses_a_shared_or_repeated_drive():
    bus = pair()
    with pytest.raises(ValueError):
        Drives([bus[0], drive()])
    d = drive()
    with pytest.raises(ValueError):
        Drives([d, d])
    with pytest.raises(ValueError, match="drives on one bus"):
        Drives([d, drive(), drive(), drive(), drive()])
    assert Drives([d, drive()]).run(100) >= 100


def test_save_and_load_cover_rise_jitter_and_the_host():
    at = read_times()
    d = reader(rise_us=0.5, jitter_us=0.5, seed=7)
    d.schedule_lines(pulses(at, 0.0, 0.6))
    d.run(20)
    mid = d.save()
    seen = data_reads(d)
    end = d.save()
    e = reader()
    e.load(mid)
    assert e.rise_us == 0.5 and e.jitter_us == 0.5
    assert np.array_equal(data_reads(e), seen) and e.save() == end
    with pytest.raises(RuntimeError):
        e.load(mid[:3])
    bus = pair()
    state = bus.save()
    bus.run_until("data", 10_000)
    after = bus.save()
    bus.load(state)
    bus.run_until("data", 10_000)
    assert bus.save() == after


def test_a_lone_drive_runs_at_the_access_point_it_always_had():
    d = Drive("1541", rom=nop_rom())
    assert d.run(100) >= 100 and d.now_us == float(d.cycles)
