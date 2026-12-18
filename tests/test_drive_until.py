"""``run_until(until_us=t)``: the drive stops before any instruction that would reach the
wires at or after ``t``, so a host change set at ``t`` afterwards is seen by the first
port access from then (nybulah's timed adapter)."""

from __future__ import annotations

import numpy as np
import pytest

from asm import assemble
from test_drive import CODE, drive, nop_rom
from test_drive_timed import TOGGLE
from vagrant_moses.drive import Drive, Drives

#: ``LDA $1800 / STA $0200 / JMP $0300``, nybulah's repro of the late stop.
LOOP = bytes([0xAD, 0x00, 0x18, 0x8D, 0x00, 0x02, 0x4C, 0x00, 0x03])
#: Each instruction of :data:`LOOP` by its address: its cycles.
SPANS = {0x300: 4, 0x303: 4, 0x306: 3}
CLK_IN = 0x04


def looping(warm: int = 100) -> Drive:
    """A 1541 running :data:`LOOP` with the trace on, ``warm`` cycles in."""
    d = drive(rise_us=1.0)
    d.write(0x300, LOOP)
    d.call(0x300)
    d.set_trace(True)
    d.run(warm)
    d.take_trace()
    return d


def access_times(d: Drive) -> np.ndarray:
    """The microsecond each traced access reached the wires at (mid-cycle, 1 MHz)."""
    return d.take_trace()["access"]["cycle"].astype(np.float64) + 0.5


@pytest.mark.parametrize("t", list(np.arange(110.0, 125.0, 0.25)))
def test_it_stops_at_the_last_boundary_before_reaching_the_wires_at_t(t):
    d = looping()
    why, cycle, _ = d.run_until(until_us=t)
    assert why == "until" and cycle == d.cycles
    assert (access_times(d) < t).all()
    assert d.cycles + SPANS[d.pc] - 0.5 >= t


@pytest.mark.parametrize("dt", [0.0, 0.3, 1.5, 2.0, 3.7, 10.49, 10.5, 10.51])
def test_a_forward_host_change_at_t_is_seen_by_the_next_port_read(dt):
    d = looping()
    t = d.now_us + dt
    assert d.run_until(until_us=t)[0] == "until"
    d.set_lines(at_us=t, clk=True)
    d.run(30)
    acc = d.take_trace()["access"]
    reads = acc[(acc["addr"] == 0x1800) & (acc["write"] == 0)]
    after = reads["cycle"] + 0.5 >= t
    assert after.any() and (reads["value"][after] & CLK_IN).all()


def test_a_change_set_in_the_past_is_taken_but_out_of_contract():
    d = looping()
    d.run(100)
    d.set_lines(at_us=d.now_us - 20, clk=True)
    d.run(20)
    assert d.host_lines["clk"] and d.peek(0x0200) & CLK_IN


def test_a_time_already_reached_runs_nothing():
    d = looping()
    at = d.cycles
    assert d.run_until(until_us=d.now_us - 5)[:2] == ("until", at)
    assert d.run_until(until_us=d.now_us)[:2] == ("until", at)


def test_the_limit_and_changes_still_stop_it_first():
    d = looping()
    why, cycle, _ = d.run_until(limit=10, until_us=d.now_us + 1000)
    assert why == "limit" and cycle >= 110
    t = drive("1571")
    t.write(CODE, assemble(TOGGLE, CODE)[0])
    t.call(CODE)
    assert t.run_until("data", until_us=t.now_us + 10_000)[0] == "changed"
    assert t.run_until("data", until_us=t.now_us + 100_000)[0] == "changed"
    assert t.run_until("data", until_us=t.now_us + 100_000)[0] == "halted"


def test_a_far_time_is_reached_in_one_run():
    d = looping()
    t = d.now_us + 50_000.25
    assert d.run_until(until_us=t)[0] == "until"
    assert t - 4 <= d.now_us < t and (access_times(d) < t).all()


def test_drives_on_one_bus_all_stop_short_of_t():
    a, b = looping(0), looping(0)
    bus = Drives([a, b])
    t = a.now_us + 500.0
    assert bus.run_until(until_us=t)[0] == "until"
    for d in (a, b):
        assert (access_times(d) < t).all() and d.now_us > t - 20
    assert b.run_until(until_us=t + 100)[0] == "until"
    assert (access_times(b) < t + 100).all()
    assert (access_times(a) < t + 100).all()


#: The 1571's CIA shifting a byte out on SRQ and DATA: port A's FSDIR out, timer A at 6.
SERIAL_OUT = ((0x1801, 0x20), (0x1802, 0x1A), (0x1800, 0), (0x4004, 6), (0x4005, 0))
CIA_CRA, CIA_SDR, SPIN = 0x400E, 0x400C, bytes([0xEA, 0x4C, 0x00, 0x03])


def shifting() -> Drive:
    """A 1571 spinning a loop that never touches a chip, its CIA starting to send."""
    d = Drive("1571", rom=nop_rom("1571"))
    d.halted = True
    d.run(100)
    for addr, value in (*SERIAL_OUT, (CIA_CRA, 0x51)):
        d.poke(addr, value)
    d.write(0x300, SPIN)
    d.call(0x300)
    d.run(10)
    d.poke(CIA_SDR, 0)
    return d


def test_the_lines_at_t_include_serial_port_edges_past_the_stop():
    start = shifting().now_us
    times = np.arange(start + 0.05, start + 60.0, 0.37)
    stepped, truth = shifting(), []
    for t in times:
        while stepped.now_us <= t:
            stepped.run(1)
        truth.append(stepped.lines_at(t))
    flips = sum(a["srq"] != b["srq"] for a, b in zip(truth, truth[1:]))
    assert flips > 10
    for t, want in zip(times, truth):
        d = shifting()
        d.run_until((), until_us=t)
        assert d.lines_at(t) == want


def first_serial_edge() -> tuple[int, int]:
    """The cycle of the serial port's first change of SRQ or DATA on the bus, and the
    first instruction start after it, from the drive's own traces."""
    d = shifting()
    base = d.lines_low & 0b1100
    d.set_trace(True)
    d.run(200)
    tr = d.take_trace()
    edge = next(int(c) for c, low in tr["lines"] if int(low) & 0b1100 != base)
    starts = [int(c) for c in tr["inst"]["cycle"]]
    return edge, next(c for c in starts if c > edge)


@pytest.mark.parametrize("dt", [0.0, 0.5, 2.0, 7.25, 40.0])
def test_a_serial_port_edge_stops_a_run_at_the_next_instruction_start(dt):
    edge, stop = first_serial_edge()
    assert shifting().cycles < edge
    d = shifting()
    assert d.run_until(("srq", "data"))[:2] == ("changed", stop)
    if dt:
        d = shifting()
        until = d.now_us + (stop - d.cycles) / d.hz * 1e6 + dt
        assert d.run_until(("srq", "data"), until_us=until)[:2] == ("changed", stop)


def test_stepping_one_cycle_at_a_time_reports_a_serial_port_edge():
    _, stop = first_serial_edge()
    d = shifting()
    while True:
        why, cycle, _ = d.run_until(("srq", "data"), limit=1)
        if why == "changed":
            break
        assert why == "limit" and cycle < stop
    assert cycle == stop
