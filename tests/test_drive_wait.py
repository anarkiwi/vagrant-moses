"""``wait_low``: run until bus lines read a level, rise included, as a host waiting on a
handshake does; and ``settled_us``, the time the wires stop changing."""

from __future__ import annotations

import pytest

from asm import assemble
from test_drive import CODE, drive
from vagrant_moses.drive import LINES, Drive, Drives

CLK, DATA, ATN = (1 << LINES[n] for n in ("clk", "data", "atn"))
RISE_US = 3.0

HOLD_THEN_RELEASE = """
  LDA #$08
  STA $1800
  LDX #$20
hold:
  DEX
  BNE hold
  LDA #$00
  STA $1800
spin:
  JMP spin
"""

SPIN = """
spin:
  JMP spin
"""


def running(src: str, **kw) -> Drive:
    """A drive calling ``src`` once the bus has settled from its power-on releases."""
    d = drive(**kw)
    d.run_until_low(0, until_us=d.settled_us)
    d.write(CODE, assemble(src, CODE)[0])
    d.call(CODE)
    return d


def first_cycle_reading(d: Drive, mask: int, low: int) -> int:
    """The cycle count at the first boundary from which the bus reads ``low``."""
    while d.lines_low & mask != low:
        d.run(1)
    return d.cycles


def test_a_release_is_reached_when_it_has_risen():
    d = running(HOLD_THEN_RELEASE, rise_us=RISE_US)
    assert d.wait_low(CLK, CLK)[0] == "reached"
    held_to = d.now_us
    why, cycle, low, at_us = d.wait_low(CLK, 0)
    assert why == "reached" and not low & CLK and d.lines_at(at_us)["clk"]
    assert d.lines_at(at_us - 0.01)["clk"] is False
    assert d.now_us <= at_us < d.now_us + 8.0 and at_us > held_to + RISE_US
    stepped = running(HOLD_THEN_RELEASE, rise_us=RISE_US)
    stepped.wait_low(CLK, CLK)
    assert cycle <= first_cycle_reading(stepped, CLK, 0)


def test_a_drive_assertion_is_reached_at_the_boundary_after_it():
    d = running(HOLD_THEN_RELEASE)
    why, cycle, low, at_us = d.wait_low(CLK, CLK)
    assert (
        why == "reached"
        and low & CLK
        and d.lines_low & CLK
        and d.now_us < at_us < d.now_us + 1
    )
    assert cycle == first_cycle_reading(running(HOLD_THEN_RELEASE), CLK, CLK)


def test_a_level_already_read_runs_nothing():
    d = running(SPIN)
    start = d.cycles
    why, cycle, low, at_us = d.wait_low(CLK, 0)
    assert (why, cycle, low) == ("reached", start, d.lines_low)
    assert d.now_us < at_us < d.now_us + 1


def test_a_scheduled_host_change_is_reached_by_its_time():
    d = running(SPIN)
    t = d.now_us + 40.0
    d.set_host_low(ATN, at_us=t)
    why, _, low, at_us = d.wait_low(ATN, ATN)
    assert why == "reached" and low & ATN and at_us == pytest.approx(t)
    assert t - 8.0 <= d.now_us <= t


def test_the_limit_the_time_and_a_halt_stop_a_wait():
    d = running(SPIN)
    assert d.wait_low(DATA, DATA, 100)[0] == "limit"
    assert d.wait_low(DATA, DATA, until_us=d.now_us + 30.0)[0] == "until"
    h = drive()
    h.write(CODE, assemble("  RTS", CODE)[0])
    h.call(CODE)
    assert h.wait_low(DATA, DATA)[0] == "halted"


def test_settled_waits_out_releases_and_scheduled_changes():
    d = drive(rise_us=RISE_US)
    assert d.settled_us > d.now_us
    d.run_until_low(0, until_us=d.settled_us)
    d.run(10)
    assert d.settled_us == d.now_us
    d.set_host_low(CLK)
    d.set_host_low(0)
    assert d.settled_us == pytest.approx(d.now_us + RISE_US)
    later = d.now_us + 50.0
    d.set_host_low(DATA, at_us=later)
    assert d.settled_us == pytest.approx(later)
    assert d.lines_at(later - 0.01)["data"]
    assert d.wait_low(DATA, DATA)[3] == pytest.approx(later)


def test_a_bus_waits_on_any_drive_as_its_leader():
    a, b = drive(), drive(unit=9)
    b.write(CODE, assemble(HOLD_THEN_RELEASE, CODE)[0])
    a.write(CODE, assemble(SPIN, CODE)[0])
    bus = Drives([a, b])
    a.call(CODE)
    b.call(CODE)
    why, cycle, low, _ = bus.wait_low(CLK, CLK)
    assert why == "reached" and low & CLK and cycle == a.cycles
    assert bus.wait_low(CLK, 0)[0] == "reached" and not bus.lines_low & CLK
    assert bus.settled_us >= bus.now_us
