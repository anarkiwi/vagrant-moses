"""The int-mask bus calls: ``run_until_low``, ``lines_low`` and ``set_host_low`` agree
with their named counterparts on one drive and on a bus of several."""

from __future__ import annotations

import pytest

from asm import assemble
from test_drive import CODE, drive, nop_rom
from vagrant_moses.drive import LINES, WATCHED_MASK, Drive, Drives, line_mask

CLK_DATA = """
  LDA #$08
  STA $1800
  LDA #$02
  STA $1800
  LDA #$00
  STA $1800
  RTS
"""


def low_of(lines: dict) -> int:
    return sum(1 << LINES[name] for name, high in lines.items() if not high)


def test_the_watched_mask_is_the_watched_lines():
    assert WATCHED_MASK == line_mask(("atn", "clk", "data", "srq"))


def test_run_until_low_stops_where_run_until_does_with_the_lines_as_an_int():
    named, masked = drive(), drive()
    for d in (named, masked):
        d.write(CODE, assemble(CLK_DATA, CODE)[0])
        d.call(CODE)
    stops = []
    while True:
        why, cycle, lines = named.run_until()
        got = masked.run_until_low()
        assert got == (why, cycle, low_of(lines)) == (why, cycle, masked.lines_low)
        stops.append(why)
        if why == "halted":
            break
    assert stops.count("changed") >= 3


def test_run_until_low_takes_a_limit_and_a_time():
    d = drive()
    d.write(CODE, assemble(CLK_DATA, CODE)[0])
    d.call(CODE)
    assert d.run_until_low(0, 3)[0] == "limit"
    assert d.run_until_low(0, 1 << 40, d.now_us + 0.5)[0] == "until"


def test_set_host_low_holds_exactly_the_mask():
    d = drive()
    d.set_lines(clk=True, srq=True)
    d.set_host_low(1 << LINES["atn"] | 1 << LINES["data"])
    assert d.host_lines == {name: name in ("atn", "data") for name in LINES}
    d.set_host_low(0)
    assert not any(d.host_lines.values())


def test_set_host_low_at_a_time_takes_effect_then():
    d = drive()
    t = d.now_us + 5.0
    d.set_host_low(1 << LINES["clk"], at_us=t)
    assert d.lines_at(t - 0.5)["clk"] and not d.lines_at(t + 0.5)["clk"]


def test_set_host_low_refuses_bits_past_the_lines():
    with pytest.raises(ValueError):
        drive().set_host_low(1 << len(LINES))


def test_a_bus_takes_the_masks_as_its_leader():
    a = Drive("1541", rom=nop_rom())
    b = Drive("1541", unit=9, rom=nop_rom())
    b.write(CODE, assemble(CLK_DATA, CODE)[0])
    bus = Drives([a, b])
    b.call(CODE)
    why, _, low = bus.run_until_low()
    assert why == "changed" and low == bus.lines_low == low_of(bus.lines)
    bus.set_host_low(1 << LINES["atn"])
    assert bus.host_lines["atn"] and bus.lines_low >> LINES["atn"] & 1
