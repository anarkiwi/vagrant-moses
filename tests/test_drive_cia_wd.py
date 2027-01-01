"""The 6526/8520 serial port start delay (nybulah's ``Cia.delay``), the 1571 WD1770 in
``Drive.wd``, its index pulse width, and the media a drive refuses."""

from __future__ import annotations

import math

import pytest

from asm import assemble
from test_drive import CODE, drive
from test_drive1581 import drive81
from test_drive_simdisk import wd_index_seen
from vagrant_moses.drive import (
    CIA_DELAY_MAX,
    INDEX_FRACTION,
    RPM_MAX,
    RPM_MIN,
    Disk,
    Drive,
    MfmDisk,
)
from vagrant_moses.iec import SRQ

LATCH = 6
SEND = """
  LDA #{latch}
  STA $400{lo}
  LDA #$00
  STA $400{hi}
  LDA #$51
  STA $400E
{pad}  LDA #$A5
  STA $400C
w: LDA $400D
  AND #$08
  BEQ w
  RTS
"""


def next_uf(t0: int, c0: int, latch: int, c: int) -> int:
    """nybulah's ``Cia.next_uf``: the first timer A underflow after cycle ``c``."""
    first, p = t0 + c0 + 1, latch + 1
    return first if c < first else first + ((c - first) // p + 1) * p


def sending(model: str, delay: int, nops: int):
    """A drive whose serial port sends a byte ``nops`` NOPs after timer A starts: the
    cycles of the CRA and SDR writes, of CNT's first fall and of the flag's read."""
    if model == "1571":
        d = drive("1571", trace=True, cia_delay=delay)
        d.poke(0x1803, 0x26)
        d.poke(0x1801, 0x02)
    else:
        d = drive81(trace=True, cia_delay=delay)
        d.poke(0x4003, 0x3A | 0x20)
        d.poke(0x4001, 0x20)
    src = SEND.format(latch=f"${LATCH:02X}", lo=4, hi=5, pad="  NOP\n" * nops)
    d.write(CODE, assemble(src, CODE)[0])
    d.take_trace()
    d.call(CODE)
    assert d.run_until_halted(5_000)
    tr = d.take_trace()
    acc, lines = tr["access"], tr["lines"]
    cra = acc["cycle"][(acc["addr"] == 0x400E) & (acc["write"] == 1)][0]
    sdr = acc["cycle"][(acc["addr"] == 0x400C) & (acc["write"] == 1)][0]
    cnt = lines["cycle"][lines["low"] >> SRQ & 1 == 1][0]
    flag = acc["cycle"][(acc["addr"] == 0x400D) & (acc["value"] & 0x08 != 0)][0]
    return d, int(cra), int(sdr), int(cnt), int(flag)


@pytest.mark.parametrize("model", ["1571", "1581"])
@pytest.mark.parametrize("nops", [0, 1, 2, 3])
@pytest.mark.parametrize("delay", range(9))
def test_a_byte_starts_at_the_first_underflow_after_the_delay(model, nops, delay):
    _, cra, sdr, cnt, flag = sending(model, delay, nops)
    assert cnt == next_uf(cra, LATCH, LATCH, sdr + delay)
    assert delay < cnt - sdr <= delay + LATCH + 1
    assert flag >= cnt + 15 * (LATCH + 1)


def test_the_delay_is_settable_kept_by_save_and_reset_and_bounded():
    d = drive("1571", cia_delay=3)
    assert d.cia_delay == 3
    state = d.save()
    e = drive("1571")
    e.load(state)
    assert e.cia_delay == 3
    e.reset()
    assert e.cia_delay == 3
    e.cia_delay = CIA_DELAY_MAX
    assert e.cia_delay == CIA_DELAY_MAX
    for bad in (-1, CIA_DELAY_MAX + 1):
        with pytest.raises(ValueError):
            e.cia_delay = bad
    assert drive(cia_delay=2).cia_delay == 2


@pytest.mark.parametrize("expansion", [(), [(0x6000, 0x8000)]])
def test_the_1571_cia_repeats_except_under_expansion_ram(expansion):
    d = drive("1571", expansion=expansion)
    mirrors = [0x4012, 0x5FF2] + ([] if expansion else [0x6002, 0x7FF2])
    for value, addr in enumerate(mirrors, 0x51):
        d.poke(addr, value)
        assert {d.peek(a) for a in (0x4002, *mirrors)} == {value}
    if expansion:
        d.poke(0x6002, 0xA5)
        assert d.peek(0x6002) == 0xA5 and d.peek(0x4002) != 0xA5


WD = """
  LDA #$09
  STA $2003
  NOP
  LDA #$18
  STA $2000
  RTS
"""


def test_the_1571_wd_shows_its_command_and_wdtest_violations():
    d = Drive("1571", rom=bytes(0x8000))
    assert d.wd.command is None and d.wd.violations == 0
    d.write(CODE, assemble(WD, CODE)[0])
    d.call(CODE)
    assert d.run_until_halted(1_000)
    wd = d.wd
    assert wd.command == 0x18 and wd.track == 9 and wd.data == 9
    assert wd.violations == 1 and not wd.busy and wd.sector == 0
    assert wd.status & 0xFD == 0
    with pytest.raises(AttributeError):
        _ = d.wd.cylinder
    d.poke(0x2000, 0x80)
    assert d.wd.busy and d.wd.command == 0x80
    with pytest.raises(AttributeError):
        _ = drive().wd.command


@pytest.mark.parametrize(
    "fraction, seen", [(0.0, False), (INDEX_FRACTION, True), (0.5, True)]
)
def test_the_1571_index_pulse_lasts_its_fraction_of_a_turn(fraction, seen):
    disk = Disk({}, index_fraction=fraction)
    d = drive("1571", disk=disk)
    assert wd_index_seen(d) == seen
    assert d.disk().index_fraction == fraction
    e = drive("1571")
    e.load(d.save())
    assert e.disk().index_fraction == fraction
    e.insert(Disk({}))
    assert e.disk().index_fraction == INDEX_FRACTION


def test_no_index_pulse_over_many_turns():
    d = drive("1571", disk=Disk({}, index_fraction=0.0))
    assert not wd_index_seen(d, polls=2_000)


BAD_GCR = [
    {"rpm": 1e-9},
    {"rpm": 0.0},
    {"rpm": -300.0},
    {"rpm": math.nan},
    {"rpm": math.inf},
    {"rpm": RPM_MIN - 1},
    {"rpm": RPM_MAX + 1},
    {"wander": (300.0, 1.0)},
    {"wander": (-300.0, 1.0)},
    {"wander": (math.nan, 1.0)},
    {"wander": (1.0, 0.0)},
    {"wander": (1.0, -1.0)},
    {"wander": (1.0, math.inf)},
    {"index_fraction": -0.1},
    {"index_fraction": 1.0},
    {"index_fraction": math.nan},
]


@pytest.mark.parametrize("kw", BAD_GCR)
def test_a_disk_that_cannot_turn_is_refused_in_python_and_natively(kw):
    with pytest.raises(ValueError):
        Disk({}, **kw)
    disk = Disk({})
    for k, v in kw.items():
        setattr(disk, k, v)
    with pytest.raises(ValueError):
        Drive("1541", rom=bytes(0x4000), disk=disk)
    d = Drive("1541", rom=bytes(0x4000))
    with pytest.raises(ValueError):
        d.insert(disk)


@pytest.mark.parametrize(
    "kw",
    [{"rpm": 1e-9}, {"rpm": math.nan}, {"index_fraction": 1.0}, {"rpm": RPM_MAX * 2}],
)
def test_an_mfm_disk_that_cannot_turn_is_refused(kw):
    with pytest.raises(ValueError):
        MfmDisk({}, **kw)
    disk = MfmDisk({})
    for k, v in kw.items():
        setattr(disk, k, v)
    with pytest.raises(ValueError):
        Drive("1581", rom=bytes(0x8000), disk=disk)


def test_the_slowest_disk_turns_and_reads_noise():
    d = Drive(
        "1541", rom=bytes(0x4000), disk=Disk({}, rpm=RPM_MIN, wander=(29.0, 1e-6))
    )
    d.poke(0x1C02, 0x6F)
    d.poke(0x1C00, 0x6C)
    d.run(1000)
    assert d.disk().rpm == RPM_MIN
