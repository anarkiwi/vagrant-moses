"""SID interrupt dispatch, chip cadence and streaming trace boundaries."""

from dataclasses import replace

import pytest
from pypsid import SidFile, write_psid

from sidfix import BANKED, sid
from vagrant_moses import machine, memmap, sidhost


def test_nested_events_and_deltas():
    events = [
        (1, None, None, "video_irq"),
        (8, None, None, "video_irq_entry"),
        (9, 0, 4, 64),
        (9, None, None, "nmi"),
        (16, None, None, "nmi_entry"),
        (17, None, None, "brk_entry"),
        (20, 1, 24, 1),
        (24, None, None, "rti"),
        (27, None, None, "rti"),
        (30, 0, 24, 15),
        (35, None, None, "rti"),
    ]
    rows = list(sidhost.timed_rows(events))
    assert rows[2] == (9, None, 8, None, 0, 4, 64)
    assert rows[6] == (20, 11, 19, None, 1, 24, 1)
    assert sidhost.handler_sources(rows)[6:] == [
        "nmi",
        "nmi",
        "video_irq",
        "video_irq",
        None,
    ]
    assert sidhost.handler_sources(rows[:3]) == [None] * 3


def test_multi_chip_trace_drains():
    tune = SidFile.parse(
        write_psid(
            load=0x1000,
            init=0x1000,
            play=0x1001,
            flags=0x64,
            version=3,
            second_sid=0x42,
            image=bytes.fromhex("60 a9 1a 8d 02 d4 8d 02 d4 8d 02 d4 8d 20 d4 60"),
        )
    )
    host = sidhost.InterruptHost(tune.header, tune.image)
    assert host.clock_hz == memmap.PAL.clock_hz
    assert host.machine.sids[0xD400].model == "8580"
    assert host.machine.sids[0xD420].model == "6581"
    host.run(host.frame_cycles * 2)
    first = host.drain_raw()
    assert host.drain_raw() == []
    host.run(host.frame_cycles)
    second = host.drain_raw()
    assert first[-1][0] <= second[0][0]
    assert [(chip, reg) for _, chip, reg, v in first + second if v == 26] == [
        (0, 2),
        (1, 0),
    ]
    assert sum(v == 26 for _, _, v in host.machine.sids[0xD400].drain_writes()) >= 6
    assert host.cycle >= host.start + host.frame_cycles * 3 and not host.jammed


@pytest.mark.parametrize("backend", ["python"] + ["native"] * machine.NATIVE)
def test_banked_play_trap(backend):
    tune = SidFile.parse(sid(BANKED, 0x1001))
    ports = []

    def trap(m):
        m.watch = frozenset((0x1001,))
        ports.append(m[1])
        return False

    host = sidhost.InterruptHost(
        tune.header, tune.image, backend=backend, trap=trap, clock="NTSC"
    )
    assert host.frame_cycles == memmap.NTSC.cycles_per_frame
    host.run(host.frame_cycles * 2)
    assert 0x35 in ports and 0x37 in ports
    rows = host.rows()
    assert any(r.chip == 0 and r.reg == 0 and r.value == 0x37 for r in rows)
    assert any(r.value == "video_irq_entry" for r in rows)


def test_events_are_the_same_read_after_a_run_or_as_they_come():
    """A host without a trap reads its machine's own log once it has run; one with a trap is
    told each event: both give one stream, however the run is cut."""
    tune = SidFile.parse(sid(BANKED, 0x1001))

    def rows(cuts, trap=None):
        host = sidhost.InterruptHost(tune.header, tune.image, trap=trap)
        out = []
        for _ in range(cuts):
            host.run(host.frame_cycles * 6 // cuts)
            out += host.drain_raw()
            assert host.machine.events == []
        return out

    whole = rows(1)
    names = {row[3] for row in whole if row[1] is None}
    assert {"video_irq_entry", "rti"} <= names
    assert rows(3) == whole == rows(1, lambda m: False)


def test_driver_boundaries():
    tune = SidFile.parse(sid(BANKED, 0x1001))
    assert (
        sidhost.driver_base(replace(tune.header, start_page=0x50), len(BANKED))
        == 0x5000
    )
    with pytest.raises(ValueError, match="overruns"):
        sidhost.driver_base(tune.header, 65536)
    with pytest.raises(ValueError, match="no free page"):
        sidhost.driver_base(replace(tune.header, real_load_address=0x400), 0xCC00)
    with pytest.raises(ValueError, match="clock"):
        sidhost.resolve_ntsc(tune.header, "unknown")


def test_rsid_startup(monkeypatch):
    tune = SidFile.parse(sid(b"\x60", 0, magic=b"RSID"))
    monkeypatch.setattr(sidhost, "poweron_writes", lambda: [(0x100, b"abc")])
    host = sidhost.InterruptHost(tune.header, tune.image)
    assert bytes(host.machine.ram[0x100:0x103]) == b"abc"
    with pytest.raises(ValueError, match="BASIC"):
        sidhost.InterruptHost(
            replace(tune.header, flags=tune.header.flags | 2), tune.image
        )


# counts loops from raster line $90 to $AC into $D400, for ever
LINES_90_AC = bytes.fromhex("78a990cd12d0d0fba200e8ac12d0c0acd0f88e00d44c0110")


@pytest.mark.parametrize("clock", ["PAL", "NTSC"])
@pytest.mark.parametrize("backend", ["python"] + ["native"] * machine.NATIVE)
def test_rsid_first_frame_has_badlines(backend, clock):
    """An init entered below line $30 finds the display a booted KERNAL turned on."""
    tune = SidFile.parse(sid(LINES_90_AC, 0, magic=b"RSID"))
    host = sidhost.InterruptHost(
        tune.header, tune.image, backend=backend, clock=clock, poweron=()
    )
    assert 0x30 < host.machine.beam(host.start)[1] < 0x80
    host.run(host.frame_cycles * 3)
    first, later = [v for _, r, v in host.chips[0].drain_writes() if r == 0][:2]
    assert abs(first - later) <= 1


def test_reset_vic_has_no_badlines_before_the_next_frame():
    """``vic=()`` is libsidplayfp's chip: DEN set below line $30 waits for a frame."""
    tune = SidFile.parse(sid(LINES_90_AC, 0, magic=b"RSID"))
    host = sidhost.InterruptHost(tune.header, tune.image, poweron=(), vic=())
    host.run(host.frame_cycles * 3)
    first, later = [v for _, r, v in host.chips[0].drain_writes() if r == 0][:2]
    assert first > later + 1
