"""The native 1581 (8520 CIA, WD1772, MFM disks), run-until-lines and the mechanism's
counters, log, spindle wander and the 1571's 2 MHz mode."""

from __future__ import annotations

import numpy as np
import pytest

import gcr
import mfm
from asm import assemble
from test_drive import HEADER, READ_AFTER_SYNC, drive, header_track, nop_rom, run_code
from vagrant_moses import roms
from vagrant_moses.drive import (
    MECH_BYTE,
    MECH_SYNC,
    Disk,
    Drive,
    MfmDisk,
    MfmTrack,
    line_mask,
)
from vagrant_moses.iec import ATN, DATA

PRG = b"\x01\x08" + bytes(range(256)) * 2
#: Motor on, side 0, then Restore, Seek to cylinder 39 and Read Sector 1 into ``$0800``.
READ_DIR = """
  LDA #$FA
  STA $4000
  LDA #$08
  JSR cmd
  LDA #$27
  STA $6003
  LDA #$18
  JSR cmd
  LDA #$01
  STA $6002
  LDA #$88
  STA $6000
  JSR settle
  LDY #0
  LDX #$08
  STX $F1
  STY $F0
r: LDA $6000
  LSR
  BCC done
  LSR
  BCC r
  LDA $6003
  STA ($F0),Y
  INY
  BNE r
  INC $F1
  BNE r
done: LDA $6000
  STA $10
  RTS
cmd: STA $6000
  JSR settle
p: LDA $6000
  LSR
  BCS p
  LDA $6000
  STA $10
  RTS
settle: LDY #$20
s: DEY
  BNE s
  RTS
"""


@pytest.fixture(scope="module", name="disk81")
def fixture_disk81():
    return mfm.disk({"HELLO": PRG}, "TEST", "81")


def drive81(disk=None, **kw):
    """A 1581 on a NOP ROM with the CIA's port A and B as the DOS sets them."""
    d = Drive("1581", disk=disk, rom=nop_rom("1581"), **kw)
    for reg, value in ((2, 0x65), (3, 0x3A), (0, 0xFE), (1, 0x00)):
        d.poke(0x4000 + reg, value)
    return d


def test_mfm_helpers_build_the_dos_layout(disk81):
    assert mfm.crc16([0xA1] * 3) == 0xCDB4
    assert mfm.physical(40, 0) == (39, 0, 1, 0)
    assert mfm.physical(1, 39) == (0, 1, 10, 1)
    img = mfm.image({"A": PRG})
    assert bytes(img[39, 0, :3]) == b"\x28\x03\x44"
    assert img[39, 1, 16 + 6 * 39] == 36 and img[0, 0, 0] == 1
    assert len(disk81.tracks) == 160
    track = disk81.tracks[(39, 1)]
    assert len(track.data) == mfm.TRACK_BYTES and track.flags.sum() == 60


def test_the_1581_reads_a_sector_through_its_cia_and_wd1772(disk81):
    d = drive81(disk81)
    assert d.hz == 2_000_000
    run_code(d, READ_DIR, 2_000_000)
    assert d.peek(0x10) & 0x1D == 0
    want = mfm.image({"HELLO": PRG}, "TEST", "81")[39, :2].tobytes()
    assert d.read(0x0800, 512) == want
    wd = d.wd
    assert (wd.cylinder, wd.track, wd.sector, wd.head) == (39, 39, 1, 1)
    assert wd.motor and not wd.busy and wd.pulses == 39
    assert d.peek(0x4000) & 0x02 == 0


def test_counters_write_protect_and_settable_values(disk81):
    d = drive81(disk81)
    d.wd.write_protect = True
    d.wd.drq_slack = 7
    d.wd.drq_wait = 3
    assert d.wd.write_protect and d.wd.drq_slack == 7 and d.wd.drq_wait == 3
    d.wd.cylinder = 5
    assert d.wd.cylinder == 5 and d.wd.track == 0
    d.wd.cylinder = 0
    assert d.peek(0x4001) & 0x40 == 0
    with pytest.raises(AttributeError):
        d.wd.track = 3
    with pytest.raises(AttributeError):
        _ = d.wd.nothing
    d.poke(0x4000, 0xFA)
    run_code(d, "  LDA $6000\n  RTS\n")
    assert d.wd.violations == 1
    run_code(d, "  NOP\n  LDA $6000\n  RTS\n")
    assert d.wd.violations == 1
    for _ in range(2):
        d.poke(0x6000, 0x68)
        d.run(100_000)
    assert d.wd.bumps == 1 and d.wd.cylinder == -1
    d.poke(0x6003, 0x60)
    d.poke(0x6000, 0x18)
    d.run(2_000_000)
    assert d.wd.inner_stops > 0 and d.wd.cylinder == 83
    d.poke(0x6000, 0xA8)
    d.run(1_000_000)
    assert d.peek(0x6000) & 0x40


def test_insert_eject_and_disk_change(disk81):
    d = drive81(disk81)
    assert d.peek(0x4000) & 0x80 == 0 and d.wd.changed
    d.poke(0x4000, 0xFA)
    d.poke(0x6003, 2)
    d.poke(0x6000, 0x18)
    d.run(100_000)
    assert d.peek(0x4000) & 0x80 and not d.wd.changed
    d.insert(None)
    assert d.disk() is None and d.peek(0x4000) & 0x82 == 0x02
    d.insert(disk81, changed=False)
    assert d.peek(0x4000) & 0x80 and len(d.disk().tracks) == 160
    with pytest.raises(ValueError):
        Drive("1541", disk=disk81, rom=nop_rom())
    with pytest.raises(ValueError):
        Drive("1581", disk=Disk({}), rom=nop_rom("1581"))


READ_TRACK = """
  LDA #$FA
  STA $4000
  LDA #$05
  STA $6003
  LDA #$18
  STA $6000
  JSR settle
p: LDA $6000
  LSR
  BCS p
  LDA #$E8
  STA $6000
  JSR settle
  LDY #0
r: LDA $6000
  AND #$02
  BEQ r
  LDA $6003
  STA $0800,Y
  INY
  BNE r
  LDA #$D0
  STA $6000
  RTS
settle: LDX #$20
s: DEX
  BNE s
  RTS
"""


def test_never_written_tracks_read_weak_and_state_round_trips():
    d = drive81(MfmDisk({(0, 1): MfmTrack(np.full(6250, 0x4E, np.uint8))}, seed=5))
    run_code(d, READ_TRACK, 2_000_000)
    assert len(set(d.read(0x0800, 256))) > 100 and d.wd.cylinder == 5
    state = d.save()
    d.run(50_000)
    after = d.save()
    d.load(state)
    d.run(50_000)
    assert d.save() == after
    assert list(d.disk().tracks) == [(0, 1)]


def test_host_srq_rises_clock_data_into_the_1581_cia():
    d = drive81()
    d.poke(0x400E, 0x00)
    for bit in (1, 0, 0, 1, 0, 1, 1, 0):
        d.set_lines(data=not bit, srq=True)
        d.run(20)
        d.set_lines(srq=False)
        d.run(20)
    assert d.peek(0x400C) == 0x96 and d.peek(0x400D) & 0x08


def test_atn_sets_the_1581_flag_and_the_acknowledge_holds_data():
    d = drive81()
    d.poke(0x4001, 0x10)
    d.peek(0x400D)
    d.set_lines(atn=True)
    d.run(10)
    assert d.peek(0x400D) & 0x10 and not d.lines["data"]
    d.set_lines(atn=False)
    d.run(10)
    assert d.lines["data"]


ACK = """
  LDA #$1A
  STA $1802
  LDA #$00
  STA $1800
w: LDA $1800
  BPL w
  LDA #$12
  STA $1800
  LDY #$40
d: DEY
  BNE d
  LDA #$10
  STA $1800
v: LDA $1800
  BMI v
  LDA #$00
  STA $1800
  RTS
"""


def test_run_until_stops_after_the_drive_changes_a_watched_line():
    d = drive()
    code = assemble(ACK, 0x0300)[0]
    d.write(0x0300, code)
    d.call(0x0300)
    why, cycle, lines = d.run_until("data", 1_000)
    assert why == "limit" and lines["data"] and cycle >= 1_000
    d.set_lines(atn=True)
    assert not d.lines["data"]
    why, at, lines = d.run_until(["data"], 10_000)
    assert why == "changed" and lines["data"] and 300 < at - cycle < 400
    why, _, _ = d.run_until(1 << ATN, 50)
    assert why == "limit"
    d.set_lines(atn=False)
    assert not d.lines["data"]
    why, end, lines = d.run_until()
    assert why == "changed" and lines["data"]
    why, end2, _ = d.run_until(limit=100_000)
    assert why == "halted" and d.halted
    assert d.run_until(limit=10)[0] == "halted"
    assert end2 > end and line_mask(["atn", "data"]) == 1 << ATN | 1 << DATA
    assert line_mask(3) == 3


def test_mechanism_counters_log_and_underruns():
    track = header_track()
    d = drive(disk=Disk({(0, 36): track}), trace=True)
    d.poke(0x1C00, 0x04)
    d.run(60_000)
    log = d.take_trace()["mech"]
    assert (log["kind"] == MECH_BYTE).sum() > 200
    syncs = log[log["kind"] == MECH_SYNC]
    assert (
        len(syncs) and (syncs["t1"] > syncs["t0"]).all() and syncs["value"].min() >= 10
    )
    d.poke(0x1C03, 0xFF)
    d.poke(0x1C0C, 0xCE)
    d.poke(0x1C01, 0x55)
    assert d.writing
    d.run(2_000)
    assert d.underruns > 0
    d.poke(0x1C0C, 0xEE)
    for k in range(40):
        d.poke(0x1C00, 0x04 | (3 - k) & 3)
        d.run(4_000)
    assert d.bumps > 0 and d.inner_stops == 0


def test_spindle_wander_moves_byte_times():
    def times(wander):
        d = drive(disk=Disk({(0, 36): header_track()}, wander=wander), trace=True)
        d.poke(0x1C00, 0x04)
        d.run(300_000)
        log = d.take_trace()["mech"]
        return log["t0"][log["kind"] == MECH_BYTE]

    plain, wobbly = times((0.0, 1.0)), times((6.0, 0.2))
    n = min(len(plain), len(wobbly))
    assert not np.allclose(plain[:n], wobbly[:n])
    assert drive(disk=Disk({}, wander=(1.0, 2.0))).disk().wander == (1.0, 2.0)
    with pytest.raises(ValueError):
        drive(disk=Disk({}, wander=(1.0, 0.0)))


FAST = """
  LDA #$26
  STA $1803
  LDA #$20
  STA $1801
  RTS
"""


def test_the_1571_switches_to_2_mhz_and_back_reading_the_disk():
    disk = Disk({(0, 36): header_track()})
    slow = drive("1571", disk=disk)
    slow.poke(0x1803, 0x26)
    slow.poke(0x1801, 0x00)
    slow.poke(0x1C00, 0x04)
    slow.run(300_000)
    run_code(slow, READ_AFTER_SYNC)
    fast = drive("1571", disk=disk)
    fast.poke(0x1C00, 0x04)
    run_code(fast, FAST)
    assert fast.hz == 2_000_000
    fast.run(600_000)
    run_code(fast, READ_AFTER_SYNC)
    assert fast.read(0x0400, 10) == slow.read(0x0400, 10)
    assert gcr.gcr_decode(gcr.raw_bits(fast.read(0x400, 10))) == HEADER
    state = fast.save()
    fast.poke(0x1801, 0x00)
    assert fast.hz == 1_000_000
    fast.load(state)
    assert fast.hz == 2_000_000
    fast.reset()
    assert fast.hz == 1_000_000


@pytest.fixture(scope="module", name="dos81")
def fixture_dos81():
    try:
        return roms.drive_rom("1581")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")


@pytest.mark.roms
def test_1581_dos_boots_with_the_bus_released(dos81, disk81):
    d = Drive("1581", unit=9, rom=dos81, disk=disk81)
    d.run(3_000_000)
    assert d.read(0x77, 2) == bytes([0x29, 0x49])
    assert all(d.lines[n] for n in ("atn", "clk", "data"))
    assert d.wd.motor and d.wd.violations > 0
