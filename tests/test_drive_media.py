"""Halts in run_until, the 1571 track 0 sensor's edge, swapping GCR media and tracks
mid-run, CPU reads with side effects, and the WD1772 constants against nybulah's."""

from __future__ import annotations

import numpy as np
import pytest

import gcr
from asm import assemble
from test_drive import (
    CODE,
    HEADER,
    READ_AFTER_SYNC,
    drive,
    header_track,
    nop_rom,
    run_code,
)
from vagrant_moses import wd1772
from vagrant_moses.drive import (
    MECH_BYTE,
    SENSOR_EDGE,
    SENSOR_EDGES,
    SENSOR_STUCK_OFF,
    SENSOR_STUCK_ON,
    Disk,
    Drive,
    Drives,
    MfmDisk,
    Track,
)

LOOP = bytes([0xEA] * 4 + [0xA2, 0x00, 0xCA, 0xD0, 0xFD, 0x60])
NOISE = np.random.default_rng(7).integers(0, 256, 0x4000, np.uint8).tobytes()


def test_a_call_after_a_halt_runs_to_its_own_halt():
    d = Drive("1541", rom=NOISE)
    d.write(0x300, LOOP)
    ends = []
    for _ in range(3):
        d.call(0x300)
        why, cycle, _ = d.run_until((), 300_000)
        assert why == "halted" and d.pc == 0xFFF0
        ends.append(cycle)
    assert ends[1] - ends[0] == ends[2] - ends[1] == ends[0]
    d.call(0x300)
    assert d.run_until("clk", 300_000)[0] == "halted"


def test_halting_by_hand_before_a_call_leaves_no_change_behind():
    d = Drive("1541", rom=NOISE)
    d.halted = True
    d.write(0x300, LOOP)
    d.call(0x300)
    assert d.run_until((), 1_000_000)[0] == "halted" and d.pc == 0xFFF0


def test_drives_stop_on_a_halt_and_not_on_the_resume():
    a, b = Drive("1541", rom=NOISE), Drive("1571", unit=9, rom=bytes(0x8000))
    b.write(0x300, LOOP)
    bus = Drives([a, b])
    for _ in range(2):
        b.call(0x300)
        assert bus.run_until((), 300_000)[0] == "halted" and b.halted
    a.write(0x300, LOOP)
    a.call(0x300)
    b.call(0x300)
    assert bus.run_until((), 300_000)[0] == "halted"
    assert bus.run_until((), 300_000)[0] == "halted" and a.halted and b.halted


CLK_PULSE = """
  LDA #$08
  STA $1800
  LDA #$00
  STA $1800
  RTS
"""


def test_an_empty_mask_stops_only_on_halt_or_the_limit():
    d = drive()
    d.write(CODE, assemble(CLK_PULSE, CODE)[0])
    d.call(CODE)
    assert d.run_until("clk")[0] == "changed"
    d.call(CODE)
    assert d.run_until(())[0] == "halted"
    d.call(CODE)
    assert d.run_until((), 3)[0] == "limit"


def track0(d) -> bool:
    return not d.peek(0x1801) & 0x01


@pytest.mark.parametrize("edge", [*SENSOR_EDGES, SENSOR_STUCK_ON, SENSOR_STUCK_OFF])
def test_the_1571_sensor_covers_halftracks_up_to_its_edge(edge):
    d = drive("1571", sensor_edge=edge)
    covered = []
    for ht in range(85):
        d.halftrack = ht
        covered.append(track0(d))
    assert covered == [ht <= edge for ht in range(85)]
    d.halftrack = 0
    again = Drive("1571", rom=nop_rom("1571"))
    again.load(d.save())
    assert again.sensor_edge == edge and track0(again) == (edge >= 0)


def test_the_sensor_edge_defaults_and_checks_its_range():
    assert SENSOR_EDGES[-1] == SENSOR_EDGE == drive("1571").sensor_edge
    assert (SENSOR_STUCK_ON, SENSOR_STUCK_OFF) == (84, -1)
    for bad in (SENSOR_STUCK_ON + 1, SENSOR_STUCK_OFF - 1):
        with pytest.raises(ValueError):
            drive("1571", sensor_edge=bad)
    d = drive()
    d.halftrack = 0
    assert not track0(d)


def read_header(d) -> bytes:
    run_code(d, READ_AFTER_SYNC)
    return d.read(0x400, 10)


def test_insert_swaps_a_gcr_disk_mid_run():
    other = gcr.header_block(17, 9, b"ZZ")
    d = drive(disk=Disk({(0, 36): header_track()}))
    first = read_header(d)
    assert first == np.packbits(gcr.gcr_bits(HEADER))[:10].tobytes()
    d.insert(Disk({(0, 36): header_track(other)}, write_protect=True))
    assert read_header(d) != first and not d.peek(0x1C00) & 0x10
    assert d.disk().write_protect and d.halftrack == 36
    d.insert({(0, 36): header_track()})
    assert read_header(d) == first
    with pytest.raises(ValueError):
        d.insert(MfmDisk())
    with pytest.raises(ValueError):
        d.insert(None)
    with pytest.raises(ValueError):
        d.insert(Disk(rpm=0.0))
    with pytest.raises(ValueError):
        Drive("1581", rom=bytes(0x8000)).insert(Disk())


def bytes_read(d, cycles):
    """The read chain's bytes over ``cycles``: (media times, values)."""
    d.run(cycles)
    mech = d.take_trace()["mech"]
    mech = mech[mech["kind"] == MECH_BYTE]
    return mech["t0"], mech["value"]


def rotations(pattern: int) -> set:
    return {((pattern << k | pattern >> (8 - k)) & 0xFF) for k in range(8)}


def test_set_track_replaces_cells_under_the_turning_head():
    n = gcr.track_cells(18)
    a, b = np.resize(gcr.raw_bits([0x55]), n), np.resize(gcr.raw_bits([0x33]), n)
    d = drive(disk=Disk({(0, 36): a}), trace=True)
    d.poke(0x1C00, 0x04)
    t0, v0 = bytes_read(d, 20_000)
    d.set_track((0, 36), Track(b))
    t1, v1 = bytes_read(d, 20_000)
    times = np.concatenate((t0, t1))
    assert set(v0.tolist()) <= rotations(0x55)
    assert set(v1[1:].tolist()) <= rotations(0x33) and len(set(v1[1:].tolist())) == 1
    assert np.ptp(np.diff(times)) < 1e-6 and d.halftrack == 36
    assert np.array_equal(d.disk().tracks[(0, 36)].cells, b)
    again = drive(disk=Disk({(0, 36): a}))
    again.load(d.save())
    assert np.array_equal(again.disk().tracks[(0, 36)].cells, b)
    d.set_track((1, 20), np.ones(100))
    assert d.disk().tracks[(1, 20)].cells.all()
    for key, cells in (((2, 0), b), ((0, 85), b), ((0, 0), [])):
        with pytest.raises(ValueError):
            d.set_track(key, Track(cells))


def test_cpu_read_has_a_register_side_effects_and_peek_none():
    d = drive(disk=Disk({(0, 36): header_track()}))
    d.poke(0x1C00, 0x04)
    d.run(2_000)
    assert d.peek(0x1C0D) & 0x02 and d.peek(0x1C0D) & 0x02
    d.cpu_read(0x1C01)
    assert not d.peek(0x1C0D) & 0x02
    d.poke(0x0010, 0x5A)
    assert d.cpu_read(0x0010) == 0x5A


#: nybulah's ``simwd`` definitions, as it writes them.
SIMWD = {
    "CPU_HZ": 2_000_000,
    "MFM_BPS": 250_000,
    "INDEX_FRACTION": 0.02,
    "SETTLE": 15 * 2_000_000 // 1000,
    "BUSY_VALID": 24 * 2_000_000 // 1_000_000,
    "STATUS_VALID": 32 * 2_000_000 // 1_000_000,
    "EARLY": 16 * 2_000_000 // 1_000_000,
    "FORCE_GAP": 16 * 2_000_000 // 1_000_000,
    "DIR_SETUP": 24 * 2_000_000 // 1_000_000,
    "DRQ_WINDOW": 41,
    "WSEC_DRQ": 2,
    "WSEC_GAP": 22,
    "WSEC_LD": 2 + 9,
    "WT_FIRST": 3,
    "IP_LIMIT": 6,
    "SPINUP_IP": 6,
    "MO_IDLE_IP": 9,
    "DAM_WINDOW": 43,
    "OUTER_STOP": -1,
    "INNER_STOP": 83,
    "CYLINDERS": 84,
    "PA_SIDE": 0x01,
    "PA_RDY": 0x02,
    "PA_MOTOR": 0x04,
    "PA_CHNG": 0x80,
    "MARK": 1,
    "WEAK": 2,
    "T0_OK": 0,
    "T0_NEVER": 1,
    "T0_ALWAYS": 2,
    **{k: 1 << i for i, k in enumerate("BUSY DRQ LD CRCE RNF RT WPROT MO".split())},
    "IP": 0x02,
    "T0": 0x04,
    "SU": 0x20,
}


def test_wd1772_constants_are_simwd_values_from_the_core():
    for name, value in SIMWD.items():
        assert getattr(wd1772, name) == value == wd1772.NAMED[name], name
    steps = np.array([[6, 12, 2, 3], [6, 12, 20, 30]]) * (2_000_000 // 1000)
    assert np.array_equal(wd1772.STEP_CYCLES, steps)
    assert wd1772.BUSY_MIN == wd1772.STATUS_VALID - wd1772.BUSY_VALID
    assert wd1772.RA_TAIL == 8 * wd1772.CPU_HZ // wd1772.MFM_BPS * 8
