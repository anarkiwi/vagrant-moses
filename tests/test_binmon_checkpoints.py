"""Native bus stops and binary monitor checkpoint records."""

import struct

import pytest

from vagrant_moses import machine as vm
from vagrant_moses._checkpoints import Checkpoints

from test_drive_stops import _machine

pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="native monitor required")


def _condition(points, key, expr):
    points.command(0x22, key + bytes([len(expr)]) + expr)


def test_range_toggle_condition_and_overlapping_temporary():
    machine = _machine(roms=())
    points = Checkpoints(machine)
    body = struct.pack("<HHBBBB", 0x1000, 0x1FFF, 0, 0, 4, 0)
    _, info = points.command(0x12, body)[0]
    key = info[:4]
    assert not machine.breakpoints()
    points.command(0x15, key + b"\1")
    _condition(points, key, b"A == $55")
    machine.mpu.a = 0
    machine.run(machine.cycle + 100)
    assert machine.last_stop.pc > 0x1000
    assert points.hit(machine.last_stop) == (False, [])
    machine.mpu.a = 0x55
    machine.ram[0x2000] = 0x42
    temp = points.command(0x12, struct.pack("<HHBBBB", 0x1000, 0x1FFF, 1, 1, 4, 1))[0][
        1
    ][:4]
    _condition(points, temp, b"@(0x2000) == $42")
    machine.run(machine.cycle + 100)
    suspend, events = points.hit(machine.last_stop)
    assert suspend and [event[:5] for event in events] == [key + b"\1", temp + b"\1"]
    assert len(machine.breakpoints()) == 1
    machine.run(machine.cycle + 100)
    suspend, events = points.hit(machine.last_stop)
    assert not suspend and len(events) == 1
    info = points.command(0x11, key)[0][1]
    assert info[13:17] == struct.pack("<I", 2)
    assert points.command(0x14, b"") == [(0x11, info), (0x14, struct.pack("<I", 1))]
    points.command(0x13, key)
    assert not machine.breakpoints()
    with pytest.raises(LookupError):
        points.command(0x11, temp)


def test_drive_store_and_silent_count():
    machine = _machine()
    points = Checkpoints(machine)
    body = struct.pack("<HHBBBBB", 0x400, 0x401, 0, 1, 6, 0, 2)
    key = points.command(0x12, body + b"\1")[0][1][:4]
    _condition(points, key, b"PC == $c003")
    machine.run(machine.cycle + 100)
    assert machine.last_stop.unit == 9 and machine.last_stop.addr == 0x401
    assert points.hit(machine.last_stop) == (False, [])
    assert points.command(0x11, key)[0][1][13] == 1
    points.close()
    assert not machine.drive_breakpoints(9) and not machine.drive_watchpoints(9)


def test_bad_checkpoint_and_condition():
    machine = _machine(roms=())
    points = Checkpoints(machine)
    body = struct.pack("<HHBBBB", 0, 65535, 1, 1, 1, 0)
    with pytest.raises(KeyError):
        points.command(0x12, body + b"\1")
    with pytest.raises(ValueError):
        points.command(0x12, body[:6])
    key = points.command(0x12, body)[0][1][:4]
    for expr in (b"X ==", b"@($10000)==0"):
        with pytest.raises(ValueError):
            _condition(points, key, expr)
    assert not points.command(0x11, key)[0][1][21]
    points.close()
    assert not machine.watchpoints()
