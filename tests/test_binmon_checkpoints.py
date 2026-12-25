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
    assert points.hit(machine.last_stop) == []
    machine.mpu.a = 0x55
    machine.ram[0x2000] = 0x42
    temp = points.command(0x12, struct.pack("<HHBBBB", 0x1000, 0x1FFF, 1, 1, 4, 1))[0][
        1
    ][:4]
    _condition(points, temp, b"@(0x2000) == $42")
    machine.run(machine.cycle + 100)
    hits = points.hit(machine.last_stop)
    assert [point.stop for point, _ in hits] == [False, True]
    assert [info[:5] for _, info in hits] == [key + b"\1", temp + b"\1"]
    assert len(machine.breakpoints()) == 1
    machine.run(machine.cycle + 100)
    assert [point.stop for point, _ in points.hit(machine.last_stop)] == [False]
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
    assert [(p.silent, p.stop) for p, _ in points.hit(machine.last_stop)] == [
        (True, False)
    ]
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
    for expr in (b"X ==", b"@($10000)==0", b"@tape:($10)==0", b"@$10==0", b"@cpu:==0"):
        with pytest.raises(ValueError):
            _condition(points, key, expr)
    assert not points.command(0x11, key)[0][1][21]
    points.close()
    assert not machine.watchpoints()


@pytest.mark.parametrize(
    "expr,holds",
    [
        (b"@($2000) == $42", True),
        (b"@cpu:($2000) == $42", True),
        (b"@CPU:$2000 != 42", False),
        (b"@ram:(2000) >= $42", True),
        (b"@io:($d020) < $10", False),
        (b"@rom:$2000 == $43", False),
    ],
)
def test_a_condition_reads_memory_as_vice_names_it(expr, holds):
    machine = _machine(roms=())
    machine.ram[0x2000] = 0x42
    points = Checkpoints(machine)
    point = points.add(0x1000, 0x1FFF, True, True, 4, False, 0, False)
    points.condition(point.number, expr)
    machine.run(machine.cycle + 100)
    assert bool(points.hit(machine.last_stop)) == holds
    points.close()


def test_a_banked_condition_on_a_drive_checkpoint_reads_the_computer():
    machine = _machine()
    machine.ram[0x0400] = 0x99
    points = Checkpoints(machine)
    own = points.add(0xC000, 0xC000, True, True, 4, False, 1, False)
    computer = points.add(0xC000, 0xC000, True, True, 4, False, 1, False)
    points.condition(own.number, b"@($0400) == $99")
    points.condition(computer.number, b"@cpu:($0400) == $99")
    machine.run(machine.cycle + 100)
    assert [p.number for p, _ in points.hit(machine.last_stop)] == [computer.number]
    points.close()


def test_moved_checkpoints_arm_the_clone_and_keep_their_counts():
    machine = _machine(roms=())
    points = Checkpoints(machine)
    point = points.add(0x1000, 0x1FFF, False, True, 4, False, 0, False)
    off = points.add(0x2000, 0x2000, True, False, 2, False, 0, False)
    machine.run(machine.cycle + 100)
    points.hit(machine.last_stop)
    twin = machine.clone()
    moved = points.moved(twin)
    assert len(twin.breakpoints()) == 1 and not twin.watchpoints()
    assert moved.get(point.number).hits == 1 and moved.last == off.number
    twin.run(twin.cycle + 100)
    moved.hit(twin.last_stop)
    assert (moved.get(point.number).hits, points.get(point.number).hits) == (2, 1)
    assert moved.add(0, 0, False, False, 4, False, 0, False).number == off.number + 1
