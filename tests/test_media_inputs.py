"""Cycle-exact cartridge and datasette events across checkpoints."""

import pytest

from vagrant_moses import kernal, tape
from vagrant_moses.machine import Machine, NATIVE

from test_cartridge import _freezer, _run
from test_tape_kernal import BODY, PRG, _readies, _until_ready

native = pytest.mark.skipif(not NATIVE, reason="native media controls")


@native
def test_freeze_replays_at_the_same_cycle_as_a_live_press():
    m = _run(_freezer(), "main: INC $0400\n  JMP main\n", ram={0x402: 0})
    live = m.clone()
    at = m.cycle + 113
    m.schedule_inputs([(at, "freeze")])
    assert m.inputs == [(at, "freeze")] and m.digest() != live.digest()
    replay = m.clone()
    live.run(at)
    live.cartridge_freeze()
    live.run(at + 2000)
    for machine in (m, replay):
        machine.run(at + 2000)
        assert machine.ram[0x402] == 1
        assert machine.digest() == live.digest()


@native
def test_tape_controls_keep_order_and_motion():
    m = Machine(backend="native")
    m.ram[0x800:0x803] = bytes.fromhex("4c 00 08")
    start = m.reset(0x800)
    m[1] = 0x17
    m.insert_tape([50] * 10)
    events = [
        (start, "tape", "record"),
        (start + 10, "tape", "forward"),
        (start + 20, "tape", "rewind"),
        (start + 30, "tape", "seek", 2),
        (start + 30, "tape", "play"),
        (start + 151, "tape", "stop"),
    ]
    m.schedule_inputs(events)
    assert m.inputs == events
    replay = m.clone()
    m.run(start + 1)
    assert m.tape_button == "record"
    m.run(start + 11)
    assert m.tape_position == 10
    m.run(start + 21)
    assert m.tape_position == 0
    m.run(start + 200)
    replay.run(start + 200)
    assert m.tape_position == 4 and m.tape_button == "stop"
    assert not m.inputs and m.digest() == replay.digest()


@native
@pytest.mark.roms
def test_replay_play_after_load(real):
    m = kernal.boot(Machine(roms=real, backend="native"))
    pulses = tape.kernal_tape(PRG, b"REPLAY", leader=4000, data_leader=1500)
    m.insert_tape(tape.write_tap(pulses))
    before = _readies(m)
    typed = kernal.type(m, 'LOAD"",1,1\r')
    m.schedule_inputs([(typed + 2 * kernal.jiffy(m), "tape", "play")])
    replay = m.clone()
    replay.run(_until_ready(m, before))
    for machine in (m, replay):
        assert bytes(machine.ram[0xC000 : 0xC000 + len(BODY)]) == BODY
    assert m.digest() == replay.digest()


@pytest.mark.parametrize(
    "args", [("freeze", True), ("tape",), ("tape", "bad"), ("tape", "seek", -1)]
)
def test_malformed_controls_are_atomic(args):
    m = Machine()
    with pytest.raises(ValueError):
        m.schedule_inputs([(1, "restore", True), (2, *args)])
    assert not m.inputs


def test_python_backend_rejects_media_controls_before_scheduling():
    m = Machine(backend="python")
    with pytest.raises(NotImplementedError):
        m.schedule_inputs([(1, "restore", True), (2, "freeze")])
    assert not m.inputs
