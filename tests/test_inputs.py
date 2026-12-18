"""Joysticks, RESTORE, the input schedule and the beam position, on each machine backend."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import inputs as vi
from vagrant_moses import memmap as mm
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program

from asm import place
from backends import every_backend

pytest.importorskip("jennings")

backend = every_backend()

ORG, OUT = 0x1000, 0xC000
A, SPACE = (1, 2), (7, 4)
SAMPLES = 24
SAMPLE = "".join(f"  LDA $DC00\n  STA ${OUT + k:04X}\n" for k in range(SAMPLES))
NMI_VECTOR = """
  LDA #<nmi
  STA $0318
  LDA #>nmi
  STA $0319
"""
NMI_COUNT = NMI_VECTOR + """loop: JMP loop
nmi: INC $C000
  RTI
"""
CIA2_NMI = """
  LDA #$00
  STA $DD04
  STA $DD05
  LDA #$81
  STA $DD0D
  LDA #$19
  STA $DD0E
"""


def _boot(src, ntsc=False):
    machine = Machine(ntsc=ntsc)
    machine.ram[OUT : OUT + SAMPLES] = bytes(SAMPLES)
    machine.ram[0x2000] = 0x40
    machine.ram[0x0318:0x031A] = b"\x00\x20"
    labels = place(machine.ram, src, ORG)
    return machine, machine.reset(ORG), labels


def _events(machine, name):
    return [cycle for cycle, event in machine.events if event == name]


# --- joysticks -----------------------------------------------------------------


def test_joysticks_pull_their_port_lines_low():
    machine = Machine()
    assert machine.joystick == (0, 0)
    machine.set_joystick(2, vi.JOY_UP | vi.JOY_FIRE)
    machine.set_joystick(1, vi.JOY_RIGHT)
    assert machine.joystick == (vi.JOY_RIGHT, 0x11)
    assert machine.io_read(0xDC00) == 0xEE
    assert machine.io_read(0xDC01) == 0xF7
    machine.io_write(0xDC02, 0xFF)
    machine.io_write(0xDC00, 0xFF)
    assert machine.io_read(0xDC00) == 0xEE
    machine.io_write(0xDC00, 0x7F)
    assert machine.io_read(0xDC00) == 0x6E
    assert machine.io_read(0xDD00) == 0xFF and machine.io_read(0xDD01) == 0xFF
    machine.set_joystick(2, 0)
    assert machine.io_read(0xDC00) == 0x7F


def test_a_joystick_line_drives_the_keyboard_matrix():
    machine = Machine()
    machine.set_key(*A, True)
    machine.set_key(*SPACE, True)
    assert machine.io_read(0xDC01) == 0xFF
    machine.set_joystick(2, vi.JOY_DOWN)
    assert machine.io_read(0xDC01) == 0xFB
    assert machine.io_read(0xDC00) == 0xFD
    machine.set_joystick(2, 0)
    machine.set_joystick(1, vi.JOY_FIRE)
    assert machine.io_read(0xDC00) == 0x7F
    assert machine.io_read(0xDC01) == 0xEF
    machine.io_write(0xDC03, 0xFF)
    machine.io_write(0xDC01, 0xFB)
    assert machine.io_read(0xDC00) == 0x7D
    machine.io_write(0xDC0E, 0x02)
    machine.set_joystick(1, 0x1F)
    assert machine.io_read(0xDC01) & 0x1F == 0
    machine.release_all()
    machine.set_joystick(1, 0)
    assert machine.io_read(0xDC00) == 0xFF


@pytest.mark.parametrize("port, bits", [(0, 1), (3, 1), (1, 0x20), (2, -1)])
def test_set_joystick_refuses_a_bad_port_or_bits(port, bits):
    with pytest.raises(ValueError):
        Machine().set_joystick(port, bits)


# --- RESTORE -------------------------------------------------------------------


def test_restore_raises_one_nmi_per_press():
    machine, start, _ = _boot(NMI_COUNT)
    machine.run(start + 100)
    now = machine.cycle
    machine.set_restore(True)
    machine.run(now + 1000)
    assert _events(machine, "nmi") == [now]
    assert len(_events(machine, "nmi_entry")) == 1 and machine.ram[OUT] == 1
    machine.set_restore(True)
    machine.run(now + 2000)
    machine.set_restore(False)
    machine.run(now + 3000)
    assert machine.ram[OUT] == 1
    machine.set_restore(True)
    machine.run(now + 4000)
    assert machine.ram[OUT] == 2 and len(_events(machine, "nmi")) == 2


def test_restore_gives_no_nmi_while_cia2_holds_the_line():
    machine, start, _ = _boot(NMI_VECTOR + CIA2_NMI + NMI_COUNT)
    machine.run(start + 1000)
    assert len(_events(machine, "nmi")) == 1 and machine.ram[OUT] == 1
    machine.set_restore(True)
    machine.set_restore(False)
    machine.run(machine.cycle + 1000)
    assert len(_events(machine, "nmi")) == 1 and machine.ram[OUT] == 1
    machine.io_read(0xDD0D)
    machine.run(machine.cycle + 10)
    machine.set_restore(True)
    machine.run(machine.cycle + 1000)
    assert len(_events(machine, "nmi")) == 2 and machine.ram[OUT] == 2


def test_cia2_gives_no_nmi_while_restore_is_held():
    machine, start, _ = _boot(NMI_COUNT)
    machine.run(start + 100)
    machine.set_restore(True)
    machine.run(machine.cycle + 1000)
    assert machine.ram[OUT] == 1
    for addr, value in ((0xDD04, 0), (0xDD05, 0), (0xDD0D, 0x81), (0xDD0E, 0x19)):
        machine.io_write(addr, value)
    machine.run(machine.cycle + 1000)
    assert len(_events(machine, "nmi")) == 1 and machine.ram[OUT] == 1
    machine.set_restore(False)
    machine.run(machine.cycle + 1000)
    assert machine.ram[OUT] == 1
    machine.io_read(0xDD0D)
    machine.io_write(0xDD0E, 0x19)
    machine.run(machine.cycle + 1000)
    assert len(_events(machine, "nmi")) == 2 and machine.ram[OUT] == 2


def test_restore_and_joysticks_survive_clone():
    machine, start, _ = _boot(NMI_VECTOR + CIA2_NMI + NMI_COUNT)
    machine.run(start + 1000)
    machine.set_restore(True)
    machine.set_joystick(2, 3)
    twin = machine.clone()
    assert twin.joystick == (0, 3)
    twin.io_read(0xDD0D)
    twin.run(twin.cycle + 10)
    twin.io_write(0xDD0E, 0x19)
    twin.run(twin.cycle + 1000)
    assert twin.ram[OUT] == 1 and _events(twin, "nmi") == _events(machine, "nmi")
    twin.set_restore(False)
    twin.io_read(0xDD0D)
    twin.run(twin.cycle + 10)
    twin.io_write(0xDD0E, 0x19)
    twin.run(twin.cycle + 1000)
    assert twin.ram[OUT] == 2


# --- the input schedule --------------------------------------------------------


def _samples(machine, start):
    machine.run(start + 8 * SAMPLES + 10)
    return list(machine.ram[OUT : OUT + SAMPLES])


@pytest.mark.parametrize("k", [0, 1, 7, 20])
def test_a_scheduled_joystick_is_seen_from_its_cycle_on(k):
    machine, start, _ = _boot(SAMPLE)
    read = start + 3 + 8 * k
    twin = machine.clone()
    machine.schedule_inputs([(read, "joy", 2, vi.JOY_FIRE)])
    twin.schedule_inputs([(read + 1, "joy", 2, vi.JOY_FIRE)])
    assert machine.inputs == [(read, "joy", 2, vi.JOY_FIRE)]
    assert _samples(machine, start) == [0xFF] * k + [0xEF] * (SAMPLES - k)
    assert _samples(twin, start) == [0xFF] * (k + 1) + [0xEF] * (SAMPLES - k - 1)
    assert machine.inputs == [] and machine.joystick == (0, vi.JOY_FIRE)


def test_a_schedule_acts_as_a_host_call_at_its_cycle():
    machine, start, _ = _boot(SAMPLE)
    twin = machine.clone()
    at = start + 3 + 8 * 5
    machine.schedule_inputs(
        [(at, "joy", 2, 1), (at + 16, "joy", 2, 3), (at + 16, "joy", 2, 7)]
    )
    twin.run(at)
    twin.set_joystick(2, 1)
    twin.run(at + 16)
    twin.set_joystick(2, 7)
    assert _samples(machine, start) == _samples(twin, start)


def test_scheduled_keys_and_restore_land_on_their_cycles():
    src = "  LDA #$FF\n  STA $DC02\n  LDA #$00\n  STA $DC00\n"
    machine, start, _ = _boot(src + SAMPLE.replace("$DC00", "$DC01"))
    first = start + 12 + 3
    machine.schedule_inputs(
        [
            (first + 8 * 2, "key", *A, True),
            (first + 8 * 4, "key", *A, False),
            (first + 8 * 6, "restore", True),
        ]
    )
    out = _samples(machine, start)
    assert out[:6] == [0xFF, 0xFF, 0xFB, 0xFB, 0xFF, 0xFF]
    assert _events(machine, "nmi") == [first + 8 * 6]


def test_a_schedule_survives_clone_and_clear():
    machine, start, _ = _boot(SAMPLE)
    at = start + 3 + 8 * 9
    machine.schedule_inputs([(at, "joy", 2, 1), (at + 100, "restore", True)])
    machine.run(start + 20)
    twin = machine.clone()
    assert twin.inputs == machine.inputs
    assert _samples(twin, start) == _samples(machine, start)
    other = machine.clone()
    other.clear_inputs()
    assert other.inputs == []


def test_an_input_for_a_cycle_already_run_applies_at_the_next():
    machine, start, _ = _boot(SAMPLE)
    machine.run(start + 4)
    machine.schedule_inputs([(start, "joy", 2, 1)])
    machine.run(start + 5)
    assert machine.inputs == [] and machine.joystick == (0, 1)


def test_scheduled_inputs_apply_under_a_driver_program():
    machine, start, labels = _boot(SAMPLE + "done: JMP done\n")
    machine.schedule_inputs([(start + 3 + 8 * 3, "joy", 2, 4)])
    machine.run_program(Program(10_000).run_to(labels["done"]))
    assert list(machine.ram[OUT : OUT + 5]) == [0xFF, 0xFF, 0xFF, 0xFB, 0xFB]


@pytest.mark.parametrize(
    "event",
    [
        (0, "mouse"),
        (0, "key", 8, 0, True),
        (0, "key", 1, 2),
        (0, "joy", 3, 1),
        ("0", "restore", True),
        (True, "restore", True),
        (0,),
    ],
)
def test_schedule_inputs_refuses_a_bad_event(event):
    machine = Machine()
    with pytest.raises(ValueError):
        machine.schedule_inputs([event])
    assert machine.inputs == []


def test_inputs_list_normalised_events_in_order():
    machine = Machine()
    machine.schedule_inputs([(9, "restore", 1), (np.int64(3), "key", 1, 2, 0)])
    machine.schedule_inputs([(3, "joy", 1, 0x1F)])
    assert machine.inputs == [
        (3, "key", 1, 2, False),
        (3, "joy", 1, 0x1F),
        (9, "restore", True),
    ]


# --- the beam ------------------------------------------------------------------


def _video(ntsc):
    return mm.video(ntsc)


@pytest.mark.parametrize("ntsc", [False, True])
def test_frame_zero_holds_cycle_zero(ntsc):
    machine = Machine(ntsc=ntsc)
    video = _video(ntsc)
    assert machine.beam(0) == (0, video.lines - 1, 0)
    assert machine.cycle_of(1, 0, 0) == video.cycles_per_line
    machine.reset(ORG)
    assert machine.beam(0) == (0, video.lines - 1, 0)
    assert machine.beam(-1) == (0, video.lines - 2, video.cycles_per_line - 1)


@pytest.mark.parametrize("ntsc", [False, True])
def test_the_beam_line_is_what_the_raster_registers_read(ntsc):
    machine, start, _ = _boot("l: JMP l\n", ntsc=ntsc)
    video = _video(ntsc)
    rng = np.random.default_rng(7)
    edge = machine.cycle_of(machine.beam(start)[0] + 2, 0, 0) + np.arange(-3, 3)
    cycles = np.concatenate(
        [start + rng.integers(0, 3 * video.cycles_per_frame, 40), edge]
    )
    for cycle in sorted(int(c) for c in cycles):
        frame, line, line_cycle = machine.beam(cycle)
        assert machine.cycle_of(frame, line, line_cycle) == cycle
        machine.run(cycle + 1)
        raster = machine.io_read(0xD012) | (machine.io_read(0xD011) & 0x80) << 1
        assert raster == (video.lines - 1 if (line, line_cycle) == (0, 0) else line)
        assert machine.vic.line_cycle == line_cycle


@pytest.mark.parametrize("ntsc", [False, True])
def test_beam_vectorises(ntsc):
    machine, start, _ = _boot("l: JMP l\n", ntsc=ntsc)
    cycles = start + np.arange(-5000, 50000, 97)
    frame, line, line_cycle = machine.beam(cycles)
    assert [machine.beam(int(c)) for c in cycles] == list(
        zip(frame.tolist(), line.tolist(), line_cycle.tolist())
    )
    assert np.array_equal(machine.cycle_of(frame, line, line_cycle), cycles)
    assert machine.beam(np.int64(start)) == machine.beam(start)
    with pytest.raises(ValueError):
        machine.cycle_of(frame, line + _video(ntsc).lines, line_cycle)
    with pytest.raises(ValueError):
        machine.cycle_of(0, 0, _video(ntsc).cycles_per_line)


def test_running_keeps_the_frame_numbering():
    machine, start, _ = _boot("l: JMP l\n")
    future = start + 123456
    before = machine.beam(future)
    machine.run(start + 50000)
    assert machine.beam(future) == before
    assert machine.clone().beam(future) == before


@pytest.mark.parametrize("ntsc", [False, True])
def test_seed_beam_rebases_the_frames(ntsc):
    machine, start, _ = _boot("l: JMP l\n", ntsc=ntsc)
    machine.run(start + 1000)
    now = machine.cycle
    before = machine.beam(now)[0]
    machine.vic.seed_beam(100, 20)
    frame, line, line_cycle = machine.beam(now)
    assert (line, line_cycle) == (100, 20) and abs(frame - before) <= 1
    assert machine.beam(now - 1)[1:] == (100, 19)
    machine.run(now + 1)
    assert machine.io_read(0xD012) == 100 and machine.vic.line_cycle == 20
    assert machine.beam(now) == (frame, line, line_cycle)
