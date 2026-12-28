"""vagrant_moses.freerun's input schedule: keys and joysticks pressed at cycles of a run, kept by
every clone, fork and replay the run makes."""

import pytest
from progs import assemble

from vagrant_moses import freerun
from vagrant_moses import inputs as vin
from vagrant_moses import roms as vroms

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

# Waits for A (keyboard row 1, column 2), then copies a border store to $C200 and runs it.
KEY = """
.org $C000
start:
  SEI
  LDA #$FF
  STA $DC02
  LDA #$00
  STA $DC03
  LDA #$FD
  STA $DC00
wait:
  LDA $DC01
  AND #$04
  BNE wait
  LDX #7
copy:
  LDA body,X
  STA $C200,X
  DEX
  BPL copy
  JMP $C200
body:
  .byte $A9, $02, $8D, $20, $D0, $4C, $05, $C2
end:
"""
PRESS = 30_000
BORDER = (0xC202, True)


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


def _key():
    img, labels = assemble(KEY, 0xC000)
    return img, labels, [(0xC000, labels["end"])]


def _press(start=PRESS):
    return vin.key_events(vin.petscii("A"), start, 2_000, 0)


def test_a_key_press_releases_the_wait(roms):
    img, labels, segments = _key()
    f = freerun.run(img, 0xC000, 4, segments, roms, inputs=_press())
    assert f.accesses[BORDER] == [0xD020] and f.writes[0xD020] == [2]
    assert labels["wait"] in f.starts and 0xC200 in f.starts
    idle = freerun.run(img, 0xC000, 4, segments, roms)
    assert BORDER not in idle.accesses and 0xD020 not in idle.writes
    assert 0xC200 not in idle.starts
    late = freerun.run(
        img, 0xC000, 1, segments, roms, inputs=_press(2 * freerun.frame_cycles())
    )
    assert BORDER not in late.accesses


def test_stages_cut_where_the_key_lets_the_copy_run(roms):
    img, _, segments = _key()
    st = freerun.stages(img, 0xC000, 4, segments, roms, inputs=_press())
    assert [s.pc for s in st] == [0xC000, 0xC200]
    assert PRESS < st[1].cycle < PRESS + 2_000 and st[1].state.pc == 0xC200
    assert BORDER not in st[0].facts.accesses and st[1].facts.accesses[BORDER] == [
        0xD020
    ]
    assert [s.pc for s in freerun.stages(img, 0xC000, 4, segments, roms)] == [0xC000]


def test_inputs_are_deterministic_and_kept_by_clones(roms):
    img, _, segments = _key()
    a = freerun.run(img, 0xC000, 3, segments, roms, inputs=_press())
    b = freerun.run(img, 0xC000, 3, segments, roms, inputs=_press())
    assert a.to_dict() == b.to_dict() and a.io_beams == b.io_beams
    hit, end = freerun.states(
        img, 0xC000, 3, segments, ["pc=$C200", "end"], roms, inputs=_press()
    )
    assert PRESS < hit.cycle < PRESS + 2_000 and end.vic[0x20] & 0x0F == 2
    w = freerun.who_writes(
        img, 0xC000, 3, 0xC200, 0xC207, segments, roms=roms, inputs=_press()
    )
    assert sorted(w.last) == list(range(0xC200, 0xC208))
    assert all(PRESS < v["cycle"] < hit.cycle for v in w.last.values())
    none = freerun.who_writes(img, 0xC000, 3, 0xC200, 0xC207, segments, roms=roms)
    assert not none.last and not none.log


def test_resume_counts_inputs_from_the_resumed_cycle(roms):
    img, _, _ = _key()
    regs = {"pc": 0xC000}
    f = freerun.resume(img, regs, 2, roms, inputs=_press(5_000))
    assert f.accesses[BORDER] == [0xD020]
    (hit,) = freerun.states(
        img, regs, 2, at=["pc=$C200"], roms=roms, inputs=_press(5_000)
    )
    assert 5_000 < hit.cycle < 7_000
    early = freerun.resume(
        img, regs, 2, roms, inputs=_press(5 * freerun.frame_cycles())
    )
    assert BORDER not in early.accesses


def test_play_schedules_the_inputs_per_song(roms):
    """The play routine stores port 2's lines each frame; fire is held from frame 2."""
    img, labels = assemble(
        """
.org $1000
init:
  RTS
play:
  LDA $DC00
  STA $1100
  RTS
""",
        0x1000,
    )
    segments = [(0x1000, labels["play"] + 7)]
    entries = ((labels["init"], 0x37), (labels["play"], 0x37))
    fire = [(2 * freerun.frame_cycles(), "joy", 2, vin.JOY_FIRE)]
    held = freerun.play(img, segments, entries, [1, 2], 5, roms, inputs=fire)
    free = freerun.play(img, segments, entries, [1, 2], 5, roms)
    assert all(v & vin.JOY_FIRE for v in free.writes[0x1100])
    assert {v & vin.JOY_FIRE for v in held.writes[0x1100]} == {0, vin.JOY_FIRE}


def test_inputs_before_the_start_are_refused(roms):
    img, _, segments = _key()
    with pytest.raises(ValueError):
        freerun.run(img, 0xC000, 1, segments, roms, inputs=[(-1, "joy", 2, 0)])
    with pytest.raises(ValueError):
        freerun.run(img, 0xC000, 1, segments, roms, inputs=[(1, "mouse", 2, 0)])
