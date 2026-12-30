"""vagrant_moses.freerun's disk drives: a program opening drive 8's command channel finds the drive
only when one is attached, in the run, each clone, fork and replay the run makes; the drive's own
CPU is traced in its own address space, code uploaded with M-W and run with M-E included, and
the drive's RAM and registers are part of each run state."""

import numpy as np
import pytest
from deity_informant_evidence.trace import Facts
from progs import assemble

from vagrant_moses import freerun, peripherals
from vagrant_moses import roms as vroms
from vagrant_moses.images.d64 import D64
from vagrant_moses.images.disks import to_disk

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(tuple(vroms.DEFAULT_ROMS) + ("dos1541",)),
    reason="the real C64 or 1541 ROMs are unavailable",
)

# CLOSE 15, READST to $C103; run from $C200 once the program has copied it there.
BODY = """
.org $C200
body:
  LDA #15
  JSR $FFC3
  JSR $FFB7
  STA $C103
closed:
  RTS
"""
# OPEN 15,8,15,"I", READST to $C100, then the body copied to $C200 and run.
OPEN = """
.org $C000
start:
  LDA #15
  LDX #8
  LDY #15
  JSR $FFBA
  LDA #1
  LDX #lo(name)
  LDY #hi(name)
  JSR $FFBD
  JSR $FFC0
  JSR $FFB7
status:
  STA $C100
  LDX #{last}
copy:
  LDA body,X
  STA $C200,X
  DEX
  BPL copy
  JMP $C200
name:
  .byte $49
body:
  .byte {body}
end:
"""
# Drive code at $0500: a store of {value} to {mark}, then back to the DOS.
DRIVE = """
.org $0500
upload:
  LDA #{value}
  STA {mark}
stored:
  RTS
"""
# OPEN 15,8,15,"M-W"+the drive code, CLOSE 15, OPEN 15,8,15,"M-E"+$0500, CLOSE 15.
UPLOAD = """
.org $C000
start:
  LDX #lo(mw)
  LDY #hi(mw)
  LDA #{mw_len}
  JSR command
  LDX #lo(me)
  LDY #hi(me)
  LDA #5
  JSR command
done:
  JMP done
command:
  JSR $FFBD
  LDA #15
  LDX #8
  LDY #15
  JSR $FFBA
  JSR $FFC0
  LDA #15
  JMP $FFC3
mw:
  .byte $4D, $2D, $57, $00, $05, {n}, {code}
me:
  .byte $4D, $2D, $45, $00, $05
end:
"""
FRAMES = 60
NOT_PRESENT = 0x80
DRIVE_ROM = 0xC000


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


@pytest.fixture(name="drives", scope="module")
def fixture_drives():
    blank = D64(np.zeros((683, 256), np.uint8))
    return [(8, "1541", to_disk("d64", blank, progress=False))]


def _open():
    body, run_at = assemble(BODY, 0xC200)
    code = body[0xC200 : run_at["closed"] + 1]
    src = OPEN.format(last=len(code) - 1, body=", ".join("$%02X" % b for b in code))
    img, labels = assemble(src, 0xC000)
    return img, dict(labels, **run_at), [(0xC000, labels["end"])]


def _upload(value=0xA5, mark=0x0580):
    drive, labels = assemble(
        DRIVE.format(value="$%02X" % value, mark="$%04X" % mark), 0x0500
    )
    code = drive[0x0500 : labels["stored"] + 1]
    src = UPLOAD.format(
        mw_len=6 + len(code), n=len(code), code=", ".join("$%02X" % b for b in code)
    )
    img, c64 = assemble(src, 0xC000)
    return img, labels, [(0xC000, c64["end"])]


def test_open_finds_the_drive_only_when_attached(roms, drives):
    img, _, segments = _open()
    f = freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert f.writes[0xC100] == [0] and f.writes[0xC103] == [0]
    bare = freerun.run(img, 0xC000, FRAMES, segments, roms)
    assert bare.writes[0xC100] == [NOT_PRESENT] and bare.writes[0xC103] == [NOT_PRESENT]
    assert not bare.drives and list(f.drives) == [8]
    d = f.drives[8]
    assert d.starts and all(s >= DRIVE_ROM for s in d.starts)
    assert all(p >= DRIVE_ROM for p, _ in d.edges) and set(d.fetches) == set(d.starts)
    assert set(d.entries.values()) == {"irq"} and all(p >= DRIVE_ROM for p in d.entries)
    assert any(a < 0x100 for a in d.writes) and any(
        0x200 <= a < 0x300 for a in d.writes
    )
    assert not (d.heights or d.banks or d.entry_beams or d.io_beams or d.drives)
    again = freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert again.to_dict() == f.to_dict() and again.io_beams == f.io_beams


def test_uploaded_drive_code_is_traced_in_the_drive_space(roms, drives):
    img, labels, segments = _upload()
    f = freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives)
    d = f.drives[8]
    ran = [labels["upload"], labels["upload"] + 2, labels["stored"]]
    assert set(ran) <= set(d.starts) and set(ran) <= set(d.fetches)
    assert d.fetches[labels["upload"]] == [0xA9] and 0xA5 in d.writes[0x0580]
    assert d.accesses[(labels["upload"] + 2, True)] == [0x0580]
    assert any(p == labels["stored"] and q >= DRIVE_ROM for p, q in d.edges)
    assert not any(labels["upload"] <= s <= labels["stored"] for s in f.starts)


def test_drive_facts_round_trip_and_union():
    a = Facts(starts=[1], drives={8: Facts(starts=[0xC000], writes={2: [1]})})
    b = Facts(
        starts=[2], drives={8: Facts(starts=[0xC001], writes={2: [3]}), 9: Facts([5])}
    )
    assert Facts.from_dict(a.to_dict()) == a and "drives" not in Facts([1]).to_dict()
    assert not Facts.from_dict(Facts([1]).to_dict()).drives
    u = a.union(b)
    assert u.drives[8].starts == [0xC000, 0xC001] and u.drives[8].writes == {2: [1, 3]}
    assert u.drives[9].starts == [5] and b.union(a).drives == u.drives
    assert Facts.from_dict(u.to_dict()) == u


def test_stages_fork_the_drive_mid_conversation(roms, drives):
    img, _, segments = _open()
    st = freerun.stages(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert [s.pc for s in st] == [0xC000, 0xC200]
    assert st[1].state.ram[0xC100] == 0 and st[1].facts.writes[0xC103] == [0]
    bare = freerun.stages(img, 0xC000, FRAMES, segments, roms)
    assert bare[1].state.ram[0xC100] == NOT_PRESENT
    assert bare[1].facts.writes[0xC103] == [NOT_PRESENT]


def test_states_and_who_writes_replay_the_drive(roms, drives):
    img, labels, segments = _open()
    at = ["pc=$C200", "pc=%d" % labels["closed"]]
    copied, closed = freerun.states(
        img, 0xC000, FRAMES, segments, at, roms, drives=drives
    )
    assert copied.ram[0xC100] == 0 and closed.ram[0xC103] == 0
    w = freerun.who_writes(
        img, 0xC000, FRAMES, 0xC100, 0xC103, segments, roms=roms, drives=drives
    )
    assert (
        w.last[0xC100]["pc"] == labels["status"]
        and w.last[0xC100]["cycle"] < copied.cycle
    )
    (stored,) = [r for r in w.log if r["addr"] == 0xC103]
    assert stored["value"] == 0 and copied.cycle < stored["cycle"] < closed.cycle
    (bare,) = freerun.states(img, 0xC000, FRAMES, segments, at[1:], roms)
    assert bare.ram[0xC103] == NOT_PRESENT and bare.cycle < closed.cycle


def test_resume_and_play_attach_the_drives(roms, drives):
    img, _, segments = _open()
    ram = bytearray(freerun.boot(roms).ram)
    for lo, hi in segments:
        ram[lo:hi] = img[lo:hi]
    f = freerun.resume(ram, {"pc": 0xC000}, FRAMES, roms, drives=drives)
    assert f.writes[0xC100] == [0]
    entries = ((0xC000, 0x37), (None, None))
    tune = freerun.play(img, segments, entries, [1], FRAMES, roms, drives=drives)
    assert tune.writes[0xC100] == [0] and tune.writes[0xC103] == [0]


@pytest.mark.parametrize(
    "bad", [(8, "1541"), (8, "1999", None), (12, "1541", None), (8, "1581", "disk")]
)
def test_a_drive_vagrant_moses_does_not_take_is_refused(roms, bad):
    img, _, segments = _open()
    with pytest.raises(ValueError):
        freerun.run(img, 0xC000, 1, segments, roms, drives=[bad])


def test_a_unit_attaches_once(roms):
    with pytest.raises(ValueError):
        peripherals.attach(freerun.boot(roms), [(8, "1541", None), (8, "1571", None)])
    m = peripherals.attach(freerun.boot(roms), [(9, "1571", None)])
    assert m.drives == [9]  # pylint: disable=no-member


def _in_ram(roms, segments, img):
    ram = bytearray(freerun.boot(roms).ram)
    for lo, hi in segments:
        ram[lo:hi] = img[lo:hi]
    return ram


def test_the_end_state_holds_the_uploaded_drive_code(roms, drives):
    img, labels, segments = _upload(0x5A, 0x0510)
    f, end = freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives, end=True)
    assert (
        f.to_dict()
        == freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives).to_dict()
    )
    d = end.drives[8]
    assert list(end.drives) == [8] and d.ram.dtype == np.uint8
    assert d.ram.size == peripherals.RAM["1541"] and d.ram[0x0510] == 0x5A
    assert bytes(d.ram[0x0500 : labels["stored"] + 1]) == bytes(
        [0xA9, 0x5A, 0x8D, 0x10, 0x05, 0x60]
    )
    assert d.pc >= DRIVE_ROM and all(0 <= v < 0x100 for v in (d.a, d.x, d.y, d.sp, d.p))
    assert (
        end.cycle >= FRAMES * freerun.frame_cycles() and end.ram[0xC000] == img[0xC000]
    )
    _, bare = freerun.run(img, 0xC000, 1, segments, roms, end=True)
    assert bare.drives == {} and bare.drives is peripherals.NO_DRIVES
    assert bare.drives.get(8) is None and len(bare.drives) == 0
    assert repr(bare.drives) == "{}"


def test_resume_and_play_give_their_end_states(roms, drives):
    img, _, segments = _upload()
    _, end = freerun.resume(
        _in_ram(roms, segments, img),
        {"pc": 0xC000},
        FRAMES,
        roms,
        drives=drives,
        end=True,
    )
    assert end.drives[8].ram[0x0580] == 0xA5
    entries = ((0xC000, 0x37), (None, None))
    tune, ends = freerun.play(
        img, segments, entries, [1, 2], 2, roms, drives=drives, end=True
    )
    assert sorted(ends) == [1, 2] and all(list(e.drives) == [8] for e in ends.values())
    again = freerun.play(img, segments, entries, [1, 2], 2, roms, drives=drives)
    assert tune.to_dict() == again.to_dict()


def test_states_and_stages_carry_the_drives(roms, drives):
    img, _, segments = _open()
    (closed,) = freerun.states(
        img, 0xC000, FRAMES, segments, ["end"], roms, drives=iter(drives)
    )
    assert list(closed.drives) == [8] and closed.drives[8].ram.size == 0x800
    st = freerun.stages(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert all(list(s.state.drives) == [8] for s in st)
    assert not np.array_equal(st[0].state.drives[8].ram, st[1].state.drives[8].ram)
    (bare,) = freerun.states(img, 0xC000, 1, segments, ["end"], roms)
    assert bare.drives == {}


@pytest.mark.parametrize("model", peripherals.MODELS)
def test_snapshot_reads_each_models_ram(roms, model):
    m = peripherals.attach(freerun.boot(roms), [(9, model, None)])
    m.run(m.cycle + 1000)
    s = peripherals.snapshot(m, drives=[(9, model, None)])
    assert (
        s.drives[9].ram.size == peripherals.RAM[model]
        and s.regs() == freerun.snapshot(m).regs()
    )
    with pytest.raises(TypeError):
        freerun.snapshot(m).drives[9] = s.drives[9]
