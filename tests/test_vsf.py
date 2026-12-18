"""VICE snapshot parsing, the seed calls it needs, and resuming x64sc snapshots."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import pytest

from vagrant_moses import memmap as mm
from vagrant_moses import vsf
from vagrant_moses.machine import Machine, boot_cycle

from asm import place
from backends import BACKENDS

pytest.importorskip("jennings")

import vsfgen  # pylint: disable=wrong-import-position

DATA = Path(__file__).parent / "data"
FIXTURE = json.loads((DATA / "vsf_vice.json").read_text())
ORG = 0x1000


def _module(name: str, major: int, minor: int, body: bytes) -> bytes:
    head = name.encode().ljust(16, b"\0") + bytes((major, minor))
    return head + struct.pack("<I", len(body) + 22) + body


def _snapshot(*modules, machine=b"C64SC", version=True) -> bytes:
    out = vsf.MAGIC + bytes((2, 0)) + machine.ljust(16, b"\0")
    if version:
        out += vsf.VERSION_MAGIC + bytes((3, 10, 0, 0, 0, 0, 0, 0))
    return out + b"".join(modules)


def _cia_body(**fields) -> bytearray:
    body = bytearray(77)
    for at, value in fields.items():
        body[int(at[1:])] = value
    return body


def _vic_body(model=0, regs=bytes(range(0x40)), status=0x05, compare=0x123):
    head = struct.pack("<B64sIIIBBIB", model, regs, 41, 0, 0x101, 0, status, compare, 0)
    tail = [b"", b"", 0, 0, b"", 0] + [0] * 19 + [0x81] + [0] * 8 + [b"\x0e" * 1024]
    tail[6] = 1
    sprites = b"".join(
        struct.pack("<IBBBBi", 0, i, 2 * i, 0, i & 1, 0) for i in range(8)
    )
    return head + struct.pack(vsf._VIC_TAIL.format, *tail) + sprites


def _fixture(name: str) -> bytes:
    return gzip.decompress((DATA / "vsf" / f"{name}.vsf.gz").read_bytes())


def test_modules_walk_the_container_with_or_without_a_version_block():
    for version in (False, True):
        data = _snapshot(
            _module("ONE", 1, 2, b"abc"), _module("TWO", 0, 0, b""), version=version
        )
        found = vsf.modules(data)
        assert list(found) == ["ONE", "TWO"]
        assert found["ONE"] == vsf.Module("ONE", 1, 2, b"abc")


@pytest.mark.parametrize(
    "data, match",
    [
        (b"not a snapshot at all, nowhere near", "not a VICE"),
        (vsf.MAGIC, "not a VICE"),
        (_snapshot(machine=b"C64"), "'C64'"),
        (_snapshot(machine=b"VIC20"), "VIC20"),
        (_snapshot(_module("CIA1", 2, 5, b"x"))[:-5], "truncated module header"),
        (_snapshot(_module("CIA1", 2, 5, b"xyz"))[:-1], "runs past"),
    ],
)
def test_foreign_or_damaged_snapshots_are_refused(data, match):
    with pytest.raises(ValueError, match=match):
        vsf.modules(data)


def test_cia_fields_come_from_their_offsets():
    body = _cia_body(
        b0=0x12,
        b1=0x34,
        b2=0xFF,
        b3=0x0F,
        b4=0x22,
        b5=0x11,
        b6=0x44,
        b7=0x33,
        b8=0x05,
        b9=0x59,
        b10=0x12,
        b11=0x91,
        b12=0xA5,
        b13=0x83,
        b14=0x29,
        b15=0x09,
        b16=0x00,
        b17=0x40,
        b18=0x10,
        b19=0x00,
        b20=0x82,
        b23=1,
        b24=2,
        b25=3,
        b26=4,
        b41=0x00,
        b43=0x01,
        b47=1,
    )
    chip = vsf.cia(vsf.Module("CIA1", 2, 5, bytes(body)))
    assert chip == vsf.Cia(
        0x12,
        0x34,
        0xFF,
        0x0F,
        0x1122,
        0x3344,
        0x4000,
        0x0010,
        0x28,
        0x09,
        0x03,
        0x82,
        True,
        0xA5,
        (0x05, 0x59, 0x12, 0x91),
        (1, 2, 3, 4),
    )


def test_unparsed_versions_and_short_bodies_are_refused():
    with pytest.raises(ValueError, match="version 2.1"):
        vsf.cia(vsf.Module("CIA1", 2, 1, bytes(77)))
    with pytest.raises(ValueError, match="truncated"):
        vsf.cia(vsf.Module("CIA2", 2, 5, bytes(47)))
    with pytest.raises(ValueError, match="version 1.2"):
        vsf.vic(vsf.Module("VIC-II", 1, 2, _vic_body()))
    with pytest.raises(ValueError, match="model 9"):
        vsf.vic(vsf.Module("VIC-II", 1, 3, _vic_body(model=9)))
    with pytest.raises(ValueError, match="truncated"):
        vsf.reu(vsf.Module("REU1764", 0, 0, struct.pack("<I", 128) + bytes(16)))
    with pytest.raises(ValueError, match="truncated"):
        vsf.sid(vsf.Module("SID2", 1, 5, bytes(33)))


def test_vic_fields_come_from_their_offsets():
    chip = vsf.vic(vsf.Module("VIC-II", 1, 3, _vic_body(model=3)))
    assert chip.ntsc and chip.model == 3
    assert chip.regs == bytes(range(0x2F))
    assert chip.irq_mask == 0x1A & 0x0F
    assert (chip.irq_status, chip.raster_compare) == (0x05, 0x123)
    assert (chip.raster_line, chip.raster_cycle) == (0x101, 41)
    assert chip.allow_bad_lines and chip.sprite_dma == 0x81
    assert chip.sprites[3] == vsf.Sprite(3, 6, True)
    assert chip.colour == b"\x0e" * 1024
    assert not vsf.vic(vsf.Module("VIC-II", 1, 3, _vic_body(model=2))).ntsc


def test_sid_and_reu_fields_come_from_their_offsets():
    regs = bytes(range(32))
    assert vsf.sid(vsf.Module("SID", 1, 5, bytes(4) + regs)) == vsf.Sid(0xD400, regs)
    second = vsf.sid(vsf.Module("SID2", 1, 5, b"\x20\xd4" + regs))
    assert second == vsf.Sid(0xD420, regs)
    body = struct.pack("<I", 1) + bytes(range(1, 17)) + bytes(range(256)) * 4
    reu = vsf.reu(vsf.Module("REU1764", 0, 0, body))
    assert reu.size_kb == 1 and reu.regs == bytes(range(1, 12))
    assert reu.ram == bytes(range(256)) * 4


def test_chips_holds_what_the_snapshot_has():
    data = _snapshot(
        _module("SID", 1, 5, bytes(36)),
        _module("SID3", 1, 5, b"\x40\xde" + bytes(32)),
        _module("CIA2", 2, 5, bytes(77)),
    )
    state = vsf.chips(data)
    assert state.cia1 is None and state.vic is None and state.reu is None
    assert state.cia2.ta == 0 and [s.base for s in state.sids] == [0xD400, 0xDE40]
    with pytest.raises(ValueError, match="no x64sc VIC-II"):
        vsf.machine(data, bytes(0x10000), {"pc": 0})


def test_a_real_snapshot_parses_as_the_program_set_it_up():
    program = vsfgen.corpus(3)[2]
    data = _fixture(program.name)
    state = vsf.chips(data)
    assert state.vic.model in vsf.PAL_MODELS and not state.vic.ntsc
    assert state.cia1.icr_mask == 0x01 and state.cia1.cra & 0x01
    assert state.cia2.irq and state.cia2.icr_mask == 0
    assert state.reu.size_kb == program.reu_kb and len(state.reu.regs) == 11
    assert state.vic.raster_line < mm.PAL.lines
    assert state.vic.raster_cycle < mm.PAL.cycles_per_line
    ram, regs = vsfgen.cpu_state(data)
    assert regs["pc"] == program.snap and len(ram) == 0x10000
    assert ram[vsfgen.CODE : vsfgen.CODE + len(program.prg) - 2] == program.prg[2:]


def test_the_fixture_is_the_corpus_the_generator_builds():
    corpus = FIXTURE["corpus"]
    programs = vsfgen.corpus(corpus["count"], corpus["seed"])
    assert {p.name: p.key for p in programs} == {
        name: entry["key"] for name, entry in FIXTURE["programs"].items()
    }


@pytest.mark.parametrize("which", BACKENDS)
@pytest.mark.parametrize("name", sorted(FIXTURE["programs"]))
def test_a_resumed_snapshot_runs_as_x64sc_did(which, name):
    corpus = FIXTURE["corpus"]
    index = int(name[3:])
    program = vsfgen.corpus(index + 1, corpus["seed"])[index]
    observed = vsfgen.run(_fixture(name), program.done, which)
    want = FIXTURE["programs"][name]
    assert observed.digest() == {"ram": want["ram"], "colour": want["colour"]}


def test_machine_from_vsf_on_each_backend():
    program = vsfgen.corpus(2)[1]
    data = _fixture(program.name)
    ram, regs = vsfgen.cpu_state(data)
    made = [Machine.from_vsf(data, ram, regs, backend=which) for which in BACKENDS]
    if len(BACKENDS) > 1:
        from vagrant_moses import _core  # pylint: disable=import-outside-toplevel

        native = _core.Machine.from_vsf(data, ram, regs)
        assert type(native).__name__ == type(made[1]).__name__
        made.append(native)
    for machine in made:
        assert machine.ntsc
        assert machine.mpu.sp == regs["sp"]
        start = machine.cycle
        while machine.mpu.pc != program.done:
            machine.run(machine.cycle + 5000)
            assert machine.cycle < start + 2_000_000
    assert len({bytes(m.ram[:]) for m in made}) == 1


def test_bad_ram_and_a_mismatched_reu_are_refused():
    data = _fixture("vsf0002")
    ram, regs = vsfgen.cpu_state(data)
    with pytest.raises(ValueError, match="64 KiB"):
        vsf.machine(data, ram[:100], regs)
    machine = Machine(reu=256)
    with pytest.raises(ValueError, match="128 KiB"):
        vsf.seed(machine, vsf.chips(data))


@pytest.fixture(params=BACKENDS)
def which(request):
    """Each backend in turn."""
    return request.param


def test_resume_sets_registers_and_runs_from_pc(which):
    machine = Machine(backend=which)
    place(
        machine.ram,
        "STA $C000\nSTX $C001\nSTY $C002\nPHP\nTSX\nSTX $C003\nl: JMP l\n",
        ORG,
    )
    machine.run(machine.reset(0xE000) + 100)
    machine.resume(ORG, a=0x12, x=0x34, y=0x56, sp=0xF0, p=0xE5)
    machine.run(machine.cycle + 200)
    assert bytes(machine.ram[0xC000:0xC004]) == bytes((0x12, 0x34, 0x56, 0xEF))
    assert machine.ram[0x01EF + 1] == 0xF5


def _irq_program(machine):
    machine.ram[0xC000:0xC003] = bytes(3)
    return place(
        machine.ram,
        """
        l: INC $C000
          JMP l
        irq: INC $C001
          LDA $DC0D
          STA $C002
          RTI
        """,
        ORG,
    )


def _pending_cia_irq(machine, seeded):
    labels = _irq_program(machine)
    machine.ram[0xFFFE:0x10000] = labels["irq"].to_bytes(2, "little")
    machine.run(machine.reset(ORG) + 100)
    machine[1] = 0x35
    machine.resume(ORG, p=0x24)
    if seeded:
        machine.cia1.seed_timer(0, 0xFFFF, 0xFFFF, 0x00)
        machine.cia1.seed_icr(0x01)
        machine.cia1.seed_flags(0x81)
    else:
        machine.io_write(0xDC04, 10)
        machine.io_write(0xDC05, 0)
        machine.io_write(0xDC0D, 0x81)
        machine.io_write(0xDC0E, 0x19)
        machine.run(machine.cycle + 100)
        machine.cia1.seed_timer(0, 0xFFFF, 0xFFFF, 0x00)
    return machine.cycle


def test_seed_flags_holds_an_irq_as_raised_long_ago(which):
    runs = []
    for seeded in (False, True):
        machine = Machine(backend=which)
        at = _pending_cia_irq(machine, seeded)
        machine.resume(ORG, p=0x20)
        machine.run(at + 300)
        runs.append(bytes(machine.ram[0xC001:0xC003]))
    assert runs[0] == runs[1] == bytes((1, 0x81))


def test_seed_flags_reads_back_and_masked_flags_hold_the_line_high(which):
    machine = Machine(backend=which)
    machine.cia1.seed_flags(0x03)
    assert machine.io_read(0xDC0D) == 0x03 and machine.io_read(0xDC0D) == 0
    assert machine.events == []


def test_cia2_seed_flags_takes_no_nmi_for_an_edge_already_seen(which):
    machine = Machine(backend=which)
    machine.run(machine.reset(ORG) + 100)
    machine.cia2.seed_icr(0x01)
    machine.cia2.seed_flags(0x81)
    machine.run(machine.cycle + 500)
    assert [e for _, e in machine.events if e == "nmi"] == []
    assert machine.io_read(0xDD0D) == 0x81


def test_seed_irq_sets_the_latch_and_the_mask_raises_the_line(which):
    machine = Machine(backend=which)
    machine.run(machine.reset(ORG) + 100)
    machine.vic.seed_irq(0x01)
    assert machine.io_read(0xD019) & 0x8F == 0x01
    machine.io_write(0xD01A, 0x01)
    assert machine.io_read(0xD019) & 0x8F == 0x81
    assert "video_irq" in [e for _, e in machine.events]
    machine.vic.seed_irq(0x00)
    assert machine.io_read(0xD019) & 0x8F == 0x00


COUNT = "l: INC $C000\n  INC $C001\n  JMP l\n"


@pytest.mark.parametrize("line, cycle", [(0x60, 3), (0xA0, 40), (0xF2, 62)])
def test_seed_bad_lines_matches_den_set_after_the_first_dma_line(which, line, cycle):
    video, boot = mm.PAL, boot_cycle(False)
    frame = video.lines * video.cycles_per_line
    there = (line + 1) * video.cycles_per_line + cycle - 1
    there += -(-(boot + 5000 - there) // frame) * frame
    counts = []
    for seeded, bad_lines in ((False, None), (True, False), (True, True)):
        machine = Machine(backend=which)
        machine.io_write(0xD011, 0x0B)
        place(machine.ram, COUNT, ORG)
        machine.reset(ORG, boot if seeded else there)
        machine.io_write(0xD011, 0x1B)
        if seeded:
            machine.vic.seed_beam(line, cycle)
            machine.vic.seed_bad_lines(bad_lines)
        machine.resume(ORG, p=0x24)
        machine.run(machine.cycle + frame)
        counts.append(bytes(machine.ram[0xC000:0xC002]))
    assert counts[0] == counts[1] != counts[2]


def test_a_seeded_reu_is_armed_as_one_that_was_written(which):
    runs = []
    for seeded in (False, True):
        machine = Machine(reu=128, backend=which)
        machine.ram[0x3000:0x3010] = bytes(16)
        machine.reu.ram[0x100:0x110] = bytes(range(0x40, 0x50))
        place(machine.ram, "LDA #$00\n  STA $FF00\nl: JMP l\n", ORG)
        machine.reset(ORG)
        machine[1] = 0x35
        regs = (0x00, 0x30, 0x00, 0x01, 0x00, 0x10, 0x00, 0x00, 0x00)
        if seeded:
            machine.reu.seed(bytes((0x10, 0x81)) + bytes(regs))
        else:
            for reg, value in enumerate(regs):
                machine.io_write(0xDF02 + reg, value)
            machine.io_write(0xDF01, 0x81)
        machine.resume(ORG, p=0x24)
        before = machine.reu.regs
        machine.run(machine.cycle + 200)
        runs.append((before, machine.reu.regs, bytes(machine.ram[0x3000:0x3010])))
    assert runs[0] == runs[1]
    assert runs[0][2] == bytes(range(0x40, 0x50))
    with pytest.raises(ValueError):
        machine.reu.seed(bytes(10))


def test_a_seeded_reu_interrupt_holds_the_line(which):
    machine = Machine(reu=128, backend=which)
    machine.run(machine.reset(ORG) + 10)
    machine.reu.seed(bytes((0xE0, 0x10, 0, 0, 0, 0, 0, 0x10, 0, 0xE0, 0)))
    assert "reu_irq" in [e for _, e in machine.events]
    assert machine.io_read(0xDF00) & 0xE0 == 0xE0
    assert machine.io_read(0xDF00) & 0xE0 == 0
