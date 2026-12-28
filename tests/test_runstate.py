"""vagrant_moses.freerun's run states at cut points and its stages: self-built packed programs
(:mod:`crunch_progs`) run on a booted C64."""

import crunch_progs as C
import numpy as np
import pytest

from vagrant_moses import freerun, kernal
from vagrant_moses import roms as vroms
from vagrant_moses.freerun import Cut

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

FRAMES = 5


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


def _plain(state, p):
    return state.ram[p.at : p.at + len(p.plain)].tobytes() == p.plain


def _ticks(a, b):
    """The IRQ handler's count from state ``a`` to state ``b``."""
    return (int(b.ram[0xC900]) - int(a.ram[0xC900])) & 0xFF


def test_cut_names_a_point_of_a_run():
    assert freerun.cut("pc=$C000") == Cut("pc", 0xC000)
    assert freerun.cut(" PC=0xc000 ") == Cut("pc", 0xC000)
    assert freerun.cut("cycle=1000") == Cut("cycle", 1000)
    assert freerun.cut("stage=2") == Cut("stage", 2)
    assert freerun.cut("end") == Cut("end") and freerun.cut("unpacked") == Cut(
        "unpacked"
    )
    for bad in (
        "pc",
        "end=1",
        "unpacked=2",
        "frame=3",
        "pc=$10000",
        "cycle=-1",
        "pc=xyz",
    ):
        with pytest.raises(ValueError):
            freerun.cut(bad)


def test_stages_split_a_decrunch_a_decrypt_and_an_irq_handler(roms):
    """Each first execution of a byte the run wrote starts a stage with its own facts and the
    memory there: the unpacked decrypt, the decrypted payload, the handler it copied."""
    p = C.chain()
    st = freerun.stages(p.image, p.entry, FRAMES, p.segments, roms)
    assert [s.pc for s in st] == [p.entry, 0xC000, 0xC100, 0xC800]
    assert [s.end for s in st[:-1]] == [s.cycle for s in st[1:]] and st[0].cycle == 0
    assert all(a.cycle < b.cycle for a, b in zip(st, st[1:]))
    start, xor, main, irq = st[0], st[1], st[2], st[3]
    assert p.labels["next"] in start.facts.starts and 0xC000 not in start.facts.starts
    assert p.labels["dec"] in xor.facts.starts and 0xC100 not in xor.facts.starts
    assert p.labels["next"] not in xor.facts.starts
    assert (
        p.labels["copy"] in main.facts.starts
        and p.labels["dec"] not in main.facts.starts
    )
    assert 0xC800 in irq.facts.starts and 0xEA31 in irq.facts.starts
    assert irq.facts.entries[0xFF48] == "irq"
    assert main.facts.fetches[0xC100] == [0xA2] and xor.facts.fetches[0xC000] == [0xA2]
    assert xor.facts.writes[0xC100] == [0xA2]
    assert start.state.ram[0xC000] != 0xA2 and _plain(main.state, p)
    assert xor.state.ram[0xC100] == 0xA2 ^ C.CHAIN_KEY and xor.state.pc == 0xC000
    assert irq.state.pc == 0xC800 and irq.state.ram[0x315] == 0xC8


def test_states_at_cuts_and_the_end(roms):
    """The machine at a pc's first execution, the first instruction from a cycle, a stage's
    cut, the last stage's cut and the end; None at a cut the run never reaches."""
    p = C.chain()
    at = [
        "end",
        "unpacked",
        "pc=$C100",
        "cycle=1000",
        Cut("stage", 2),
        "stage=9",
        "pc=$1234",
    ]
    at += ["cycle=1001", "cycle=10000000"]
    end, unpacked, pc, cyc, stage, never, nowhere, same, after = freerun.states(
        p.image, p.entry, FRAMES, p.segments, at, roms, progress=True
    )
    assert (
        never is None and nowhere is None and after is None and same.cycle == cyc.cycle
    )
    assert pc.pc == 0xC100 and stage.cycle == pc.cycle and _plain(stage, p)
    assert unpacked.pc == 0xC800 and 1000 <= cyc.cycle < 1010
    assert p.labels["start"] <= cyc.pc < p.labels["packed"]
    assert end.cycle >= FRAMES * freerun.frame_cycles() and not end.jammed
    assert p.labels["spin"] <= end.pc <= 0xFFFF and _ticks(pc, end) >= 2
    assert end.sid[0x18] == 0x0F and end.vic[0x20] & 0x0F == 6 and end.colour[0] == 3
    assert end.port_data & 7 == 7 and end.cia1.shape == (16,) and end.sid.shape == (32,)
    assert end.ram.dtype == np.uint8 and end.ram.shape == (0x10000,)
    assert end.colour.shape == (0x400,) and end.colour.max() <= 0x0F
    assert pc.sid[0x18] == 0 and pc.vic[0x20] & 0x0F != 6


def test_states_resume_a_state(roms):
    """A state's RAM and registers resume the run: its IRQ handler counts on."""
    p = C.chain()
    (end,) = freerun.states(p.image, p.entry, FRAMES, p.segments, roms=roms)
    regs = end.regs()
    assert set(regs) == {"pc", "a", "x", "y", "sp", "p", "port_dir", "port_data"}
    (more,) = freerun.states(end.ram, regs, 3, at=["end"], roms=roms)
    assert _ticks(end, more) >= 2 and not more.jammed
    f = freerun.resume(end.ram, regs, 1, roms)
    assert 0xC800 in f.starts


def test_in_place_decrunch_over_its_stub_and_a_jam(roms):
    """A decruncher moved off its stub unpacks over the stub and the packed data: the stub's
    own first address starts the last stage; the run ends where the CPU jams."""
    p = C.in_place()
    assert p.segments[0][0] <= p.labels["packed"] < p.at + len(p.plain)
    st = freerun.stages(p.image, p.entry, FRAMES, p.segments, roms)
    assert [s.pc for s in st] == [p.entry, 0x0340, 0x0810]
    assert st[2].facts.starts == [0x0810, 0x0812, 0x0815, 0x0817, p.labels["halt"]]
    assert st[2].end - st[2].cycle < 100
    end, unpacked, late = freerun.states(
        p.image, p.entry, FRAMES, p.segments, ["end", "unpacked", "cycle=50000"], roms
    )
    assert late is None
    assert end.jammed and end.pc == p.labels["halt"] and end.ram[0x400] == 0x42
    assert end.cycle == st[2].end and end.vic[0x21] & 0x0F == 5
    assert unpacked.pc == 0x0810 and _plain(unpacked, p) and not unpacked.jammed


def test_stack_keyed_decrypt_is_a_stage(roms):
    p = C.stack_key()
    st = freerun.stages(p.image, p.entry, 2, p.segments, roms)
    assert [s.pc for s in st] == [0xC000, 0xC100]
    assert _plain(st[1].state, p) and st[1].facts.writes[0xC400] == [7]
    assert set(st[1].facts.writes[0xD020]) == {7}


def test_snapshot_of_a_booted_machine(roms):
    m = freerun.boot(roms)
    s = freerun.snapshot(m, m.cycle - 5)
    assert s.cycle == 5 and s.pc == kernal.READY and not s.jammed
    assert not s.sid.any() and int(s.ram[0x0314]) | int(s.ram[0x0315]) << 8 == 0xEA31


def test_run_gives_its_end_state(roms):
    """``run(..., end=True)`` gives the facts and the machine where the observing pass ended,
    SID writes and the IRQ handler's count included."""
    p = C.chain()
    f, end = freerun.run(p.image, p.entry, FRAMES, p.segments, roms, end=True)
    assert (
        f.to_dict() == freerun.run(p.image, p.entry, FRAMES, p.segments, roms).to_dict()
    )
    (cut,) = freerun.states(p.image, p.entry, FRAMES, p.segments, roms=roms)
    assert end.cycle >= FRAMES * freerun.frame_cycles() and end.drives == {}
    assert end.sid[0x18] == 0x0F and np.array_equal(end.sid, cut.sid)
    assert end.vic[0x20] & 0x0F == 6 and _ticks(cut, end) <= 1


def test_stages_give_the_end_state_of_states(roms):
    """``stages(..., end=True)`` gives the stages unchanged and the state ``states`` gives at
    the end, from the same replay."""
    p = C.chain()
    got, end = freerun.stages(p.image, p.entry, FRAMES, p.segments, roms, end=True)
    plain = freerun.stages(p.image, p.entry, FRAMES, p.segments, roms)
    (cut,) = freerun.states(p.image, p.entry, FRAMES, p.segments, roms=roms)
    assert [(s.pc, s.cycle, s.end) for s in got] == [
        (s.pc, s.cycle, s.end) for s in plain
    ]
    assert end.cycle == cut.cycle == got[-1].end and end.pc == cut.pc
    assert np.array_equal(end.ram, cut.ram) and np.array_equal(end.sid, cut.sid)
