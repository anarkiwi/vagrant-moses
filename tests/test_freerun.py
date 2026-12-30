"""vagrant_moses.freerun: observed facts of programs, snapshots and tunes on a booted C64."""

import json

import pytest
from deity_informant_evidence import trace
from progs import assemble

from vagrant_moses import freerun, kernal
from vagrant_moses import roms as vroms

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

# An IRQ handler through the KERNAL, an indexed table read and a store into its own opcode.
PROGRAM = """
.org $C000
start:
  SEI
  LDA #lo(irq)
  STA $0314
  LDA #hi(irq)
  STA $0315
  CLI
loop:
  LDX count
  LDA tab,X
  INC count
  LDA flip
  EOR #$20
  STA flip
flip:
  NOP
  JMP loop
irq:
  INC $D020
  LDA $DC0D
  JMP $EA31
count:
  .byte 0
tab:
  .byte 1,2,3,4
"""


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


def _program():
    img, labels = assemble(PROGRAM, 0xC000)
    return img, labels, [(0xC000, labels["tab"] + 4)]


def test_run_enters_like_sys_and_sees_interrupts_and_sites(roms):
    img, labels, segments = _program()
    f = freerun.run(img, 0xC000, 20, segments, roms)
    assert {labels["start"], labels["loop"], labels["irq"]} <= set(f.starts)
    assert f.entries[0xFF48] == "irq"
    assert (labels["irq"] + 6, 0xEA31) in f.edges
    assert f.accesses[(labels["loop"] + 3, False)] == list(
        range(labels["tab"], labels["tab"] + 256)
    )
    assert f.accesses[(labels["irq"], True)] == [0xD020]
    assert f.fetches[labels["flip"]] == [0xCA, 0xEA]
    assert f.fetches[labels["start"]] == [0x78]
    assert f.entry_sp == {0xC000: [0xF1]}
    assert f.banks[labels["loop"]] == [7]
    assert sorted(set(f.writes[labels["flip"]])) == [0xCA, 0xEA]


def test_resume_takes_the_snapshot_s_registers_and_its_ram_vectors(roms):
    img, labels = assemble(
        """
.org $C000
go:
  STA $0400
  STX $0401
  STY $0402
spin:
  JMP spin
irq:
  INC $0410
  LDA $DC0D
  RTI
""",
        0xC000,
    )
    img[0xFFFE:0x10000] = labels["irq"].to_bytes(2, "little")
    regs = {"pc": labels["go"], "a": 0x11, "x": 0x22, "y": 0x33, "sp": 0xF0, "p": 0x20}
    f = freerun.resume(img, regs | {"port_dir": 0x2F, "port_data": 0x35}, 3, roms)
    assert (
        f.writes[0x400] == [0x11]
        and f.writes[0x401] == [0x22]
        and f.writes[0x402] == [0x33]
    )
    assert {labels["go"], labels["spin"], labels["irq"]} <= set(f.starts)
    assert f.banks[labels["go"]] == [5]
    assert f.entries == {labels["irq"]: "irq"}
    assert len(f.writes[0x410]) >= 2


def test_play_calls_init_per_song_then_play_once_a_frame(roms):
    img, labels = assemble(
        """
.org $1000
init:
  STA $1100
  RTS
play:
  LDX $1100
  LDA tab,X
  INC $1101
  RTS
tab:
  .byte 7,8,9
""",
        0x1000,
    )
    segments = [(0x1000, labels["tab"] + 3)]
    entries = ((labels["init"], 0x37), (labels["play"], 0x35))
    f = freerun.play(img, segments, entries, [1, 3], 10, roms)
    lengths = {1: 10, 2: 50}
    joined, ends = freerun.play(
        img, segments, entries, list(lengths), lengths, roms, end=True
    )
    expected = trace.Facts()
    for song, frames in lengths.items():
        single, states = freerun.play(
            img, segments, entries, [song], frames, roms, end=True
        )
        assert ends[song].cycle == states[song].cycle
        expected = expected.union(single)
    assert ends[1].cycle < ends[2].cycle
    assert joined == expected
    with pytest.raises(KeyError):
        freerun.play(img, segments, entries, [3], lengths, roms)
    assert f.writes[0x1100] == [0, 2]
    assert f.accesses[(labels["play"] + 3, False)] == [labels["tab"], labels["tab"] + 2]
    assert len(f.writes[0x1101]) == 10
    assert f.entry_port[labels["play"]] == [[0x2F, 0x35]]
    assert f.entry_port[labels["init"]] == [[0x2F, 0x37]]
    assert set(f.starts) == {
        labels["init"],
        labels["init"] + 3,
        *(labels["play"] + k for k in (0, 3, 6, 9)),
    }


def test_facts_round_trip_and_union(roms):
    img, labels, segments = _program()
    f = freerun.run(img, 0xC000, 5, segments, roms)
    back = trace.Facts.loads(f.dumps())
    assert (
        back.fetches == f.fetches
        and back.accesses == f.accesses
        and back.entries == f.entries
    )
    assert "fetches" not in trace.Facts(starts=[1]).to_dict()
    g = trace.Facts(
        starts=[0x10], edges=[(0x10, 0x12)], fetches={labels["flip"]: [0x60]},
        page1={labels["loop"]: [0x1F0, 0x1F1]}, entry_port={0x10: [[0, 0]]},
    )  # fmt: skip
    u = f.union(g)
    assert u.fetches[labels["flip"]] == [0x60, 0xCA, 0xEA] and 0x10 in u.starts
    assert (0x10, 0x12) in u.edges and u.page1[labels["loop"]] == [0x1F0, 0x1F1]
    assert u.entry_port[0x10] == [[0, 0]] and u.entries == f.entries
    json.dumps(f.to_dict())


def test_boot_reaches_ready_and_frames():
    assert freerun.frame_cycles() == 312 * 63 and freerun.frame_cycles(True) == 263 * 65
    m = freerun.boot(freerun.real_roms())
    assert m.mpu.pc == kernal.READY


@pytest.mark.parametrize("ntsc", [False, True])
def test_cia_play_runs_on_its_timer_within_video_frames(roms, ntsc):
    img, labels = assemble(
        """
.org $1000
init:
  LDA #$FF
  STA $DC04
  LDA #$0F
  STA $DC05
  RTS
play:
  INC $1100
  LDA #$07
  STA $DC05
  RTS
""",
        0x1000,
    )
    entries = ((labels["init"], 0x37), (labels["play"], 0x37))
    _, ends = freerun.play(
        img,
        [(0x1000, 0x1101)],
        entries,
        [1, 2],
        {1: 2, 2: 2},
        roms,
        ntsc=ntsc,
        cia_songs=[2],
        end=True,
    )
    assert ends[1].ram[0x1100] == 2
    assert ends[2].ram[0x1100] == (16 if ntsc else 19)
    assert ends[1].cycle == ends[2].cycle == 2 * freerun.frame_cycles(ntsc)


def test_paced_call_limit_counts_returns_and_resumes(roms):
    m = freerun.boot(roms)
    m.ram[0x1000:0x1004] = bytes.fromhex("EE 00 11 60")
    m.ram[0x1100] = 0
    idle = 0x1200
    freerun._loop(m, idle)  # pylint: disable=protected-access
    host = freerun._Host(  # pylint: disable=protected-access
        m, {"pc": idle}, idle, [], freerun.Call(0x1000), kernal.jiffy
    )
    host.arm()
    end = m.cycle + 8 * freerun.frame_cycles()
    host.go(end, "calls", plays=3)
    assert host.played == m.ram[0x1100] == 3 and m.cycle < end
    host.go(end, plays=5)
    assert host.played == m.ram[0x1100] == 5
    host.go(m.cycle + 10, plays=6)
    assert host.played == 5


def test_stage_bus_streams_once_across_forks(roms):
    img, labels, segments = _program()
    batches = []

    def take(machine, writes):
        batches.append((machine.cycle, writes))

    stages = freerun.stages(img, 0xC000, 4, segments, roms, bus=take)
    assert len(stages) > 1
    start, initial = batches[0]
    assert initial.size == 0
    assert batches[-1][0] == start + stages[-1].end
    times = [c for c, _ in batches]
    assert max(b - a for a, b in zip(times, times[1:])) <= freerun.frame_cycles(False)
    writes = [w for _, batch in batches for w in batch if w["addr"] == 0xD020]
    assert writes and all(w["pc"] == labels["irq"] for w in writes)
    cycles = [int(w["cycle"]) for w in writes]
    assert cycles == sorted(set(cycles))
    assert all(b == a + 1 for a, b in zip(cycles[::2], cycles[1::2]))


@pytest.mark.parametrize("ntsc", [False, True])
def test_capture_frame_matches_stage_setup_and_scanout(roms, ntsc):
    img, labels, segments = _program()
    changes, progress = [], []

    def take(_, writes):
        changes.extend(
            (int(w["cycle"]), int(w["value"])) for w in writes if w["addr"] == 0xD020
        )

    def report(done, total):
        progress.append((done, total))

    freerun.stages(img, 0xC000, 4, segments, roms, ntsc, bus=take)
    frame = freerun.capture_frame(img, 0xC000, 3, segments, roms, ntsc, progress=report)
    assert progress == [(1, 3), (2, 3), (3, 3)]
    stop = frame.start + freerun.frame_cycles(ntsc)
    border = [w for w in frame.changes() if w["addr"] == 0xD020]
    assert border[0]["cycle"] < frame.start <= border[-1]["cycle"]
    assert all(w["pc"] == labels["irq"] for w in border)
    assert [(w["cycle"], w["value"]) for w in border] == [
        (cycle, value) for cycle, value in changes if cycle < stop
    ]


@pytest.mark.parametrize("with_bus", [False, True])
def test_stage_history_follows_modified_code_across_forks(roms, with_bus):
    img, labels, segments = _program()
    batches, bus_batches = [], []

    def history(machine, instructions, writes):
        batches.append((machine.cycle, instructions, writes))

    def bus(machine, writes):
        bus_batches.append((machine.cycle, writes))

    stages = freerun.stages(
        img, 0xC000, 3, segments, roms, history=history, bus=bus if with_bus else None
    )
    start, initial, empty = batches[0]
    assert len(initial) == len(empty) == 0
    assert len(stages) > 1 and batches[-1][0] == start + stages[-1].end
    if with_bus:
        assert [(c, id(w)) for c, _, w in batches] == [
            (c, id(w)) for c, w in bus_batches
        ]
    rows = [
        (
            (row.cycle, row.pc, row.bytes[0])
            if hasattr(row, "pc")
            else (row["cycle"], row["pc"], row["bytes"][0])
        )
        for _, instructions, _ in batches
        for row in instructions
    ]
    cycles = [cycle for cycle, _, _ in rows]
    assert cycles == sorted(set(cycles))
    flip = labels["flip"]
    executed = [(cycle, op) for cycle, pc, op in rows if pc == flip]
    stores = [
        (w["cycle"], w["value"])
        for _, _, writes in batches
        for w in writes
        if w["addr"] == flip
    ]
    assert {op for _, op in executed} == {0xCA, 0xEA}
    assert len(executed) <= len(stores) <= len(executed) + 1
    assert all(
        t < cycle and value == op for (t, value), (cycle, op) in zip(stores, executed)
    )


def test_frame_host(roms):
    m = freerun.boot(roms)
    m.ram[0x1000:0x1005] = bytes.fromhex("60 EE 00 11 60")
    ref = m.clone()
    first, repeat = freerun.Call(0x1000), freerun.Call(0x1001)
    marks = []
    host = freerun.FrameHost(
        m,
        first=first,
        repeat=repeat,
        every=kernal.jiffy,
        mark=lambda n, c: marks.append((n, c)),
    )
    begin = m.cycle
    writes = []
    host.run_frames(
        3,
        accesses=lambda _, rows, events, log: writes.extend(
            e for e in events if e["addr"] == 0x1100 and e["write"] and not e["dummy"]
        ),
    )
    assert len(writes) == 3
    idle = host.idle
    freerun._loop(ref, idle)
    entries = []

    class Reference(freerun._Host):
        def _enter(self, mc, call):
            if call is repeat:
                entries.append(mc.cycle)
            super()._enter(mc, call)

    old = Reference(ref, {"pc": idle}, idle, [first], repeat, kernal.jiffy)
    old.arm()
    old.go(begin + 3 * freerun.frame_cycles(), plays=3)
    assert marks == list(enumerate(entries, 1))
    assert host.init <= marks[0][1] and ref.digest() == m.digest()
    with pytest.raises(ValueError, match="completed"):
        host.run_frames(2, budget=1)


def test_mark_site(roms):
    m = freerun.boot(roms)
    m.ram[0x1000:0x1002] = bytes.fromhex("EA 60")
    marks = []
    host = freerun.FrameHost(
        m,
        first=freerun.Call(0x1000),
        site=0x1001,
        mark=lambda n, c: marks.append((n, c)),
    )
    host.run_frames(1)
    assert marks == [(1, host.init + 2)]
    host.enter(freerun.Call(0x1200, 7))
    assert m.mpu.pc == 0x1200 and m.mpu.a == 7
    with pytest.raises(ValueError, match="requires first"):
        freerun.FrameHost(m, repeat=freerun.Call(0x1000))
    with pytest.raises(ValueError, match="positive"):
        host.run_frames(0)
    with pytest.raises(ValueError, match="idle"):
        freerun.FrameHost(m).enter(freerun.Call(0x1000))


def test_access_stream(roms):
    img, labels, segments = _program()
    batches = []

    def take(machine, instructions, transfers, writes):
        batches.append((machine.cycle, instructions, transfers, writes))

    stages = freerun.stages(img, 0xC000, 4, segments, roms, accesses=take)
    assert len(stages) > 1 and not len(batches[0][2])
    assert batches[-1][0] == batches[0][0] + stages[-1].end
    starts = {
        int(row["cycle"]): int(row["pc"]) for _, rows, _, _ in batches for row in rows
    }
    events = [row for _, _, rows, _ in batches for row in rows if row["addr"] == 0xD020]
    assert events and all(starts[int(e["start"])] == labels["irq"] for e in events)
    assert [e["cycle"] for e in events] == sorted({e["cycle"] for e in events})
    assert {bool(e["write"]) for e in events} == {False, True}
