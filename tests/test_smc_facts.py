"""The trace's per-site facts, the recorder's last writers and watch logs, access cycles,
the shared opcode table, and re-decoding a moved pc."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import smc
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program

from asm import place

pytest.importorskip("jennings")
native = pytest.mark.skipif(not smc.TRACE, reason="no native trace")

ORG = 0x1000
WINDOW = (0xD000, 0xE000)
NOWHERE = 0xFFFF

#: CIA 1 IRQs into RAM, a table read by X, an unchanging store and an LDA#/LDY# toggled site.
GAME = """
        SEI
        LDA #$35
        STA $01
        LDA #<irq
        STA $FFFE
        LDA #>irq
        STA $FFFF
        LDA #$7F
        STA $DC0D
        LDA $DC0D
        LDA #$00
        STA $DC05
        LDA #$C0
        STA $DC04
        LDA #$81
        STA $DC0D
        LDA #$11
        STA $DC0E
        CLI
        LDX #$00
loop:   LDA tab,X
        INX
        CPX #$04
        BNE same
        LDX #$00
same:   LDA #$07
put:    STA seven
site:   LDA #$01
        LDA site
        EOR #$09
tog:    STA site
        JMP loop
irq:    BIT $DC0D
        BPL soft
bump:   INC count
        RTI
soft:   RTI
tab:    .byte 01, 02, 03, 04
count:  .byte 00
seven:  .byte 00
"""


def _game(run=40_000, watch=None, hook=None, **trace):
    m = Machine(backend="native")
    labels = place(m.ram, GAME, ORG)
    start = m.reset(ORG)
    rec = smc.Recorder(m, bytes(m.ram))
    tr = smc.Tracer(rec, smc.trace_table(), NOWHERE, WINDOW, **trace)
    watches = [rec.watch(*(labels.get(a, a) for a in w[:2]), w[2]) for w in watch or ()]
    rec.begin()
    tr.phase(tr.CALL, m.mpu.sp)
    if hook is not None:
        m.set_decode_hook(hook)
    m.run(start + run)
    return m, rec, tr, labels, watches


def test_the_trace_table_is_the_cpu_s_accesses():
    t = np.frombuffer(smc.trace_table(), "<u2")
    assert t[0x8D] == 4 | 1 << 5 | 1 << 6 and t[0x8F] == 4 | 1 << 5 | 4 << 6
    assert t[0xB1] == 8 | 1 << 4 and t[0xEE] == 4 | 3 << 4 and t[0x6C] == 9
    assert t[0x20] == 4 | 2 << 9 and t[0x00] == 3 << 9 and t[0x48] == 1 << 9
    assert t[0x04] == 1 | 1 << 4 and t[0x1C] == 5 | 1 << 4 and t[0xA9] == 0
    assert t[0x4C] == 0 and t[0x60] == 0


@native
def test_a_main_context_calling_far_is_not_busy():
    src = """
        LDA #$35
        STA $01
        LDA #<irq
        STA $FFFE
        LDA #>irq
        STA $FFFF
    loop: JSR sub
        JMP loop
    sub: RTS
    irq: RTI
    """
    m = Machine(backend="native")
    labels = place(m.ram, src, 0x4000)
    start = m.reset(0x4000)
    rec = smc.Recorder(m, bytes(m.ram))
    scan = smc.Scan(rec, smc.trace_table(), NOWHERE)
    rec.begin()
    started = []

    def trap(mc):
        if not started:
            started.append(mc.cycle)
            scan.start(1000)
        return False

    m.set_trap(trap, {labels["loop"]})
    m.run(start + 20_000)
    vector, insns, busy = scan.result()
    assert vector is not None and insns > 1000 and busy is None


@native
def test_facts_give_each_site_s_opcodes_data_addresses_and_entries():
    m, _, tr, labels, _ = _game()
    f = tr.facts()
    fetches, accesses = dict(f.fetches), dict(f.accesses)
    assert [p for p, _ in f.fetches] == f.starts
    assert fetches[labels["site"]] == [0xA0, 0xA9] and fetches[labels["loop"]] == [0xBD]
    tab = labels["tab"]
    assert accesses[(labels["loop"], False)] == list(range(tab, tab + 4))
    assert (labels["loop"], True) not in accesses
    assert accesses[(labels["bump"], False)] == accesses[(labels["bump"], True)]
    assert accesses[(labels["bump"], True)] == [labels["count"]]
    assert accesses[(labels["tog"], True)] == [labels["site"]]
    assert accesses[(labels["irq"], False)] == [0xDC0D]
    assert dict(f.entries) == {labels["irq"]: [smc.SOURCES.index("cia_irq")]}
    assert m.ram[labels["count"]] > 5


@native
def test_a_byte_s_last_writer_is_its_store_with_its_decode_cycle():
    decodes = []
    _, rec, _, labels, _ = _game(hook=lambda mc: decodes.append((mc.mpu.pc, mc.cycle)))
    bump = [t for pc, t in decodes if pc == labels["bump"]]
    w = rec.writer(labels["count"])
    assert w.kind == "cpu" and w.pc == labels["bump"] and w.op == 0xEE
    assert w.cycle in bump[-2:]
    first_put = next(t for pc, t in decodes if pc == labels["put"])
    assert rec.writer(labels["seven"]) == smc.Writer(
        "cpu", labels["put"], 0x8D, first_put
    )
    assert rec.writer(labels["tab"]) is None
    irq = [t for pc, t in decodes if pc == labels["irq"]]
    rows = rec.writers(0x1F0, 0x1FF)
    pushed = rows[rows["kind"] == smc.WRITERS.index("irq_push")]
    assert len(pushed) and set(pushed["cycle"].tolist()) <= set(irq)
    rec.host_write(labels["seven"], 0x99)
    assert rec.writer(labels["seven"]) is None


@native
def test_a_watch_keeps_the_latest_writes_and_counts_the_rest():
    m, rec, _, labels, (count, seven, stack) = _game(
        watch=[("count", "count", 3), ("seven", "seven", 2), (0x1F0, 0x1FF, 0)]
    )
    n = m.ram[labels["count"]]
    got = rec.writes(count)
    assert got.dropped == n - 3 and len(got.log) == 3
    assert list(got.log["value"]) == [n - 2, n - 1, n]
    assert list(got.log["old"]) == [n - 3, n - 2, n - 1]
    assert set(got.log["pc"]) == {labels["bump"]} and set(got.log["op"]) == {0xEE}
    assert np.all(np.diff(got.log["cycle"]) > 0)
    assert len(rec.writes(count).log) == 0
    same = rec.writes(seven).log
    assert len(same) == 2 and set(same["value"]) == set(same["old"]) == {7}
    pushes = rec.writes(stack)
    assert len(pushes.log) == 0 and pushes.dropped >= 3 * n
    with pytest.raises(ValueError):
        rec.writes(9)
    with pytest.raises(ValueError):
        rec.watch(0x20, 0x10)


@native
def test_the_trace_keeps_each_access_s_cycle_on_request():
    decodes = []
    m, _, tr, labels, _ = _game(
        hook=lambda mc: decodes.append((mc.mpu.pc, mc.cycle)), cycles=True
    )
    log, idx, vals, cycles = tr.snap()
    assert len(idx) == 2 * len(vals)
    cycles = np.frombuffer(cycles, "<u8").astype(np.int64)
    assert len(cycles) == len(log) and np.all(np.diff(cycles) >= 0)
    icr = [c for (a, _, w), c in zip(log, cycles) if a == 0xDC0D and not w]
    irq = [t for pc, t in decodes if pc == labels["irq"]]
    late = np.asarray(icr[-len(irq) :]) - np.asarray(irq)
    assert len(set(late.tolist())) == 1 and 0 < late[0] < 4
    assert m.cycle >= cycles[-1]
    assert len(_game(run=2000)[2].snap()) == 3


@native
def test_records_carry_cycles_through_calls():
    src = """
    entry: LDA $D012
           STA $D020
           RTS
    idle:  JMP idle
    """
    m = Machine(backend="native")
    labels = place(m.ram, src, ORG)
    m.reset(labels["idle"])
    rec = smc.Recorder(m, bytes(m.ram))
    smc.Tracer(rec, smc.trace_table(), labels["idle"], WINDOW, cycles=True)
    calls = smc.Calls(rec, [(smc.Tracer.CALL, labels["entry"], 0)] * 3, labels["idle"])
    m.run(m.cycle + 2000)
    calls.close()
    r = calls.take()
    cycles = np.frombuffer(r.cycles, "<u8").astype(np.int64)
    assert len(r.log) == 4 * 6 and len(cycles) == 6
    gaps = np.diff(cycles)
    assert gaps[0] == gaps[2] == gaps[4] and gaps[1] == gaps[3] > gaps[0]


def _moved(backend):
    src = """
    a:  INC $3000
        JMP a
    b:  INC $3001
    c:  JMP c
    """
    m = Machine(backend=backend)
    labels = place(m.ram, src, ORG)
    m.reset(labels["a"])
    out = m.run_program(Program(100_000).count_to(labels["a"], 3))
    assert out.status == "halt" and m.mpu.pc == labels["a"]
    hits = int(m.ram[0x3000])
    m.mpu.pc = labels["b"]
    assert m.moved()
    out = m.run_program(Program(100_000).run_to([labels["b"]]).run_to([labels["c"]]))
    assert out.status == "halt" and not m.moved()
    return hits, int(m.ram[0x3000]), int(m.ram[0x3001]), out.cycle


@pytest.mark.parametrize("backend", ["python", "native"])
def test_a_pc_moved_at_a_stop_is_decoded_again_before_the_run(backend):
    hits, after, flag, _ = _moved(backend)
    assert hits == after == 2 and flag == 1


def test_both_machines_run_a_moved_pc_alike():
    assert _moved("python") == _moved("native")


@native
def test_the_decode_hook_sees_the_moved_pc():
    src = """
    a:  INC $3000
        JMP a
    b:  JMP b
    """
    m = Machine(backend="native")
    labels = place(m.ram, src, ORG)
    start = m.reset(labels["a"])
    seen = []

    def trap(mc):
        mc.stop = True
        return False

    m.set_trap(trap, {labels["a"]})
    m.run(start + 1000)
    m.set_trap(None, set())
    stopped = m.cycle
    m.mpu.pc = labels["b"]
    m.set_decode_hook(lambda mc: seen.append((mc.mpu.pc, mc.cycle)))
    m.run(stopped + 30)
    assert seen[0][0] == labels["b"] and m.ram[0x3000] == 0
    assert {pc for pc, _ in seen} == {labels["b"]}


@native
@pytest.mark.parametrize("ntsc", [False, True])
def test_the_beam_of_each_traced_raster_read_is_the_line_it_read(ntsc):
    src = """
    loop: LDA $D012
          LDX $D011
          NOP
          JMP loop
    """
    m = Machine(backend="native", ntsc=ntsc)
    place(m.ram, src, ORG)
    start = m.reset(ORG)
    rec = smc.Recorder(m, bytes(m.ram))
    tr = smc.Tracer(rec, smc.trace_table(), NOWHERE, WINDOW, cycles=True)
    tr.phase(tr.CALL, m.mpu.sp)
    m.run(start + 3 * 20_000)
    log, _, _, cycles = tr.snap()
    beam = smc.beam_of(m, cycles)
    lo = np.array([v for a, v, _ in log if a == 0xD012])
    hi = np.array([v >> 7 for a, v, _ in log if a == 0xD011])
    rows = beam[np.array([a == 0xD012 for a, _, _ in log])]
    keep = ~((rows["line"] == 0) & (rows["cycle"] == 0))
    n = min(len(lo), len(hi))
    line = (lo[:n] | hi[:n] << 8)[keep[:n]]
    assert len(line) > 1000 and np.array_equal(line, rows["line"][:n][keep[:n]])
    assert len(set(rows["frame"].tolist())) >= 2


PARKED = """
        LDA #$05
first:  STA $D020
        STA $2000
        LDA #$06
second: STA $2001
spin:   JMP spin
"""


@native
def test_a_recorder_armed_at_a_parked_pc_gives_that_instruction_its_writes():
    m = Machine(backend="native")
    labels = place(m.ram, PARKED, 0x4000)
    m.reset(0x4000)
    m.run_program(Program(1000).run_to(labels["first"]))
    rec = smc.Recorder(m, bytes(m.ram))
    io, ram = rec.watch(0xD020, 0xD020), rec.watch(0x2000, 0x2001)
    m.run(m.cycle + 40)
    rec.finish()
    border = rec.writes(io).log
    assert list(border["pc"]) == [labels["first"]] and list(border["value"]) == [5]
    assert border["op"][0] == 0x8D
    stores = rec.writes(ram).log
    assert list(stores["pc"]) == [labels["first"] + 3, labels["second"]]
    assert list(stores["value"]) == [5, 6]
    assert rec.writer(0x2000).pc == labels["first"] + 3


TARGETED = """
        LDA #$02
        STA $D020
        LDA #$05
        STA $D020
        LDA #$07
        STA $D418
        LDA #$3F
        STA $DC02
        STA $DD02
        STA $2000
spin:   JMP spin
"""


@native
def test_watch_rows_name_the_chip_a_store_reached_and_its_register_before():
    m = Machine(backend="native")
    labels = place(m.ram, TARGETED, 0x4000)
    start = m.reset(0x4000)
    rec = smc.Recorder(m, bytes(m.ram))
    io, ram = rec.watch(0xD000, 0xDFFF), rec.watch(0x2000, 0x2000)
    m.run(start + 60)
    rec.finish()
    log = rec.writes(io).log
    assert [smc.TARGETS[t] for t in log["target"]] == [
        "vic",
        "vic",
        "sid",
        "cia1",
        "cia2",
    ]
    assert list(log["value"]) == [2, 5, 7, 0x3F, 0x3F]
    assert log["old"][1] == 0xF2 and log["old"][3] == 0
    row = rec.writes(ram).log
    assert smc.TARGETS[row["target"][0]] == "ram" and row["pc"][0] == labels["spin"] - 3


@native
@pytest.mark.parametrize("watched", [False, True])
def test_io_and_underlying_ram_keep_separate_writers(watched):
    m = Machine(backend="native")
    labels = place(
        m.ram,
        """
border: INC $D020
        LDA $D020
volume: STA $D418
same:   STA $D020
        LDA #$34
        STA $01
under:  STA $D020
spin:   JMP spin
""",
        ORG,
    )
    m.ram[0xD020] = m.ram[0xD418] = 0
    start = m.reset(ORG)
    rec = smc.Recorder(m, bytes(m.ram))
    if watched:
        watch = rec.watch(0xD020, 0xD418)
    m.run(start + 80)
    ram = rec.writer(0xD020)
    assert ram.kind == "cpu" and ram.pc == labels["under"] and ram.op == 0x8D
    assert rec.writer(0xD418) is None
    rec.host_write(1, 0x35)
    border = rec.writer(0xD020)
    volume = rec.writer(0xD418)
    assert border == smc.Writer("cpu", ORG, 0xEE, start)
    assert volume == smc.Writer("cpu", labels["volume"], 0x8D, start + 10)
    rows = rec.writers(0xD020, 0xD418)
    assert list(rows["pc"][[0, -1]]) == [ORG, labels["volume"]]
    if watched:
        log = rec.writes(watch).log
        assert list(log["pc"]) == [ORG, labels["volume"], labels["same"], ram.pc]
        assert [smc.TARGETS[t] for t in log["target"]] == ["vic", "sid", "vic", "ram"]
        assert log[2]["old"] == log[2]["value"] == log[0]["value"]
        assert log[3]["old"] == 0 and log[3]["value"] == 0x34
    rec.host_write(0xD020, 1)
    assert rec.writer(0xD020) is None
    rec.host_write(1, 0x34)
    assert rec.writer(0xD020) == ram


@native
def test_unwatched_cia_store_preserves_ram_writer_and_ignores_same_value():
    m = Machine(backend="native")
    labels = place(
        m.ram,
        """
        LDA #$34
        STA $01
        LDA #$3F
ram:    STA $DC02
        LDA #$37
        STA $01
        LDA #$3F
cia:    STA $DC02
        STA $DC02
spin:   JMP spin
""",
        ORG,
    )
    m.ram[0xDC02] = 0
    start = m.reset(ORG)
    rec = smc.Recorder(m, bytes(m.ram))
    m.run(start + 80)
    assert rec.writer(0xDC02).pc == labels["cia"]
    rec.host_write(1, 0x34)
    assert rec.writer(0xDC02).pc == labels["ram"]


@native
def test_mapped_operands():
    m = Machine(backend="native")
    labels = place(m.ram, GAME, ORG)
    start = m.reset(ORG)
    rec = smc.Recorder(m, bytes(m.ram))
    tr = smc.Tracer(rec, smc.trace_table(), NOWHERE, WINDOW)
    with pytest.raises(ValueError, match="not armed"):
        tr.operands()
    tr.track_operands((labels["loop"], labels["count"]))
    rec.begin()
    tr.phase(tr.CALL, m.mpu.sp)
    m.run(start + 40_000)
    facts = tr.operands()
    loop = labels["loop"]
    assert (loop, 5, 0xBD) in facts.fetches
    assert (loop, False, 5, 0, labels["tab"] + 2, 3) in facts.values
    assert (loop, False, 5, 0, labels["tab"] + 2, labels["tab"], 2) in facts.bases
    assert (labels["put"], True, 5, 0, labels["seven"], 7) in facts.values
    assert (labels["bump"], True, 5, 1, labels["count"], 1) in facts.values
    assert (5, 1) in facts.sampled
    tr.track_operands((loop, 0xD400))
    m.run(start + 50_000)
    assert tr.operands().sampled == {(5, None)}
