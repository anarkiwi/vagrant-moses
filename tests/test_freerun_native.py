"""vagrant_moses.freerun on vagrant-moses' native trace facts: the same facts as the two-pass
reference (:mod:`freerun_reference`), interrupt entries' beam positions, the beam in run
states, value search, who writes a range and resuming with a snapshot's chip state."""

import crunch_progs as C
import freerun_reference as R
import numpy as np
import pytest
import test_freerun as T
import vsf_progs
from deity_informant_6502.isa import MEM_MODES, OPCODES
from progs import assemble

from vagrant_moses import freerun
from vagrant_moses import roms as vroms
from vagrant_moses import smc, vsf

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

# Raster IRQs at lines $40 and $C0, KERNAL banked out, each handler pointing $FFFE at the other.
RASTER = """
.org $C000
start:
  SEI
  LDA #$7F
  STA $DC0D
  STA $DD0D
  LDA $DC0D
  LDA $DD0D
  LDA #$35
  STA $01
  LDA #lo(ha)
  STA $FFFE
  LDA #hi(ha)
  STA $FFFF
  LDA #$1B
  STA $D011
  LDA #$40
  STA $D012
  LDA #$01
  STA $D01A
  STA $D019
  CLI
spin:
  JMP spin
ha:
  PHA
  LDA #$C0
  STA $D012
  STA $D020
  LDA #lo(hb)
  STA $FFFE
  LDA #hi(hb)
  STA $FFFF
  INC $C300
  ASL $D019
  PLA
  RTI
hb:
  PHA
  LDA #$40
  STA $D012
  LDA #lo(ha)
  STA $FFFE
  LDA #hi(ha)
  STA $FFFF
  INC $C301
  ASL $D019
  PLA
  RTI
end:
"""

# Waits for raster line $80, then counts.
WAIT = """
.org $C000
start:
  SEI
wait:
  LDA $D012
  CMP #$80
  BNE wait
hit:
  INC $C100
spin:
  JMP spin
end:
"""

# The undocumented NOP zp and NOP abs, then a plain load.
NOPS = """
.org $C000
start:
  .byte $04, $FB
  .byte $0C, $00, $C1
  LDA $FB
spin:
  JMP spin
end:
"""

# A RAM IRQ handler counting at $C100 under a raster interrupt the snapshot set up.
SPIN = """
.org $C000
spin:
  JMP spin
irq:
  INC $C100
  ASL $D019
  RTI
"""


# The facts the reference does not observe.
_BEAMS_AND_COPIES = (
    "entry_beams",
    "io_beams",
    "bank_entry_beams",
    "bank_io_beams",
    "copies",
    "copy_pcs",
    "copies_dropped",
)

# $E544 as SEC, RTS in RAM and as the KERNAL's own code, each called under its mapping, and a
# (zp),Y read of the screen and RMW of the border between them.
MAPPED = """
.org $C000
start:
  SEI
  LDA #$38
  STA $E544
  LDA #$60
  STA $E545
  LDA #$35
  STA $01
  JSR $E544
  INC $D020
  LDA #$37
  STA $01
  JSR $E544
  LDA #$04
  STA $FC
  LDY #$02
  LDA ($FB),Y
spin:
  JMP spin
end:
"""


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


def _both(monkeypatch, fn):
    """``fn()`` as freerun observes, then as the two-pass reference does."""
    new = fn()
    with monkeypatch.context() as mp:
        mp.setattr(freerun, "_observe", R.observe)
        old = fn()
    return new, old


def _same(new, old):
    d = new.to_dict()
    for name in _BEAMS_AND_COPIES:
        d.pop(name, None)
    assert d == old.to_dict()


def _prog(src):
    img, labels = assemble(src, 0xC000)
    return img, labels, [(0xC000, labels.get("end", 0xC100))]


def test_run_facts_match_the_two_pass_reference(roms, monkeypatch):
    img, _, segments = T._program()  # pylint: disable=protected-access
    new, old = _both(monkeypatch, lambda: freerun.run(img, 0xC000, 20, segments, roms))
    assert old.fetches and old.accesses and old.entries == {0xFF48: "irq"}
    _same(new, old)


def test_resume_facts_match_the_two_pass_reference(roms, monkeypatch):
    img, labels = assemble(SPIN, 0xC000)
    img[0xFFFE:0x10000] = labels["irq"].to_bytes(2, "little")
    regs = {"pc": labels["spin"], "p": 0x20, "port_dir": 0x2F, "port_data": 0x35}
    new, old = _both(monkeypatch, lambda: freerun.resume(img, regs, 4, roms))
    assert old.entries == {labels["irq"]: "irq"}
    _same(new, old)


@pytest.mark.parametrize("quiet", [True, False])
def test_play_facts_match_the_two_pass_reference(roms, monkeypatch, quiet):
    img, labels = assemble(
        """
.org $1000
init:
  STA $1100
  RTS
play:
  LDX $1100
  LDA tab,X
  STA $D400,X
  INC $1101
  RTS
tab:
  .byte 7,8,9
""",
        0x1000,
    )
    segments = [(0x1000, labels["tab"] + 3)]
    entries = ((labels["init"], 0x37), (labels["play"], 0x37))
    new, old = _both(
        monkeypatch,
        lambda: freerun.play(img, segments, entries, [1, 3], 6, roms, quiet=quiet),
    )
    assert old.accesses[(labels["play"] + 6, True)] == [0xD400, 0xD402]
    _same(new, old)


@pytest.mark.parametrize("prog", [C.chain, C.in_place, C.stack_key])
def test_stage_facts_match_the_two_pass_reference(roms, monkeypatch, prog):
    p = prog()
    new, old = _both(
        monkeypatch, lambda: freerun.stages(p.image, p.entry, 3, p.segments, roms)
    )
    assert [s.pc for s in new] == [s.pc for s in old] and len(new) >= 2
    for a, b in zip(new, old):
        _same(a.facts, b.facts)


def test_the_undocumented_nops_read_their_operand(roms, monkeypatch):
    """The recorder's opcode table reads at a NOP's operand, as the CPU does; the reference's
    has no read there and so no access. Everything else is the same."""
    img, labels, segments = _prog(NOPS)
    new, old = _both(monkeypatch, lambda: freerun.run(img, 0xC000, 2, segments, roms))
    assert new.accesses[(0xC000, False)] == [0xFB]
    assert new.accesses[(0xC002, False)] == [0xC100]
    assert (0xC000, False) not in old.accesses and (0xC002, False) not in old.accesses
    assert new.accesses[(labels["spin"] - 2, False)] == [0xFB]
    for k in ((0xC000, False), (0xC002, False)):
        del new.accesses[k]
        assert new.bank_accesses[(*k, 7)] == old.bank_accesses[(*k, 7)]
    _same(new, old)


def test_the_opcode_table_differs_only_at_nops_with_an_operand():
    new = np.frombuffer(smc.trace_table(), "<u2")
    old = np.frombuffer(R.trace_table(), "<u2")
    differ = {OPCODES[op] for op in np.flatnonzero(new != old)}
    assert differ and all(mn == "NOP" and md in MEM_MODES for mn, md in differ)
    assert not old[new != old].any() and np.all(new[new != old] & 1 << 4)


def test_interrupt_entries_carry_their_beam_positions(roms, monkeypatch):
    """Two raster handlers chained through the RAM vector: each is an entry, entered on its
    own line; the vector-target reference named only the one the vector held last."""
    img, labels, segments = _prog(RASTER)
    new, old = _both(monkeypatch, lambda: freerun.run(img, 0xC000, 6, segments, roms))
    ha, hb = labels["ha"], labels["hb"]
    assert new.entries[ha] == new.entries[hb] == "irq"
    assert len({ha, hb} & set(old.entries)) == 1
    assert {ln for ln, _ in new.entry_beams[ha]} == {0x40}
    assert {ln for ln, _ in new.entry_beams[hb]} == {0xC0}
    assert all(c < 20 for _, c in new.entry_beams[ha] + new.entry_beams[hb])
    assert set(new.entry_beams) <= set(new.entries)


def test_entry_beams_round_trip_and_union(roms):
    img, labels, segments = _prog(RASTER)
    f = freerun.run(img, 0xC000, 3, segments, roms)
    back = type(f).loads(f.dumps())
    assert back.entry_beams == f.entry_beams and back == f
    g = type(f)(entry_beams={labels["ha"]: [[1, 2]], 0x10: [[3, 4]]})
    u = f.union(g)
    assert [1, 2] in u.entry_beams[labels["ha"]] and u.entry_beams[0x10] == [[3, 4]]
    assert all(b in u.entry_beams[labels["ha"]] for b in f.entry_beams[labels["ha"]])


def test_io_accesses_carry_their_bus_cycles_beam(roms):
    """The handler at line $40 stores $D012 then $D020 a few cycles after its entry, and
    acknowledges with a read and a write of $D019; the set-up's stores are on its own beam.
    """
    img, labels, segments = _prog(RASTER)
    f = freerun.run(img, 0xC000, 6, segments, roms)
    ha = labels["ha"]
    border = f.io_beams[(ha + 6, 0xD020, "write")]
    assert {ln for ln, _ in border} == {0x40}
    entry = [c for _, c in f.entry_beams[ha]]
    assert all(0 < c - e < 30 for (_, c), e in zip(border, entry)) and len(
        border
    ) == len(entry)
    raster = [c for _, c in f.io_beams[(ha + 3, 0xD012, "write")]]
    assert [c + 4 for c in raster] == [c for _, c in border]
    ack = labels["hb"] - 5
    reads, writes = (
        f.io_beams[(ack, 0xD019, "read")],
        f.io_beams[(ack, 0xD019, "write")],
    )
    assert all(w[1] - r[1] == 2 and w[0] == r[0] == 0x40 for r, w in zip(reads, writes))
    assert {ln for ln, _ in f.io_beams[(labels["hb"] + 3, 0xD012, "write")]} == {0xC0}
    for (pc, addr, kind), beams in f.io_beams.items():
        assert pc in f.starts and 0xD000 <= addr <= 0xDFFF and beams
        assert addr in f.accesses[(pc, kind == "write")]
    assert sorted({(p, a) for p, a, _ in f.io_beams}) == sorted(
        {(p, a) for (p, _), v in f.accesses.items() for a in v if 0xD000 <= a <= 0xDFFF}
    )


def test_each_mapping_of_an_address_keeps_its_own_facts(roms, monkeypatch):
    img, labels, segments = _prog(MAPPED)
    new, old = _both(monkeypatch, lambda: freerun.run(img, 0xC000, 3, segments, roms))
    for name in ("bank_edges", "bank_fetches", "bank_accesses"):
        assert getattr(new, name) == getattr(old, name)
    rom = roms[0xE000][0x544]
    assert new.fetches[0xE544] == sorted((0x38, rom)) and new.banks[0xE544] == [5, 7]
    assert new.bank_fetches[0xE544, 5] == [0x38] and new.bank_fetches[0xE544, 7] == [
        rom
    ]
    assert (0xE545, 5) in new.bank_fetches and (0xE545, 7) not in new.bank_fetches
    assert new.for_bank(5).fetches[0xE544] == [0x38]
    assert new.bank_accesses[labels["spin"] - 2, False, 7] == [0x402]
    ((pc, addr, kind, bank),) = [
        k for k in new.bank_io_beams if k[1:3] == (0xD020, "read")
    ]
    assert (
        bank == 5
        and new.bank_io_beams[pc, addr, kind, 5] == new.io_beams[pc, addr, kind]
    )
    assert new.bank_io_beams[pc, addr, "write", 5] == new.io_beams[pc, addr, "write"]


def test_interrupt_entries_are_kept_by_the_handlers_mapping(roms):
    img, labels, segments = _prog(RASTER)
    f = freerun.run(img, 0xC000, 6, segments, roms)
    for name in ("ha", "hb"):
        assert f.bank_entry_beams[labels[name], 5] == f.entry_beams[labels[name]]
    assert {mapping for _, mapping in f.bank_entry_beams} == {5}


def test_facts_do_not_depend_on_when_the_rings_are_folded(roms, monkeypatch):
    """Folds inside an instruction, between an ``INC``'s read and write or a pointer's bytes
    and its data, give the facts of one fold a frame."""
    img, _, segments = _prog(MAPPED)
    whole = freerun.run(img, 0xC000, 1, segments, roms)
    made = freerun._Host.go  # pylint: disable=protected-access

    def go(self, *args):
        self.step = 1
        made(self, *args)

    monkeypatch.setattr(freerun._Host, "go", go)  # pylint: disable=protected-access
    assert freerun.run(img, 0xC000, 1, segments, roms) == whole


def test_observe_refuses_a_machine_whose_rings_are_in_use(roms):
    m = freerun.boot(roms)
    m.history_arm(8)
    with pytest.raises(ValueError, match="unarmed"):
        freerun.observe(m, roms, 100)
    m.history_disarm()
    freerun.observe(m, roms, 100)
    assert not m.history_armed and not m.access_armed


def test_io_beams_round_trip_and_union(roms):
    img, labels, segments = _prog(RASTER)
    f = freerun.run(img, 0xC000, 3, segments, roms)
    back = type(f).loads(f.dumps())
    assert back.io_beams == f.io_beams and back == f
    site = (labels["ha"] + 6, 0xD020, "write")
    g = type(f)(io_beams={site: [[1, 2]], (0x10, 0xD400, "read"): [[3, 4]]})
    u = f.union(g)
    assert u.io_beams[site] == sorted(f.io_beams[site] + [[1, 2]])
    assert u.io_beams[(0x10, 0xD400, "read")] == [[3, 4]]
    assert "io_beams" not in type(f)().to_dict()


def test_run_states_carry_the_beam(roms):
    img, labels, segments = _prog(WAIT)
    hit, end = freerun.states(
        img, 0xC000, 3, segments, [f"pc={labels['hit']}", "end"], roms
    )
    assert hit.line == 0x80 and 0 <= hit.line_cycle < 63
    assert 0 <= end.line < 312 and 0 <= end.line_cycle < 63
    p = C.chain()
    st = freerun.stages(p.image, p.entry, 2, p.segments, roms)
    assert all(0 <= s.state.line < 312 for s in st)


def test_where_finds_a_value_in_each_state(roms):
    p = C.chain()
    start, unpacked = freerun.states(
        p.image, p.entry, 3, p.segments, ["stage=0", "unpacked"], roms
    )
    seq = p.plain[0x100:0x110]
    got = freerun.where([start, None, unpacked], seq)
    assert got[0] == [] and got[1] is None and 0xC100 in got[2]
    byte = freerun.where([unpacked], seq[0])[0]
    assert 0xC100 in byte and len(byte) == int(np.sum(unpacked.ram == seq[0]))
    assert all(unpacked.ram[a] == seq[0] for a in byte)
    st = freerun.stages(p.image, p.entry, 3, p.segments, roms)
    assert 0xC100 in freerun.where(st, seq)[-1]
    with pytest.raises(ValueError):
        freerun.where([unpacked], b"")


def test_who_writes_names_the_last_writers_and_logs_the_writes(roms):
    """The decrunch writes the payload, then the XOR decrypt writes it again; up to the
    decrypt's stage cut only the decrunch has."""
    p = C.chain()
    put = p.labels["put"]
    w = freerun.who_writes(p.image, p.entry, 3, 0xC100, 0xC10F, p.segments, roms=roms)
    assert sorted(w.last) == list(range(0xC100, 0xC110))
    assert {(v["kind"], v["pc"], v["op"]) for v in w.last.values()} == {
        ("cpu", 0xC007, 0x9D)
    }
    assert [r["pc"] for r in w.log] == [put] * 16 + [0xC007] * 16 and w.dropped == 0
    assert [r["value"] for r in w.log[16:]] == list(p.plain[0x100:0x110])
    assert [r["old"] for r in w.log[16:]] == [
        b ^ C.CHAIN_KEY for b in p.plain[0x100:0x110]
    ]
    assert all(a["cycle"] < b["cycle"] for a, b in zip(w.log, w.log[1:]))
    early = freerun.who_writes(
        p.image, p.entry, 3, 0xC100, 0xC10F, p.segments, "stage=1", roms=roms
    )
    assert {v["pc"] for v in early.last.values()} == {put} and len(early.log) == 16
    few = freerun.who_writes(
        p.image, p.entry, 3, 0xC100, None, p.segments, limit=1, roms=roms
    )
    assert list(few.last) == [0xC100] and len(few.log) == 1 and few.dropped == 1
    assert few.log[0]["pc"] == 0xC007
    never = freerun.who_writes(p.image, p.entry, 3, 0xC100, at="pc=$1234", roms=roms)
    assert never is None


def _snapshot_program():
    img, labels = assemble(SPIN, 0xC000)
    img[0xFFFE:0x10000] = labels["irq"].to_bytes(2, "little")
    regs = {
        "pc": labels["spin"],
        "p": 0x20,
        "sp": 0xF0,
        "port_dir": 0x2F,
        "port_data": 0x35,
    }
    vic = bytearray(64)
    vic[0x11], vic[0x1A], vic[0x20] = 0x1B, 0x01, 0x02
    return img, labels, regs, vsf_progs.snapshot(vic, compare=0x80)


def test_resume_takes_chip_state_from_a_snapshot(roms):
    """The snapshot's raster interrupt drives the handler at its line, the KERNAL's timer
    interrupt is not there; without the snapshot the booted CIA's is."""
    img, labels, regs, data = _snapshot_program()
    assert vsf.chips(data).vic.raster_compare == 0x80
    f = freerun.resume(img, regs, 5, roms, chips=data)
    irq = labels["irq"]
    assert f.entries == {irq: "irq"} and {ln for ln, _ in f.entry_beams[irq]} == {0x80}
    assert 4 <= len(f.writes[0xC100]) <= 6
    booted = freerun.resume(img, regs, 5, roms)
    assert len({ln for ln, _ in booted.entry_beams[irq]}) > 1


def test_states_and_stages_resume_with_chip_state(roms):
    img, labels, regs, data = _snapshot_program()
    (end,) = freerun.states(img, regs, 3, at=["end"], roms=roms, chips=data)
    assert end.vic[0x20] & 0x0F == 2 and end.ram[0xC100] >= 2
    st = freerun.stages(img, regs, 2, roms=roms, chips=data)
    assert st[0].pc == labels["spin"] and labels["irq"] in st[0].facts.starts
    assert st[0].state.pc == labels["spin"] and st[0].state.sp == 0xF0
    w = freerun.who_writes(img, regs, 3, 0xC100, roms=roms, chips=data)
    assert w.last[0xC100]["pc"] == labels["irq"]
    with pytest.raises(ValueError):
        freerun.states(img, 0xC000, 1, roms=roms, chips=data)
