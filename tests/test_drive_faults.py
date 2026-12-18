"""Drive RAM faults for nybulah's RAM tester: stuck bits, coupled cells and aliased spans,
as the CPU, the host and the drive's RAM mirrors see them, and their state."""

from __future__ import annotations

import pytest

from asm import assemble
from test_drive import CODE, drive
from vagrant_moses.drive import FAULTS, Drive

OUT = 0x0400


def cpu_run(d: Drive, src: str) -> bytes:
    """Run ``src`` at :data:`CODE` to its return; the 16 bytes it left at :data:`OUT`."""
    d.write(CODE, assemble(src, CODE)[0])
    d.call(CODE)
    assert d.run_until_halted(10_000)
    return d.read(OUT, 16)


def test_a_stuck_bit_reads_forced_for_the_cpu_host_and_mirrors():
    d = drive()
    d.add_fault("stuck", 0x0642, 0x08, 0x08)
    out = cpu_run(
        d,
        "  LDA #$00\n  STA $0642\n  LDA $0642\n  STA $0400\n"
        "  LDA $2642\n  STA $0401\n  LDA #$F7\n  STA $0642\n  LDA $0642\n"
        "  STA $0402\n  RTS\n",
    )
    assert out[:3] == bytes([0x08, 0x08, 0xFF])
    assert d.peek(0x0642) == 0xFF and d.cpu_read(0x0642) == 0xFF
    d.poke(0x0642, 0x00)
    assert d.peek(0x0642) == 0x08
    assert d.faults == [("stuck", 0x0642, 0x08, 0x08)]
    d.clear_faults()
    assert d.peek(0x0642) == 0x00 and d.faults == []


def test_a_stuck_bit_only_forces_its_mask():
    d = drive()
    d.add_fault("stuck", 0x0700, 0x81, 0x01)
    d.poke(0x0700, 0xFE)
    assert d.peek(0x0700) == 0x7F
    d.poke(0x0700, 0x00)
    assert d.peek(0x0700) == 0x01


COUPLING = """
  LDA #$00
  STA $0510
  STA $0511
  LDA #$01
  STA $0510
  LDA $0511
  STA $0400
  LDA #$00
  STA $0511
  LDA #$03
  STA $0510
  LDA $0511
  STA $0401
  LDA #$00
  STA $0510
  LDA #$FE
  STA $0510
  LDA $0511
  STA $0402
  LDA #$00
  STA $0510
  LDA #$01
  STA $0510
  LDA $0510
  STA $0403
  RTS
"""


def test_a_rising_aggressor_bit_sets_the_victim_and_nothing_else_does():
    """nybulah's idempotent coupling fault: a write taking the bit from 0 to 1 sets it at
    the victim, after the aggressor write lands; a write leaving it 1, or keeping it 0,
    leaves the victim be."""
    d = drive()
    d.add_fault("coupling", 0x0510, 0x01, 0x0511)
    assert cpu_run(d, COUPLING)[:4] == bytes([0x01, 0x00, 0x00, 0x01])
    d.poke(0x0510, 0x00)
    d.poke(0x0511, 0x00)
    d.poke(0x0510, 0x01)
    assert d.peek(0x0511) == 0x01


def test_a_coupling_mask_sets_every_bit_of_it():
    d = drive()
    d.add_fault("coupling", 0x0520, 0x06, 0x0521)
    d.poke(0x0520, 0x02)
    assert d.peek(0x0521) == 0x06
    d.poke(0x0521, 0x00)
    d.poke(0x0520, 0x06)
    assert d.peek(0x0521) == 0x00


ALIAS = """
  LDA #$5A
  STA $9123
  LDA $8123
  STA $0400
  LDA #$A5
  STA $8FFF
  LDA $9FFF
  STA $0401
  RTS
"""


def test_an_aliased_span_repeats_its_backing_bytes():
    d = drive(expansion=[(0x8000, 0xA000)])
    d.write(0x8000, bytes(range(256)))
    d.write(0x9000, bytes(256))
    d.add_fault("alias", 0x8000, 0xA000, 0x1000)
    assert d.read(0x9000, 256) == bytes(range(256))
    assert cpu_run(d, ALIAS)[:2] == bytes([0x5A, 0xA5])
    d.write(0x9200, b"\x11\x22")
    assert d.read(0x8200, 2) == b"\x11\x22"
    d.clear_faults()
    d.poke(0x9200, 0x33)
    assert d.peek(0x8200) == 0x11


def test_an_expansion_of_fewer_bytes_is_mirrored_and_kept():
    d = drive(expansion=[(0x8000, 0xA000, 0x1000)])
    assert cpu_run(d, ALIAS)[:2] == bytes([0x5A, 0xA5])
    d.clear_faults()
    d.poke(0x9300, 0x44)
    assert d.peek(0x8300) == 0x44 and d.faults == []


def test_an_alias_over_the_1541_ram_reaches_its_mirrors():
    d = drive()
    d.add_fault("alias", 0x0400, 0x0800, 0x0200)
    d.poke(0x2700, 0x99)
    assert d.peek(0x0500) == 0x99 and d.peek(0x0300) != 0x99


def test_faults_survive_save_and_load():
    d = drive()
    d.add_fault("stuck", 0x0642, 0x08, 0x08)
    d.add_fault("coupling", 0x0510, 0x01, 0x0511)
    state = d.save()
    e = drive()
    e.load(state)
    assert e.faults == d.faults and e.peek(0x0642) & 0x08
    e.poke(0x0510, 0x01)
    assert e.peek(0x0511) & 0x01
    e.clear_faults()
    e.load(state)
    assert e.faults == d.faults


@pytest.mark.parametrize(
    "kind, args",
    [
        ("stuck", (0x1800, 1, 1)),
        ("stuck", (0xC000, 1, 1)),
        ("stuck", (0x0100, 0x100, 1)),
        ("coupling", (0x0510, 0x00, 0x0511)),
        ("coupling", (0x0510, 0x01, 0x8000)),
        ("alias", (0x0400, 0x0900, 0x100)),
        ("alias", (0x0400, 0x0400, 0x100)),
        ("alias", (0x0400, 0x0800, 0)),
        ("alias", (0x0400, 0x0800, 0x400)),
        ("bridge", (1, 2, 3)),
        ("stuck", (1, 2)),
    ],
)
def test_faults_off_ram_or_malformed_are_refused(kind, args):
    d = drive()
    with pytest.raises(ValueError):
        d.add_fault(kind, *args)
    assert d.faults == []


def test_fault_kinds_and_mirrors_need_ram():
    assert set(FAULTS) == {"stuck", "coupling", "alias"}
    plain = Drive("1541", rom=bytes(0x4000), expansion=[(0x8000, 0xA000, 0x2000)])
    plain.poke(0x9000, 0x12)
    assert plain.peek(0x8000) != 0x12
    with pytest.raises(ValueError):
        Drive("1541", rom=bytes(0x4000), expansion=[(0x8000, 0xA000, 0)])
    d = Drive("1581", rom=bytes(0x8000))
    d.add_fault("alias", 0x0800, 0x2000, 0x0800)
    assert d.faults == [("alias", 0x0800, 0x2000, 0x0800)]
