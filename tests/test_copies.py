"""Copy provenance on the native machine: the stores of a byte loaded from memory, through
the registers and the stack, each logged with its source; transformed bytes never."""

from __future__ import annotations

import pytest

from vagrant_moses import machine as vm
from vagrant_moses.machine import Copy, Machine

from asm import place
from test_drive import nop_rom

pytest.importorskip("jennings")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")

ORG = 0x1000

#: Copies (to screen RAM, RAM under I/O, the VIC-II, via the stack and transfers) and non-copies.
PROGRAM = """
  SEI
  LDX #$07
scr: LDA blk,X
scr_st: STA $0400,X
  DEX
  BPL scr
  LDA #$34
  STA $01
  LDX #$03
io: LDA blk,X
io_st: STA $D000,X
  DEX
  BPL io
  LDA #$37
  STA $01
  LDA blk
vic: STA $D020
  LDA b1
  PHA
  LDA #$00
  PLA
pla: STA $C000
  LDA b2
  TAX
  LDA #$00
  TXA
txa: STA $C001
  LDY b3
  TYA
  TAX
stx: STX $C002
  LAX b4
sax: SAX $C003
  LAX b4
  LDA b5
  SAX $C004
  LDA $E000
rom: STA $E000
  LDY #$03
dec: LDA enc,Y
  EOR #$5A
  STA enc,Y
  DEY
  BPL dec
  LDA blk
  CLC
  ADC #$00
  STA $C005
  LDA b6
  PHA
  PLA
  JSR sub
host: LDA b7
pause: STA $C007
l: JMP l
sub: PLA
  PLA
  STA $C006
  JMP host
blk: .byte 0B
b1: .byte 16
b2: .byte 21
b3: .byte 2C
b4: .byte 37
b5: .byte 42
b6: .byte 4D
b7: .byte 58
enc: .byte 01, 02, 03, 04
"""


def _machine(limit=65536):
    """A ROM-less native machine at ``PROGRAM``'s start, armed; its labels and a log of
    ``pc -> [cycle of each opcode fetch]``."""
    m = Machine(backend="native")
    labels = place(m.ram, PROGRAM, ORG)
    m.reset(ORG)
    m.copies_arm(limit)
    decodes = {}
    m.set_decode_hook(lambda mm: decodes.setdefault(mm.mpu.pc, []).append(mm.t))
    return m, labels, decodes


def _rows(labels):
    """``(label, dst, src, chip, src_chip)`` of the copies ``PROGRAM`` makes, in order."""
    blk = labels["blk"]
    return (
        [("scr_st", 0x0400 + x, blk + x, "ram", "ram") for x in range(7, -1, -1)]
        + [("io_st", 0xD000 + x, blk + x, "ram", "ram") for x in range(3, -1, -1)]
        + [
            ("vic", 0xD020, blk, "vic", "ram"),
            ("pla", 0xC000, blk + 1, "ram", "ram"),
            ("txa", 0xC001, blk + 2, "ram", "ram"),
            ("stx", 0xC002, blk + 3, "ram", "ram"),
            ("sax", 0xC003, blk + 4, "ram", "ram"),
            ("rom", 0xE000, 0xE000, "ram", "kernal"),
            ("pause", 0xC007, blk + 7, "ram", "ram"),
        ]
    )


def _expected(labels, decodes):
    """The ``Copy`` entries ``PROGRAM`` logs, each on its store's opcode fetch."""
    seen = {}
    out = []
    for label, dst, src, chip, src_chip in _rows(labels):
        pc = labels[label]
        n = seen[pc] = seen.get(pc, -1) + 1
        out.append(
            Copy(
                decodes[pc][n],
                pc,
                dst,
                src,
                chip,
                src_chip,
                dst >> 12 == 0xD and chip == "ram",
            )
        )
    return out


def _stop_at(m, labels, label):
    """Run to the decode of ``label``."""
    b = m.breakpoint(labels[label])
    m.run(m.cycle + 5000)
    assert m.last_stop.reason == "break" and m.mpu.pc == labels[label]
    m.clear_breakpoint(b)


def test_copies_are_logged_with_their_sources_and_transforms_are_not():
    m, labels, decodes = _machine()
    assert m.copies_armed and m.copies() == []
    _stop_at(m, labels, "l")
    assert m.copies() == _expected(labels, decodes)
    assert [c.under_io for c in m.copies()].count(True) == 4
    assert m.copies_dropped() == 0
    enc = labels["enc"]
    assert m.ram[enc : enc + 4] == bytes(b ^ 0x5A for b in (1, 2, 3, 4))
    assert m.ram[0xD000:0xD004] == bytes([0x0B, 0x16, 0x21, 0x2C])
    assert (m.ram[0xC003], m.ram[0xC004]) == (0x37, 0x37 & 0x42)


def test_take_empties_the_log_and_disarming_stops_it():
    m, labels, decodes = _machine()
    _stop_at(m, labels, "l")
    assert m.copies(take=True) == _expected(labels, decodes) and m.copies() == []
    m.copies_disarm()
    assert not m.copies_armed and m.copies() == [] and m.copies_dropped() == 0
    m.copies_arm()
    assert m.copies_armed and m.copies() == []


def test_the_log_keeps_the_latest_and_counts_what_it_dropped():
    m, labels, decodes = _machine(limit=3)
    _stop_at(m, labels, "l")
    want = _expected(labels, decodes)
    assert m.copies() == want[-3:] and m.copies_dropped() == len(want) - 3
    m, labels, _ = _machine(limit=0)
    _stop_at(m, labels, "l")
    assert m.copies() == [] and m.copies_dropped() == len(want)


def test_a_clone_carries_the_origins_and_the_log():
    m, labels, decodes = _machine()
    _stop_at(m, labels, "pause")
    copy = m.clone()
    assert copy.copies_armed and copy.copies() == m.copies()
    for machine in (m, copy):
        _stop_at(machine, labels, "l")
    assert copy.copies() == m.copies() == _expected(labels, decodes)
    m.copies_disarm()
    assert copy.copies_armed and not m.clone().copies_armed


def test_the_host_setting_a_register_or_resuming_forgets_its_origin():
    m, labels, _ = _machine()
    _stop_at(m, labels, "pause")
    m.mpu.a = m.mpu.a
    _stop_at(m, labels, "l")
    assert m.copies()[-1].dst == 0xE000
    m, labels, _ = _machine()
    _stop_at(m, labels, "pause")
    m.mpu.x, m.mpu.y, m.mpu.pc = 0, 0, labels["pause"]
    _stop_at(m, labels, "l")
    assert m.copies(take=True)[-1].dst == 0xC007
    m.resume(labels["pause"], a=m.mpu.a)
    _stop_at(m, labels, "l")
    assert m.copies() == []


def test_a_drive_on_the_bus_leaves_the_copies_as_they_were():
    m, labels, decodes = _machine()
    m.attach_drive(8, "1541", None, rom=nop_rom())
    _stop_at(m, labels, "pause")
    copy = m.clone()
    for machine in (m, copy):
        _stop_at(machine, labels, "l")
    assert copy.drives == [8]
    assert copy.copies() == m.copies() == _expected(labels, decodes)


def test_watch_stops_and_a_segment_profiler_leave_the_copies_as_they_were():
    m, labels, decodes = _machine()
    m.profile_segments()
    w = m.watchpoint(0xC000, 0xC001, "w")
    stops = []
    while m.mpu.pc != labels["l"]:
        m.run(m.cycle + 5000)
        if m.last_stop is not None:
            stops.append(m.last_stop)
    assert [s.addr for s in stops if s.reason == "watch"] == [0xC000, 0xC001]
    m.clear_watchpoint(w)
    assert m.copies() == _expected(labels, decodes)


def test_the_python_machine_has_no_copy_provenance():
    python = Machine(backend="python")
    with pytest.raises(NotImplementedError):
        python.copies_arm()
    python.copies_disarm()
    assert not python.copies_armed and python.copies() == []
    assert python.copies(take=True) == [] and python.copies_dropped() == 0


@pytest.mark.roms
def test_a_booted_c64_with_a_drive_logs_the_same_copies(real):
    """Under the real KERNAL with a 1541 on the bus, as on the ROM-less machine."""
    # pylint: disable=import-outside-toplevel
    from vagrant_moses import kernal, roms

    try:
        dos = roms.drive_rom("1541")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1541", None, rom=dos)
    labels = place(m.ram, PROGRAM, ORG)
    m.copies_arm()
    m.resume(ORG)
    _stop_at(m, labels, "l")
    got = [(c.pc, c.dst, c.src, c.chip, c.src_chip) for c in m.copies()]
    assert got == [(labels[r[0]], *r[1:]) for r in _rows(labels)]
