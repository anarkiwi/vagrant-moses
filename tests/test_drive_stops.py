"""Breakpoints and watchpoints on the CPUs of drives on a C64's serial bus: each stop ends
the run with the whole machine at one moment (``docs/drives.md``, Stops)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from vagrant_moses import kernal
from vagrant_moses import machine as vm
from vagrant_moses.machine import Breakpoint, Machine, Stop, Watchpoint

from asm import place
from test_drive_smc import PROG, READY, UPLOAD, _uploader
from test_drive_smc import fixture_dos  # pylint: disable=unused-import

pytest.importorskip("jennings")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")

ORG = 0x1000
PAL = 985_248
DRIVE = 1_000_000
QUIET = (
    "  SEI\n  LDA #$0B\n  STA $D011\n  LDA #$7F\n  STA $DC0D\n  STA $DD0D\n"
    "  LDA $DC0D\n  LDA $DD0D\n"
)
SPIN = QUIET + "l: JMP l\n"  # no interrupts, no badlines: an instruction every 3 cycles
COUNT = QUIET + "l: INC $2000\n  JMP l\n"
INC, LOOP = 0xC000, 0xC003
MW = bytes([0xA9, 0x5A, 0x8D, 0x10, 0x05, 0x60])  # LDA #$5A, STA $0510, RTS


def _rom(code: bytes) -> bytes:
    """A 1541 ROM whose reset runs ``code`` at ``$C000``, the rest ``NOP``s."""
    rom = bytearray([0xEA] * 0x4000)
    rom[: len(code)] = code
    rom[-4:] = bytes([0x00, 0xC0, 0x00, 0xC0])
    return bytes(rom)


def _counter(store: int) -> bytes:
    """``INC store`` (6 cycles), ``JMP $C000`` (3)."""
    return _rom(bytes([0xEE, store & 0xFF, store >> 8, 0x4C, 0x00, 0xC0]))


def _machine(src=SPIN, roms=(_counter(0x0400), _counter(0x0401))):
    """A ROM-less native C64 running ``src`` at ``ORG`` past its first frame, 1541s on units
    8, 9, ... of ``roms``."""
    m = Machine(backend="native")
    place(m.ram, src, ORG)
    m.reset(ORG)
    for unit, rom in enumerate(roms, 8):
        m.attach_drive(unit, "1541", None, rom=rom)
    m.run(m.cycle + 20_000)
    return m


def _moment(m, stop) -> Fraction:
    """When the CPU of ``stop`` stood still, in seconds: a drive's at the instruction start
    its stop names, the C64's at the decode it stopped before."""
    if stop.unit is None:
        return Fraction(m.cycle - 1, PAL)
    return Fraction(m.drive_cpu(stop.unit)[6], DRIVE)


def _stops(m, limit, n=1 << 30):
    """Up to ``n`` stops of runs to ``limit``, each with its moment."""
    out = []
    while len(out) < n:
        m.run(limit)
        if m.last_stop is None:
            break
        out.append((m.last_stop, _moment(m, m.last_stop)))
    return out


def _brk(pc, cycle, unit):
    return Stop(
        "break", pc, None, None, None, None, cycle, False, (), False, None, unit
    )


def test_a_drive_breakpoint_stops_its_cpu_before_the_instruction_and_the_c64_after_it():
    m = _machine()
    spin = m.mpu.pc
    b = m.drive_breakpoint(8, LOOP)
    assert m.drive_breakpoints(8) == [Breakpoint(b, LOOP)] and m.breakpoints() == []
    last = None
    for _ in range(4):
        m.run(m.cycle + 100_000)
        pc, *_, cycle = m.drive_cpu(8)
        assert m.last_stop == _brk(LOOP, cycle, 8) and pc == LOOP
        assert last is None or cycle == last + 9
        tau, s = Fraction(cycle, DRIVE), m.cycle - 1
        assert Fraction(s - 3, PAL) <= tau < Fraction(s, PAL), (cycle, s)
        assert m.mpu.pc == spin
        assert cycle <= m.drive_cpu(9)[6] < cycle + 6
        last = cycle
    assert m.pending_break(8) is None and m.pending_hits(8) == 0
    m.drive_clear_breakpoint(8, b)
    assert m.drive_breakpoints(8) == []
    limit = m.cycle + 10_000
    m.run(limit)
    assert m.last_stop is None and m.cycle >= limit


def test_a_drive_watch_reports_the_write_and_stops_after_the_instruction():
    m = _machine()
    w = m.drive_watchpoint(9, 0x0401, 0x0401, "w")
    assert m.drive_watchpoints(9) == [
        Watchpoint(w, 0x0401, 0x0401, "w", None, 0xFF, False)
    ]
    for _ in range(3):
        before = m.drive_read(9, 0x0401, 1)[0]
        m.run(m.cycle + 100_000)
        pc, *_, cycle = m.drive_cpu(9)
        after = (before + 1) & 0xFF
        assert m.last_stop == Stop(
            "watch",
            INC,
            0x0401,
            after,
            before,
            w,
            cycle - 1,
            False,
            (w,),
            True,
            "ram",
            9,
        )
        assert pc == LOOP and m.drive_read(9, 0x0401, 1)[0] == after
        tau, s = Fraction(cycle, DRIVE), m.cycle - 1
        assert Fraction(s - 3, PAL) <= tau < Fraction(s, PAL)
        assert cycle < m.drive_cpu(8)[6] <= cycle + 6


def test_hits_wait_their_turn_and_a_breakpoint_is_owed_behind_them():
    m = _machine()
    w = m.drive_watchpoint(8, 0x0400, 0x0400, "rw")
    b = m.drive_breakpoint(8, LOOP)
    loop, read, write, again = (s for s, _ in _stops(m, m.cycle + 100_000, 4))
    assert loop == _brk(LOOP, loop.cycle, 8)
    assert (read.reason, read.write, read.cycle) == ("watch", False, loop.cycle + 6)
    assert (write.reason, write.write, write.target) == ("watch", True, w)
    assert (write.cycle, write.value) == (read.cycle + 2, (read.value + 1) & 0xFF)
    assert again == _brk(LOOP, loop.cycle + 9, 8)
    m.drive_clear_breakpoint(8, b)
    m.run(m.cycle + 100_000)
    assert m.pending_hits(8) == 1 and m.pending_break(8) is None
    m.drop_hits(8)
    assert m.pending_hits(8) == 0 and m.pending_hits() == 0
    m.drive_breakpoint(8, LOOP)
    m.run(m.cycle + 100_000)
    assert m.last_stop.write is False and m.pending_hits(8) == 1
    assert m.pending_break(8) is not None and m.pending_break(9) is None


def _probe():
    """One 1541 running from ``$0300`` in its RAM: ``LDX #1``, then a loop of ``LDA $17FF,X``
    (a dummy read of ``$1700``), ``LDA $FFFC``, ``STA $1C02`` and ``JMP $0302``."""
    m = _machine(roms=(_rom(bytes([0x4C, 0x00, 0x03])),))
    code = [
        0xA2,
        0x01,
        0xBD,
        0xFF,
        0x17,
        0xAD,
        0xFC,
        0xFF,
        0x8D,
        0x02,
        0x1C,
        0x4C,
        0x02,
        0x03,
    ]
    m.drive_write(8, 0x0300, bytes(code))
    m.drive_write(8, 0xC000, bytes([0x4C, 0x00, 0x03]))
    m.run(m.cycle + 1_000)
    return m


def test_a_dummy_read_of_a_chip_hits_with_the_chip_s_name():
    m = _probe()
    m.drive_watchpoint(8, 0x1700, 0x1C02)
    m.drive_watchpoint(8, 0xFFFC, 0xFFFC, "r")
    stops = [s for s, _ in _stops(m, m.cycle + 100_000, 11)]
    first = [s.addr for s in stops].index(0x1700)
    stops = stops[first : first + 8]
    assert [(s.addr, s.chip, s.dummy, s.pc, s.write) for s in stops[:4]] == [
        (0x1700, "open", True, 0x0302, False),
        (0x1800, "via1", False, 0x0302, False),
        (0xFFFC, "rom", False, 0x0305, False),
        (0x1C02, "via2", False, 0x0308, True),
    ]
    assert [s.cycle - stops[0].cycle for s in stops[:4]] == [0, 1, 5, 9]
    assert [s.cycle - 16 for s in stops[4:]] == [s.cycle for s in stops[:4]]
    m = _probe()
    w = m.drive_watchpoint(8, 0x1700, 0x17FF, dummy=False)
    m.run(m.cycle + 100_000)
    assert m.last_stop is None and m.drive_watchpoints(8)[0].dummy is False
    m.drive_clear_watchpoint(8, w)
    assert m.drive_watchpoints(8) == []


def test_c64_and_drive_stops_come_in_time_order():
    m = _machine(COUNT)
    w = m.watchpoint(0x2000, 0x2000, "w")
    m.drive_breakpoint(8, INC)
    m.drive_watchpoint(9, 0x0401, 0x0401, "w")
    start = (
        m.ram[0x2000],
        m.drive_read(8, 0x0400, 1)[0],
        m.drive_read(9, 0x0401, 1)[0],
    )
    limit = m.cycle + 2_000
    stops = _stops(m, limit)
    moments = [t for _, t in stops]
    assert moments == sorted(moments)
    units = [s.unit for s, _ in stops]
    end = (m.ram[0x2000], m.drive_read(8, 0x0400, 1)[0], m.drive_read(9, 0x0401, 1)[0])
    counts = [(e - s) & 0xFF for s, e in zip(start, end)]
    assert units.count(None) == counts[0] > 0
    assert units.count(8) - counts[1] in (0, 1) and units.count(9) == counts[2]
    assert all(s.target == w for s, _ in stops if s.unit is None)
    assert any(
        a[0].unit is not None and b[0].unit is None for a, b in zip(stops, stops[1:])
    )
    assert m.cycle >= limit


def test_a_clone_at_a_stop_replays_the_original():
    m = _machine(COUNT)
    m.drive_breakpoint(8, LOOP)
    m.watchpoint(0x2000, 0x2000, "w")
    _stops(m, m.cycle + 100_000, 5)
    while m.pending_hits() or m.pending_hits(8):
        m.run(m.cycle + 100_000)
    c = m.clone()
    assert (
        c.drive_breakpoints(8) == [] and c.watchpoints() == [] and c.last_stop is None
    )
    assert c.digest() == m.digest()
    c.drive_breakpoint(8, LOOP)
    c.watchpoint(0x2000, 0x2000, "w")
    limit = m.cycle + 20_000
    ours, theirs = _stops(m, limit), _stops(c, limit)
    assert len(ours) > 20 and ours == theirs
    assert c.digest() == m.digest() and c.cycle == m.cycle


def test_stops_change_nothing_but_where_runs_end():
    plain, armed, unmet = _machine(COUNT), _machine(COUNT), _machine(COUNT)
    ids = (
        armed.drive_breakpoint(8, INC),
        armed.drive_breakpoint(9, LOOP),
        armed.drive_watchpoint(9, 0x0401, 0x0401),
    )
    unmet.drive_breakpoint(8, 0x1234)
    unmet.drive_watchpoint(9, 0x0700, 0x07FF)
    limit = plain.cycle + 50_000
    assert len(_stops(armed, limit)) > 1000 and not _stops(unmet, limit)
    for clear, unit, i in zip(
        (armed.drive_clear_breakpoint,) * 2 + (armed.drive_clear_watchpoint,),
        (8, 9, 9),
        ids,
    ):
        clear(unit, i)
    armed.drop_hits(9)
    for m in (plain, armed, unmet):
        m.run(limit + 1_000)
    assert armed.digest() == plain.digest() == unmet.digest()
    assert armed.drive_cpu(9) == plain.drive_cpu(9)


def test_a_breakpoint_at_a_drive_s_pc_stops_before_it_moves():
    m = _machine()
    m.drive_breakpoint(8, LOOP)
    m.run(m.cycle + 100_000)
    pc, *_, cycle = m.drive_cpu(9)
    m.drive_breakpoint(9, pc)
    m.run(m.cycle + 100_000)
    assert m.last_stop == _brk(pc, cycle, 9) and m.drive_cpu(9)[6] == cycle


def test_run_until_lines_ends_at_a_drive_stop():
    m = _machine()
    m.drive_breakpoint(9, LOOP)
    reason, cycle, _ = m.run_until_lines("atn", m.cycle + 100_000)
    assert reason == "stopped" and m.last_stop.unit == 9 and cycle == m.cycle - 1


def test_drive_stops_need_an_attached_drive_and_a_native_machine():
    m = _machine(roms=(_counter(0x0400),))
    with pytest.raises(ValueError):
        m.drive_breakpoint(9, 0xC000)
    with pytest.raises(ValueError):
        m.drive_clear_breakpoint(8, 7)
    with pytest.raises(ValueError):
        m.drive_clear_watchpoint(8, 7)
    with pytest.raises(ValueError):
        m.drive_watchpoint(8, 0x0400, 0x0400, "x")
    assert m.drive_watchpoints(8) == [] and m.pending_break(8) is None
    m.set_decode_hook(lambda mm: mm.drive_breakpoint(8, 0xC000))
    with pytest.raises(RuntimeError, match="running"):
        m.run(m.cycle + 100)
    assert m.drive_breakpoints(8) == []
    python = Machine(backend="python")
    for call in (python.drive_breakpoint, python.drive_watchpoint):
        with pytest.raises(NotImplementedError):
            call(8, 0xC000)
    python.drop_hits(8)
    assert python.pending_hits(8) == 0 and python.pending_break(8) is None
    assert vm.DRIVE_CHIPS[0] == "ram" and "via2" in vm.DRIVE_CHIPS


def test_a_jam_ends_a_run_with_drives_attached():
    m = _machine("  .byte $02\n", (_counter(0x0400),))
    assert m.jammed
    cycle = m.cycle
    m.run(m.cycle + 100_000)
    assert m.jammed and m.cycle == cycle
    assert abs(Fraction(m.drive_cpu(8)[6], DRIVE) - Fraction(cycle, PAL)) < Fraction(
        10, DRIVE
    )
    assert m.run_until_lines("atn", m.cycle + 100)[0] == "stopped" and m.cycle == cycle


def _next(m):
    """The stop of a run of at most 200,000 cycles, or ``None``."""
    m.run(m.cycle + 200_000)
    return m.last_stop


@pytest.mark.roms
def test_code_sent_by_m_w_and_run_by_m_e_stops_at_its_breakpoint_and_watch(real, dos):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1541", None, rom=dos)
    m.attach_drive(9, "1541", None, rom=dos)
    m.run(m.cycle + 3_000_000)
    m.drive_breakpoint(8, UPLOAD)
    w = m.drive_watchpoint(8, 0x0510, 0x0510, "w")
    prog = _uploader(8, MW)
    m.ram[PROG : PROG + len(prog)] = prog
    kernal.type(m, f"SYS{PROG}\r")
    start, brk = m.cycle, None
    while brk is None:
        assert m.cycle - start < 20_000_000
        brk = _next(m)
    assert brk == _brk(UPLOAD, m.drive_cpu(8)[6], 8) and m.drive_cpu(8)[0] == UPLOAD
    assert m.drive_read(8, UPLOAD, len(MW)) == MW
    tau, s = Fraction(brk.cycle, DRIVE), m.cycle - 1
    assert Fraction(s - 7, PAL) <= tau < Fraction(s, PAL)
    assert brk.cycle <= m.drive_cpu(9)[6] < brk.cycle + 7
    fork = m.clone()
    fork.drive_watchpoint(8, 0x0510, 0x0510, "w")
    assert fork.digest() == m.digest()
    watch = _next(m)
    assert watch == Stop(
        "watch",
        UPLOAD + 2,
        0x0510,
        0x5A,
        watch.old,
        w,
        watch.cycle,
        False,
        (w,),
        True,
        "ram",
        8,
    )
    assert m.drive_cpu(8)[0] == UPLOAD + 5 and watch.cycle == m.drive_cpu(8)[6] - 1
    assert _next(fork) == watch and fork.digest() == m.digest()
    readies = bytes(m.ram[0x400:0x7E8]).count(READY)
    while _next(m) is None and bytes(m.ram[0x400:0x7E8]).count(READY) <= readies:
        assert m.cycle - start < 40_000_000
    assert m.last_stop is None


@pytest.mark.parametrize("hits", [True, False])
def test_drop_drive_hits_and_break_independently(hits):
    m = _machine()
    w = m.drive_watchpoint(8, 0x0400, 0x0400, "rw")
    bp = m.drive_breakpoint(8, LOOP)
    limit = m.cycle + 1000
    m.run(limit)
    if m.last_stop.reason == "break":
        m.run(limit)
    assert m.pending_hits(8) == 1 and m.pending_break(8) == bp
    m.drop_hits(8, hits=hits, brk=not hits)
    fork = m.clone()
    assert m.pending_break(8) == (bp if hits else None)
    m.run(limit)
    assert m.last_stop.reason == ("break" if hits else "watch")
    m.drive_clear_watchpoint(8, w)
    m.run(limit)
    assert m.last_stop.reason == "break" and m.cycle > fork.cycle
    m.drive_clear_breakpoint(8, bp)
    m.run(limit)
    fork.run(limit)
    assert m.digest() == fork.digest()
