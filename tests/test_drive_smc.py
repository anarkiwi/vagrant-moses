"""The smc trace of the CPUs of drives on a C64's serial bus: ``smc.DriveTracer``."""

from __future__ import annotations

import pytest

from vagrant_moses import kernal, roms, smc
from vagrant_moses.machine import Machine

pytest.importorskip("cloudchaymber")
pytestmark = pytest.mark.skipif(not smc.DRIVES, reason="no native drive trace")

SETLFS, SETNAM, OPEN, CLOSE = 0xFFBA, 0xFFBD, 0xFFC0, 0xFFC3
PROG = 0xC000
UPLOAD = 0x0500
READY = bytes([18, 5, 1, 4, 25, 46])


def _rom(store: int) -> bytes:
    """A 1541 ROM whose reset code at ``$C000`` loops ``INC store``, the rest ``NOP``s."""
    rom = bytearray([0xEA] * 0x4000)
    rom[:6] = bytes([0xEE, store & 0xFF, store >> 8, 0x4C, 0x00, 0xC0])
    rom[-4:] = bytes([0x00, 0xC0, 0x00, 0xC0])
    return bytes(rom)


def _two_drives():
    """A machine with two 1541s of synthetic ROMs: unit 8 counts in ``$0400``, 9 in ``$0401``."""
    m = Machine(backend="native")
    m.attach_drive(8, "1541", None, rom=_rom(0x0400))
    m.attach_drive(9, "1541", None, rom=_rom(0x0401))
    return m


def test_a_unit_s_trace_gathers_its_cpu_s_facts_in_its_address_space():
    m = _two_drives()
    m.run(20_000)
    tr = smc.DriveTracer(m, 8)
    assert tr.armed and not m.drive_smc_armed(9)
    m.run(m.cycle + 20_000)
    f = tr.facts()
    assert isinstance(f, smc.Facts)
    assert f.starts == [0xC000, 0xC003]
    assert f.edges == [(0xC000, 0xC003), (0xC003, 0xC000)]
    assert f.writes[0][0] == 0x0400 and len(f.writes[0][1]) == 256
    assert f.accesses == [((0xC000, False), [0x0400]), ((0xC000, True), [0x0400])]
    assert f.fetches == [(0xC000, [0xEE]), (0xC003, [0x4C])]
    assert f.banks == [(0xC000, [0]), (0xC003, [0])]
    assert f.heights == [(0xC000, [0]), (0xC003, [0])]
    assert not f.page1 and not f.entries
    tr.disarm()
    assert not tr.armed
    with pytest.raises(RuntimeError):
        tr.facts()


def test_two_units_are_traced_apart():
    m = _two_drives()
    eight, nine = smc.DriveTracer(m, 8), smc.DriveTracer(m, 9)
    m.run(30_000)
    assert [a for a, _ in eight.facts().writes] == [0x0400]
    assert [a for a, _ in nine.facts().writes] == [0x0401]
    eight.disarm()
    m.run(m.cycle + 10_000)
    assert nine.armed and nine.facts().starts == [0xC000, 0xC003]


def test_a_phase_pauses_the_trace_and_sets_its_stack_base():
    m = _two_drives()
    tr = smc.DriveTracer(m, 8, sp0=0xF0)
    tr.phase(smc.Tracer.NONE)
    m.run(10_000)
    assert tr.facts().starts == []
    sp = m.drive_cpu(8)[4]
    tr.phase(smc.Tracer.CALL, 0xF0)
    m.run(m.cycle + 10_000)
    assert tr.facts().heights == [(0xC000, [sp - 0xF0]), (0xC003, [sp - 0xF0])]


def test_a_clone_runs_as_the_traced_original_and_starts_untraced():
    m = _two_drives()
    m.run(10_000)
    tr = smc.DriveTracer(m, 8)
    c = m.clone()
    assert not c.drive_smc_armed(8) and not c.drive_smc_armed(9)
    for x in (m, c):
        x.run(60_000)
    assert m.digest() == c.digest()
    assert m.drive_read(8, 0x0400, 2) == c.drive_read(8, 0x0400, 2)
    theirs = smc.DriveTracer(c, 9)
    c.run(c.cycle + 10_000)
    assert [a for a, _ in theirs.facts().writes] == [0x0401]
    assert [a for a, _ in tr.facts().writes] == [0x0400]


def test_a_trace_needs_the_unit_and_a_table():
    m = _two_drives()
    with pytest.raises(ValueError):
        smc.DriveTracer(m, 10)
    with pytest.raises(ValueError):
        smc.DriveTracer(m, 8, table=bytes(4))
    with pytest.raises(RuntimeError):
        m.drive_smc_phase(8, smc.Tracer.CALL, 0)


def _uploader(unit: int, code: bytes) -> bytes:
    """A C64 program at :data:`PROG` sending ``unit`` ``M-W`` of ``code`` to
    :data:`UPLOAD` and ``M-E`` there, each by ``OPEN 15,unit,15,"..."`` and ``CLOSE 15``.
    """
    mw = b"M-W" + bytes([UPLOAD & 0xFF, UPLOAD >> 8, len(code)]) + code
    me = b"M-E" + bytes([UPLOAD & 0xFF, UPLOAD >> 8])
    mw_at, me_at, send = PROG + 0x30, PROG + 0x50, PROG + 0x13
    lo, hi = (lambda a: a & 0xFF), (lambda a: a >> 8)
    prog = bytearray(0x50 + len(me))
    prog[:0x13] = bytes(
        [0xA9, len(mw), 0xA2, lo(mw_at), 0xA0, hi(mw_at)]  # LDA #len LDX #< LDY #>
        + [0x20, lo(send), hi(send)]  # JSR send
        + [0xA9, len(me), 0xA2, lo(me_at), 0xA0, hi(me_at)]
        + [0x20, lo(send), hi(send)]
        + [0x60]  # RTS
    )
    prog[0x13:0x27] = bytes(
        [0x20, lo(SETNAM), hi(SETNAM)]
        + [0xA9, 15, 0xA2, unit, 0xA0, 15]  # LDA #15 LDX #unit LDY #15
        + [0x20, lo(SETLFS), hi(SETLFS), 0x20, lo(OPEN), hi(OPEN)]
        + [0xA9, 15, 0x4C, lo(CLOSE), hi(CLOSE)]  # LDA #15 JMP CLOSE
    )
    prog[0x30 : 0x30 + len(mw)] = mw
    prog[0x50:] = me
    return bytes(prog)


def _drive_code(store: int) -> bytes:
    """Drive code: ``LDA #$A5``, ``STA store``, ``INC store+1``, ``RTS``."""
    lo, hi = store & 0xFF, store >> 8
    return bytes([0xA9, 0xA5, 0x8D, lo, hi, 0xEE, lo + 1, hi, 0x60])


def _sys(m, unit: int, code: bytes) -> None:
    """Run the uploader of ``code`` to ``unit`` by ``SYS`` until BASIC is ready again."""
    prog = _uploader(unit, code)
    m.ram[PROG : PROG + len(prog)] = prog
    readies = bytes(m.ram[0x400:0x7E8]).count(READY)
    start = m.cycle
    kernal.type(m, f"SYS{PROG}\r")
    while bytes(m.ram[0x400:0x7E8]).count(READY) <= readies:
        assert m.cycle - start < 20_000_000, bytes(m.ram[0x400:0x7E8])
        m.run(m.cycle + 200_000)


@pytest.fixture(scope="module", name="dos")
def fixture_dos():
    """The 1541's DOS ROM, fetched and verified."""
    try:
        return roms.drive_rom("1541")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")


@pytest.mark.roms
def test_code_uploaded_by_m_w_and_run_by_m_e_shows_in_the_drive_trace(real, dos):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1541", None, rom=dos)
    m.attach_drive(9, "1541", None, rom=dos)
    m.run(m.cycle + 3_000_000)
    eight, nine = smc.DriveTracer(m, 8), smc.DriveTracer(m, 9)
    code = _drive_code(0x0600)
    _sys(m, 8, code)
    assert m.drive_read(8, UPLOAD, len(code)) == code
    assert m.drive_read(8, 0x0600, 1) == b"\xa5"
    f = eight.facts()
    run = [UPLOAD, UPLOAD + 2, UPLOAD + 5, UPLOAD + 8]
    assert set(run) <= set(f.starts)
    assert not set(range(UPLOAD, UPLOAD + len(code))) - set(run) & set(f.starts)
    writes = dict(f.writes)
    for i, b in enumerate(code):
        assert b in writes[UPLOAD + i]
    assert writes[0x0600] == [0xA5] and 0x0601 in writes
    assert ((UPLOAD + 2, True), [0x0600]) in f.accesses
    assert (UPLOAD, [0xA9]) in f.fetches
    assert all(b == [0] for _, b in f.banks)
    g = nine.facts()
    assert g.starts and not set(run) & set(g.starts)
    assert UPLOAD not in dict(g.writes)
    _sys(m, 9, _drive_code(0x0700))
    assert set(run) <= set(nine.facts().starts)
    assert dict(nine.facts().writes)[0x0700] == [0xA5]
    assert 0x0700 not in dict(eight.facts().writes)
