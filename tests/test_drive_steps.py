"""Single steps of a drive's CPU on a C64's serial bus, runs to a drive cycle and the drive's
instruction history (``docs/drives.md``, Drive steps)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from vagrant_moses import kernal
from vagrant_moses import machine as vm
from vagrant_moses.machine import Machine, Stop

from test_drive_smc import PROG, UPLOAD, _uploader
from test_drive_smc import fixture_dos  # pylint: disable=unused-import
from test_drive_stops import DRIVE, MW, PAL, _counter, _machine

pytest.importorskip("jennings")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")

STEPPER = {
    0xC000: [0xA2, 0x03],  # LDX #3
    0xC002: [0xCA],  # DEX
    0xC003: [0xD0, 0xFD],  # BNE $C002
    0xC005: [0x20, 0x10, 0xC0],  # JSR $C010
    0xC008: [0x4C, 0x00, 0xC0],  # JMP $C000
    0xC010: [0xA9, 0x5A],  # LDA #$5A
    0xC012: [0x8D, 0x10, 0x05],  # STA $0510
    0xC015: [0x60],  # RTS
}
PATH = [
    (0xC000, None),
    (0xC002, 2),
    (0xC003, 2),
    (0xC002, 3),
    (0xC003, 2),
    (0xC002, 3),
    (0xC003, 2),
    (0xC005, 2),
    (0xC010, 6),
    (0xC012, 2),
    (0xC015, 4),
    (0xC008, 6),
    (0xC000, 3),
]
"""``STEPPER``'s instruction starts from ``$C000``, with the cycles of the one before."""
TIMED = {
    0xC000: [0xA9, 0xC0, 0x8D, 0x0E, 0x18],  # LDA #$C0 / STA $180E: T1 IRQ on
    0xC005: [0xA9, 0x40, 0x8D, 0x0B, 0x18],  # LDA #$40 / STA $180B: T1 free running
    0xC00A: [0xA9, 0x40, 0x8D, 0x04, 0x18],  # LDA #$40 / STA $1804
    0xC00F: [0xA9, 0x00, 0x8D, 0x05, 0x18],  # LDA #$00 / STA $1805: T1 starts
    0xC014: [0x58],  # CLI
    0xC015: [0xEA] * 11 + [0x4C, 0x15, 0xC0],  # NOP x 11 / JMP $C015
    0xC100: [0xAD, 0x04, 0x18, 0x40],  # the IRQ handler: LDA $1804 / RTI
}


def _rom(parts, irq=0xC000) -> bytes:
    """A 1541 ROM of ``parts`` (address: bytes) resetting to ``$C000``, its IRQ at ``irq``."""
    rom = bytearray([0xEA] * 0x4000)
    for addr, code in parts.items():
        rom[addr - 0xC000 : addr - 0xC000 + len(code)] = bytes(code)
    rom[-4:] = bytes([0x00, 0xC0, irq & 0xFF, irq >> 8])
    return bytes(rom)


def _stepper(roms=()):
    """A C64 spinning with a 1541 on unit 8 running ``STEPPER`` (another drive per extra ROM),
    stopped with drive 8 at ``$C000``."""
    m = _machine(roms=(_rom(STEPPER),) + tuple(roms))
    b = m.drive_breakpoint(8, 0xC000)
    m.run(m.cycle + 100_000)
    m.drive_clear_breakpoint(8, b)
    assert m.drive_cpu(8)[0] == 0xC000
    return m


def _step(pc, cycle, unit=8, reason="step"):
    return Stop(reason, pc, None, None, None, None, cycle, False, (), False, None, unit)


def _bounded(m, cycle, unit=8, c64=3, others=()):
    """The machine stands at one moment with drive ``unit`` stopped on ``cycle``: the C64 at
    its first instruction start after it, its last at most ``c64`` cycles before; each of
    ``others`` (unit, its longest instruction) before its first instruction after it."""
    assert m.drive_cpu(unit)[6] == cycle
    tau, s = Fraction(cycle, DRIVE), m.cycle - 1
    assert Fraction(s - c64, PAL) <= tau < Fraction(s, PAL), (cycle, s)
    for other, longest in others:
        assert cycle <= m.drive_cpu(other)[6] < cycle + longest


def test_steps_run_one_instruction_each_across_branches_and_a_subroutine():
    m = _stepper()
    spin = m.mpu.pc
    cycle = m.drive_cpu(8)[6]
    for pc, took in PATH[1:]:
        stop = m.drive_step(8)
        cycle += took
        assert stop == m.last_stop == _step(pc, cycle)
        assert m.drive_cpu(8)[0] == pc and m.pending_step(8) is None
        _bounded(m, cycle)
        assert m.mpu.pc == spin
    assert m.drive_read(8, 0x0510, 1)[0] == 0x5A


def test_a_step_from_a_drive_not_stopped_runs_its_next_instruction():
    m = _stepper()
    after = dict(zip([pc for pc, _ in PATH[:-1]], PATH[1:]))
    stepped = 0
    for _ in range(12):
        m.run(m.cycle + 777)
        assert m.last_stop is None
        pc, *_, cycle = m.drive_cpu(8)
        if pc in (0xC002, 0xC003):
            continue
        nxt, took = after[pc]
        assert m.drive_step(8) == _step(nxt, cycle + took)
        _bounded(m, cycle + took)
        stepped += 1
    assert stepped


def test_steps_keep_the_other_drive_within_one_of_its_instructions():
    m = _stepper([_counter(0x0400)])
    cycle = m.drive_cpu(8)[6]
    for pc, took in PATH[1:]:
        assert m.drive_step(8) == _step(pc, cycle + took)
        cycle += took
        _bounded(m, cycle, others=[(9, 6)])


def test_a_step_waits_behind_the_hits_and_breakpoint_due_where_the_drive_stopped():
    m = _stepper()
    w = m.drive_watchpoint(8, 0x0510, 0x0510, "w")
    b = m.drive_breakpoint(8, 0xC015)
    m.run(m.cycle + 100_000)
    hit = m.last_stop
    assert (hit.reason, hit.target, m.drive_cpu(8)[0]) == ("watch", w, 0xC015)
    rts = m.drive_cpu(8)[6]
    assert m.pending_break(8) == b
    assert m.drive_step(8) == _step(0xC015, rts, reason="break")
    assert m.pending_step(8) == rts + 1 and m.pending_break(8) is None
    assert m.drive_step(8) == _step(0xC008, rts + 6)
    assert m.pending_step(8) is None
    m.run(m.cycle + 100_000)
    assert m.last_stop.reason == "watch" and m.pending_break(8) == b
    m.drop_hits(8)
    assert m.drive_step(8) == _step(0xC008, rts + 37 + 6)


def test_a_step_a_stop_cuts_short_waits_for_the_next_run():
    m = _stepper()
    assert m.run_until_drive(8, m.drive_cpu(8)[6] + 16) == "reached"
    assert m.drive_cpu(8)[0] == 0xC005
    cycle = m.drive_cpu(8)[6]
    c64 = m.breakpoint(m.mpu.pc)
    cut = 0
    while (stop := m.drive_step(8)).unit is None:
        assert m.pending_step(8) == cycle + 1 and m.drive_cpu(8)[6] <= cycle + 6
        cut += 1
        assert cut < 10
    assert cut and stop == _step(0xC010, cycle + 6)
    m.clear_breakpoint(c64)
    m.drop_hits()
    m.drive_breakpoint(8, 0xC012)
    assert m.drive_step(8) == _step(0xC012, cycle + 8, reason="break")
    assert m.pending_step(8) is None


def test_a_step_at_the_limit_returns_none_and_waits():
    m = _stepper()
    cycle = m.drive_cpu(8)[6]
    assert m.drive_step(8, limit=m.cycle - 1) is None
    assert m.pending_step(8) == cycle + 1
    assert m.run_until_drive(8, cycle + 4, limit=m.cycle - 1) == "limit"
    assert m.pending_step(8) == cycle + 4 and m.clone().pending_step(8) is None
    m.drop_hits(8, brk=False)
    assert m.pending_step(8) == cycle + 4
    m.drop_hits(8, hits=False)
    assert m.pending_step(8) is None
    m.run(m.cycle + 100)
    assert m.last_stop is None


def test_a_step_into_an_interrupt_handler_runs_its_entry_with_the_instruction():
    m = _machine(roms=(_rom(TIMED, irq=0xC100),))
    prev = m.drive_cpu(8)
    for _ in range(400):
        stop = m.drive_step(8)
        if stop.reason == "interrupt":
            break
        assert stop.reason == "step"
        prev = m.drive_cpu(8)
    else:
        pytest.fail("no interrupt entered")
    pc, *_, sp, status, cycle = m.drive_cpu(8)
    assert sp == (prev[4] - 3) & 0xFF
    assert status & 4
    assert m.drive_read(8, 0x0101 + sp, 1)[0] == status & ~0x14
    assert pc == stop.pc == 0xC100 and stop.cycle == cycle
    took = {0xEA: 2, 0x4C: 3}[m.drive_read(8, prev[0], 1)[0]]
    assert cycle == prev[6] + took + 7
    ret = m.drive_read(8, 0x0100 + sp + 2, 2)
    back = 0xC015 if prev[0] == 0xC020 else prev[0] + 1
    assert ret[0] | ret[1] << 8 == back
    _bounded(m, cycle)
    assert m.drive_step(8) == _step(0xC103, cycle + 4)
    assert m.drive_step(8) == _step(back, cycle + 10)


def test_brk_is_an_instruction_step_even_at_the_irq_vector():
    m = _machine(roms=(_rom({0xC000: [0x00]}),))
    pc, *_, sp, _, cycle = m.drive_cpu(8)
    assert pc == 0xC000
    assert m.drive_step(8) == _step(0xC000, cycle + 7)
    assert m.drive_read(8, 0x0100 + ((sp - 2) & 0xFF), 1)[0] & 0x10


def test_irq_after_a_store_that_replaces_its_opcode_with_brk():
    parts = {**TIMED, 0xC014: [0x78], 0xC015: [0x6C, 0x00, 0x02]}
    m = _machine(roms=())
    m.attach_drive(8, "1541", None, rom=_rom(parts, irq=0xC100))
    m.drive_write(8, 0x0200, bytes([0x15, 0xC0]))
    m.run(m.cycle + 1000)
    m.drive_write(8, 0x0200, bytes([0x00, 0x05]))
    m.drive_write(8, 0x0500, bytes([0x58, 0x8D, 0x01, 0x05]))  # CLI / STA $0501
    assert m.drive_step(8).pc == 0x0500
    assert m.drive_step(8).pc == 0x0501
    stop = m.drive_step(8)
    assert m.drive_read(8, 0x0501, 1) == bytes([0])
    assert stop.pc == 0xC100 and stop.reason == "interrupt"


def test_replay_to_a_drive_cycle_lands_on_a_recorded_stop():
    m = _machine(roms=(_counter(0x0400), _counter(0x0401)))
    m.run(m.cycle + 1234)
    checkpoint, plain = m.clone(), m.clone()
    m.drive_breakpoint(8, 0xC003)
    for _ in range(7):
        m.run(m.cycle + 100_000)
    stop = m.last_stop
    at = m.clone()
    assert checkpoint.run_until_drive(stop.unit, stop.cycle) == "reached"
    assert checkpoint.last_stop == _step(0xC003, stop.cycle)
    assert checkpoint.digest() == m.digest() == at.digest()
    assert checkpoint.cycle == m.cycle and checkpoint.drive_cpu(9) == m.drive_cpu(9)
    plain.run(m.cycle)
    assert plain.drive_cpu(8)[6] != stop.cycle and plain.digest() != m.digest()
    m.drive_clear_breakpoint(8, 0)
    limit = m.cycle + 5000
    m.run(limit)
    checkpoint.run(limit)
    assert checkpoint.digest() == m.digest()


def test_a_run_to_a_drive_cycle_stops_at_the_first_instruction_start_at_or_after_it():
    m = _stepper()
    cycle = m.drive_cpu(8)[6]
    assert m.run_until_drive(8, cycle) == "reached"
    assert m.last_stop == _step(0xC000, cycle)
    assert m.run_until_drive(8, cycle + 3) == "reached"
    assert m.last_stop == _step(0xC003, cycle + 4)
    with pytest.raises(ValueError, match="past"):
        m.run_until_drive(8, cycle)
    c64 = m.breakpoint(m.mpu.pc)
    assert m.run_until_drive(8, cycle + 30) == "stopped"
    assert m.last_stop.unit is None and m.pending_step(8) == cycle + 30
    m.clear_breakpoint(c64)
    m.drop_hits()
    assert m.drive_step(8).cycle == m.drive_cpu(8)[6]
    assert m.pending_step(8) is None


def test_the_history_records_each_instruction_start_and_keeps_the_latest():
    m = _stepper()
    assert not m.drive_history_armed(8) and m.drive_history(8) == []
    m.drive_history_arm(8, limit=5)
    assert m.drive_history_armed(8)
    cycle = m.drive_cpu(8)[6]
    starts = [(cycle, 0xC000)]
    for pc, took in PATH[1:]:
        m.drive_step(8)
        cycle += took
        starts.append((cycle, pc))
    rows = m.drive_history(8)
    assert [(r.cycle, r.pc) for r in rows] == starts[-6:-1]
    assert rows[-1].bytes == bytes(STEPPER[0xC008])
    assert rows[-3].a == 0x5A and rows[-3].bytes == bytes(STEPPER[0xC012])
    assert m.drive_history(8, take=True) == rows
    assert m.drive_history(8) == []
    assert m.clone().drive_history_armed(8) is False
    plain = _stepper()
    plain.run_until_drive(8, cycle)
    m.run(m.cycle + 10_000)
    plain.run(m.cycle)
    assert len(m.drive_history(8)) == 5 and m.last_stop is None
    assert m.digest() == plain.digest()
    m.drive_history_disarm(8)
    assert not m.drive_history_armed(8)
    with pytest.raises(ValueError):
        m.drive_history_arm(8, limit=0)


def test_steps_need_a_running_attached_drive_and_a_native_machine():
    m = _stepper()
    with pytest.raises(ValueError, match="no drive"):
        m.drive_step(9)
    m.set_decode_hook(lambda mm: mm.drive_step(8))
    with pytest.raises(RuntimeError, match="running"):
        m.run(m.cycle + 100)
    m.set_decode_hook(None)
    with pytest.raises(ValueError):
        Machine(backend="native").drive_step(8)
    python = Machine(backend="python")
    for call in (python.drive_step, python.run_until_drive, python.drive_history_arm):
        with pytest.raises(NotImplementedError):
            call(8, 0)
    with pytest.raises(NotImplementedError):
        python.pending_step(8)


@pytest.mark.roms
def test_code_sent_by_m_w_and_run_by_m_e_steps_instruction_by_instruction(real, dos):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1541", None, rom=dos)
    m.attach_drive(9, "1541", None, rom=dos)
    m.run(m.cycle + 3_000_000)
    b = m.drive_breakpoint(8, UPLOAD)
    prog = _uploader(8, MW)
    m.ram[PROG : PROG + len(prog)] = prog
    kernal.type(m, f"SYS{PROG}\r")
    start = m.cycle
    while m.last_stop is None or m.last_stop.unit != 8:
        assert m.cycle - start < 20_000_000
        m.run(m.cycle + 200_000)
    m.drive_clear_breakpoint(8, b)
    _check_limits(m)
    cycle = m.drive_cpu(8)[6]
    for pc, took in ((UPLOAD + 2, 2), (UPLOAD + 5, 4)):
        cycle += took
        assert m.drive_step(8) == _step(pc, cycle)
        _bounded(m, cycle, c64=7, others=[(9, 7)])
    sp = m.drive_cpu(8)[4]
    ret = m.drive_read(8, 0x0100 + sp + 1, 2)
    back = (ret[0] | ret[1] << 8) + 1
    cycle += 6
    assert m.drive_step(8) == _step(back, cycle)
    _bounded(m, cycle, c64=7, others=[(9, 7)])
    assert m.drive_read(8, 0x0510, 1)[0] == 0x5A


def _check_limits(m):
    reference = m.clone()
    reference.run(m.cycle + 1, boundary=True)
    for limit in (m.cycle, m.cycle + 1, reference.cycle):
        plain, replay = m.clone(), m.clone()
        plain.run(limit, boundary=True)
        assert replay.run_until_drive(8, m.drive_cpu(8)[6] + 1000, limit) == "limit"
        assert (replay.cycle, replay.digest()) == (plain.cycle, plain.digest())
        step = m.clone()
        if step.drive_step(8, limit) is None:
            assert (step.cycle, step.digest()) == (plain.cycle, plain.digest())
        else:
            assert step.cycle <= plain.cycle and limit > m.cycle


def test_drive_deadlines_use_the_c64_decode_cycle():
    _check_limits(_machine())


def test_first_fetch_is_a_drive_deadline():
    m = Machine(backend="native")
    m.ram[0x1000:0x1003] = bytes.fromhex("4c 00 10")
    m.reset(0x1000, cycle=0)
    m.attach_drive(8, "1541", None, rom=_counter(0x400))
    _check_limits(m)


def test_execution_clocks_and_independent_drains():
    m = _stepper()
    m.history_arm(100)
    m.drive_history_arm(8, 100)
    m.run(m.cycle + 200)
    rows = m.drive_history(8)
    drive = m.execution_array(8, take=False)
    assert len(drive) == len(rows) > 5
    assert drive["local"].tolist() == [r.cycle for r in rows]
    assert drive["cycle"].tolist() == [r.cycle * PAL // DRIVE for r in rows]
    assert drive["bytes"].tolist() == [list(r.bytes) for r in rows]
    for field in ("pc", "a", "x", "y", "sp", "p"):
        assert drive[field].tolist() == [getattr(r, field) for r in rows]
    assert (m.execution_array(8) == drive).all()
    assert not m.drive_history(8)
    host = m.history()
    cpu = m.execution_array()
    assert len(cpu) == len(host) > 0
    assert cpu["local"].tolist() == cpu["cycle"].tolist() == [r.cycle for r in host]
    assert not m.history()
