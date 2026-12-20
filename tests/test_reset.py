"""The first instruction boundary, opcode fetch and stop after reset."""

import pytest

from vagrant_moses import cartridge, smc
from vagrant_moses.machine import Machine, NATIVE, boot_cycle
from vagrant_moses.program import Program

from backends import BACKENDS
from cartgen import cbm80, crt
from test_cartridge import _easyflash
from test_drive import nop_rom

ENTRY = 0x1000
ROMS = {0xE000: bytes(0x1FFC) + b"\x00\x10\x00\x10"}
native = pytest.mark.skipif(not NATIVE, reason="native breakpoint support required")


@pytest.mark.parametrize("backend", BACKENDS)
def test_reset_vector_and_clone(backend):
    m = Machine(backend=backend, roms=ROMS)
    m.ram[ENTRY : ENTRY + 4] = b"\xa9\x42\xa9\x17"
    m[1] = 0x34
    start = m.reset(cycle=0)
    assert (start, m.cycle, m.mpu.pc) == (0, 0, ENTRY)
    assert m.reset_pending and not m.moved()
    twin = m.clone()
    m.run(start, boundary=True)
    assert m.cycle == start and m.digest() == twin.digest()
    assert twin.mpu.pc == ENTRY and twin.reset_pending
    twin.mpu.pc += 2
    for machine, pc, expected in ((m, ENTRY, 0x42), (twin, ENTRY + 2, 0x17)):
        stop = machine.run_program(Program(10).run_to(pc))
        assert stop.status == "halt" and machine.cycle == start + 1
        assert machine.mpu.pc == pc and machine.mpu.a == 0
        assert not machine.reset_pending
        machine.run(start + 2)
        assert machine.mpu.a == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_reset_overrides_vector_and_clears_jam(backend):
    m = Machine(backend=backend, roms=ROMS)
    m.ram[0x2000] = 2
    m.reset(0x2000, 0)
    assert m.mpu.pc == 0x2000
    m.run(10)
    assert m.jammed
    m.reset(cycle=m.cycle)
    assert not m.jammed and m.mpu.pc == ENTRY


@native
@pytest.mark.parametrize("drive", [False, True])
def test_first_decode_breakpoint_and_resume(drive):
    m = Machine(backend="native")
    m.ram[ENTRY : ENTRY + 4] = bytes.fromhex("e8 4c 01 10")
    start = m.reset(ENTRY)
    if drive:
        m.attach_drive(8, "1541", None, rom=nop_rom())
    seen = []
    m.set_decode_hook(lambda machine: seen.append((machine.mpu.pc, machine.cycle)))
    m.breakpoint(ENTRY)
    m.run(start, boundary=True)
    assert not seen and m.cycle == start and m.last_stop is None
    m.run(start + 100)
    assert seen == [(ENTRY, start)]
    assert (m.last_stop.reason, m.last_stop.pc, m.last_stop.cycle) == (
        "break",
        ENTRY,
        start,
    )
    assert (m.cycle, m.mpu.x) == (start + 1, 0)
    m.run(start + 100)
    assert m.mpu.x == 1 and m.last_stop is None
    assert seen[1] == (ENTRY + 1, start + 2)


@native
@pytest.mark.roms
def test_cbm80_stops_at_kernal_reset(real):
    m = Machine(backend="native", roms=real)
    rom = cbm80("  LDA #$12\n  STA $0400\nidle: JMP idle\n")
    m.attach_cartridge(crt(cartridge.NORMAL, [(0, 0x8000, rom)]))
    start = m.reset()
    assert start == m.cycle == boot_cycle(False)
    assert m.mpu.pc == 0xFCE2
    m.breakpoint(m.mpu.pc)
    m.run(start + 100)
    assert (m.last_stop.reason, m.last_stop.pc, m.last_stop.cycle) == (
        "break",
        0xFCE2,
        start,
    )
    assert m.mpu.x == 0 and m.cycle == start + 1
    m.run(start + 200_000)
    assert m.ram[0x0400] == 0x12


@native
def test_reset_vector_uses_initial_cartridge_bank():
    m = Machine(backend="native", roms=ROMS)
    m.attach_cartridge(_easyflash())
    m.io_write(0xDE00, 2)
    assert m[0xFFFC] == 0x32
    start = m.reset(cycle=0)
    assert m.mpu.pc == 0xE000
    m.breakpoint(0xE000)
    m.run(start + 10)
    assert m.last_stop.bank == 0 and m.last_stop.pc == 0xE000


@native
def test_recorder_starts_at_first_fetch():
    m = Machine(backend="native")
    m.ram[ENTRY : ENTRY + 6] = bytes.fromhex("8d 00 04 4c 03 10")
    start = m.reset(ENTRY)
    m.mpu.a = m.ram[0x400] ^ 0xFF
    rec = smc.Recorder(m, bytes(m.ram))
    trace = smc.Tracer(rec, smc.trace_table(), 0xFFFF, (0xD000, 0xE000))
    rec.begin()
    trace.phase(trace.CALL, m.mpu.sp)
    assert not trace.facts().starts
    m.run(start + 5)
    assert trace.facts().edges == [(ENTRY, ENTRY + 3)]
    assert rec.writer(0x400) == smc.Writer("cpu", ENTRY, 0x8D, start)
    rec.disarm()


@native
def test_reset_state_matches_python_cycle_for_cycle():
    machines = [Machine(backend=b, roms=ROMS) for b in ("native", "python")]
    for m in machines:
        m.ram[ENTRY : ENTRY + 5] = bytes.fromhex("a9 23 4c 00 10")
        m.reset(cycle=0)
    for cycle in range(6):
        for m in machines:
            m.run(cycle)
        assert machines[0].canonical_state() == machines[1].canonical_state()
