"""A C64 loading from a 1541 on its serial bus: KERNAL and DOS ROMs, a disk built as tracks."""

from __future__ import annotations

import time

import numpy as np
import pytest

from vagrant_moses import iec, kernal, media, roms
from vagrant_moses.drive import Disk, MfmDisk, disk_of
from vagrant_moses.machine import Machine

import gcr
import mfm

pytestmark = pytest.mark.roms

READY = bytes([18, 5, 1, 4, 25, 46])
PRG = (
    b"\x00\xc0" + np.random.default_rng(1541).integers(0, 256, 300, np.uint8).tobytes()
)


@pytest.fixture(scope="module", name="dos")
def fixture_dos():
    """The 1541's DOS ROM, fetched and verified."""
    try:
        return roms.drive_rom("1541")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")


def _readies(m) -> int:
    return bytes(m.ram[0x400:0x7E8]).count(READY)


def _command(m, text: str, budget: int = 40_000_000) -> int:
    """Type ``text`` and run until BASIC prints READY again; the cycles it took."""
    before, start = _readies(m), m.cycle
    kernal.type(m, text)
    while _readies(m) <= before:
        assert m.cycle - start < budget, bytes(m.ram[0x400:0x7E8])
        m.run(m.cycle + 200_000)
    return m.cycle - start


@pytest.fixture(name="c64")
def fixture_c64(real, dos):
    m = kernal.boot(Machine(roms=real, backend="native"))
    disk = Disk(
        gcr.disk_1541({"HELLO": PRG, "WORLD": b"\x01\x08" + bytes(40)}, "TEST", "01")
    )
    m.attach_drive(8, "1541", disk, rom=dos)
    return m


def test_load_dollar_lists_the_directory(c64):
    took = _command(c64, 'LOAD"$",8\r')
    listing = bytes(c64.ram[0x0801:0x0A00])
    assert b'"TEST' in listing and b'"HELLO"' in listing and b'"WORLD"' in listing
    assert b"PRG" in listing
    print(f'LOAD"$" took {took} cycles')


def test_a_file_loads_to_its_address(c64):
    _command(c64, 'LOAD"HELLO",8,1\r')
    assert bytes(c64.ram[0xC000 : 0xC000 + len(PRG) - 2]) == PRG[2:]
    assert c64.drives == [8]
    assert c64.drive_read(8, 0x77, 2) == bytes([0x28, 0x48])
    assert disk_of(c64, 8).tracks


def test_the_bus_is_idle_after_a_load(c64):
    _command(c64, 'LOAD"WORLD",8\r')
    assert c64.iec_low & (1 << iec.ATN | 1 << iec.CLK) == 0


def test_attaching_refuses_a_unit_twice_and_the_python_backend(c64, real):
    with pytest.raises(ValueError):
        c64.attach_drive(8)
    with pytest.raises(NotImplementedError):
        Machine(roms=real, backend="python").attach_drive(8)


def test_speed_is_reported(c64):
    """Combined C64 and drive cycles per second of wall time while loading; reports only."""
    t0, start = time.perf_counter(), c64.cycle
    drive0 = c64.drive_cpu(8)[-1]
    _command(c64, 'LOAD"HELLO",8,1\r')
    dt = time.perf_counter() - t0
    combined = (c64.cycle - start) + (c64.drive_cpu(8)[-1] - drive0)
    print(f"{combined / dt / 1e6:.2f} M combined cycles/s")


@pytest.fixture(scope="module", name="dos81")
def fixture_dos81():
    """The 1581's DOS ROM, fetched and verified."""
    try:
        return roms.drive_rom("1581")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")


def test_a_1581_lists_and_loads_an_mfm_disk(real, dos81):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1581", mfm.disk({"HELLO": PRG}, "MFM", "81"), rom=dos81)
    _command(m, 'LOAD"$",8\r')
    listing = bytes(m.ram[0x0801:0x0A00])
    assert b'"MFM' in listing and b'"HELLO"' in listing
    _command(m, 'LOAD"HELLO",8,1\r')
    assert bytes(m.ram[0xC000 : 0xC000 + len(PRG) - 2]) == PRG[2:]
    assert m.drive_wd(8)["cylinder"] == 0 and isinstance(disk_of(m, 8), MfmDisk)


def test_run_until_lines_stops_at_the_first_bus_change(c64, real):
    kernal.type(c64, 'LOAD"$",8\r')
    why, cycle, low = c64.run_until_lines("atn", c64.cycle + 40_000_000)
    assert why == "changed" and low & 1 << iec.ATN
    assert abs(c64.cycle - cycle) < 10
    why, _, _ = c64.run_until_lines(["data", "clk"], c64.cycle + 5_000_000)
    assert why == "changed"
    why, end, _ = c64.run_until_lines("srq", c64.cycle + 1_000)
    assert why == "limit" and end >= cycle
    with pytest.raises(ValueError, match="no drive"):
        Machine(roms=real, backend="native").run_until_lines("atn", 1_000)


def test_a_load_works_with_a_slow_bus_and_two_drives(real, dos):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.set_bus(rise_us=1.0)
    assert m.bus_rise_us == 1.0
    disk = Disk(gcr.disk_1541({"HELLO": PRG}, "TEST", "01"))
    m.attach_drive(8, "1541", disk, rom=dos)
    m.attach_drive(9, "1541", None, rom=dos)
    kernal.type(m, 'LOAD"$",8\r')
    why, cycle, _ = m.run_until_lines("atn", m.cycle + 40_000_000)
    assert why == "changed"
    for unit in (8, 9):
        assert abs(m.drive_cpu(unit)[-1] - cycle * 1e6 / 985_248) < 16
    _command(m, "")
    _command(m, 'LOAD"HELLO",8,1\r')
    assert bytes(m.ram[0xC000 : 0xC000 + len(PRG) - 2]) == PRG[2:]
    m.set_bus(rise_us=0.0)
    assert m.bus_rise_us == 0.0
    with pytest.raises(ValueError):
        m.set_bus(rise_us=-1.0)
    with pytest.raises(NotImplementedError):
        Machine(roms=real, backend="python").set_bus(rise_us=1.0)


def test_running_to_the_cycle_it_stands_on_is_a_no_op(c64):
    c64.run(c64.cycle + 1_000)
    at = c64.cycle
    c64.run(at)
    assert c64.cycle == at
    c64.run(at + 1)
    assert c64.cycle >= at + 1


def test_two_loads_in_a_row(c64):
    """A file loaded high leaves BASIC's variables past its memory, as on the real C64:
    the next command is out of memory until NEW, and then the drive answers again."""
    _command(c64, 'LOAD"HELLO",8,1\r')
    assert bytes(c64.ram[0xC000 : 0xC000 + len(PRG) - 2]) == PRG[2:]
    _command(c64, 'LOAD"$",8\r')
    assert b'"HELLO"' not in bytes(c64.ram[0x0801:0x0A00])
    _command(c64, "NEW\r")
    _command(c64, 'LOAD"$",8\r')
    assert b'"HELLO"' in bytes(c64.ram[0x0801:0x0A00])


IRQ_ENTRY = 0xFF48


@pytest.mark.parametrize("boundary", [False, True])
def test_a_trap_stops_a_run_with_a_drive_attached(c64, boundary):
    """A trap's stop ends the run at the trapped decode, as without drives, and the next
    run resumes from there to the next one."""
    hits = []

    def trap(m):
        hits.append(m.cycle)
        m.stop = True
        return False

    c64.set_trap(trap, {IRQ_ENTRY})
    limit = c64.cycle + 200_000
    c64.run(limit, boundary=boundary)
    assert len(hits) == 1 and c64.cycle < limit and c64.mpu.pc == IRQ_ENTRY
    first = c64.cycle
    c64.run(limit, boundary=boundary)
    assert len(hits) == 2 and first < c64.cycle < limit and c64.mpu.pc == IRQ_ENTRY
    c64.set_trap(lambda m: False, set())
    c64.run(limit, boundary=boundary)
    assert c64.cycle >= limit


def test_a_trap_stop_ends_run_until_lines_as_stopped(c64):
    """A hook's stop ends a run_until_lines at that decode, reported apart from a change."""

    def trap(m):
        m.stop = True
        return False

    c64.set_trap(trap, {IRQ_ENTRY})
    limit = c64.cycle + 200_000
    why, cycle, _ = c64.run_until_lines("srq", limit)
    assert (
        why == "stopped" and cycle == c64.cycle - 1 < limit and c64.mpu.pc == IRQ_ENTRY
    )
    c64.set_trap(lambda m: False, set())
    why, cycle, _ = c64.run_until_lines("srq", limit)
    assert why == "limit" and cycle >= limit


PCS = [0xC005, 0xC000, 0xC009, 0xC002, 0xC008, 0xC005, 0xC000] * 3
# (cycles, next pc) of each instruction; STA and INC write on their bus cycles 3 and 5.
SET_PC = {
    0xC000: (2, 0xC002),
    0xC002: (4, 0xC005),
    0xC005: (6, 0xC008),
    0xC008: (2, 0xC009),
    0xC009: (3, 0xC000),
}


def _set_pc_steps(m, boundary, watched):
    """The machine with its screen blanked and IRQs masked, ``LDA #1; STA $C100; INC $C100;
    NOP; JMP $C000`` at ``$C000``: ``(cycles, pc, stop)`` of a run to one past ``cycle``
    after each move of pc, and whether a run to ``cycle`` left it be."""
    m.run(m.cycle + 2_000_000, boundary=True)
    m.ram[0xC000:0xC00C] = bytes.fromhex("a9018d00c1ee00c1ea4c00c0")
    m.io_write(0xD011, 0x0B)
    m.mpu.p |= 0x04
    m.run(m.cycle + 200, boundary=True)
    if watched:
        m.watchpoint(0xC100, 0xC100, "w")
        m.breakpoint(0xC000)
    steps, idle = [], []
    for pc in PCS:
        m.mpu.pc = pc
        cycle = m.cycle
        m.run(cycle)
        idle.append((m.cycle, m.mpu.pc, m.moved()) == (cycle, pc, True))
        m.run(cycle + 1, boundary=boundary)
        stop = m.last_stop and (m.last_stop.reason, m.last_stop.cycle - cycle)
        steps.append((m.cycle - cycle, m.mpu.pc, stop))
    return steps, all(idle)


@pytest.mark.parametrize("watched", [False, True])
def test_a_run_after_the_host_moves_pc_runs_the_instruction_there(real, dos, watched):
    """With or without a drive, each run to one past ``cycle`` after the host sets pc runs
    the instruction at the new pc, and a run to ``cycle`` runs nothing."""
    plain, plain_idle = _set_pc_steps(
        Machine(roms=real, backend="native"), True, watched
    )
    assert plain_idle
    stops = {0xC002: ("watch", 2), 0xC005: ("watch", 4), 0xC009: ("break", 2)}
    assert plain == [(*SET_PC[pc], stops.get(pc) if watched else None) for pc in PCS]
    for boundary in (True, False):
        m = Machine(roms=real, backend="native")
        m.attach_drive(8, "1541", None, rom=dos)
        assert _set_pc_steps(m, boundary, watched) == (plain, True)


@pytest.mark.parametrize(
    "kind,model,cls", [("d64", "1541", Disk), ("d81", "1581", MfmDisk)]
)
def test_written_disk_loads_and_validates(real, request, kind, model, cls):
    dos = request.getfixturevalue("dos" if model == "1541" else "dos81")
    image = media.format(kind, "TEST", "01")
    media.write_file(image, "HELLO", PRG)
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, model, cls.from_image(bytes(image)), rom=dos)
    _command(m, 'LOAD"HELLO",8,1\r')
    assert bytes(m.ram[0xC000 : 0xC000 + len(PRG) - 2]) == PRG[2:]
    _command(m, "NEW\r")
    m.ram[0xC000] = 255
    _command(m, '10 OPEN15,8,15,"V":INPUT#15,E,E$,T,S:POKE49152,E:CLOSE15\rRUN\r')
    assert m.ram[0xC000] == 0, media.decode_text(
        bytes(m.ram[0x400:0x7E8]), "screen"
    ).strip()
