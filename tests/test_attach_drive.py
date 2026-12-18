"""A C64 loading from a 1541 on its serial bus: KERNAL and DOS ROMs, a disk built as tracks."""

from __future__ import annotations

import time

import numpy as np
import pytest

from vagrant_moses import iec, kernal, roms
from vagrant_moses.drive import Disk, disk_of
from vagrant_moses.machine import Machine

import gcr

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
    with pytest.raises(RuntimeError):
        c64.clone()


def test_speed_is_reported(c64):
    """Combined C64 and drive cycles per second of wall time while loading; reports only."""
    t0, start = time.perf_counter(), c64.cycle
    drive0 = c64.drive_cpu(8)[-1]
    _command(c64, 'LOAD"HELLO",8,1\r')
    dt = time.perf_counter() - t0
    combined = (c64.cycle - start) + (c64.drive_cpu(8)[-1] - drive0)
    print(f"{combined / dt / 1e6:.2f} M combined cycles/s")
