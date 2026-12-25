"""Automation commands on a native machine through both monitor front ends."""

from contextlib import contextmanager

import pytest
from vice_driver.binmon import (
    OPCODE,
    BinmonError,
    RELEASE_OBSERVED,
    RELEASE_TIMEOUT,
    TAP_MODE_FIXED,
)
from vice_driver.screen import parse_screen_response

from test_attach_drive import _command
from test_binmon import _client, _program
from test_drive_stops import _rom
from vagrant_moses import drive, kernal, media
from vagrant_moses.images import disks
from vagrant_moses.machine import Machine, NATIVE
from vagrant_moses.monitor import EmuMon

pytestmark = pytest.mark.skipif(not NATIVE, reason="needs native monitor")


@contextmanager
def _monitor(machine, wire):
    if wire:
        with _client(machine, local_files=True) as (client, _):
            yield client
    else:
        client = EmuMon(machine)
        try:
            yield client
        finally:
            client.close()


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("mode", [0, TAP_MODE_FIXED])
def test_scan(wire, mode):
    # PA1 and PA2 low, two reads of PB2.
    m = _program(
        bytes.fromhex(
            "78 a9 ff 8d 02 dc a9 f9 8d 00 dc ad 01 dc 85 40 ad 01 dc 85 41 4c 15 10"
        )
    )
    with _monitor(m, wire) as mon:
        mon.keymatrix_set([(5, 4, 1)])
        mon.keymatrix_tap([(1, 2)], mode, 1)
        assert mon.keymatrix_get().keyarr[1] == 4
        mon.run_until_pc(0x1015, timeout=2)
        keys = mon.keymatrix_get()
        assert keys.n_keys == 1 and keys.keyarr[5] == 16
        assert mon.mem_get(0x40, 0x40) == b"\xfb"
        if mode == TAP_MODE_FIXED:
            assert mon.mem_get(0x41, 0x41) == b"\xfb"
            assert keys.cia1_reads_sampling == keys.cia1_reads_total == 2
            assert keys.release_reason == 0
        else:
            assert mon.mem_get(0x41, 0x41) == b"\xff"
            assert keys.keyarr[1] == 0
            assert keys.cia1_reads_sampling == keys.cia1_reads_total == 1
            assert keys.release_reason == RELEASE_OBSERVED
        assert mon.cpuhistory_get(1)[0].pc == 0x1013
        screen = parse_screen_response(mon.screen_get())
        assert screen.rows == 25


def test_unobserved_timeout_and_validation():
    monitor = EmuMon(_program(bytes.fromhex("4c 00 10")))
    monitor.keymatrix_tap([(3, 1)], frames=1)
    with pytest.raises(BinmonError, match="timed out"):
        monitor.run_until_pc(0x1200, timeout=0.1)
    assert monitor.keymatrix_get().release_reason == RELEASE_TIMEOUT
    assert monitor.keymatrix_get().keyarr == bytes(8)
    for keys in ([], [(8, 0)]):
        with pytest.raises(BinmonError):
            monitor.keymatrix_tap(keys)
    with pytest.raises(BinmonError):
        monitor.cpuhistory_get(0)


def test_network_client_cannot_open_host_files():
    with _client(_program(bytes.fromhex("4c 00 10"))) as (client, _):
        with pytest.raises(BinmonError):
            client.attach_drive("host.d64")
        for cmd in (OPCODE.KEYMATRIX_SET, OPCODE.KEYMATRIX_GET, OPCODE.KEYMATRIX_TAP):
            assert client.call(cmd, b"\x01", require_ok=False).err == 0x80


@pytest.mark.parametrize("wire", [False, True])
def test_run_cycles_counts_a_drive_s_clock_and_a_disk_needs_no_wait(wire, tmp_path):
    machine = _program(bytes.fromhex("4c 00 10"))
    machine.attach_drive(8, rom=_rom(bytes.fromhex("4c 00 c0")))
    path = tmp_path / "data.d64"
    path.write_bytes(media.format("d64", "ALPHA", "AA"))
    with _monitor(machine, wire) as mon:
        mon.run_cycles(100)
        start = mon.cycle(1)
        mon.run_cycles(1000, memspace=1)
        assert 1000 <= mon.cycle(1) - start < 1100
        before = machine.cycle
        mon.attach_drive(str(path), wait=True)
        mon.flush_drive(str(path), wait=True)
        mon.wait_for_disk(8)
        assert (machine.cycle > before) == wire


@pytest.mark.parametrize("wire", [False, True])
def test_drive_swap(wire, tmp_path):
    machine = _program(bytes.fromhex("4c 00 10"))
    machine.attach_drive(8, rom=_rom(bytes.fromhex("4c 00 c0")))
    path = tmp_path / "data.d64"
    original = media.format("d64", "ALPHA", "AA")
    path.write_bytes(original)
    with _monitor(machine, wire) as mon:
        mon.mem_set(0x0500, b"hello", memspace=1)
        mon.attach_drive(str(path))
        mon.flush_drive(str(path))
        assert path.read_bytes() == original
        mon.detach_drive()
        assert mon.mem_get(0x0500, 0x0504, memspace=1) == b"hello"
    assert not drive.disk_of(machine).tracks


def test_flush_disk_changes(tmp_path):
    machine = _program(bytes.fromhex("4c 00 10"))
    machine.attach_drive(8, rom=_rom(bytes.fromhex("4c 00 c0")))
    path = tmp_path / "data.d64"
    path.write_bytes(media.format("d64", "ALPHA", "AA"))
    monitor = EmuMon(machine)
    monitor.attach_drive(path)
    updated = media.format("d64", "BETA", "BB")
    media.write_file(updated, "PLAYER", b"\x00\x10\x60")
    machine._monitor_insert(8, drive._media(disks.load(updated), None))
    with pytest.raises(BinmonError):
        monitor.flush_drive("unknown.d64")
    original = path.read_bytes()
    path.write_bytes(b"concurrent update")
    with pytest.raises(BinmonError, match="changed on host"):
        monitor.flush_drive(path)
    assert path.read_bytes() == b"concurrent update"
    path.write_bytes(original)
    monitor.flush_drive(path)
    assert path.read_bytes() == updated
    monitor.close()


@pytest.mark.roms
def test_guest_save(real, tmp_path):
    path = tmp_path / "guest.d64"
    path.write_bytes(media.format("d64", "DATA", "AA"))
    machine = kernal.boot(Machine(roms=real, backend="native"))
    mon = EmuMon(machine, history=0)
    mon.attach_drive(path)
    _command(machine, '10 PRINT "TEST"\rSAVE"MYFILE",8\r')
    mon.flush_drive(path)
    files = media.read_disk(path.read_bytes())
    assert len(files) == 1
    saved = files[0]
    assert saved.name == "MYFILE" and b"TEST" in saved.data
    mon.close()
