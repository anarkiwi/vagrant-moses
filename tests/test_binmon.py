"""Unmodified vice-driver client talking to a live native machine."""

import socket
import struct
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from vice_driver.binmon import BinMon, CHECK_STORE, OPCODE
from vice_driver.screen import parse_screen_response, CHARSET_RAM, CHARSET_ROM_LOWER

from vagrant_moses import binmon, kernal
from vagrant_moses.machine import Machine, NATIVE
from test_drive_smc import PROG, UPLOAD, _uploader
from test_drive_smc import fixture_dos  # pylint: disable=unused-import
from test_drive_stops import MW, _machine, _rom

pytestmark = pytest.mark.skipif(not NATIVE, reason="native monitor required")


@contextmanager
def _client(machine, history=16, *, local_files=False):
    def serve():
        conn, _ = listener.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return binmon.serve_client(
                machine, conn, history=history, local_files=local_files
            )

    with (
        socket.create_server(("127.0.0.1", 0)) as listener,
        ThreadPoolExecutor() as pool,
    ):
        events = []
        result = pool.submit(serve)
        with BinMon(
            *listener.getsockname(), auto_resume=False, on_event=events.append
        ) as client:
            yield client, events
            client.quit()
        assert result.result(timeout=5)


def _program(code):
    m = Machine(backend="native", roms={0xE000: bytes(0x1FFC) + b"\x00\x10\x00\x10"})
    m.ram[0x1000 : 0x1000 + len(code)] = code
    m.reset(0x1000, 0)
    return m


def test_store_and_history():
    m = _program(bytes.fromhex("ea a9 42 8d 00 20 4c 00 10"))
    with _client(m, history=2) as (client, _):
        cp = client.checkpoint_set(0x2000, op=CHECK_STORE, stop_when_hit=True)
        client.condition_set(cp.checknum, "A == $42")
        client.wait_for_checkpoint(cp.checknum)
        assert client.checkpoint_get(cp.checknum).hit_count == 1
        assert client.mem_get(0x2000, 0x2000) == b"B"
        rows = client.cpuhistory_get()
        assert len(rows) == 2
        load, store = rows[0], rows[1]
        assert (load.pc, load.op, load.p1) == (0x1001, 0xA9, 0x42)
        assert (store.pc, store.op, store.a, store.p2) == (0x1003, 0x8D, 0x42, 0x20)
        assert store.cycle == load.cycle + 2
        client.checkpoint_toggle(cp.checknum, False)
        assert not client.checkpoint_list()[0].enabled
        client.checkpoint_delete(cp.checknum)
        assert client.checkpoint_list() == []


def test_step_over_and_return():
    m = _program(bytes.fromhex("20 07 10 20 07 10 02 e8 60"))
    with _client(m) as (client, events):
        client.advance_instructions(1, True)
        assert client.registers_get()[3] == 0x1003
        client.advance_instructions()
        assert client.registers_get()[3] == 0x1007
        client.call(OPCODE.EXECUTE_UNTIL_RETURN)
        regs = client.registers_get()
        assert (regs[1], regs[3]) == (2, 0x1006)
        client.exit()
        client.ping()
        assert events[-1].opcode == OPCODE.JAM
        assert events[-1].body == b"\x06\x10"
        client.reset(1)
        assert client.registers_get()[3] == 0x1000
        client.advance_instructions(2)
        assert client.registers_get()[1] == 1


def test_errors_and_keyboard():
    with _client(_machine(roms=())) as (client, _):
        for code, body, err in [
            (0xFE, b"", 0x83),
            (0x84, b"\1\0", 0x8F),
            (0x31, b"\1", 2),
            (0x11, bytes(4), 1),
            (0x71, b"", 0x80),
            (0xCC, b"\7", 0x81),
        ]:
            assert client.call(code, body, require_ok=False).err == err
        assert len(client.vice_info()) == 4
        client.mem_set(0xC6, b"\0")
        client.keyboard_feed("SYS")
        assert client.mem_get(0x277, 0x279) == b"SYS"
        assert client.registers_available()["PC"] == 3
        client.registers_set({0: 99})
        assert client.registers_get()[0] == 99
        client.exit()
        client.ping()


def test_drive_stop_and_history():
    rom = _rom(bytes.fromhex("a9 55 4c 00 05"))
    m = _program(bytes.fromhex("e8 4c 00 10"))
    m.attach_drive(8, "1541", None, rom=rom)
    m.attach_drive(9, "1541", None, rom=rom)
    m.drive_history_arm(8, 4096)
    m.history_arm(3)
    with _client(m) as (client, _):
        assert client.registers_get()[1] == 0
        client.mem_set(UPLOAD, MW, memspace=1)
        assert client.run_until(UPLOAD, memspace=1)
        assert client.registers_get(1)[0] == 0x55
        assert client.cpuhistory_get(1, 1)[0].pc == 0xC002
        client.reset(8)
        assert client.registers_get(1)[3] == 0xC000
    assert m.history_armed and m.drive_history_armed(8)
    assert not m.drive_history_armed(9)
    m.run(m.cycle + 20000)
    assert len(m.history()) == 3
    assert len(m.drive_history(8)) == 4096


@pytest.mark.roms
def test_drive_upload(real, dos):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1541", None, rom=dos)
    m.run(m.cycle + 3_000_000)
    with _client(m) as (client, _):
        client.mem_set(PROG, _uploader(8, MW))
        client.keyboard_feed(f"SYS{PROG}\r")
        cp = client.checkpoint_set(UPLOAD, memspace=1, stop_when_hit=True)
        client.wait_for_checkpoint(cp.checknum, timeout=30)
        assert client.checkpoint_get(cp.checknum).memspace == 1
        assert client.mem_get(UPLOAD, UPLOAD + len(MW) - 1, memspace=1) == MW
        regs = client.registers_get(1)
        assert (regs[3], regs[0]) == m.drive_cpu(8)[:2]
        assert regs[3] == UPLOAD


def test_reconnect_and_framing():
    m = _program(bytes.fromhex("4c 00 10"))
    m.history_arm(5)
    ready = Future()
    with ThreadPoolExecutor() as pool:
        server = pool.submit(binmon.serve, m, port=0, history=0, ready=ready.set_result)
        address = ready.result(timeout=5)
        with BinMon(*address, auto_resume=False) as first:
            first.checkpoint_set(0x1000)
        with BinMon(*address, auto_resume=False) as client:
            try:
                assert not client.checkpoint_list()
                client.advance_instructions()
                assert not client.cpuhistory_get()
                sock = client._sock
                sock.settimeout(5)
                head = struct.pack("<BBIIB", 2, 3, 0, 123, 0x81)
                sock.sendall(head[:3])
                sock.sendall(
                    head[3:] + struct.pack("<BBIIB", 2, 2, 65545, 124, 1) + bytes(65545)
                )
                errors = []
                while len(errors) < 2:
                    packet = client._read_response()
                    if packet.req_id != 0xFFFFFFFF:
                        errors.append((packet.req_id, packet.err))
                assert errors == [(123, 0x82), (124, 0x80)]
                client.ping()
            finally:
                client.quit()
        assert server.result(timeout=5) is True
        assert m.history_armed


def test_screen_snapshot():
    """Read both a chargen window and a relocated bitmap in RAM."""
    machine = Machine(backend="native", roms={0xD000: b"X" * 2048 + b"Y" * 2048})
    machine.reset(0x1000)
    with _client(machine) as (client, _):
        client.mem_set(0xD018, b"\x16", bank="io")
        client.mem_set(0xD800, b"\xf5", bank="io")
        client.mem_set(0x0400, b"\x01", bank="ram")
        cycle = machine.cycle
        snap = parse_screen_response(client.screen_get())
        assert snap == binmon.screen(machine)
        assert (snap.screen_addr, snap.charset_addr, snap.charset_kind) == (
            0x400,
            0x1800,
            CHARSET_ROM_LOWER,
        )
        assert (
            snap.charset == b"Y" * 2048 and snap.cell(0, 0) == 1 and snap.color[0] == 5
        )
        assert machine.cycle == cycle
        client.mem_set(0xDD02, b"\x03", bank="io")
        client.mem_set(0xDD00, b"\x02", bank="io")
        client.mem_set(0xD011, b"\x20", bank="io")
        client.mem_set(0xD018, b"\x28", bank="io")
        client.mem_set(0x6000, b"\xaa", bank="ram")
        snap = parse_screen_response(client.screen_get())
        assert snap == binmon.screen(machine)
        assert (snap.vic_bank, snap.screen_addr, snap.bitmap_addr) == (
            1,
            0x4800,
            0x6000,
        )
        assert snap.charset_kind == CHARSET_RAM and snap.charset[0] == 0xAA
