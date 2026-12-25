"""VICE binary monitor for a native Machine. One client owns execution at a time."""

import select
import socket
import struct

from vice_driver.binmon import API_VERSION, STX
from vice_driver.protocol import CHECKPOINT_INFO, EVENT_REQ_ID, BinmonError, OPCODE
from vice_driver.screen import parse_screen_response

from . import __version__, _monitor_memory, kernal
from ._checkpoints import Checkpoints
from ._monitor_io import MonitorIO

_REQUEST = struct.Struct("<BBIIB")
_RESPONSE = struct.Struct("<BBIBBI")
_QUANTUM = 4096
_MAX_BODY = 65536 + 8
_MEMORY = (
    OPCODE.MEM_GET,
    OPCODE.MEM_SET,
    OPCODE.REGISTERS_GET,
    OPCODE.REGISTERS_SET,
    OPCODE.BANKS_AVAILABLE,
    OPCODE.REGISTERS_AVAILABLE,
)
_POINTS = (
    OPCODE.CHECKPOINT_GET,
    OPCODE.CHECKPOINT_SET,
    OPCODE.CHECKPOINT_DELETE,
    OPCODE.CHECKPOINT_LIST,
    OPCODE.CHECKPOINT_TOGGLE,
    OPCODE.CONDITION_SET,
)
_RESUMING = (OPCODE.ADVANCE_INSTRUCTIONS, OPCODE.EXECUTE_UNTIL_RETURN, OPCODE.EXIT)
_UNSUPPORTED = (OPCODE.DUMP, OPCODE.UNDUMP, OPCODE.DISPLAY_GET)


def screen(machine):
    """The stopped native machine as a vice-driver ScreenSnapshot."""
    return parse_screen_response(_monitor_memory.screen_packet(machine))


def _read(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return bytes(data)


class _Session(MonitorIO):
    def __init__(self, machine, sock, history, local_files):
        super().__init__(machine)
        self.history = history
        self.local_files = local_files
        self.sock = sock
        self.points = Checkpoints(machine)

    def send(self, code, body=b"", request=EVENT_REQ_ID, error=0):
        header = _RESPONSE.pack(STX, API_VERSION, len(body), code, error, request)
        self.sock.sendall(header + body)

    def event(self, code, unit=None):
        m = self.m
        pc = m.drive_cpu(unit)[0] if unit else m.mpu.pc
        if code == OPCODE.STOPPED:
            registers = _monitor_memory.dispatch(m, OPCODE.REGISTERS_GET, b"\0")
            self.send(OPCODE.REGISTERS_GET, registers)
        self.send(code, struct.pack("<H", pc))

    def run(self, steps, over, return_sp):
        m = self.m
        self.event(OPCODE.RESUMED)
        deadline = m.cycle + _QUANTUM
        while True:
            stepping = bool(steps)
            if stepping:
                pc, sp = m.mpu.pc, m.mpu.sp
                op = m.monitor_read(0, pc, 1, 0, False)[0]
                if over and return_sp is None and op == 0x20:
                    return_sp = (sp - 2) & 255
                returning = return_sp == sp and op in (0x60, 0x40)
            fetching = stepping and m.reset_pending
            start = m.cycle
            self._run_to(start + 1 if stepping else deadline, boundary=True)
            stop = m.last_stop
            if stop:
                hits = self.points.hit(stop)
                for point, info in hits or ():
                    if not point.silent:
                        self.send(CHECKPOINT_INFO, info)
                if hits is None or any(point.stop for point, _ in hits):
                    self.event(OPCODE.STOPPED, stop.unit)
                    return
            if m.jammed:
                self.event(OPCODE.JAM)
                return
            if stepping and not fetching and m.cycle > start:
                if returning:
                    return_sp = None
                if return_sp is None:
                    steps -= 1
                    if not steps:
                        self.event(OPCODE.STOPPED)
                        return
            if not stepping or (return_sp is not None and m.cycle >= deadline):
                if select.select([self.sock], [], [], 0)[0]:
                    self.event(OPCODE.STOPPED)
                    return
                deadline = m.cycle + _QUANTUM

    def command(self, cmd, body, request):
        m = self.m
        if cmd in _MEMORY:
            data = _monitor_memory.dispatch(m, cmd, body)
            reply = OPCODE.REGISTERS_GET if cmd == OPCODE.REGISTERS_SET else cmd
            self.send(reply, data, request)
            return
        if cmd in _POINTS:
            for code, data in self.points.command(cmd, body):
                self.send(code, data, request)
            return
        data = b""
        if cmd == OPCODE.KEYMATRIX_SET:
            if not body or len(body) != 1 + body[0] * 3:
                raise struct.error
            self.keymatrix_set(struct.iter_unpack("<bbB", body[1:]))
        elif cmd == OPCODE.KEYMATRIX_TAP:
            mode, frames, count = struct.unpack_from("<BHB", body)
            if len(body) != 4 + count * 2:
                raise struct.error
            self.keymatrix_tap(struct.iter_unpack("<bb", body[4:]), mode, frames)
        elif cmd == OPCODE.KEYMATRIX_GET:
            if body:
                raise struct.error
            tap = self.keymatrix_get()
            data = struct.pack(
                "<8sB3xIIBBH",
                tap.keyarr,
                tap.custom,
                tap.cia1_reads_total,
                tap.cia1_reads_sampling,
                tap.release_reason,
                tap.n_keys,
                tap.frames_until_timeout,
            )
        elif cmd == OPCODE.DRIVE_ATTACH and self.local_files:
            unit, drive, length = struct.unpack_from("<BBB", body)
            if len(body) != 3 + length:
                raise struct.error
            new = unit not in m.drives
            self.attach_drive(body[3:].decode("ascii"), unit, drive)
            if new and unit in m.drives:
                m._monitor_record(unit, self.history)
        elif cmd == OPCODE.SCREEN_GET:
            if body:
                raise struct.error
            data = _monitor_memory.screen_packet(m)
        elif cmd == OPCODE.VICE_INFO:
            version = bytes(int(n) for n in __version__.split("+")[0].split("."))
            data = b"\4" + version[:4].ljust(4, b"\0") + b"\4" + bytes(4)
        elif cmd == OPCODE.CPUHISTORY_GET:
            space, count = struct.unpack("<BI", body)
            _monitor_memory._space(m, space)
            count &= 65535
            if not count:
                raise ValueError
            data = m._monitor_history(space + 7 if space else 0, count)
        elif cmd == OPCODE.KEYBOARD_FEED:
            if not body or len(body) != 1 + body[0]:
                raise struct.error
            if body[0]:
                kernal.type_text(m, body[1:])
        elif cmd == OPCODE.RESET:
            (mode,) = struct.unpack("B", body)
            if mode in (0, 1):
                if mode:
                    for unit in m.drives:
                        m._monitor_reset_drive(unit)
                m.reset(cycle=m.cycle)
            elif mode in m.drives:
                m._monitor_reset_drive(mode)
            else:
                raise ValueError
        elif cmd in _RESUMING:
            steps, over, return_sp = 0, False, None
            if cmd == OPCODE.ADVANCE_INSTRUCTIONS:
                over, steps = struct.unpack("<?H", body)
                steps = max(1, steps)
            elif cmd == OPCODE.EXECUTE_UNTIL_RETURN:
                steps, return_sp = 1, m.mpu.sp
            self.send(cmd, request=request)
            return steps, over, return_sp
        elif cmd not in (OPCODE.PING, OPCODE.QUIT):
            error = 0x8F if cmd in _UNSUPPORTED else 0x83
            self.send(0, request=request, error=error)
            return
        self.send(cmd, data, request)

    def listen(self):
        while True:
            stx, api, size, request, cmd = _REQUEST.unpack(
                _read(self.sock, _REQUEST.size)
            )
            if size > _MAX_BODY:
                self.send(0, request=request, error=0x80)
                while size:
                    size -= len(_read(self.sock, min(size, _MAX_BODY)))
                continue
            body = _read(self.sock, size)
            if (
                stx != STX
                or api not in (1, 2)
                or (api == 1 and cmd in (OPCODE.KEYBOARD_FEED, OPCODE.DISPLAY_GET))
            ):
                self.send(0, request=request, error=0x81 if stx != STX else 0x82)
                continue
            try:
                execution = self.command(cmd, body, request)
            except struct.error:
                error = 0x80
            except KeyError:
                error = 2
            except LookupError:
                error = 1
            except (ValueError, OverflowError, BinmonError, OSError):
                error = 0x81
            else:
                if execution:
                    self.run(*execution)
                if cmd == OPCODE.QUIT:
                    return True
                continue
            self.send(0, request=request, error=error)


def serve_client(machine, connection, *, history=65535, local_files=False):
    """Run a connected client until disconnect. Return True on QUIT."""
    if not hasattr(machine, "_monitor_record"):
        raise TypeError("the binary monitor needs a native Machine")
    if not 0 <= history <= 65535:
        raise ValueError("history must be in 0..65535")
    session = _Session(machine, connection, history, local_files)
    depths = {}
    try:
        for unit in (0, *machine.drives):
            depths[unit] = machine._monitor_record(unit, history)
        machine.run(machine.cycle, boundary=True)
        session.event(OPCODE.STOPPED)
        return session.listen()
    except (EOFError, ConnectionError):
        return False
    finally:
        session.points.close()
        for unit, depth in depths.items():
            machine._monitor_record(unit, depth)
        session.close()


def serve(machine, host="127.0.0.1", port=6502, *, history=65535, ready=None):
    """Serve successive TCP clients until QUIT. Only bind to trusted interfaces."""
    with socket.create_server((host, port)) as listener:
        if ready is not None:
            ready(listener.getsockname())
        while True:
            connection, _ = listener.accept()
            with connection:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                if serve_client(machine, connection, history=history):
                    return True
