"""A C64 program host with the KERNAL's file and keyboard calls serviced in Python.

:class:`KernalHost` traps the real KERNAL's jump table onto files in a host directory;
:func:`sys_addr` finds a BASIC stub's SYS target; :func:`boot`, :func:`load_prg` and
:func:`type` boot a real-ROM :class:`~vagrant_moses.machine.Machine`, load and type at it.
"""

from __future__ import annotations

import re
from collections import deque
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional, Tuple

from . import memmap as mm
from .bus import Bus
from .inputs import key_events, petscii

SYS_TOKEN = 0x9E
ST = 0x90
#: Zero page: BASIC's TXTTAB, VARTAB, ARYTAB, STREND, FRETOP and MEMSIZ; LOAD's end (EAL).
TXTTAB, VARTAB, ARYTAB, STREND, FRETOP, MEMSIZ, EAL = (
    0x2B,
    0x2D,
    0x2F,
    0x31,
    0x33,
    0x37,
    0xAE,
)
#: The keyboard buffer, its length (NDX) and its size.
KEYD, NDX, KEYD_SIZE = 0x0277, 0xC6, 10
#: The cycles :func:`boot` allows the KERNAL from reset to ``READY.``.
BOOT_BUDGET = 5_000_000
#: The screen editor's keyboard wait (Commodore's ``LOOP3``, ``LDA NDX``): where a booted C64
#: idles at BASIC's ``READY.`` prompt until a key is in the buffer.
READY = 0xE5CD

#: ``{name: address}`` of all 39 KERNAL jump-table entries, ``$FF81-$FFF3``.
JUMP_TABLE: Dict[str, int] = {
    "CINT": 0xFF81,
    "IOINIT": 0xFF84,
    "RAMTAS": 0xFF87,
    "RESTOR": 0xFF8A,
    "VECTOR": 0xFF8D,
    "SETMSG": 0xFF90,
    "SECOND": 0xFF93,
    "TKSA": 0xFF96,
    "MEMTOP": 0xFF99,
    "MEMBOT": 0xFF9C,
    "SCNKEY": 0xFF9F,
    "SETTMO": 0xFFA2,
    "ACPTR": 0xFFA5,
    "CIOUT": 0xFFA8,
    "UNTLK": 0xFFAB,
    "UNLSN": 0xFFAE,
    "LISTEN": 0xFFB1,
    "TALK": 0xFFB4,
    "READST": 0xFFB7,
    "SETLFS": 0xFFBA,
    "SETNAM": 0xFFBD,
    "OPEN": 0xFFC0,
    "CLOSE": 0xFFC3,
    "CHKIN": 0xFFC6,
    "CHKOUT": 0xFFC9,
    "CLRCHN": 0xFFCC,
    "CHRIN": 0xFFCF,
    "CHROUT": 0xFFD2,
    "LOAD": 0xFFD5,
    "SAVE": 0xFFD8,
    "SETTIM": 0xFFDB,
    "RDTIM": 0xFFDE,
    "STOP": 0xFFE1,
    "GETIN": 0xFFE4,
    "CLALL": 0xFFE7,
    "UDTIM": 0xFFEA,
    "SCREEN": 0xFFED,
    "PLOT": 0xFFF0,
    "IOBASE": 0xFFF3,
}


class CallRegisters(NamedTuple):
    """The registers, of ``A``, ``X`` and ``Y``, a routine takes its input from
    (``reads``) and those it may change, results included (``writes``)."""

    reads: frozenset[str]
    writes: frozenset[str]


#: ``{address: CallRegisters}`` of every :data:`JUMP_TABLE` entry, as documented for its
#: callers (``docs/c64.md``, KERNAL I/O, has where the ROM differs).
CALL_REGISTERS: Dict[int, CallRegisters] = {
    JUMP_TABLE[name]: CallRegisters(frozenset(reads), frozenset(writes))
    for name, reads, writes in (
        ("CINT", "", "AXY"),
        ("IOINIT", "", "AXY"),
        ("RAMTAS", "", "AXY"),
        ("RESTOR", "", "AXY"),
        ("VECTOR", "XY", "AXY"),
        ("SETMSG", "A", "A"),
        ("SECOND", "A", "A"),
        ("TKSA", "A", "A"),
        ("MEMTOP", "XY", "XY"),
        ("MEMBOT", "XY", "XY"),
        ("SCNKEY", "", "AXY"),
        ("SETTMO", "A", ""),
        ("ACPTR", "", "AX"),
        ("CIOUT", "A", ""),
        ("UNTLK", "", "A"),
        ("UNLSN", "", "A"),
        ("LISTEN", "A", "A"),
        ("TALK", "A", "A"),
        ("READST", "", "A"),
        ("SETLFS", "AXY", ""),
        ("SETNAM", "AXY", ""),
        ("OPEN", "", "AXY"),
        ("CLOSE", "A", "AXY"),
        ("CHKIN", "X", "AX"),
        ("CHKOUT", "X", "AX"),
        ("CLRCHN", "", "AX"),
        ("CHRIN", "", "AX"),
        ("CHROUT", "A", "A"),
        ("LOAD", "AXY", "AXY"),
        ("SAVE", "AXY", "AXY"),
        ("SETTIM", "AXY", ""),
        ("RDTIM", "", "AXY"),
        ("STOP", "", "AX"),
        ("GETIN", "", "AXY"),
        ("CLALL", "", "AX"),
        ("UDTIM", "", "AX"),
        ("SCREEN", "", "XY"),
        ("PLOT", "XY", "AXY"),
        ("IOBASE", "", "XY"),
    )
}

#: The jump-table entries :class:`KernalHost` services in Python.
SERVICED = (
    "READST",
    "SETLFS",
    "SETNAM",
    "OPEN",
    "CLOSE",
    "CHKIN",
    "CHKOUT",
    "CLRCHN",
    "CHRIN",
    "CHROUT",
    "LOAD",
    "SAVE",
    "GETIN",
    "CLALL",
)

FILE_OPEN, FILE_NOT_OPEN, FILE_NOT_FOUND = 2, 3, 4
NOT_INPUT_FILE, NOT_OUTPUT_FILE, MISSING_FILE_NAME = 6, 7, 8
ST_EOF, ST_VERIFY, ST_TIMEOUT_READ = 0x40, 0x10, 0x02

_CARRY, _ZERO, _NEGATIVE = 0x01, 0x02, 0x80
_DRIVE_PREFIX = re.compile(r"^@?\d?:")


def sys_addr(mem, base: int = 0x0801) -> int:
    """The first numeric SYS operand in the tokenised BASIC program at ``base``.

    Only each line's token bytes are scanned; pointer cycles and lines running
    off the end of ``mem`` stop the walk.

    Raises:
      ValueError: no line holds a numeric SYS.
    """
    size = len(mem) if hasattr(mem, "__len__") else 0x10000
    line, seen = base, set()
    while line not in seen and line + 4 <= size:
        seen.add(line)
        nxt = mem[line] | mem[line + 1] << 8
        if not nxt:
            break
        pos = line + 4
        while pos < size and mem[pos]:
            if mem[pos] == SYS_TOKEN:
                pos += 1
                while pos < size and mem[pos] == 0x20:
                    pos += 1
                digits = ""
                while pos < size and 0x30 <= mem[pos] <= 0x39:
                    digits += chr(mem[pos])
                    pos += 1
                if digits:
                    return int(digits)
            else:
                pos += 1
        line = nxt
    raise ValueError(f"no numeric SYS in the BASIC program at ${base:04X}")


def place_prg(store, prg, start: Optional[int] = None) -> Tuple[int, int]:
    """Hand PRG ``prg``'s bytes to ``store(addr, data)`` from ``start`` (default its
    header address) in runs that do not wrap past ``$FFFF``; ``(start, end)``, ``end``
    the address after the last byte as LOAD returns it."""
    prg = bytes(prg)
    if len(prg) < 2:
        raise ValueError("a PRG starts with its 2-byte load address")
    start = prg[0] | prg[1] << 8 if start is None else start
    body = prg[2:]
    first = body[: 0x10000 - start]
    store(start, first)
    if len(body) > len(first):
        store(0, body[len(first) :])
    return start, (start + len(body)) & 0xFFFF


def place_files(store, files) -> int:
    """Hand ``store(addr, data)`` what loading each of ``files`` (``media.MediaFile``, as
    ``media.read_tap`` lists a tape) in turn leaves in memory: a file's tape header, if
    any, in the tape buffer, then its program at its own address (:func:`place_prg`).

    Returns how many programs that was. Sections of a tape that hold no file are passed
    over; :class:`ValueError` for a file only partly read."""
    count = 0
    for file in files:
        if file.error and not file.data:
            continue
        if file.error:
            raise ValueError(f"{file.name!r}: {file.error}")
        if file.header:
            store(mm.RAM_CELLS["TBUFFR"][0], file.header)
        place_prg(store, file.data)
        count += 1
    return count


def _word(ram, at: int) -> int:
    return ram[at] | ram[at + 1] << 8


def _put_word(ram, at: int, value: int) -> None:
    ram[at], ram[at + 1] = value & 0xFF, value >> 8 & 0xFF


def link_lines(ram) -> None:
    """Rewrite each BASIC line's link from ``TXTTAB`` on, as BASIC's ``LINKPRG`` does."""
    line, seen = _word(ram, TXTTAB), set()
    while ram[(line + 1) & 0xFFFF] and line not in seen:
        seen.add(line)
        end = next((y for y in range(5, 0x100) if not ram[(line + y) & 0xFFFF]), None)
        if end is None:
            return
        nxt = (line + end + 1) & 0xFFFF
        _put_word(ram, line, nxt)
        line = nxt


def boot(machine, budget: int = BOOT_BUDGET):
    """Reset ``machine`` (real ROMs, power-on) through the reset vector and run it to
    :data:`READY`; ``machine``. :class:`KernalHostError` if ``budget`` cycles run out first.
    """
    # pylint: disable-next=import-outside-toplevel
    from .program import Program

    machine.reset()
    out = machine.run_program(Program(budget).run_to(READY))
    if out.status != "halt":
        raise KernalHostError(f"the KERNAL did not reach READY: {out}")
    return machine


def load_prg(machine, prg) -> int:
    """Put PRG ``prg`` in RAM at its header address as BASIC's direct-mode ``LOAD"NAME",8,1``
    leaves it: ``EAL``, ``VARTAB``, ``ARYTAB`` and ``STREND`` at the end, ``FRETOP`` at
    ``MEMSIZ``, the lines relinked (``LINKPRG``); the end address."""
    ram = machine.ram

    def store(addr: int, data: bytes) -> None:
        ram[addr : addr + len(data)] = data

    _, end = place_prg(store, prg)
    for at in (EAL, VARTAB, ARYTAB, STREND):
        _put_word(ram, at, end)
    _put_word(ram, FRETOP, _word(ram, MEMSIZ))
    link_lines(ram)
    return end


def jiffy(machine) -> int:
    """The cycles between the KERNAL's keyboard scans: CIA 1 Timer A's period."""
    return machine.cia1.timer(0)[1] + 1


def type_text(machine, text, hold: Optional[int] = None) -> int:
    """Type ``text`` (ASCII ``str`` or PETSCII ``bytes``, :func:`~vagrant_moses.inputs.petscii`)
    at ``machine``: into the keyboard buffer when it fits and nothing is scheduled, else as
    keys held and released ``hold`` cycles each (default two scans); the last release's cycle.
    """
    codes = petscii(text)
    ram, queued = machine.ram, machine.inputs
    count = ram[NDX]
    if not queued and count + len(codes) <= KEYD_SIZE:
        ram[KEYD + count : KEYD + count + len(codes)] = codes
        ram[NDX] = count + len(codes)
        return machine.cycle
    hold = 2 * jiffy(machine) if hold is None else hold
    start = max([machine.cycle] + [event[0] + hold for event in queued])
    events = key_events(codes, start, hold, hold)
    machine.schedule_inputs(events)
    return events[-1][0]


type = type_text  # pylint: disable=redefined-builtin


class KernalHostError(RuntimeError):
    """A hosted program ran past its step budget."""


class TouchBus(Bus):
    """A :class:`Bus` recording the ``addr >> 12`` page of every write in ``touched``."""

    def __init__(self, ram, roms, touched: set):
        self.touched = touched
        super().__init__(ram, roms)

    def __setitem__(self, addr: int, value: int) -> None:
        self.touched.add(addr >> 12)
        super().__setitem__(addr, value)


class KernalHost:
    """A whole C64 program run with the KERNAL I/O calls serviced against ``host_dir``.

    A call is trapped whenever the KERNAL is banked in and PC reaches its
    jump-table entry, then returns as RTS would with the real register ABI.
    """

    def __init__(self, host_dir, *, roms=None, mpu=None):
        self.host_dir = Path(host_dir)
        ram = bytearray(0x10000)
        ram[mm.CPU_DDR], ram[mm.CPU_PORT] = mm.DDR_DEFAULT, mm.BANK_DEFAULT
        self.touched: set = set()
        self.bus = TouchBus(ram, roms, self.touched)
        self.ram = ram
        if mpu is None:
            try:
                # pylint: disable-next=import-outside-toplevel
                from deity_informant_6502.vm import PcodeMPU as MPU
            except ImportError as exc:
                raise ImportError(
                    "KernalHost needs a 6510 core: pip install vagrant-moses[cpu]"
                ) from exc
            mpu = MPU(memory=self.bus)
            mpu.bus_dummies = False
        self.mpu = mpu
        self.output = bytearray()
        self.keys: deque = deque()
        self.files: Dict[int, Tuple[object, bool]] = {}
        self.lfs, self.name = (0, 0, 0), ""
        self.chan_in: Optional[int] = None
        self.chan_out: Optional[int] = None
        self.calls: Dict[int, Callable[[], None]] = {
            JUMP_TABLE[name]: getattr(self, "_" + name.lower()) for name in SERVICED
        }

    def tap_key(self, petscii: int) -> "KernalHost":
        """Queue one PETSCII key for GETIN and keyboard CHRIN."""
        self.keys.append(petscii & 0xFF)
        return self

    def screen(self) -> bytes:
        """The default text screen RAM ``$0400-$07FF``."""
        return bytes(self.ram[mm.SCREEN_RAM : mm.SCREEN_RAM + 0x400])

    def _store(self, addr: int, data: bytes) -> None:
        for i, byte in enumerate(data):
            self.bus[addr + i] = byte

    def load_prg(self, prg: bytes) -> int:
        """Place a PRG at its header address and reset the CPU to start there."""
        load, _ = place_prg(self._store, prg)
        mpu = self.mpu
        mpu.a = mpu.x = mpu.y = mpu.p = 0
        mpu.sp, mpu.pc = 0xFF, load
        return load

    def step(self) -> None:
        """Execute one instruction, or service a trapped KERNAL call and return."""
        mpu = self.mpu
        call = self.calls.get(mpu.pc) if self.bus.bits & mm.HIRAM else None
        if call is None:
            mpu.step()
            return
        if mpu.pc != JUMP_TABLE["READST"]:
            self.ram[ST] = 0
        call()
        ram, sp = self.ram, mpu.sp
        lo, hi = ram[0x100 | (sp + 1) & 0xFF], ram[0x100 | (sp + 2) & 0xFF]
        mpu.pc, mpu.sp = (hi << 8 | lo) + 1 & 0xFFFF, (sp + 2) & 0xFF
        mpu.processorCycles += 6

    def run(self, until=None, max_steps: int = 2_000_000) -> "KernalHost":
        """Step until ``until(host)`` holds, or by default until PC stops moving.

        Raises:
          KernalHostError: ``max_steps`` ran out first.
        """
        for _ in range(max_steps):
            pc = self.mpu.pc
            if until is not None and until(self):
                return self
            self.step()
            if until is None and self.mpu.pc == pc:
                return self
        raise KernalHostError(
            f"no stop within {max_steps} steps (PC ${self.mpu.pc:04X})"
        )

    def run_to_unpacked(
        self, prg: bytes, entry: int = 0x0801, max_steps: int = 2_000_000
    ) -> Tuple[int, bytes]:
        """Run a packed PRG from ``entry`` until PC enters a page it wrote itself.

        Returns ``(pc, code)``: the code runs from PC to the end of the contiguous
        run of written pages; pages the PRG itself occupies never count.

        Raises:
          KernalHostError: ``max_steps`` ran out first.
        """
        load = self.load_prg(prg)
        own = range(load >> 12, ((load + max(len(prg) - 2, 1) - 1) >> 12) + 1)
        touched = self.touched
        touched.clear()
        self.mpu.pc = entry
        for _ in range(max_steps):
            pc = self.mpu.pc
            if pc >> 12 in touched and pc >> 12 not in own:
                end = pc >> 12
                while end + 1 in touched:
                    end += 1
                return pc, bytes(self.ram[pc : (end + 1) << 12])
            self.step()
        raise KernalHostError(f"nothing unpacked within {max_steps} steps")

    def _flags(self, carry: int, a: Optional[int]) -> None:
        mpu = self.mpu
        p = mpu.p & ~_CARRY | carry
        if a is not None:
            mpu.a = a
            p = p & ~(_ZERO | _NEGATIVE) | (0 if a else _ZERO) | a & _NEGATIVE
        mpu.p = p

    def _ok(self, a: Optional[int] = None) -> None:
        self._flags(0, a)

    def _err(self, code: int) -> None:
        self._flags(_CARRY, code)

    def _path(self) -> Path:
        base = _DRIVE_PREFIX.sub("", self.name.split(",", 1)[0])
        return self.host_dir / str(self.lfs[1]) / base

    def _readst(self) -> None:
        self._ok(self.ram[ST])

    def _setlfs(self) -> None:
        mpu = self.mpu
        self.lfs = (mpu.a, mpu.x, mpu.y)
        self._ok()

    def _setnam(self) -> None:
        mpu, bus = self.mpu, self.bus
        addr = mpu.x | mpu.y << 8
        self.name = bytes(bus[(addr + i) & 0xFFFF] for i in range(mpu.a)).decode(
            "latin-1"
        )
        self._ok()

    def _open(self) -> None:
        lfn, _, sec = self.lfs
        if lfn in self.files:
            self._err(FILE_OPEN)
            return
        if not self.name:
            self._err(MISSING_FILE_NAME)
            return
        mods = self.name.split(",")[1:]
        write = sec == 1 or any(m.strip().upper().startswith("W") for m in mods)
        path = self._path()
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(path, "wb")
        else:
            try:
                handle = open(path, "rb")
            except OSError:
                self._err(FILE_NOT_FOUND)
                return
        self.files[lfn] = (handle, write)
        self._ok()

    def _select(self, write: bool) -> None:
        lfn = self.mpu.x
        if lfn not in self.files:
            self._err(FILE_NOT_OPEN)
        elif self.files[lfn][1] != write:
            self._err(NOT_OUTPUT_FILE if write else NOT_INPUT_FILE)
        else:
            if write:
                self.chan_out = lfn
            else:
                self.chan_in = lfn
            self._ok()

    def _chkin(self) -> None:
        self._select(False)

    def _chkout(self) -> None:
        self._select(True)

    def _clrchn(self) -> None:
        self.chan_in = self.chan_out = None
        self._ok()

    def _close(self) -> None:
        lfn = self.mpu.a
        entry = self.files.pop(lfn, None)
        if entry is not None:
            entry[0].close()
        if self.chan_in == lfn:
            self.chan_in = None
        if self.chan_out == lfn:
            self.chan_out = None
        self._ok()

    def _clall(self) -> None:
        for handle, _ in self.files.values():
            handle.close()
        self.files.clear()
        self._clrchn()

    def _chrin(self) -> None:
        if self.chan_in is None:
            self._ok(self.keys.popleft() if self.keys else 0)
            return
        handle = self.files[self.chan_in][0]
        byte = handle.read(1)
        if not byte:
            self.ram[ST] |= ST_EOF | ST_TIMEOUT_READ
            self._ok(0x0D)
            return
        if not handle.peek(1):
            self.ram[ST] |= ST_EOF
        self._ok(byte[0])

    def _chrout(self) -> None:
        a = self.mpu.a
        if self.chan_out is None:
            self.output.append(a)
        else:
            self.files[self.chan_out][0].write(bytes((a,)))
        self._ok()

    def _getin(self) -> None:
        self._ok(self.keys.popleft() if self.keys else 0)

    def _load(self) -> None:
        mpu, bus = self.mpu, self.bus
        if not self.name:
            self._err(MISSING_FILE_NAME)
            return
        try:
            data = self._path().read_bytes()
        except OSError:
            data = b""
        if len(data) < 2:
            self._err(FILE_NOT_FOUND)
            return
        start = mpu.x | mpu.y << 8 if self.lfs[2] == 0 else None

        def verify(addr: int, body: bytes) -> None:
            if any(bus[addr + i] != byte for i, byte in enumerate(body)):
                self.ram[ST] |= ST_VERIFY

        _, end = place_prg(verify if mpu.a else self._store, data, start)
        mpu.x, mpu.y = end & 0xFF, end >> 8
        self._ok()

    def _save(self) -> None:
        mpu, bus = self.mpu, self.bus
        if not self.name:
            self._err(MISSING_FILE_NAME)
            return
        start = bus[mpu.a] | bus[(mpu.a + 1) & 0xFF] << 8
        end = mpu.x | mpu.y << 8
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        body = bytes(bus[addr] for addr in range(start, end))
        path.write_bytes(start.to_bytes(2, "little") + body)
        self._ok()


__all__ = [
    "BOOT_BUDGET",
    "JUMP_TABLE",
    "KEYD",
    "NDX",
    "READY",
    "boot",
    "jiffy",
    "link_lines",
    "load_prg",
    "place_files",
    "place_prg",
    "type",
    "type_text",
    "SERVICED",
    "ST",
    "SYS_TOKEN",
    "KernalHost",
    "KernalHostError",
    "TouchBus",
    "sys_addr",
]
