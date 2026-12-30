"""A cycle-exact C64: a 6510 on the :class:`~vagrant_moses.bus.Bus` with the VIC-II and two CIAs.

:class:`Machine` mirrors libsidplayfp's ``MOS6510`` cycle tables, RDY stalls and
interrupt delay; its Python reference steps deity_informant_6502's P-Code MPU on its own bus (the
``cpu`` extra). SID chips are pluggable devices;
every interrupt raise, entry and RTI is reported to ``on_event``.
"""

from __future__ import annotations

from functools import cache
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from . import digest as _digest
from . import cartridge, iec
from . import memmap as mm
from .bus import Bus
from .c64 import poweron_ram
from .roms import rom_less
from .sid import PyNativeSid, sid_at
from .cia import Cia
from .inputs import Inputs
from .reu import Reu
from .eventsched import PHI1, PHI2, Event, Scheduler
from .vicii import Vic

try:
    from . import _core
except ImportError:  # no wheel for this platform: the Python machine only
    _core = None

NATIVE = _core is not None
NativeSid = _core.NativeSid if NATIVE else PyNativeSid
_MAX = 65536
# Entry kinds of libsidplayfp's per-opcode cycle tables; those below R write.
W, PUSHPCH, LOWPC, PUSHSR = range(4)
R, X2, F, CLI, SEI, POPSR, BR, BRK0, VECLO, VECHI, FN, RTI, HALT, ANE = range(4, 18)
# Throw-away reads: the byte after the opcode, and the address the opcode's mode works out.
DP, DA = 18, 19
FETCHES = frozenset((F, CLI, SEI, RTI, FN))
_READS = (R, X2, DP, DA)
BRK_ENTRIES = (BRK0, PUSHPCH, LOWPC, PUSHSR, VECLO, VECHI, FN)
RESET_ENTRIES = (FN,)
_ANE_MAGIC = 0xEF
_CLI_BASE, _SEI_BASE = 0x58 << 3, 0x78 << 3
_IRQ_I = 0x04
SOURCES = ("nmi", "video_irq", "cia_irq", "reu_irq")
_NMI, _VIDEO, _CIA, _REU = range(4)
_IRQS = (_VIDEO, _CIA, _REU)

_READ_OPS = frozenset(
    "ADC AND CMP EOR LDA LDX LDY ORA SBC BIT CPX CPY LAX LAS ANC ALR ARR ANE LXA "
    "SBX NOP".split()
)
_RMW_OPS = frozenset("ASL LSR ROL ROR INC DEC SLO RLA SRE RRA DCP ISC".split())
_STORE_OPS = frozenset("STA STX STY SAX SHA SHX SHY TAS".split())
_BRANCHES = {
    "BPL": (0x80, 0),
    "BMI": (0x80, 1),
    "BVC": (0x40, 0),
    "BVS": (0x40, 1),
    "BCC": (0x01, 0),
    "BCS": (0x01, 1),
    "BNE": (0x02, 0),
    "BEQ": (0x02, 1),
}
_OP_TAIL = {
    "CLI": (CLI,),
    "SEI": (SEI,),
    "PHA": (W,),
    "PHP": (W,),
    "PLA": (R, R),
    "PLP": (R, POPSR),
    "JSR": (R, W, W, R, F),
    "JMP": (F,),
    "RTS": (R, R, R, DA),
    "RTI": (R, POPSR, R, R, RTI),
}
_PREFIX = {
    "impl": (DP,),
    "acc": (DP,),
    "imm": (R,),
    "rel": (R,),
    "zp": (R,),
    "zpx": (R, R),
    "zpy": (R, R),
    "abs": (R, R),
    "ind": (R, R, R, R),
    "indx": (R, R, R, R),
}


class Watchpoint(NamedTuple):
    """A data watchpoint as the native ``Machine.watchpoints()`` lists it (``docs/native.md``,
    Watchpoints): CPU data accesses of ``lo..hi``, ``kind`` ``"r"``, ``"w"`` or ``"rw"``,
    meeting ``(byte & mask) == (value & mask)`` unless ``value`` is ``None``, with ``changed``
    writes that change the byte only, and dummy accesses only with ``dummy``."""

    id: int
    lo: int
    hi: int
    kind: str
    value: Optional[int]
    mask: int
    changed: bool
    dummy: bool = True


class Breakpoint(NamedTuple):
    """A pc breakpoint as the native ``Machine.breakpoints()`` lists it (``docs/native.md``,
    Watchpoints)."""

    id: int
    addr: int


class Stop(NamedTuple):
    """What the last run stopped at (native ``Machine.last_stop``, ``docs/native.md``,
    Watchpoints): a watchpoint hit (``reason`` ``"watch"``), its access and the watchpoints
    it met; or a breakpoint (``"break"``), its ``pc`` and opcode fetch ``cycle``, the rest
    ``None``, ``False`` or ``()``. ``unit`` is the drive whose CPU stopped
    (``docs/drives.md``, Stops), its ``cycle`` that CPU's and ``chip`` a name of
    ``DRIVE_CHIPS``; ``None`` for the C64's. ``bank`` is the cartridge bank the access
    reached through ``"roml"``/``"romh"``, or the breakpoint's pc lies in (``docs/devices.md``,
    Cartridges); ``None`` otherwise. A drive's step or run to a drive cycle
    (``docs/drives.md``, Drive steps) stops as a breakpoint does, ``"step"``, or
    ``"interrupt"`` when the CPU entered an interrupt handler after the instruction before.
    """

    reason: str
    pc: int
    addr: Optional[int]
    value: Optional[int]
    old: Optional[int]
    target: Optional[int]
    cycle: int
    dummy: bool
    targets: Tuple[int, ...] = ()
    write: bool = False
    chip: Optional[str] = None
    unit: Optional[int] = None
    bank: Optional[int] = None


DRIVE_CHIPS = ("ram", "via1", "via2", "cia", "wd", "rom", "open")
"""The chips a drive's ``Stop.chip`` names (``moses_core::drive::CHIPS``)."""


class Instruction(NamedTuple):
    """An instruction start a drive's history recorded (native ``Machine.drive_history``,
    ``docs/drives.md``, Drive steps): its drive ``cycle``, ``pc``, the registers as it
    started, and the three bytes from ``pc`` on (its opcode and operands, and what follows).
    """

    cycle: int
    pc: int
    a: int
    x: int
    y: int
    sp: int
    p: int
    bytes: bytes


ACCESS_CHIPS = getattr(_core, "ACCESS_CHIPS", ())
"""The physical targets of CPU accesses, indexed by the chip field."""

ACCESS_DTYPE = np.dtype(
    [
        ("cycle", np.int64),
        ("start", np.int64),
        ("pc", np.uint16),
        ("op", np.uint16),
        ("addr", np.uint16),
        ("mapping", np.uint16),
        ("value", np.uint8),
        ("chip", np.uint8),
        ("write", np.bool_),
        ("dummy", np.bool_),
    ]
)
"""Packed data transfers returned by ``Machine.access_array``."""

HISTORY_DTYPE = np.dtype(
    [
        ("cycle", np.uint64),
        ("pc", np.uint16),
        ("mapping", np.uint16),
        ("bytes", np.uint8, (3,)),
    ]
)
"""Fetch records returned by ``Machine.history_array``."""

COVERAGE_DTYPE = np.dtype(
    [("cycle", np.uint64), ("pc", np.uint16), ("opcode", np.uint8)]
)
"""First fetches returned by ``Machine.coverage_array``."""


EXECUTION_DTYPE = np.dtype(
    [("cycle", np.uint64), ("local", np.uint64)]
    + HISTORY_DTYPE.descr[1:]
    + [(name, np.uint8) for name in ("a", "x", "y", "sp", "p", "via")]
)
"""Native instruction starts in C64 and local cycles from ``Machine.execution_array``."""


class C64Instruction(NamedTuple):
    """One C64 instruction start, with the interrupt entering a handler if any."""

    cycle: int
    pc: int
    a: int
    x: int
    y: int
    sp: int
    p: int
    bytes: bytes
    interrupt: Optional[str]


class Copy(NamedTuple):
    """A logged store of a byte with an origin, as the native ``Machine.copies()`` lists it
    (``docs/native.md``, Copy provenance): the storing instruction's opcode fetch ``cycle``
    and ``pc``, the address ``dst`` stored to and ``src`` the byte was loaded from, what the
    store reached (``chip``, a name of ``Stop.chip``) and what the load reached
    (``src_chip``), and whether the store reached the RAM under the I/O area."""

    cycle: int
    pc: int
    dst: int
    src: int
    chip: str
    src_chip: str
    under_io: bool
    src_mapping: int = 0
    dst_mapping: int = 0

    @property
    def src_bank(self):
        """The source cartridge bank if the byte came from ROML or ROMH."""
        state = cartridge.mapping(self.src_mapping)
        return state.bank if state and self.src_chip in ("roml", "romh") else None

    @property
    def dst_bank(self):
        """The destination cartridge bank for a store reaching ROML or ROMH."""
        state = cartridge.mapping(self.dst_mapping)
        return state.bank if state and self.chip in ("roml", "romh") else None


def _cpu():
    """The Python machine's CPU, deity_informant_6502's P-Code MPU on this machine's own bus, and
    deity_informant_6502's opcode tables."""
    try:
        # pylint: disable=import-outside-toplevel
        from deity_informant_6502.isa import MEM_MODES, OPCODES
        from deity_informant_6502.vm import PcodeMPU
    except ImportError as exc:
        raise ImportError(
            "the cycle-exact machine runs on deity_informant_6502: pip install vagrant-moses[cpu]"
        ) from exc
    return PcodeMPU, MEM_MODES, OPCODES


def opcode_layout(op: int) -> Tuple[Tuple[int, ...], int, str]:
    """libsidplayfp's cycle entries after ``op``'s fetch, its exec entry and kind.

    The exec entry is where the CPU core runs the instruction (its data access);
    the kind is ``"rmw"``, ``"absx"``/``"absy"``/``"indy"`` (page-cross skip),
    ``"branch"`` or ``""``.
    """
    _, mem_modes, opcodes = _cpu()
    mn, mode = opcodes[op]
    if mn == "JAM":
        return (HALT,), -1, ""
    if mn == "BRK":
        return BRK_ENTRIES, -1, ""
    if mn == "ANE":
        return (ANE, F), -1, ""
    reads = mn in _READ_OPS and mode in mem_modes
    rmw = mn in _RMW_OPS and mode != "acc"
    if mode in ("absx", "absy", "indy"):
        skip = X2 if reads else R
        prefix = (R, skip, DA) if mode != "indy" else (R, R, skip, DA)
    elif mn == "JSR":
        prefix = (R,)
    else:
        prefix = _PREFIX[mode]
    ents = list(prefix) + ([R] if reads or rmw else [])
    if mn in _BRANCHES:
        ents += [BR, DA]
    elif rmw:
        ents += [W, W]
    elif mn in _STORE_OPS:
        ents += [W]
    elif mn in _OP_TAIL:
        ents += _OP_TAIL[mn]
    elif mn != "NOP":
        ents += [F]
    if ents[-1] not in FETCHES:
        ents.append(F)
    exec_at = next(i for i, k in enumerate(ents) if k not in _READS) - 1
    kind = "branch" if mn in _BRANCHES else "rmw" if rmw else mode if X2 in ents else ""
    return tuple(ents), exec_at, kind


def _layouts():
    opcodes = _cpu()[2]
    out = []
    for op in range(256):
        ents, exec_at, kind = opcode_layout(op)
        mn, mode = opcodes[op]
        mode = "rts" if mn == "RTS" else mode if mode in _MODES else ""
        out.append((ents, exec_at + 1, kind, op << 3, _BRANCHES.get(mn), mode))
    return tuple(out)


_MODES = {"": 0, "absx": 1, "absy": 2, "indy": 3, "rts": 4}


@cache
def _native_layouts():
    """Immutable opcode layouts in the native machine's input format."""
    if Machine.LAYOUTS is None:
        Machine.LAYOUTS = _layouts()
    return tuple(
        (
            ents,
            exec_at,
            kind == "rmw",
            _MODES[mode],
            base,
            branch and (branch[0], bool(branch[1])),
        )
        for ents, exec_at, kind, base, branch, mode in Machine.LAYOUTS
    )


def _rom_images(roms: Optional[Dict[int, bytes]] = None):
    """BASIC, CHARGEN and KERNAL as address-space images :class:`~vagrant_moses.bus.Bus` keeps;
    ``roms`` (base -> bytes) overrides the ROM-less set per ROM."""
    roms = {**rom_less(), **(roms or {})}
    images = []
    for base in (mm.BASIC_BASE, mm.CHARGEN_BASE, mm.KERNAL_BASE):
        image = bytearray(0x10000)
        image[base : base + len(roms[base])] = roms[base]
        images.append(bytes(image))
    return tuple(images)


def boot_cycle(ntsc: bool) -> int:
    """The cycle sidplayfp's CPU first runs: after its fixed power-on event count.

    sidtrace pins the power-on delay to its maximum, so ``Player::initialise``
    fires ``3 * (0x1FFF + 8000)`` VIC, CIA-timer and TOD events before the reset.
    """
    cpl = mm.video(ntsc).cycles_per_line
    pattern = (0, 1, 11, 14, 15, 54, 55, 56, 57) + ((58,) if ntsc else ())
    tod = 17045 if ntsc else 19704
    target = 3 * (0x1FFF + 8000)
    lines = target // len(pattern) + 2
    times = [0, 1, 1, 1, 1]
    times += [n * cpl + lc for n in range(lines) for lc in pattern if n * cpl + lc]
    times += [k * tod for k in range(lines * cpl // tod + 1) for _ in (0, 1)]
    times.sort()
    return times[target - 1]


_ATOMS = (int, float, str, bytes, tuple, frozenset, type(None))
_MISSING = object()


def _fields(obj) -> List[str]:
    names = list(getattr(obj, "__dict__", ()))
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        names += (slots,) if isinstance(slots, str) else slots
    return [n for n in dict.fromkeys(names) if n[:2] != "__" and hasattr(obj, n)]


def _graft(src, dst, memo: Dict[int, object]) -> None:
    """Copy ``src``'s state onto its freshly built twin ``dst``, recursively.

    Objects ``dst`` already holds a twin of (the chips, their events, the CPU) are grafted
    in place, keeping the twin's own callbacks; ``memo`` maps each source object to its twin.
    """
    memo[id(src)] = dst
    for name in _fields(src):
        setattr(
            dst, name, _twin(getattr(src, name), getattr(dst, name, _MISSING), memo)
        )


def _twin(value, mine, memo: Dict[int, object]):
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, _ATOMS):
        return value
    if isinstance(value, bytearray):
        out = (
            mine
            if type(mine) is bytearray and len(mine) == len(value)
            else bytearray(len(value))
        )
        out[:] = value
        memo[id(value)] = out
        return out
    if isinstance(value, list):
        return [_twin(v, _MISSING, memo) for v in value]
    if isinstance(value, dict):
        get = mine.get if isinstance(mine, dict) else lambda _k: _MISSING
        return {k: _twin(v, get(k), memo) for k, v in value.items()}
    if callable(value):
        return value if mine is _MISSING else mine
    if type(mine) is type(value) and mine is not value:
        _graft(value, mine, memo)
        return mine
    return value


class Machine(Bus, Inputs):
    """The C64 under sidplayfp: a cycle-exact 6510 with the VIC-II and two CIAs.

    ``sids`` maps a 32-byte-aligned I/O base to a device with ``read(cycle, reg)``
    and ``write(cycle, reg, value)``, or to a :class:`NativeSid`, which the native machine
    logs without calling Python except for ``$D419-$D41C``; the ``$D400`` device answers the
    rest of ``$D400-$D7FF``. ``on_event(cycle, name)`` gets each raise, entry and RTI.
    ``on_io(addr, value, write)`` gets each I/O access the CPU or a DMA makes while it runs,
    with the value read or written.
    ``reu`` is the size in KiB of a 17xx REU at ``$DF00`` (``None``: none). ``roms`` maps a
    ROM base to its bytes and overrides sidplayfp's ROM-less set per ROM.
    """

    # pylint: disable=too-many-instance-attributes

    LAYOUTS = None

    def __new__(
        cls,
        ntsc: bool = False,
        sids: Optional[Dict[int, object]] = None,
        cia_new: bool = False,
        on_event: Optional[Callable[[int, str], None]] = None,
        backend: Optional[str] = None,
        reu: Optional[int] = None,
        roms: Optional[Dict[int, bytes]] = None,
        on_io: Optional[Callable[[int, int, bool], None]] = None,
        **_kwargs,
    ):
        """The native machine for ``backend="native"`` (the default when ``_core``
        imports), else this pure-Python reference; subclasses are always Python."""
        if backend not in (None, "native", "python"):
            raise ValueError(f"backend must be 'native' or 'python', got {backend!r}")
        if backend == "native" and not NATIVE:
            raise ImportError("vagrant_moses._core is not built")
        if cls is not Machine or backend == "python" or not NATIVE:
            return super().__new__(cls)
        _cpu()
        lines, cycles_per_line = mm.video(ntsc).geometry
        return _core.Machine(
            ntsc,
            dict(sids or {}),
            cia_new,
            on_event,
            _native_layouts(),
            poweron_ram(),
            _rom_images(roms),
            lines,
            cycles_per_line,
            reu,
            on_io=on_io,
        )

    def __init__(
        self,
        ntsc: bool = False,
        sids: Optional[Dict[int, object]] = None,
        cia_new: bool = False,
        on_event: Optional[Callable[[int, str], None]] = None,
        backend: Optional[str] = None,
        reu: Optional[int] = None,
        roms: Optional[Dict[int, bytes]] = None,
        on_io: Optional[Callable[[int, int, bool], None]] = None,
    ):
        del backend
        mpu_cls = _cpu()[0]
        if Machine.LAYOUTS is None:
            Machine.LAYOUTS = _layouts()
        super().__init__(roms=roms)
        self.ntsc = ntsc
        self.sched = Scheduler()
        self.vic = Vic(self.sched, ntsc, self._vic_irq, self._set_ba)
        self.cia1 = Cia(self.sched, self._cia_irq, cia_new)
        self.cia2 = Cia(self.sched, self._cia_nmi, cia_new, nmi=True)
        self.clear_int = Event(self._remove_irq)
        self.sids = dict(sids or {})
        self.events: List[Tuple[int, str]] = []
        self.on_event = on_event or (
            lambda cycle, name: self.events.append((cycle, name))
        )
        self.on_io = on_io
        self._obs = None
        self._running = False
        self.stop = False
        self._parked = False
        self.colour = bytearray(0x400)
        self.seed = 3686734
        self.asserted = [False] * len(SOURCES)
        self.dma = False
        self.reu = (
            None
            if reu is None
            else Reu(reu, self, lambda on: self._irq(on, _REU), self._request)
        )
        self.irq_cause = _CIA
        self.irq_count = 0
        self.ic, self.pin, self.nmi, self.iflag, self.rdy = (
            _MAX,
            False,
            False,
            False,
            True,
        )
        self.d1x1 = False
        self._init_inputs()
        self.pending: List[Tuple[int, int]] = []
        self.last_read = 0
        self.vec_addr = self.target = 0
        self.cross = self.taken = False
        self._write_pc = -1
        self.op_pc = self.dummy = 0
        self.ents, self.idx, self.base, self.exec_at, self.rmw = (
            BRK_ENTRIES,
            6,
            0,
            0,
            False,
        )
        self.t, self.cc, self.jammed = 0, 6, False
        self.mpu = mpu_cls(memory=self)
        self.mpu.bus_dummies = False
        self.cia1.reset()
        self.cia2.reset()
        self.vic.reset()

    def attach_drive(self, unit=8, model="1541", disk=None, rom=None):
        """Disk drives run on the native machine only (``vagrant_moses.drive.attach``)."""
        raise NotImplementedError("disk drives need the native backend")

    def set_bus(self, rise_us: float = 0.0):
        """The serial bus's rise time: native machine only (``docs/drives.md``)."""
        raise NotImplementedError("disk drives need the native backend")

    def attach_cartridge(self, crt):
        """Cartridges run on the native machine only (``vagrant_moses.cartridge.attach``)."""
        raise NotImplementedError("cartridges need the native backend")

    def cartridge_freeze(self):
        """The freeze button: native machine only (``docs/devices.md``, Cartridges)."""
        raise NotImplementedError("cartridges need the native backend")

    def detach_cartridge(self):
        """No cartridge is ever on the Python machine's port."""

    def cart_state(self):
        """``None``: no cartridge is ever on the Python machine's port."""
        return None

    @staticmethod
    def from_vsf(data, ram, regs, roms=None, sids=None, backend=None):
        """A machine resumed from VICE snapshot ``data`` (:func:`~vagrant_moses.vsf.machine`):
        native unless ``backend="python"``, as ``Machine(...)``."""
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        from . import vsf  # pylint: disable=import-outside-toplevel

        return vsf.machine(data, ram, regs, roms=roms, sids=sids, backend=backend)

    def device(self, offset: int = 0, entry=None, leave=None):
        """The I/O chips as a ``jennings.device.v1`` capsule: the native machine's only."""
        raise NotImplementedError("Machine.device needs the native machine")

    def clone(self) -> "Machine":
        """An independent machine that runs cycle-identically to this one from here on.

        Everything the machine models is copied. Python SID devices are shared; each
        :class:`PyNativeSid` is copied with empty write logs. Events collect into the copy's
        ``events`` (no ``on_event`` sink); ``on_io`` is not carried over. A subclass's own
        attributes are copied as values, objects by reference. Refused while running.
        """
        if self._running:
            raise RuntimeError("the machine is running")
        memo: Dict[int, object] = {}
        sids = {}
        for base, dev in self.sids.items():
            if isinstance(dev, PyNativeSid) and id(dev) not in memo:
                memo[id(dev)] = dev.fork()
            sids[base] = memo.get(id(dev), dev)
        out = Machine.__new__(type(self), backend="python")
        Machine.__init__(
            out,
            self.ntsc,
            sids,
            reu=None if self.reu is None else self.reu.size_kb,
        )
        memo[id(self.sched)] = out.sched
        _graft(self, out, memo)
        out.sched.now, out.sched.next = self.sched.now, self.sched.next
        out.sched.queue = [memo[id(event)] for event in self.sched.queue]
        out.bits = -1
        out.remap()
        return out

    def digest(self) -> bytes:
        """A 16-byte digest of the machine's whole state, the cycle aside (``docs/native.md``,
        Digest): equal on both backends for the same state."""
        return _digest.digest(self)

    def canonical_state(self) -> bytes:
        """The canonical bytes :meth:`digest` hashes (``docs/native.md``, Digest)."""
        return _digest.canonical(self)

    @staticmethod
    def digest_bytes(data) -> bytes:
        """The digest of ``data`` as :meth:`digest` hashes canonical bytes."""
        return _digest.hash_bytes(data)

    @property
    def cycle(self) -> int:
        """The machine's current cycle."""
        return self.t

    # --- keyboard --------------------------------------------------------------

    @property
    def keymatrix(self) -> bytes:
        """CIA 1's keyboard matrix: byte ``row`` (PA line) has bit ``col`` (PB line)
        set for each key held, as VICE's ``keyarr``."""
        return bytes(self.cia1.keys)

    @keymatrix.setter
    def keymatrix(self, rows) -> None:
        rows = bytes(rows)
        if len(rows) != 8:
            raise ValueError("the keyboard matrix has 8 rows")
        self.cia1.keys[:] = rows

    def set_key(self, row: int, col: int, down: bool) -> None:
        """Hold (``down``) or release the key at PA line ``row``, PB line ``col``."""
        if not (0 <= row < 8 and 0 <= col < 8):
            raise ValueError(f"key ({row}, {col}) is off the matrix")
        keys = self.cia1.keys
        keys[row] = keys[row] | 1 << col if down else keys[row] & ~(1 << col)

    def release_all(self) -> None:
        """Release every key."""
        self.cia1.keys[:] = bytes(8)

    # --- I/O page --------------------------------------------------------------

    def __setitem__(self, addr: int, value: int) -> None:
        if self.io and addr >> 12 == 0xD:
            self.pending.append((addr, value))
            return
        if addr == 0xFF00 and self.reu is not None and self.reu.armed:
            if self.rmw:
                value = self[addr]
            self.reu.ff00()
        super().__setitem__(addr, value)

    def dma_read(self, addr: int) -> int:
        """A DMA read: as the CPU's, but ``$00``/``$01`` are the RAM under the port."""
        if addr < 2:
            return self.ram[addr]
        page = self.pages[addr >> 12]
        return page[addr] if page is not None else self.io_read(addr)

    def dma_write(self, addr: int, value: int) -> None:
        """A DMA write: the I/O page now, else RAM (also under the port and ROMs)."""
        if self.io and addr >> 12 == 0xD:
            self.io_write(addr, value)
        else:
            self.ram[addr] = value

    def _request(self) -> None:
        self.dma = True

    def _sid(self, addr: int):
        return sid_at(self.sids, addr)

    def io_read(self, addr: int) -> int:
        page = addr >> 8
        if page < 0xD4:
            value = self.vic.read(addr)
        elif page < 0xD8 or page >= 0xDE:
            dev = self._sid(addr)
            reu = self.reu.read(addr) if page == 0xDF and self.reu else None
            if reu is not None:
                value = reu
            elif dev is None:
                self.seed = (self.seed * 1664525 + 1013904223) & 0xFFFFFFFF
                value = self.seed & 0xFF
            else:
                value = dev.read(self.sched.time(PHI1), addr & 0x1F)
        elif page < 0xDC:
            value = self.colour[addr & 0x3FF]
        elif page == 0xDC:
            value = self.cia1.read(addr)
        else:
            value = self.cia2.read(addr)
            if not addr & 0x0F:
                regs = self.cia2.regs
                value = value & 0x3F | iec.loopback(regs[0] | ~regs[2])
        self.last_read = value
        if self._obs:
            self._obs(addr, value, False)
        return value

    def io_write(self, addr: int, value: int) -> None:
        if self._obs:
            self._obs(addr, value, True)
        page = addr >> 8
        if page < 0xD4:
            self.vic.write(addr, value)
        elif page == 0xDF and self.reu is not None:
            self.reu.write(addr, value)
        elif page < 0xD8 or page >= 0xDE:
            dev = self._sid(addr)
            if dev is not None:
                args = self.sched.time(PHI1), addr & 0x1F, value
                if isinstance(dev, (PyNativeSid, NativeSid)):
                    dev.write(*args, pc=self._write_pc)
                else:
                    dev.write(*args)
        elif page < 0xDC:
            self.colour[addr & 0x3FF] = value & 0x0F
        else:
            (self.cia1 if page == 0xDC else self.cia2).write(addr, value)

    # --- interrupt lines -------------------------------------------------------

    def _mark(self, kind: int) -> None:
        if kind != _NMI and not any(self.asserted[k] for k in _IRQS):
            self.irq_cause = kind
        self.asserted[kind] = True
        self.on_event(self.sched.time(PHI1), SOURCES[kind])

    def _irq(self, state: bool, kind: int) -> None:
        if state:
            self._mark(kind)
            if not self.irq_count:
                self.pin = True
                self._calc()
            self.irq_count += 1
        else:
            self.asserted[kind] = False
            other = next((k for k in _IRQS if k != kind and self.asserted[k]), None)
            if other is not None:
                self.irq_cause = other
            self.irq_count -= 1
            if not self.irq_count:
                self.pin = False
                self.sched.schedule(self.clear_int, 2, PHI1)

    def _vic_irq(self, state: bool) -> None:
        self._irq(state, _VIDEO)

    def _cia_irq(self, state: bool) -> None:
        self._irq(state, _CIA)

    def _cia_nmi(self, state: bool) -> None:
        self._nmi_line(state, self.restore, self.sched.time(PHI1))

    def _set_ba(self, state: bool) -> None:
        self.rdy = state

    def _check(self) -> bool:
        return self.nmi or (self.pin and not self.iflag)

    def _calc(self) -> None:
        if self.ic == _MAX and self._check():
            self.ic = self.cc

    def _remove_irq(self) -> None:
        if not self.nmi and self.ic != _MAX:
            self.ic = _MAX

    # --- CPU -------------------------------------------------------------------

    def _decode(self) -> None:
        """Fetch the opcode at PC (``fetchNextOpcode``) and lay out its cycles."""
        mpu = self.mpu
        pc = mpu.pc
        obs, self._obs = self._obs, None
        op = self[pc]
        self.ents, self.exec_at, kind, self.base, branch, mode = Machine.LAYOUTS[op]
        self.idx, self.rmw, self.op_pc = 0, kind == "rmw", pc
        nxt = (pc + 2) & 0xFFFF
        if branch:
            mask, want = branch
            self.taken = bool(mpu.p & mask) == bool(want)
            rel = self[(pc + 1) & 0xFFFF]
            target = (nxt + rel - (0x100 if rel & 0x80 else 0)) & 0xFFFF
            self.cross = (target ^ nxt) & 0xFF00 != 0
            self.dummy = nxt & 0xFF00 | target & 0xFF
        elif mode == "rts":
            sp = mpu.sp
            lo, hi = self[0x100 | (sp + 1) & 0xFF], self[0x100 | (sp + 2) & 0xFF]
            self.dummy = hi << 8 | lo
        elif mode:
            lo = self[(pc + 1) & 0xFFFF]
            if mode == "indy":
                lo, hi = self[lo], self[(lo + 1) & 0xFF]
            else:
                hi = self[nxt]
            low = lo + (mpu.x if mode == "absx" else mpu.y)
            self.cross = low > 0xFF
            self.dummy = hi << 8 | low & 0xFF
        self._obs = obs
        if not self._check():
            self.ic = _MAX
        elif self.ic != _MAX:
            self.ic = -_MAX

    def _fetch(self) -> None:
        """``interruptsAndNextOpcode``: start an interrupt or the next opcode."""
        ic = self.ic
        if ic != _MAX and self.cc > ic + 2:
            obs, self._obs = self._obs, None
            self.touch(self.mpu.pc)
            self._obs = obs
            self.ents, self.idx, self.base = BRK_ENTRIES, 0, 0
            self.d1x1, self.ic = True, _MAX
        else:
            self._decode()

    def _push(self, value: int) -> None:
        mpu = self.mpu
        self.ram[0x100 | mpu.sp] = value
        mpu.sp = (mpu.sp - 1) & 0xFF

    def _stall(self, cc: int) -> None:
        if cc == _CLI_BASE:
            self.iflag = False
            if self.pin and self.ic == _MAX:
                self.ic = -_MAX
        elif cc == _SEI_BASE:
            self.iflag = True
            if not self.nmi and cc <= self.ic + 2:
                self.ic = _MAX
        if self.ic == cc:
            self.ic = cc - 1

    def _special(self, kind: int, t: int) -> None:
        # pylint: disable=too-many-branches
        mpu = self.mpu
        if kind == F:
            self._fetch()
        elif kind == W:
            if self.pending:
                self._write_pc = self.op_pc
                try:
                    self.io_write(*self.pending.pop(0))
                finally:
                    self._write_pc = -1
        elif kind == X2:
            if not self.cross:
                self.idx += 1
                self.cc += 1
        elif kind in (DP, DA):
            self.touch(self.op_pc + 1 if kind == DP else self.dummy)
            if self.idx == self.exec_at:
                self._exec()
        elif kind == BR:
            if not self.taken:
                self._fetch()
                return
            self.touch(self.op_pc + 2)
            if not self.cross:
                self.idx += 1
                self.cc += 1
                if self.ic >> 3 == self.cc >> 3:
                    self.ic += 2
        elif kind == CLI:
            self.iflag = False
            self._calc()
            self._fetch()
        elif kind == SEI:
            self.iflag = True
            self._fetch()
            if not self.nmi and self.ic != _MAX:
                self.ic = _MAX
        elif kind == POPSR:
            self.iflag = bool(mpu.p & _IRQ_I)
            self._calc()
        elif kind == RTI:
            self.on_event(t + 1, "rti")
            self._fetch()
        elif kind == BRK0:
            self.touch(mpu.pc + (not self.d1x1))
            if not self.d1x1:
                mpu.pc = (mpu.pc + 2) & 0xFFFF
        elif kind == PUSHPCH:
            self._push(mpu.pc >> 8)
        elif kind == LOWPC:
            self._push(mpu.pc & 0xFF)
            nmi = self.nmi
            self.vec_addr = mm.CPU_NMI_VECTOR if nmi else mm.CPU_IRQ_VECTOR
            self.nmi = False
            self._calc()
            name = "brk"
            if nmi:
                name = SOURCES[_NMI]
            elif self.d1x1:
                name = SOURCES[self.irq_cause]
            self.on_event(t + 1, name + "_entry")
        elif kind == PUSHSR:
            self._push((mpu.p & ~0x30) | (0x20 if self.d1x1 else 0x30))
        elif kind == VECLO:
            self.target = self[self.vec_addr]
            self.d1x1 = False
        elif kind == VECHI:
            self.target |= self[self.vec_addr + 1] << 8
            self.iflag = True
            mpu.p |= _IRQ_I
        elif kind == FN:
            if not self.reset_pending:
                mpu.pc = self.target
            self._decode()
        elif kind == HALT:
            self.jammed = True
        elif kind == ANE:
            value = (mpu.a | _ANE_MAGIC) & mpu.x & self[(mpu.pc + 1) & 0xFFFF]
            mpu.a = value
            mpu.p = (mpu.p & 0x7D) | (value & 0x80) | (0 if value else 0x02)
            mpu.pc = (mpu.pc + 2) & 0xFFFF

    def clear_events(self) -> None:
        """Forget the events collected so far."""
        self.events.clear()

    def run(self, limit: int, boundary: bool = False) -> None:
        """Run the CPU and the chips up to cycle ``limit``, or until something sets ``stop``
        (the run then ends after the cycle that set it); ``boundary`` runs on to the first
        decode at or after ``limit``, the CPU at an instruction boundary."""
        if self._running:
            raise RuntimeError("the machine is already running")
        self.stop = False
        self._obs, self._running = self.on_io, True
        try:
            if self.t < limit:
                self._parked = False
                if self.moved():
                    self._decode()
            self._run(limit)
            while boundary and not (self.idx == 0 and self.t >= limit):
                if self.jammed or self.stop:
                    break
                self._run(self.t + 1)
        finally:
            self._obs, self._running = None, False

    def moved(self) -> bool:
        """Whether the host moved ``mpu.pc`` since the CPU stopped at a decode: the next run
        decodes again there first."""
        return (
            self.ents is not BRK_ENTRIES
            and not self.reset_pending
            and self.idx == 0
            and self.mpu.pc != self.op_pc
        )

    def touch(self, addr: int) -> int:
        """A throw-away CPU read of ``addr``: a bus access with the chips' side effects."""
        return self[addr & 0xFFFF]

    def _exec(self) -> None:
        self.mpu.step()
        if self.rmw and self.pending:
            self.pending.insert(0, (self.pending[0][0], self.last_read))

    def _run(self, limit: int) -> None:
        sched = self.sched
        t = self.t
        while t < limit and not self.jammed and not self.stop:
            if t >= self.next_input:
                self._inputs_due(t)
            t2 = t << 1
            if sched.next <= t2:
                self.cc = self.base + self.idx
                sched.run(t2)
            kind = self.ents[self.idx]
            sched.now = t2 + 1
            if kind >= R and (not self.rdy or self.dma):
                go = False
                if self.dma:
                    self.cc = self.base + self.idx
                    go = self.reu.step(not self.rdy)
                    self.dma = not go
                if not go:
                    self._stall(self.base + self.idx)
                    t += 1
                    continue
            self.idx += 1
            self.cc = self.base + self.idx
            if kind == R:
                if self.idx == self.exec_at:
                    self._exec()
            else:
                self.t = t
                self._special(kind, t)
            t += 1
        self.t = t

    @property
    def reset_pending(self) -> bool:
        """Whether the first opcode fetch after reset is still due."""
        return self.ents is RESET_ENTRIES

    def reset(self, entry: Optional[int] = None, cycle: Optional[int] = None) -> int:
        """Bring the chips to ``cycle`` (:func:`boot_cycle`) and start the CPU at ``entry``.

        By default the PC comes from the reset vector. It is ready immediately,
        with the opcode fetch due on the first run.
        The CPU port is set to ``$2F``/``$37`` and the registers cleared, as
        sidplayfp's reset leaves them; RAM is whatever the caller wrote to it.
        """
        cycle = boot_cycle(self.ntsc) if cycle is None else cycle
        self.sched.run(cycle << 1)
        self.sched.now = cycle << 1 | PHI2
        self.t = cycle
        self[mm.CPU_DDR], self[mm.CPU_PORT] = mm.DDR_DEFAULT, mm.BANK_DEFAULT
        mpu = self.mpu
        mpu.sp, mpu.p, mpu.a, mpu.x, mpu.y = 0xFF, 0, 0, 0, 0
        if entry is None:
            vector = mm.CPU_RESET_VECTOR
            entry = self[vector] | self[vector + 1] << 8
        mpu.pc = self.target = self.op_pc = entry
        self.ents, self.idx, self.base, self.cc = RESET_ENTRIES, 0, 6, 6
        self._parked = self.jammed = self.stop = False
        return cycle

    def resume(
        self, pc: int, a: int = 0, x: int = 0, y: int = 0, sp: int = 0xFF, p: int = 0
    ) -> None:
        """Fetch the opcode at ``pc`` on the current cycle with these registers, between
        instructions: the I flag follows ``p`` and a pending interrupt is taken after it.
        """
        mpu = self.mpu
        mpu.a, mpu.x, mpu.y, mpu.sp = a & 0xFF, x & 0xFF, y & 0xFF, sp & 0xFF
        mpu.p = p & 0xFF
        self.iflag = bool(p & _IRQ_I)
        self.target = pc & 0xFFFF
        self.ents, self.idx, self.base, self.cc = BRK_ENTRIES, 6, 0, 6
        self.ic = -_MAX if self._check() else _MAX
        self._parked = self.jammed = self.stop = False

    def run_program(self, program):
        """Run driver program ``program`` (:class:`~vagrant_moses.program.Program`) here."""
        from .program import run  # pylint: disable=import-outside-toplevel

        return run(self, program)

    def run_forks(self, programs, threads: Optional[int] = None, keep: bool = False):
        """:func:`~vagrant_moses.program.run_forks` on clones of this machine, in turn."""
        del threads
        from .program import run_forks_python  # pylint: disable=import-outside-toplevel

        return run_forks_python(self, programs, keep)

    def profile_segments(self, *_args, **_kwargs):
        """The segment profiler is native only (``docs/native.md``, Segment profile)."""
        raise NotImplementedError("the segment profiler is native only")

    def segment_profile(self, *_args, **_kwargs):
        """The segment profiler is native only (``docs/native.md``, Segment profile)."""
        raise NotImplementedError("the segment profiler is native only")

    def watchpoint(self, *_args, **_kwargs):
        """Watchpoints are native only (``docs/native.md``, Watchpoints)."""
        raise NotImplementedError("watchpoints are native only")

    def clear_watchpoint(self, *_args, **_kwargs):
        """Watchpoints are native only (``docs/native.md``, Watchpoints)."""
        raise NotImplementedError("watchpoints are native only")

    def watchpoints(self) -> List[Watchpoint]:
        """None set: watchpoints are native only."""
        return []

    def breakpoint(self, *_args, **_kwargs):
        """Breakpoints are native only (``docs/native.md``, Watchpoints)."""
        raise NotImplementedError("breakpoints are native only")

    def clear_breakpoint(self, *_args, **_kwargs):
        """Breakpoints are native only (``docs/native.md``, Watchpoints)."""
        raise NotImplementedError("breakpoints are native only")

    def breakpoints(self) -> List[Breakpoint]:
        """None set: breakpoints are native only."""
        return []

    def pending_hits(self, unit: Optional[int] = None) -> int:
        """None waiting: watchpoints are native only."""
        del unit
        return 0

    def pending_break(self, unit: Optional[int] = None) -> Optional[int]:
        """None owed: breakpoints are native only."""
        del unit
        return None

    def drop_hits(self, unit: Optional[int] = None, *, hits=True, brk=True) -> None:
        """Nothing to drop: watchpoints are native only."""
        del unit, hits, brk

    def drive_watchpoint(self, *_args, **_kwargs):
        """Disk drives run on the native machine only (``docs/drives.md``, Stops)."""
        raise NotImplementedError("disk drives need the native backend")

    def drive_breakpoint(self, *_args, **_kwargs):
        """Disk drives run on the native machine only (``docs/drives.md``, Stops)."""
        raise NotImplementedError("disk drives need the native backend")

    def drive_step(self, *_args, **_kwargs):
        """Disk drives run on the native machine only (``docs/drives.md``, Drive steps)."""
        raise NotImplementedError("disk drives need the native backend")

    def run_until_drive(self, *_args, **_kwargs):
        """Disk drives run on the native machine only (``docs/drives.md``, Drive steps)."""
        raise NotImplementedError("disk drives need the native backend")

    def pending_step(self, unit: int) -> Optional[int]:
        """Disk drives run on the native machine only (``docs/drives.md``, Drive steps)."""
        raise NotImplementedError(
            f"no drive {unit}: disk drives need the native backend"
        )

    def access_arm(self, *_args, **_kwargs):
        raise NotImplementedError("CPU access capture is native only")

    def access_disarm(self) -> None:
        """The Python machine has no CPU access log."""

    @property
    def access_armed(self) -> bool:
        """The Python machine never records CPU accesses."""
        return False

    @property
    def access_limit(self) -> int:
        """The Python machine has no CPU access ring."""
        return 0

    def access_array(self, take: bool = True) -> Tuple[np.ndarray, int]:
        """The Python machine has no recorded CPU accesses."""
        del take
        return np.frombuffer(b"", dtype=ACCESS_DTYPE), 0

    def history_arm(self, *_args, **_kwargs):
        """Instruction history is native only."""
        raise NotImplementedError("instruction history is native only")

    def history_disarm(self) -> None:
        """The Python machine has no instruction history."""

    @property
    def history_armed(self) -> bool:
        """The Python machine never records instructions."""
        return False

    @property
    def history_limit(self) -> int:
        """The Python machine has no instruction ring."""
        return 0

    def history(self, take: bool = False) -> List[C64Instruction]:
        """The Python machine has no recorded instructions."""
        del take
        return []

    def history_array(self, take: bool = True) -> np.ndarray:
        """The Python machine has no recorded instructions."""
        del take
        return np.frombuffer(b"", dtype=HISTORY_DTYPE)

    def coverage_arm(self, *_args, **_kwargs):
        """Opcode coverage is native only (``docs/native.md``, Opcode coverage)."""
        raise NotImplementedError("opcode coverage is native only")

    def coverage_disarm(self) -> None:
        """Nothing to disarm: opcode coverage is native only."""

    @property
    def coverage_armed(self) -> bool:
        """Never armed: opcode coverage is native only."""
        return False

    def coverage_array(self, take: bool = True) -> np.ndarray:
        """None recorded: opcode coverage is native only."""
        del take
        return np.frombuffer(b"", dtype=COVERAGE_DTYPE)

    def execution_array(
        self, unit: Optional[int] = None, take: bool = True
    ) -> np.ndarray:
        """The Python machine has no recorded instructions or drives."""
        del take
        if unit is not None:
            raise NotImplementedError("disk drives need the native backend")
        return np.frombuffer(b"", dtype=EXECUTION_DTYPE)

    def drive_history_arm(self, *_args, **_kwargs):
        """Disk drives run on the native machine only (``docs/drives.md``, Drive steps)."""
        raise NotImplementedError("disk drives need the native backend")

    @property
    def last_stop(self) -> Optional[Stop]:
        """Always ``None``: watchpoints are native only."""
        return None

    def copies_arm(self, *_args, **_kwargs):
        """Copy provenance is native only (``docs/native.md``, Copy provenance)."""
        raise NotImplementedError("copy provenance is native only")

    def copies_disarm(self) -> None:
        """Nothing to disarm: copy provenance is native only."""

    @property
    def copies_armed(self) -> bool:
        """Never armed: copy provenance is native only."""
        return False

    def copies(self, take: bool = False) -> List[Copy]:
        """None logged: copy provenance is native only."""
        del take
        return []

    def copies_dropped(self) -> int:
        """None dropped: copy provenance is native only."""
        return 0

    def insert_tape(self, tape) -> None:
        """The datasette is native only (``docs/devices.md``, Tape)."""
        raise NotImplementedError("the datasette needs the native backend")

    def eject_tape(self) -> bool:
        """No tape to take out: the datasette is native only."""
        return False

    def tape_play(self) -> None:
        """The datasette is native only (``docs/devices.md``, Tape)."""
        raise NotImplementedError("the datasette needs the native backend")

    tape_record = tape_stop = tape_rewind = tape_forward = tape_play

    def tape_seek(self, pulse: int) -> None:
        """The datasette is native only (``docs/devices.md``, Tape)."""
        raise NotImplementedError("the datasette needs the native backend")

    tape_button = tape_position = tape_length = property(
        lambda self: None, doc="``None``: no tape (the datasette is native only)."
    )

    @property
    def tape_motor(self) -> bool:
        """Whether ``$01`` runs the datasette's motor (bit 5 driven low or not driven)."""
        return not self.port_dir & self.port_data & 0x20

    def tape_written(self, take: bool = False) -> List[Tuple[int, bool]]:
        """None logged: the datasette is native only."""
        del take
        return []

    def profile_arm(self, *_args, **_kwargs):
        """The call-stack profiler is native only (``docs/native.md``, Call-stack profile)."""
        raise NotImplementedError("the call-stack profiler is native only")

    def profile_disarm(self) -> None:
        """Nothing to disarm: the call-stack profiler is native only."""

    @property
    def profile_armed(self) -> bool:
        """Never armed: the call-stack profiler is native only."""
        return False

    def profile(self, take: bool = False):
        """``None``: the call-stack profiler is native only."""
        del take


__all__ = [
    "NATIVE",
    "BRK_ENTRIES",
    "Breakpoint",
    "ACCESS_CHIPS",
    "ACCESS_DTYPE",
    "C64Instruction",
    "Copy",
    "DRIVE_CHIPS",
    "FETCHES",
    "Instruction",
    "Machine",
    "SOURCES",
    "Stop",
    "Watchpoint",
    "boot_cycle",
    "opcode_layout",
]
