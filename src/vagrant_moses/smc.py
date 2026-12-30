"""The native machine's self-modifying-code recorder (:mod:`vagrant_moses._core` only).

Armed with a lift-time image, the machine keeps each byte's last writer and turns every fetch or
control read that departs from the image into a deduplicated :class:`Event`, with no Python call
per instruction; ``docs/native.md`` defines the writers, roles, timings and mappings.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import machine as _machine

__all__ = [
    "AVAILABLE",
    "TRACE",
    "CALLS",
    "FRAMES",
    "Budget",
    "Calls",
    "Chunk",
    "DRIVES",
    "DriveTracer",
    "ENTRY_FIELDS",
    "EVENT_FIELDS",
    "Frames",
    "Records",
    "SOURCES",
    "STOPS",
    "Event",
    "Facts",
    "Operands",
    "Recorder",
    "Scan",
    "Tracer",
    "WATCH_LIMIT",
    "WRITERS",
    "WRITER_FIELDS",
    "TARGETS",
    "WRITE_FIELDS",
    "Writer",
    "Writes",
    "beam_of",
    "opcode_table",
    "trace_table",
]

AVAILABLE = _machine.NATIVE and hasattr(_machine._core.Machine, "smc_arm")
TRACE = AVAILABLE and hasattr(_machine._core.Machine, "smc_trace")
CALLS = AVAILABLE and hasattr(_machine._core.Machine, "smc_calls")
FRAMES = AVAILABLE and hasattr(_machine._core.Machine, "smc_frames")
DRIVES = AVAILABLE and hasattr(_machine._core.Machine, "drive_smc_trace")
#: The interrupt sources (an event's or entry's ``kind`` indexes it) and the reasons a run
#: stops (:attr:`Calls.outcome` and :attr:`Frames.outcome` index it).
SOURCES = getattr(_machine._core, "SOURCES", ()) if AVAILABLE else ()
STOPS = getattr(_machine._core, "STOPS", ()) if AVAILABLE else ()
#: ``(name, little-endian numpy type)`` of the fields of an event (21 bytes) and of a frame's
#: entry (18 bytes), as ``numpy.dtype`` takes them.
EVENT_FIELDS = [("record", "<u4"), ("icount", "<u4"), ("pos", "<u4"), ("at", "<u2")] + [
    (r, "u1") for r in ("a", "x", "y", "sp", "p", "depth", "kind")
]
ENTRY_FIELDS = (
    [("at", "<u2"), ("pc", "<u2")]
    + [(r, "u1") for r in ("a", "x", "y", "sp", "p", "kind")]
    + [("insns", "<u4"), ("cycles", "<u4")]
)
#: The kinds of a byte's last writer (:class:`Writer` and the ``kind`` field of
#: :data:`WRITER_FIELDS` and :data:`WRITE_FIELDS` index it).
WRITERS = (
    "none",
    "cpu",
    "irq_push",
    "nmi_push",
    "brk_push",
    "reu_dma",
    "cpu_port",
    "reset",
    "host",
)
#: ``(name, little-endian numpy type)`` of a byte's last writer (12 bytes): the cycle the
#: writing instruction was decoded on (-1: no writer), its pc and opcode, and the kind.
WRITER_FIELDS = [("cycle", "<i8"), ("pc", "<u2"), ("op", "u1"), ("kind", "u1")]
#: Where a logged write landed (the ``target`` field of :data:`WRITE_FIELDS` indexes it):
#: RAM, or the I/O chip a store in the I/O window reached.
TARGETS = ("ram", "vic", "sid", "colour", "cia1", "cia2", "io1", "io2")
#: ``(name, little-endian numpy type)`` of a logged write (17 bytes); for an I/O store
#: ``old`` is the register as a read just before it returned (the RAM byte under SID and
#: the I/O expansion areas, which have no such read).
WRITE_FIELDS = [
    ("cycle", "<i8"),
    ("addr", "<u2"),
    ("pc", "<u2"),
    ("value", "u1"),
    ("old", "u1"),
    ("op", "u1"),
    ("kind", "u1"),
    ("target", "u1"),
]
#: The writes a watch keeps by default.
WATCH_LIMIT = 4096
_PTR = {"ind": 1, "indy": 2, "indx": 3}
_RET = {"RTS": 1, "RTI": 2}
_FORMS = ("zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy", "ind")
_STORES = {"STA": 1, "STX": 2, "STY": 3, "SAX": 4}
_PUSHES = {"PHA": 1, "PHP": 1, "JSR": 2, "BRK": 3}


class Event(NamedTuple):
    """A distinct event: who wrote the byte, how it was read, when and through which map."""

    writer: str
    writer_op: Optional[int]
    role: str
    timing: str
    mapping: str
    first: int


@lru_cache(maxsize=None)
def opcode_table() -> bytes:
    """Per opcode: length (bits 0-1), pointer form (bits 2-3: ``ind``, ``indy``, ``indx``)
    and return pull (bits 4-5: ``RTS``, ``RTI``), from deity_informant_6502's opcode table.
    """
    from deity_informant_6502.isa import (  # pylint: disable=import-outside-toplevel
        MODE_LEN,
        OPCODES,
    )

    out = bytearray(256)
    for op in range(256):
        mn, mode = OPCODES[op]
        out[op] = MODE_LEN[mode] | _PTR.get(mode, 0) << 2 | _RET.get(mn, 0) << 4
    return bytes(out)


@lru_cache(maxsize=None)
def trace_table() -> bytes:
    """:class:`Tracer`'s and :class:`Scan`'s opcode table, 256 little-endian ``u16``: the
    address form (bits 0-3), a data read (bit 4) or store (bit 5) of the form's address, the
    register a plain store stores (bits 6-8) and the bytes pushed below ``sp`` (bits 9-10).

    A read-modify-write reads and stores; the undocumented ``NOP`` with an operand reads its
    address, as the CPU does; ``JSR``, ``BRK``, ``PHA`` and ``PHP`` store only by their pushes,
    never at the form's address. ``JMP``'s and ``JSR``'s target is no data access.
    """
    from deity_informant_6502.isa import (  # pylint: disable=import-outside-toplevel
        MEM_MODES,
        OPCODES,
        is_read,
        is_rmw,
        is_store,
    )

    t = np.zeros(256, "<u2")
    for op in range(256):
        mn, mode = OPCODES[op]
        data = mode in MEM_MODES and mn not in ("JSR", "JMP")
        read = data and (is_read(op) or is_rmw(op) or mn == "NOP")
        store = data and (is_store(op) or is_rmw(op))
        flags = (
            read << 4 | store << 5 | _STORES.get(mn, 0) << 6 | _PUSHES.get(mn, 0) << 9
        )
        if flags or mode == "ind":
            t[op] = flags | (_FORMS.index(mode) + 1 if mode in _FORMS else 0)
    return t.tobytes()


class Facts(NamedTuple):
    """A trace's lift facts, ascending: instruction starts, ``(pc, next)`` edges, the values
    stored per address, ``(pc, lo, hi)`` page-1 data ranges, and stack heights (``sp`` less the
    call's entry ``sp``) and bank bits per start; the opcodes fetched per start, the data
    addresses each start read (``store`` false) or stored (true) as ``((pc, store),
    addresses)``, and the interrupt kinds (:data:`SOURCES` index, 4 BRK) entered at each
    handler pc. Use ``cartridge.mapping`` to decode the bank bits when a cartridge is attached.
    """

    starts: List[int]
    edges: List[Tuple[int, int]]
    writes: List[Tuple[int, List[int]]]
    page1: List[Tuple[int, int, int]]
    heights: List[Tuple[int, List[int]]]
    banks: List[Tuple[int, List[int]]]
    fetches: Sequence[Tuple[int, List[int]]] = ()
    accesses: Sequence[Tuple[Tuple[int, bool], List[int]]] = ()
    entries: Sequence[Tuple[int, List[int]]] = ()


class Writer(NamedTuple):
    """A byte's last writer: its kind (:data:`WRITERS`), the writing instruction's pc and
    opcode (None unless ``cpu`` or ``cpu_port``) and the cycle it was decoded on (a push: the
    handler's first decode; DMA: the write's cycle)."""

    kind: str
    pc: int
    op: Optional[int]
    cycle: int


class Writes(NamedTuple):
    """A watch's writes since the last take, oldest first (:data:`WRITE_FIELDS` rows), and how
    many writes it has dropped since it was set."""

    log: np.ndarray
    dropped: int


def beam_of(machine, cycles) -> np.ndarray:
    """``(frame, line, cycle)`` rows, one per cycle in ``cycles`` (little-endian ``u64`` bytes,
    as :attr:`Records.cycles`, or an array): where ``machine``'s raster beam is on each.
    """
    if isinstance(cycles, (bytes, bytearray, memoryview)):
        cycles = np.frombuffer(cycles, "<u8")
    frame, line, cyc = machine.beam(np.asarray(cycles, np.int64))
    out = np.empty(len(frame), [("frame", "<i8"), ("line", "<u2"), ("cycle", "u1")])
    out["frame"], out["line"], out["cycle"] = frame, line, cyc
    return out


def _native(recorder, available: bool, what: str, method: str):
    """``recorder``'s machine, when the native core has ``method``."""
    if not available:
        raise ImportError(f"{what} needs vagrant_moses._core with {method}")
    return recorder.m


class Recorder:
    """The recorder of the native ``machine``, armed over ``image`` (``banked``: classify RAM
    written under ROM or the I/O window by its mapping)."""

    def __init__(self, machine, image, banked: bool = True):
        if not AVAILABLE:
            raise ImportError("the SMC recorder needs vagrant_moses._core with smc_arm")
        self.m = machine
        machine.smc_arm(bytes(image), opcode_table(), banked)

    def begin(self) -> None:
        """End the pre-lift phase: call 0 starts under the bank bits now."""
        self.m.smc_begin()

    def next_call(self) -> None:
        self.m.smc_next_call()

    def frame_clock(self, frame_cycles: int) -> None:
        """Index events by ``(cycle - t0) // frame_cycles`` from the next decode (at ``t0``)."""
        self.m.smc_frame_clock(frame_cycles)

    @property
    def call(self) -> int:
        """The call index: -1 before :meth:`begin`."""
        return self.m.smc_call

    def host_write(self, addr: int, value: int) -> None:
        """``machine[addr] = value`` that no instruction owns (a call frame, the port)."""
        self.m.smc_host_write(addr, value)

    @property
    def deadline(self) -> Optional[int]:
        """The first decode after this cycle stops the run and sets :attr:`timed_out`."""
        return self.m.smc_deadline

    @deadline.setter
    def deadline(self, cycle: Optional[int]) -> None:
        self.m.smc_deadline = cycle

    @property
    def timed_out(self) -> bool:
        return self.m.smc_timed_out

    def finish(self) -> None:
        """Attribute the last instruction's writes once the run is over."""
        self.m.smc_finish()

    def events(self) -> List[Event]:
        """The distinct events, in the order first seen."""
        return [Event(*e) for e in self.m.smc_events()]

    def unclassified(self) -> Tuple[int, list]:
        """``(count, sample)``: bytes that changed with no writer (``unowned``, with the role
        and pc of the read) or writes no decode accounts for (``unattributed``)."""
        return self.m.smc_unclassified()

    def disarm(self) -> None:
        self.m.smc_disarm()

    def writers(self, lo: int, hi: int) -> np.ndarray:
        """The last writer of each byte of ``lo..hi`` (inclusive), :data:`WRITER_FIELDS` rows:
        the bytes whose value a write changed since arming, the writes so far attributed.
        The current store mapping selects I/O or its underlying RAM independently.
        """
        return np.frombuffer(self.m.smc_writers(lo, hi), WRITER_FIELDS)

    def writer(self, addr: int) -> Optional[Writer]:
        """Last writer in the current store mapping, or None for an unowned byte."""
        row = self.writers(addr, addr)[0]
        kind = int(row["kind"])
        if kind in (0, WRITERS.index("host")):
            return None
        op = int(row["op"]) if WRITERS[kind] in ("cpu", "cpu_port") else None
        return Writer(WRITERS[kind], int(row["pc"]), op, int(row["cycle"]))

    def watch(self, lo: int, hi: int, limit: int = WATCH_LIMIT) -> int:
        """Log every CPU, push and DMA write to ``lo..hi`` (inclusive) from now, a store of the
        value already held included, keeping the latest ``limit``; the watch's index."""
        return self.m.smc_watch(lo, hi, limit)

    def bus_watch(self, lo: int, hi: int, limit: int = WATCH_LIMIT) -> int:
        """Like watch, with one record per transfer timed at the bus write."""
        return self.m.smc_bus_watch(lo, hi, limit)

    def writes(self, watch: int) -> Writes:
        """Watch ``watch``'s writes since the last take, emptied."""
        log, dropped = self.m.smc_watch_take(watch)
        return Writes(np.frombuffer(log, WRITE_FIELDS), dropped)


class Operands(NamedTuple):
    """Distinct mapped CPU fetches, operands and pre-instruction samples.

    Fetches are (address, mapping, value). Values and bases share the prefix
    (pc, store, mapping, slot, address), then the bus byte or (base, index).
    Samples are (mapping, byte), with None for an I/O window.
    """

    fetches: frozenset
    values: frozenset
    bases: frozenset
    sampled: frozenset


class Tracer:
    """The armed ``recorder``'s trace: lift facts of the call phase's instructions and one
    record per phase. ``table`` holds 256 little-endian ``u16`` per opcode (``docs/native.md``,
    :func:`trace_table`); calls return to ``sentinel``; the CPU and DMA I/O accesses at
    ``window`` (``(lo, hi)``) are logged as the machine answers them. ``facts`` false keeps only
    the records; ``cycles`` keeps each logged access's cycle (:attr:`Records.cycles`,
    :func:`beam_of`)."""

    NONE, INIT, CALL = range(3)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, recorder, table, sentinel, window, facts=True, cycles=False):
        self.m = _native(recorder, TRACE, "the trace", "smc_trace")
        self.cycles = cycles
        self.m.smc_trace(bytes(table), sentinel, window[0], window[1], facts, cycles)

    def track_operands(self, sample: Optional[Tuple[int, int]] = None) -> None:
        """Start fresh operand sets. Optionally sample (pc, address) before execution."""
        self.m.smc_operands(sample)

    def operands(self) -> Operands:
        """The distinct operands of the calls since :meth:`track_operands`."""
        return Operands(*map(frozenset, self.m.smc_operand_facts()))

    def phase(self, phase: int, sp0: int = 0) -> None:
        """Enter ``phase`` (:attr:`NONE`, :attr:`INIT`, :attr:`CALL`), a call entered at ``sp0``."""
        self.m.smc_trace_phase(phase, sp0)

    def snap(self) -> tuple:
        """Close the phase: ``(log, idx, vals)``, its ``(addr, value, write)`` I/O accesses in
        order and the RAM bytes changed since the previous snap (``idx`` little-endian
        ``u16``); with ``cycles``, ``(log, idx, vals, cycles)``, the accesses' cycles as
        little-endian ``u64``."""
        log, idx, vals, cycles = self.m.smc_trace_snap()
        return (log, idx, vals, cycles) if self.cycles else (log, idx, vals)

    def facts(self) -> Facts:
        return _facts(self.m.smc_trace_facts())


def _facts(f) -> Facts:
    """The native trace's facts tuple as :class:`Facts`."""
    starts, edges, writes, page1, heights, banks, fetches, accesses, entries = f
    return Facts(
        starts,
        edges,
        [(a, list(v)) for a, v in writes],
        page1,
        heights,
        [(p, list(v)) for p, v in banks],
        [(p, list(v)) for p, v in fetches],
        [((p, st), list(v)) for p, st, v in accesses],
        [(p, list(v)) for p, v in entries],
    )


class DriveTracer:
    """The trace of the CPU of the drive attached to ``machine`` as ``unit``: the
    :class:`Facts` of every instruction it starts from now while its phase is
    :attr:`Tracer.CALL` (as armed, entered at ``sp0``, default its stack pointer now), in the
    drive's address space, with no Python call per instruction. ``table`` is as
    :class:`Tracer`'s (default :func:`trace_table`); the ``sentinel`` is not traced. It needs
    no :class:`Recorder` and leaves ``machine.clone()`` allowed; the clone's drives start
    untraced. ``docs/drives.md`` has the drive's banks, stores and interrupt kinds."""

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, machine, unit: int, table=None, sentinel=0xFFF0, sp0=None):
        if not DRIVES:
            raise ImportError(
                "the drive trace needs vagrant_moses._core with drive_smc_trace"
            )
        self.m, self.unit = machine, unit
        table = trace_table() if table is None else bytes(table)
        machine.drive_smc_trace(unit, table, sentinel, sp0)

    def phase(self, phase: int, sp0: int = 0) -> None:
        """Enter ``phase`` (:attr:`Tracer.NONE` pauses, :attr:`Tracer.CALL` traces), entered
        at ``sp0``."""
        self.m.drive_smc_phase(self.unit, phase, sp0)

    @property
    def armed(self) -> bool:
        return self.m.drive_smc_armed(self.unit)

    def facts(self) -> Facts:
        """The facts so far, the last instruction's stores valued from memory now."""
        return _facts(self.m.drive_smc_facts(self.unit))

    def disarm(self) -> None:
        """Stop tracing and drop the facts gathered."""
        self.m.drive_smc_disarm(self.unit)


class Scan:
    """The armed ``recorder``'s scan of an interrupt-driven phase's main context. ``table``
    holds 256 little-endian ``u16`` per opcode: the address form (as :class:`Tracer`'s), bit 4
    a read and bit 5 a CPU store of it; the ``sentinel`` is not counted."""

    def __init__(self, recorder, table, sentinel):
        self.m = _native(recorder, TRACE, "the scan", "smc_scan")
        self.m.smc_scan(bytes(table), sentinel)

    def start(self, frame_cycles: int) -> None:
        """Start at the next decode, frames of ``frame_cycles`` cycles from it."""
        self.m.smc_scan_start(frame_cycles)

    def result(self) -> Tuple[Optional[Tuple[int, int, int]], int, Optional[int]]:
        """``(vector, insns, busy)``: ``(port bits, RAM $0314 word, RAM $FFFE word)`` at the
        first decode (None before it), the main context's instructions until the first that
        stores outside page 1 or touches I/O, and that one's frame (None: none did)."""
        return self.m.smc_scan_result()


class Budget(NamedTuple):
    """The cycles and instructions a unit (a call or a frame) and a song (all its units) may
    run, 0 for no limit. A run that hits one stops, and :attr:`Calls.outcome` or
    :attr:`Frames.outcome` says which (:data:`STOPS`); the open unit then closes as halted
    (``cycles``)."""

    unit_cycles: int = 0
    unit_insns: int = 0
    song_cycles: int = 0
    song_insns: int = 0


class Records(NamedTuple):
    """A :class:`Calls` run's records, one per closed phase, as little-endian bytes: ``meta``
    7 per record (``phase, halt, a, x, y, sp, p``; halt 0 return, 1 cycles, 2 jam), ``log`` 4
    per logged I/O access (``addr`` u16, ``value``, ``write``) ending at the u64 ``log_end``,
    and the RAM changed since the previous record (the first: since ``origin``) as u16
    ``idx`` and ``vals`` ending at the u64 ``delta_end``. ``events`` holds the interrupts
    taken inside the records, :data:`EVENT_FIELDS` per event, ``record`` the index of the
    record in these. ``cycles`` holds each logged access's cycle as a u64 when the
    :class:`Tracer` keeps them (else empty)."""

    origin: bytes
    meta: bytes
    log: bytes
    log_end: bytes
    idx: bytes
    vals: bytes
    delta_end: bytes
    events: bytes = b""
    cycles: bytes = b""


class Chunk(NamedTuple):
    """The frames :meth:`Frames.take` returns: their ``records``, the ``entries`` (one
    :data:`ENTRY_FIELDS` row per record) and the ``events`` (:data:`EVENT_FIELDS`)."""

    records: Records
    entries: bytes
    events: bytes


class Calls:
    """A queue of calls the armed ``recorder``'s machine runs from ``sentinel`` with no Python
    call per call: each pushes a return to ``sentinel - 1``, and the sentinel's trap closes the
    call's :class:`Tracer` record (when one is armed) and starts the next. ``queue`` holds
    ``(phase, pc, a)`` (phase :attr:`Tracer.INIT` or :attr:`Tracer.CALL`), or those packed as 4
    bytes per call (``phase, pc lo, pc hi, a``); ``ports`` maps
    ``"init"``/``"call"`` to the ``$01`` value stored before such a call when it differs;
    ``call_cycles`` (0: none) is each call's cycle limit (``budget.unit_cycles`` when that is
    set); ``times`` (default: once each) how many calls back to back each queued call makes.
    ``budget`` (:class:`Budget`) limits each call and the whole queue.

    An interrupt taken inside a call joins the call's record: its handler returns through the
    sentinel and the interrupt is an event of the record (:attr:`Records.events`)."""

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        recorder,
        queue,
        sentinel,
        ports=None,
        call_cycles=0,
        times=None,
        budget=None,
    ):
        self.m = _native(recorder, CALLS, "the call queue", "smc_calls")
        if not isinstance(queue, (bytes, bytearray, memoryview)):
            queue = bytes(
                b for ph, pc, a in queue for b in (ph, pc & 0xFF, pc >> 8, a & 0xFF)
            )
        ports = ports or {}
        self.m.smc_calls(
            queue,
            sentinel,
            ports.get("init"),
            ports.get("call"),
            call_cycles,
            None if times is None else list(times),
            None if budget is None else tuple(budget),
        )

    @property
    def left(self) -> int:
        """The queued calls not yet started."""
        return self.m.smc_calls_left

    @property
    def outcome(self) -> int:
        """Why the run stopped: an index of :data:`STOPS` (0: no limit was hit)."""
        return self.m.smc_outcome

    def close(self) -> None:
        """Close the open record once the run is over (halt ``jam`` or ``cycles``)."""
        self.m.smc_calls_close()

    def records(self) -> Records:
        *rec, cycles = self.m.smc_calls_records()
        return Records(*rec, self.m.smc_calls_events(), cycles)

    def take(self) -> Records:
        """:meth:`records`, emptied: the next record's changes are against the ``origin`` of
        the next take, the RAM the last record taken left."""
        *rec, cycles, events = self.m.smc_calls_take_all()
        return Records(*rec, events, cycles)

    def entries(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]]]:
        """``(entry_sp, entry_port)``: each call's ``(pc, sp)`` after its return frame and
        ``(pc, port dir, port data)``, ascending; interrupt handlers entered inside a call
        count as calls."""
        return self.m.smc_calls_entries()


class Frames:
    """The interrupt frames of the armed ``recorder``'s machine (which needs a :class:`Tracer`
    over ``sentinel``): each NMI or IRQ from its entry to its RTI is a record, recorded with no
    Python call. A handler's pushed return is pointed at ``sentinel``, whose trap resumes the
    interrupted code. An interrupt taken inside a frame is an event of its record, with the
    instruction count of the interrupted context at the boundary it was taken at; BRK is no
    frame. ``budget`` (:class:`Budget`) limits each frame and the run.

    Run the machine in windows, :meth:`take` the closed frames after each, and :meth:`close`
    at the end."""

    def __init__(self, recorder, sentinel, budget=None):
        self.m = _native(recorder, FRAMES, "the frames", "smc_frames")
        self.m.smc_frames(sentinel, None if budget is None else tuple(budget))

    def take(self) -> Chunk:
        """The frames closed since the last take, emptied: the next frame's changes are against
        the RAM the last one left."""
        *rec, cycles, entries, events = self.m.smc_frames_take()
        return Chunk(Records(*rec, events, cycles), entries, events)

    def _get(self):
        return self.m.smc_frames_state()

    @property
    def image(self) -> Optional[bytes]:
        """The RAM at the first entry (None before it)."""
        return self._get()[0]

    @property
    def dirty(self) -> bool:
        """RAM outside page 1 changed between two frames: the interrupted code does real work."""
        return self._get()[1]

    @property
    def foreign(self) -> int:
        """The kinds taken outside any frame, bit ``k`` for kind ``k`` (4: BRK)."""
        return self._get()[2]

    @property
    def open(self) -> bool:
        """Whether a frame is open: a run that ends now cuts it."""
        return self._get()[3]

    @property
    def closed(self) -> int:
        """The frames closed so far."""
        return self._get()[4]

    @property
    def outcome(self) -> int:
        """Why the run stopped: an index of :data:`STOPS` (0: no limit was hit)."""
        return self.m.smc_outcome

    def entries(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]]]:
        """``(entry_sp, entry_port)``: each handler entry's ``(pc, sp)`` after the interrupt
        frame it pushed and ``(pc, port dir, port data)``, ascending."""
        return self.m.smc_frames_entries()

    def close(self) -> None:
        """Stop recording once the run is over; :meth:`take` still returns the closed frames.
        A frame still open is closed as halted (``jam``, else ``cycles``) when the CPU jammed
        or a limit stopped the run, else dropped, as a run's end cuts it."""
        self.m.smc_frames_close()
