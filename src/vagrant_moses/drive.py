"""Native 1541, 1571 and 1581 drives on their own serial bus, for running drive code alone.

:class:`Drive` is a drive core (``moses_core::drive``) and the host end of its IEC lines on
jennings' timed wires; :class:`Drives` puts several on one bus. :class:`Disk` holds GCR media
as plain numpy cell arrays by ``(side, halftrack)`` and :class:`MfmDisk` a 1581's MFM tracks
by ``(cylinder, head)``.
``docs/drives.md`` has the model, the trace records and the limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import hostprog, roms
from .iec import LINES

try:
    from . import _core
except ImportError:  # pragma: no cover - the extension is built in every test run
    _core = None

#: One instruction as it starts: cycle, PC and the registers.
INST_DTYPE = np.dtype(
    [("cycle", "<u8"), ("pc", "<u2")] + [(r, "u1") for r in ("a", "x", "y", "sp", "p")]
)
#: One device access: cycle, address, value, whether a write, whether a dummy access.
ACCESS_DTYPE = np.dtype(
    [
        ("cycle", "<u8"),
        ("addr", "<u2"),
        ("value", "u1"),
        ("write", "u1"),
        ("dummy", "u1"),
    ]
)
#: One change of the bus: cycle and the lines low, one bit per :data:`iec.LINES` number.
LINE_DTYPE = np.dtype([("cycle", "<u8"), ("low", "u1")])
#: One read chain event: ``kind`` (:data:`MECH_BYTE` with ``t0 == t1`` and the byte, or
#: :data:`MECH_SYNC` with its start, end and run of ones), times in media microseconds.
MECH_DTYPE = np.dtype([("kind", "u1"), ("t0", "<f8"), ("t1", "<f8"), ("value", "<u4")])
MECH_BYTE, MECH_SYNC = 0, 1

#: Where :meth:`Drive.call` returns to; reaching it halts the CPU.
RETURN_TRAP = 0xFFF0
MODELS = ("1541", "1571", "1581")
#: The 1541's and 1571's mechanism port and its spindle motor output.
_VIA2_PB, _PB_MOTOR = 0x1C00, 0x04
#: The lines :meth:`Drive.run_until` watches by default.
WATCHED = ("atn", "clk", "data", "srq")
#: :data:`WATCHED` as an int mask, one bit per :data:`LINES` number.
WATCHED_MASK = sum(1 << LINES[name] for name in WATCHED)
#: The 1571 track 0 sensor's edges (``Drive(sensor_edge=)``): default, stuck on, stuck off.
SENSOR_EDGE, SENSOR_STUCK_ON, SENSOR_STUCK_OFF = (
    _core.SENSOR if _core is not None else (5, 84, -1)
)
SENSOR_EDGES = range(SENSOR_EDGE - 3, SENSOR_EDGE + 1)  # as DOS's track 0 rule allows
#: The spindle speeds a disk may turn at (rpm), the shortest wander period (s), the index
#: pulse's default share of a turn, and the longest 6526/8520 start delay (cycles).
(RPM_MIN, RPM_MAX), WANDER_PERIOD_MIN, INDEX_FRACTION, CIA_DELAY_MAX = (
    (_core.RPM, _core.WANDER_PERIOD_MIN, _core.INDEX_FRACTION, _core.CIA_DELAY_MAX)
    if _core is not None
    else ((30.0, 3000.0), 1e-6, 0.02, 0xFFFF)
)
#: The RAM faults :meth:`Drive.add_fault` takes, with their arguments.
FAULTS = {
    "stuck": ("addr", "mask", "value"),
    "coupling": ("aggressor", "bit", "victim"),
    "alias": ("lo", "hi", "backing"),
}


def check_media(rpm, index_fraction, wander=(0.0, 1.0)) -> None:
    """Raise ValueError unless a spindle can turn at ``rpm`` with ``wander`` (amplitude
    rpm, period s) and ``index_fraction`` is a share of a turn in [0, 1)."""
    rpm, frac = float(rpm), float(index_fraction)
    amp, period = (float(v) for v in wander)
    if not RPM_MIN <= rpm <= RPM_MAX:
        raise ValueError(f"{rpm} rpm is not {RPM_MIN} to {RPM_MAX}")
    if not (math.isfinite(amp) and abs(amp) < rpm):
        raise ValueError(f"a wander of {amp} rpm at {rpm} rpm")
    if not (math.isfinite(period) and period >= WANDER_PERIOD_MIN):
        raise ValueError(f"a wander period of {period} s")
    if not 0.0 <= frac < 1.0:
        raise ValueError(f"an index fraction of {frac}")


def log_bytes(log):
    """``(bytes, times)`` of the byte-ready events in a ``mech`` trace."""
    events = log[log["kind"] == MECH_BYTE]
    return bytes(events["value"].astype(np.uint8)), events["t0"].copy()


def true_syncs(log, data):
    """``(positions, runs)`` of the logged syncs inside a capture of ``data``.

    The capture must be one contiguous run of the latched bytes.
    """
    stream, times = log_bytes(log)
    first = stream.find(bytes(data))
    if first < 0:
        raise ValueError("capture is not a contiguous run of latched bytes")
    syncs = log[log["kind"] == MECH_SYNC]
    pos = np.searchsorted(times, syncs["t1"]) - first
    runs = syncs["value"].astype(np.int64)
    keep = (pos > 0) & (pos < len(data))
    return pos[keep], runs[keep]


def _cells(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, np.uint8) != 0, np.uint8)


def _keyed(tracks, kind, make) -> dict:
    """``tracks`` with integer keys, each value a ``kind`` (``make`` builds one from data)."""
    return {
        (int(a), int(b)): t if isinstance(t, kind) else make(t)
        for (a, b), t in tracks.items()
    }


@dataclass
class Track:
    """A halftrack's cells, one 0/1 each with the index at cell 0, and its weak cells."""

    cells: np.ndarray
    weak: Optional[np.ndarray] = None

    def __post_init__(self):
        self.cells = _cells(self.cells)
        if self.weak is not None:
            self.weak = _cells(self.weak)
            if len(self.weak) != len(self.cells):
                raise ValueError("weak cells must match the cells in length")


def _arrays(*raw: bytes) -> list:
    """Writable uint8 copies of ``raw`` (None for empty)."""
    return [np.frombuffer(r, np.uint8).copy() if r else None for r in raw]


@dataclass
class Disk:
    """Tracks by ``(side, halftrack)`` (track ``n`` is halftrack ``2n``), the spindle speed,
    the seed of unwritten halftracks' noise and of weak cells, the write protect tab, the
    speed's wander and the 1571 index pulse's share of a turn (0: it never shows).
    """

    tracks: Dict[Tuple[int, int], Track] = field(default_factory=dict)
    rpm: float = 300.0
    seed: int = 0
    write_protect: bool = False
    #: Sinusoidal speed variation: amplitude (rpm) and period (seconds).
    wander: Tuple[float, float] = (0.0, 1.0)
    index_fraction: float = INDEX_FRACTION

    def __post_init__(self):
        check_media(self.rpm, self.index_fraction, self.wander)
        self.tracks = _keyed(self.tracks, Track, Track)

    @classmethod
    def from_image(cls, data_or_path, kind=None, **kw) -> "Disk":
        """The disk of a D64/D71/G64/G71/NIB/NB2/NBZ/P64/SCP image or KryoFlux stream set
        (bytes or a path); ``kind`` None sniffs it. ``kw``: ``rpm``, ``seed``,
        ``write_protect``."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return _loaded_as(disks.load(data_or_path, kind, **kw), cls)

    def to_image(self, kind: str = "g64") -> bytes:
        """The disk as image bytes: ``d64``, ``d71``, ``g64``, ``nib``, ``nbz``, ``p64``."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return disks.from_disk(self, kind)


#: :class:`MfmTrack` flag bits: an address mark byte (``$A1``/``$C2`` with a missing clock)
#: and a byte that reads at random.
MARK, WEAK = 1, 2


@dataclass
class MfmTrack:
    """An MFM track's bytes from the index, and a :data:`MARK`/:data:`WEAK` flag per byte."""

    data: np.ndarray
    flags: Optional[np.ndarray] = None

    def __post_init__(self):
        self.data = np.ascontiguousarray(np.asarray(self.data, np.uint8))
        if self.flags is None:
            self.flags = np.zeros(len(self.data), np.uint8)
        self.flags = np.ascontiguousarray(np.asarray(self.flags, np.uint8))
        if len(self.flags) != len(self.data):
            raise ValueError("flags must match the data in length")


@dataclass
class MfmDisk:
    """A double-density disk: tracks by ``(cylinder, head)``, the spindle speed, the index
    pulse's share of a turn, the seed of weak bytes, and the write protect tab."""

    tracks: Dict[Tuple[int, int], MfmTrack] = field(default_factory=dict)
    rpm: float = 300.0
    index_fraction: float = INDEX_FRACTION
    seed: int = 0
    write_protect: bool = False

    def __post_init__(self):
        check_media(self.rpm, self.index_fraction)
        self.tracks = _keyed(self.tracks, MfmTrack, lambda t: MfmTrack(*t))

    @classmethod
    def from_image(cls, data_or_path, kind=None, **kw) -> "MfmDisk":
        """The disk of a D81 or IMD image (bytes or a path), D81 error bytes as bad
        sectors."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return _loaded_as(disks.load(data_or_path, kind, **kw), cls)

    def to_image(self, kind: str = "d81") -> bytes:
        """The disk as a D81, with error bytes when a sector reads badly."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return disks.from_disk(self, kind)


def _loaded_as(disk, cls):
    if not isinstance(disk, cls):
        raise ValueError(
            f"the image holds a {type(disk).__name__}, not a {cls.__name__}"
        )
    return disk


def _disk_args(disk: Disk) -> list:
    return [
        (s, h, t.cells.tobytes(), b"" if t.weak is None else t.weak.tobytes())
        for (s, h), t in sorted(disk.tracks.items())
    ]


def _mfm_args(disk: MfmDisk) -> tuple:
    tracks = [
        (c, h, t.data.tobytes(), t.flags.tobytes())
        for (c, h), t in sorted(disk.tracks.items())
    ]
    return (
        tracks,
        float(disk.rpm),
        float(disk.index_fraction),
        int(disk.seed),
        bool(disk.write_protect),
    )


def _media(disk, wd: Optional[Dict[str, int]]) -> Optional[dict]:
    """The native side's media dict for ``disk`` and the WD1772 settings ``wd``."""
    media: dict = {} if wd is None else {"wd": {k: int(v) for k, v in wd.items()}}
    if isinstance(disk, MfmDisk):
        media["mfm"] = _mfm_args(disk)
    elif disk is not None:
        media.update(
            tracks=_disk_args(disk),
            rpm=float(disk.rpm),
            seed=int(disk.seed),
            write_protect=bool(disk.write_protect),
            wander=tuple(map(float, disk.wander)),
            index_fraction=float(disk.index_fraction),
        )
    return media or None


def _drive_args(model: str, unit: int, disk, rom, wd=None) -> tuple:
    """``(model, rom, unit, media)`` as the native side takes them."""
    if model not in MODELS:
        raise ValueError(f"unknown drive model {model!r}")
    if isinstance(disk, dict):
        disk = Disk(disk)
    if isinstance(disk, MfmDisk) != (model == "1581") and disk is not None:
        raise ValueError(f"a {model} takes {'an' if model == '1581' else 'no'} MfmDisk")
    rom = roms.drive_rom(model) if rom is None else bytes(rom)
    return model, rom, unit, _media(disk, wd)


def line_mask(lines) -> int:
    """A mask of ``lines``: an int as it is, else line names (one bit per line number)."""
    if isinstance(lines, (int, np.integer)):
        return int(lines)
    if isinstance(lines, str):
        lines = (lines,)
    return sum(1 << LINES[name] for name in set(lines))


def _until_args(lines_change, limit, until_us) -> tuple:
    """A native ``run_until``'s mask, limit and time (None: no time)."""
    until = None if until_us is None else float(until_us)
    return line_mask(lines_change), int(limit), until


def _named(low: int) -> Dict[str, bool]:
    """``{line: held low}`` of a mask with one bit per line number."""
    return {name: bool(low >> n & 1) for name, n in LINES.items()}


class WdView:
    """The 1581's WD1772 and mechanism as nybulah's ``simwd.Wd`` shows them, or the 1571's
    WD1770 by the same names (``command``, None before one, ``violations``, ``track``,
    ``sector``, ``data``, ``busy``, ``status``); ``docs/drives.md`` lists them.
    """

    SETTABLE = ("write_protect", "drq_slack", "drq_wait", "cylinder")

    def __init__(self, core):
        object.__setattr__(self, "_core", core)

    def __getattr__(self, name):
        stats = self._core.wd_stats()
        if name not in stats:
            raise AttributeError(name)
        value = stats[name]
        return (
            bool(value)
            if name in ("busy", "motor", "write_protect", "changed")
            else value
        )

    def __setattr__(self, name, value):
        if name not in self.SETTABLE:
            raise AttributeError(f"{name} is read-only")
        self._core.set_wd(name, int(value))


class Drive:  # pylint: disable=too-many-public-methods
    """A 1541, 1571 or 1581 running its DOS ROM (or ``rom``) as ``unit``, ``disk`` in (an
    :class:`MfmDisk` for the 1581).

    ``expansion`` adds RAM at ``[lo, hi)`` (``(lo, hi, size)``: ``size`` bytes, repeated);
    ``wd`` takes ``simwd.Wd`` keywords; the rest are settings ``docs/drives.md`` describes.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        model: str = "1541",
        unit: int = 8,
        disk: Disk | MfmDisk | dict | None = None,
        rom: Optional[bytes] = None,
        expansion: Iterable[Tuple[int, int]] = (),
        trace: bool = False,
        wd: Optional[Dict[str, int]] = None,
        rise_us: float = 0.0,
        jitter_us: float = 0.0,
        seed: int = 0,
        sensor_edge: int = SENSOR_EDGE,
        cia_delay: int = 0,
    ):
        if _core is None:  # pragma: no cover
            raise ImportError("vagrant_moses._core is not built")
        self.model = model
        spans = [tuple(int(v) for v in span) for span in expansion]
        self._core = _core.Drive(
            *_drive_args(model, unit, disk, rom, wd),
            [span[:2] for span in spans],
            trace,
            float(rise_us),
            float(jitter_us),
            int(seed),
        )
        for lo, hi, *size in spans:
            if size and size[0] < (hi or 0x10000) - lo:
                self._core.add_fault("mirror", lo, hi or 0x10000, size[0])
        self.sensor_edge = sensor_edge
        self.cia_delay = cia_delay

    def set_lines(self, at_us: Optional[float] = None, **lines: bool) -> None:
        """Assert (True: pull low) or release the named host lines now, or at ``at_us``
        microseconds from cycle 0 (nanosecond resolution)."""
        at = None if at_us is None else float(at_us)
        for name, low in lines.items():
            self._core.set_line(LINES[name], bool(low), at)

    def schedule_lines(
        self, changes: Iterable[Tuple[float, object]], after_us: Optional[float] = None
    ) -> None:
        """Replace the host's changes after ``after_us`` (None: now) with ``changes``,
        ``(time_us, lines held low)``, lines a mask or names."""
        self._core.schedule_lines(
            [(float(t), line_mask(low)) for t, low in changes],
            None if after_us is None else float(after_us),
        )

    @property
    def now_us(self) -> float:
        """The time the drive's next instruction starts, microseconds from its cycle 0."""
        return self._core.now_us

    def lines_at(self, at_us: float) -> Dict[str, bool]:
        """The bus levels at ``at_us``, rise included, as the wires know them now, with
        the serial port changes before ``at_us`` that the run has not reached yet."""
        return {name: not v for name, v in _named(self.lines_low_at(at_us)).items()}

    def lines_low_at(self, at_us: float) -> int:
        """:meth:`lines_at` as the int mask of the lines low, one bit per :data:`LINES`."""
        return self._core.bus_low_at(float(at_us))

    @property
    def rise_us(self) -> float:
        """Microseconds released CLK, DATA and SRQ read low on this drive's bus."""
        return self._core.rise_us

    @rise_us.setter
    def rise_us(self, value: float) -> None:
        self._core.rise_us = float(value)

    @property
    def jitter_us(self) -> float:
        """The port B bus read jitter, uniform over plus or minus this many microseconds."""
        return self._core.jitter[0]

    def set_jitter(self, jitter_us: float, seed: int = 0) -> None:
        """Jitter port B's bus reads over plus or minus ``jitter_us``, from ``seed``."""
        self._core.set_jitter(float(jitter_us), int(seed))

    @property
    def lines(self) -> Dict[str, bool]:
        """The bus levels: True while a line is high."""
        return {name: not low for name, low in _named(self._core.bus_low).items()}

    @property
    def host_lines(self) -> Dict[str, bool]:
        """The lines the host asserts (holds low)."""
        return _named(self._core.host_low)

    @property
    def drive_lines(self) -> Dict[str, bool]:
        """The lines the drive asserts."""
        return _named(self._core.drive_low)

    def run(self, cycles: int) -> int:
        """Run ``cycles`` drive cycles (to the next instruction boundary); the cycle count."""
        self._core.run(int(cycles))
        return self.cycles

    def run_until_halted(self, budget: int, step: int = 1000) -> bool:
        """Run in ``step``-cycle slices until a :meth:`call` returns or ``budget`` passes."""
        end = self.cycles + budget
        while not self.halted and self.cycles < end:
            self._core.run(min(step, end - self.cycles))
        return self.halted

    def run_until_low(
        self, mask: int = WATCHED_MASK, limit: int = 1 << 62, until_us=None
    ) -> Tuple[str, int, int]:
        """:meth:`run_until` with an int ``mask`` of lines, returning the lines then low
        as one too (bit ``LINES[name]``): ``(reason, cycle, low)``."""
        return self._core.run_until_low(mask, limit, until_us)

    def wait_low(
        self, mask: int, low: int, limit: int = 1 << 62, until_us=None
    ) -> Tuple[str, int, int, float]:
        """Run every drive on the bus until the lines in the int ``mask`` read ``low`` held
        low as this drive sees them, rise included (``"reached"``), a :meth:`call`
        returns, ``limit`` cycles pass or as :meth:`run_until` before ``until_us``:
        ``(reason, cycle, lines low, at_us)``, the lines as read at ``at_us``. A level a
        host change or a rise brings is read at its time, the drive stopped before it as
        ``until_us`` stops it, so ``at_us`` may be past :attr:`now_us`."""
        return self._core.wait_low(mask, low, limit, until_us)

    def run_host(self, ops, n: int, data=None, **kw) -> "hostprog.HostResult":
        """Run the host program ``ops`` (:mod:`vagrant_moses.hostprog`) for ``n`` bytes,
        every drive on the bus running, this one leading; keyword options as
        :func:`vagrant_moses.hostprog.run`."""
        return hostprog.run(self._core, ops, n, data, **kw)

    @property
    def settled_us(self) -> float:
        """The time from which no change already made or scheduled, rise included, can
        change a line: no earlier than :attr:`now_us`."""
        return self._core.settled_us

    @property
    def lines_low(self) -> int:
        """The lines low on the bus now, one bit per :data:`LINES` number."""
        return self._core.bus_low

    def set_host_low(self, low: int, at_us: Optional[float] = None) -> None:
        """Hold exactly the lines in the int mask ``low`` low from now or ``at_us``,
        releasing the rest."""
        self._core.set_host_low(low, at_us)

    def run_until(
        self, lines_change=WATCHED, limit: int = 1 << 62, until_us=None
    ) -> Tuple[str, int, Dict[str, bool]]:
        """Run until the drive changes a line it drives in ``lines_change`` (a mask or names),
        a :meth:`call` returns, ``limit`` drive cycles pass, or (``"until"``) just before an
        instruction reaching the wires at or after ``until_us``: ``(reason, cycle, lines)``.
        """
        why, cycle = self._core.run_until(*_until_args(lines_change, limit, until_us))
        return why, cycle, self.lines

    @property
    def hz(self) -> int:
        """The CPU's clock in Hz (a 1571 switches through VIA1 PA5)."""
        return self._core.hz

    @property
    def wd(self) -> WdView:
        """The 1581's WD1772 and mechanism counters, or the 1571's WD1770's."""
        return WdView(self._core)

    @property
    def cia_delay(self) -> int:
        """Cycles the 1571/1581 serial port waits before the underflow a byte starts on."""
        return self._core.cia_delay

    @cia_delay.setter
    def cia_delay(self, value: int) -> None:
        if not 0 <= int(value) <= CIA_DELAY_MAX:
            raise ValueError(f"a CIA delay of {value} cycles")
        self._core.cia_delay = int(value)

    def add_fault(self, kind: str, *args: int) -> None:
        """Put a RAM fault on the drive: ``"stuck"`` (addr, mask, value), ``"coupling"``
        (aggressor, bit, victim) or ``"alias"`` (lo, hi, backing); see :data:`FAULTS`.
        """
        if kind not in FAULTS or len(args) != 3:
            raise ValueError(f"no fault {kind!r} of {len(args)} arguments")
        self._core.add_fault(kind, *(int(v) for v in args))

    def clear_faults(self) -> None:
        """Take off every fault added; mirrors from ``expansion`` stay."""
        self._core.clear_faults()

    @property
    def faults(self) -> List[Tuple[str, int, int, int]]:
        """The faults added, as :meth:`add_fault` takes them, addresses as RAM cells."""
        return self._core.faults

    def insert(self, disk: Disk | MfmDisk | dict | None, changed: bool = True) -> None:
        """Swap the disk: an :class:`MfmDisk` or None (eject) in the 1581, ``changed``
        latching /DISK CHNG; a :class:`Disk` in the 1541/1571, which have no such latch.
        """
        if self.model == "1581":
            if disk is not None and not isinstance(disk, MfmDisk):
                raise ValueError("a 1581 takes an MfmDisk")
            self._core.insert(None if disk is None else _mfm_args(disk), bool(changed))
            return
        disk = Disk(disk) if isinstance(disk, dict) else disk
        if not isinstance(disk, Disk):
            raise ValueError(f"a {self.model} takes a Disk")
        self._core.insert_gcr(_media(disk, None))

    def set_track(self, key: Tuple[int, int], track) -> None:
        """Replace ``(side, halftrack)``'s cells with a :class:`Track` (a 1581's ``(cylinder,
        head)`` with an :class:`MfmTrack`) in place, the head and mechanism kept."""
        a, b = (int(k) for k in key)
        if self.model == "1581":
            t = track if isinstance(track, MfmTrack) else MfmTrack(*track)
            self._core.set_track((a, b, t.data.tobytes(), t.flags.tobytes()))
            return
        t = track if isinstance(track, Track) else Track(track)
        weak = b"" if t.weak is None else t.weak.tobytes()
        self._core.set_track((a, b, t.cells.tobytes(), weak))

    @property
    def sensor_edge(self) -> int:
        """The 1571 track 0 sensor's edge: PA0 reads low at halftracks up to it."""
        return self._core.sensor_edge

    @sensor_edge.setter
    def sensor_edge(self, value: int) -> None:
        self._core.sensor_edge = int(value)

    @property
    def bumps(self) -> int:
        """Steps against the outer stop (1541/1571)."""
        return self._core.mech_stats()["bumps"]

    @property
    def inner_stops(self) -> int:
        """Steps against the inner stop (1541/1571)."""
        return self._core.mech_stats()["inner_stops"]

    @property
    def underruns(self) -> int:
        """Write mode byte boundaries with no VIA2 port A write since the last (armed by
        such a write while writing)."""
        return self._core.mech_stats()["underruns"]

    @property
    def writing(self) -> bool:
        """Whether the 1541/1571 head is in write mode."""
        return self._core.mech_stats()["writing"]

    @property
    def cycles(self) -> int:
        """The drive's cycle count."""
        return self._core.cycles

    def peek(self, addr: int) -> int:
        """The byte at ``addr`` as the CPU reads it, changing nothing."""
        return self._core.peek(addr & 0xFFFF)

    def poke(self, addr: int, value: int) -> None:
        """Write ``value`` to ``addr`` now, with a register's side effects."""
        self._core.poke(addr & 0xFFFF, value & 0xFF)

    def cpu_read(self, addr: int) -> int:
        """Read ``addr`` now as the CPU would, with a register's side effects."""
        return self._core.cpu_read(addr & 0xFFFF)

    def read(self, addr: int, n: int) -> bytes:
        """``n`` bytes from ``addr`` (:meth:`peek`)."""
        return self._core.read(addr & 0xFFFF, n)

    def write(self, addr: int, data: bytes) -> None:
        """``data`` from ``addr`` (:meth:`poke`)."""
        self._core.write(addr & 0xFFFF, bytes(data))

    def call(self, addr: int) -> None:
        """Run from ``addr`` with :data:`RETURN_TRAP` pushed; its ``RTS`` halts the CPU."""
        self._core.call(addr & 0xFFFF)

    @property
    def halted(self) -> bool:
        """Whether a :meth:`call` has returned."""
        return self._core.halted

    @halted.setter
    def halted(self, value: bool) -> None:
        """Halt or resume the CPU; only a :meth:`call` returning stops :meth:`run_until`."""
        self._core.halted = bool(value)

    @property
    def halftrack(self) -> int:
        """The head's halftrack (track ``n`` is halftrack ``2n``)."""
        return self._core.halftrack

    @halftrack.setter
    def halftrack(self, value: int) -> None:
        self._core.halftrack = int(value)

    def reset(self) -> None:
        """RESET: the CPU from the reset vector and the chips reset; time goes on."""
        self._core.reset()

    def save(self) -> bytes:
        """The whole bus's state: rise and jitter, each drive's CPU, RAM, chips and media,
        the host's lines and the wires."""
        return self._core.save()

    def load(self, state: bytes) -> None:
        """Restore a :meth:`save` of a drive built the same way."""
        self._core.load(bytes(state))

    def set_trace(self, on: bool) -> None:
        """Start (True) or stop recording the trace."""
        self._core.set_trace(bool(on))

    def take_trace(self) -> Dict[str, np.ndarray]:
        """The trace since last taken: ``inst``, ``access`` and ``lines`` record arrays."""
        inst, access, lines, mech = self._core.take_trace()
        return {
            "inst": np.frombuffer(inst, INST_DTYPE),
            "access": np.frombuffer(access, ACCESS_DTYPE),
            "lines": np.frombuffer(lines, LINE_DTYPE),
            "mech": np.frombuffer(mech, MECH_DTYPE),
        }

    def disk(self) -> Disk | MfmDisk | None:
        """The disk as it now is: the tracks given and every track written (the 1581's
        :class:`MfmDisk`, or None with none in)."""
        if self.model == "1581":
            return _disk_out(self._core.mfm_disk(), MfmDisk, MfmTrack)
        return _disk_out(self._core.disk())


class Drives:
    """Several :class:`Drive` objects on one standalone bus in lockstep, the first leading.

    Each drive must be alone on its bus; they join from their cycle 0, keep their read
    jitter and share ``rise_us`` (the first drive's by default) and the host's lines.
    """

    def __init__(self, drives: Sequence[Drive], rise_us: Optional[float] = None):
        self.drives: List[Drive] = list(drives)
        rise = self.drives[0].rise_us if rise_us is None else float(rise_us)
        _core.Drive.join([d._core for d in self.drives], rise)

    def __getitem__(self, i: int) -> Drive:
        return self.drives[i]

    def __len__(self) -> int:
        return len(self.drives)

    def run(self, cycles: int) -> int:
        """Run ``cycles`` of the leader's cycles, every drive to the same time."""
        return self.drives[0].run(cycles)

    def run_until(
        self, lines_change=WATCHED, limit: int = 1 << 62, until_us=None
    ) -> Tuple[str, int, Dict[str, bool]]:
        """:meth:`Drive.run_until` stopping on any drive's own change or halt, or before
        any drive reaches the wires at or after ``until_us``; ``limit`` and the cycle are
        the leader's."""
        run = self.drives[0]._core.run_until_any
        return (*run(*_until_args(lines_change, limit, until_us)), self.lines)

    def run_until_low(
        self, mask: int = WATCHED_MASK, limit: int = 1 << 62, until_us=None
    ) -> Tuple[str, int, int]:
        """:meth:`run_until` as :meth:`Drive.run_until_low`: ``(reason, cycle, low)``."""
        return self.drives[0]._core.run_until_any_low(mask, limit, until_us)

    def wait_low(
        self, mask: int, low: int, limit: int = 1 << 62, until_us=None
    ) -> Tuple[str, int, int, float]:
        """:meth:`Drive.wait_low` as the leader sees the bus, ``limit`` and the cycle
        the leader's."""
        return self.drives[0].wait_low(mask, low, limit, until_us)

    def run_host(self, ops, n: int, data=None, **kw) -> "hostprog.HostResult":
        """:meth:`Drive.run_host`, the first drive leading."""
        return self.drives[0].run_host(ops, n, data, **kw)

    @property
    def settled_us(self) -> float:
        """:attr:`Drive.settled_us` of the shared bus."""
        return self.drives[0].settled_us

    def lines_at(self, at_us: float) -> Dict[str, bool]:
        """:meth:`Drive.lines_at` of the shared bus."""
        return self.drives[0].lines_at(at_us)

    def lines_low_at(self, at_us: float) -> int:
        """:meth:`Drive.lines_low_at` of the shared bus."""
        return self.drives[0].lines_low_at(at_us)

    @property
    def lines_low(self) -> int:
        """:attr:`Drive.lines_low` at the leader's time."""
        return self.drives[0].lines_low

    def set_host_low(self, low: int, at_us: Optional[float] = None) -> None:
        """:meth:`Drive.set_host_low` on the shared bus."""
        self.drives[0].set_host_low(low, at_us)

    def set_lines(self, at_us: Optional[float] = None, **lines: bool) -> None:
        """:meth:`Drive.set_lines` on the shared bus."""
        self.drives[0].set_lines(at_us, **lines)

    def schedule_lines(self, changes, after_us: Optional[float] = None) -> None:
        """:meth:`Drive.schedule_lines` on the shared bus."""
        self.drives[0].schedule_lines(changes, after_us)

    @property
    def lines(self) -> Dict[str, bool]:
        """The bus levels at the leader's time: True while a line is high."""
        return self.drives[0].lines

    @property
    def host_lines(self) -> Dict[str, bool]:
        """The lines the host asserts."""
        return self.drives[0].host_lines

    @property
    def now_us(self) -> float:
        """The leader's next instruction start, microseconds from cycle 0."""
        return self.drives[0].now_us

    @property
    def rise_us(self) -> float:
        """Microseconds released CLK, DATA and SRQ read low."""
        return self.drives[0].rise_us

    @rise_us.setter
    def rise_us(self, value: float) -> None:
        self.drives[0].rise_us = value

    def save(self) -> bytes:
        """The whole bus's state (:meth:`Drive.save`)."""
        return self.drives[0].save()

    def load(self, state: bytes) -> None:
        """Restore a :meth:`save` of a bus built the same way."""
        self.drives[0].load(state)


def _disk_out(raw, disk=Disk, track=Track):
    """The ``disk`` the native side's ``raw`` tuple describes (None for None)."""
    if raw is None:
        return None
    tracks, *rest = raw
    return disk({(a, b): track(*_arrays(x, y)) for a, b, x, y in tracks}, *rest)


def attach(
    machine,
    unit: int = 8,
    model: str = "1541",
    disk: Disk | MfmDisk | dict | None = None,
    rom: Optional[bytes] = None,
) -> None:
    """Put a ``model`` drive on native ``machine``'s serial bus as ``unit``, ``disk`` in.

    The drive runs as from the machine's cycle 0, so its first run catches it up.
    """
    # pylint: disable-next=protected-access
    machine._attach_drive(*_drive_args(model, unit, disk, rom))


def disk_of(machine, unit: int = 8) -> Disk | MfmDisk:
    """The disk in ``machine``'s drive ``unit`` as it now is."""
    mfm = _disk_out(
        machine._drive_mfm_disk(unit), MfmDisk, MfmTrack
    )  # pylint: disable=protected-access
    if mfm is not None:
        return mfm
    return _disk_out(machine._drive_disk(unit))  # pylint: disable=protected-access


def motor_on(machine, unit: int = 8) -> bool:
    """Whether the spindle motor of ``machine``'s drive ``unit`` is switched on."""
    controller = machine.drive_wd(unit)
    if "motor" in controller:
        return bool(controller["motor"])
    return bool(machine.drive_read(unit, _VIA2_PB, 1)[0] & _PB_MOTOR)


def _register(name: str):
    def get(self):
        return getattr(self._core, name)

    def put(self, value):
        setattr(self._core, name, int(value))

    return property(get, put, doc=f"The CPU's {name.upper()}.")


for _reg in ("pc", "a", "x", "y", "sp", "p"):
    setattr(Drive, _reg, _register(_reg))

__all__ = [
    "MECH_BYTE",
    "MECH_DTYPE",
    "MECH_SYNC",
    "log_bytes",
    "true_syncs",
    "WATCHED",
    "WdView",
    "line_mask",
    "MARK",
    "MfmDisk",
    "MfmTrack",
    "WEAK",
    "attach",
    "check_media",
    "disk_of",
    "motor_on",
    "CIA_DELAY_MAX",
    "FAULTS",
    "INDEX_FRACTION",
    "RPM_MAX",
    "RPM_MIN",
    "WANDER_PERIOD_MIN",
    "ACCESS_DTYPE",
    "Disk",
    "Drive",
    "Drives",
    "INST_DTYPE",
    "LINE_DTYPE",
    "MODELS",
    "RETURN_TRAP",
    "SENSOR_EDGE",
    "SENSOR_EDGES",
    "SENSOR_STUCK_OFF",
    "SENSOR_STUCK_ON",
    "Track",
]
