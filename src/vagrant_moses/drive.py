"""Native 1541 and 1571 drives on their own serial bus, for running drive code alone.

:class:`Drive` is a drive core (``moses_core::drive``) and the host end of its IEC lines on a
two-core jennings system; :class:`Disk` holds its media as plain numpy cell arrays by
``(side, halftrack)``. ``docs/drives.md`` has the model, the trace records and the limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from . import roms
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

#: Where :meth:`Drive.call` returns to; reaching it halts the CPU.
RETURN_TRAP = 0xFFF0
MODELS = ("1541", "1571")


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


@dataclass
class Disk:
    """Tracks by ``(side, halftrack)`` (track ``n`` is halftrack ``2n``), the spindle speed,
    the seed of unwritten halftracks' noise and of weak cells, and the write protect tab.
    """

    tracks: Dict[Tuple[int, int], Track] = field(default_factory=dict)
    rpm: float = 300.0
    seed: int = 0
    write_protect: bool = False

    def __post_init__(self):
        self.tracks = _keyed(self.tracks, Track, Track)

    @classmethod
    def from_image(cls, data_or_path, kind=None, **kw) -> "Disk":
        """The disk of a D64/D71/G64/G71/NIB/NB2/NBZ/P64 image (bytes or a path);
        ``kind`` None sniffs it. ``kw``: ``rpm``, ``seed``, ``write_protect``."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return _media(disks.load(data_or_path, kind, **kw), cls)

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
    index_fraction: float = 0.02
    seed: int = 0
    write_protect: bool = False

    def __post_init__(self):
        self.tracks = _keyed(self.tracks, MfmTrack, lambda t: MfmTrack(*t))

    @classmethod
    def from_image(cls, data_or_path, kind=None, **kw) -> "MfmDisk":
        """The disk of a D81 image (bytes or a path), its error bytes as bad sectors."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return _media(disks.load(data_or_path, kind, **kw), cls)

    def to_image(self, kind: str = "d81") -> bytes:
        """The disk as a D81, with error bytes when a sector reads badly."""
        from .images import disks  # pylint: disable=import-outside-toplevel

        return disks.from_disk(self, kind)


def _media(disk, cls):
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


def _drive_args(model: str, unit: int, disk, rom) -> tuple:
    """``(model, rom, unit, tracks, rpm, seed, write_protect)`` as the native side takes them."""
    if model not in MODELS:
        raise ValueError(f"unknown drive model {model!r}")
    if isinstance(disk, dict):
        disk = Disk(disk)
    rom = roms.drive_rom(model) if rom is None else bytes(rom)
    if disk is None:
        return model, rom, unit, None, 300.0, 0, False
    return (
        model,
        rom,
        unit,
        _disk_args(disk),
        float(disk.rpm),
        int(disk.seed),
        bool(disk.write_protect),
    )


def _named(low: int) -> Dict[str, bool]:
    """``{line: held low}`` of a mask with one bit per line number."""
    return {name: bool(low >> n & 1) for name, n in LINES.items()}


class Drive:  # pylint: disable=too-many-public-methods
    """A 1541 or 1571 running its DOS ROM (or ``rom``) as ``unit``, ``disk`` inserted.

    ``expansion`` adds RAM at ``[lo, hi)`` spans (``hi`` 0 for ``$10000``); ``trace``
    records each instruction, device access and bus change for :meth:`take_trace`.
    """

    def __init__(
        self,
        model: str = "1541",
        unit: int = 8,
        disk: Disk | dict | None = None,
        rom: Optional[bytes] = None,
        expansion: Iterable[Tuple[int, int]] = (),
        trace: bool = False,
    ):
        if _core is None:  # pragma: no cover
            raise ImportError("vagrant_moses._core is not built")
        self.model = model
        self._core = _core.Drive(
            *_drive_args(model, unit, disk, rom),
            [(int(lo), int(hi)) for lo, hi in expansion],
            trace,
        )

    def set_lines(self, **lines: bool) -> None:
        """Assert (True: pull low) or release the named host lines now."""
        for name, low in lines.items():
            self._core.set_line(LINES[name], bool(low))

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
        """The whole state: CPU, RAM, chips, media, host lines and the wires."""
        return self._core.save()

    def load(self, state: bytes) -> None:
        """Restore a :meth:`save` of a drive built the same way."""
        self._core.load(bytes(state))

    def set_trace(self, on: bool) -> None:
        """Start (True) or stop recording the trace."""
        self._core.set_trace(bool(on))

    def take_trace(self) -> Dict[str, np.ndarray]:
        """The trace since last taken: ``inst``, ``access`` and ``lines`` record arrays."""
        inst, access, lines = self._core.take_trace()
        return {
            "inst": np.frombuffer(inst, INST_DTYPE),
            "access": np.frombuffer(access, ACCESS_DTYPE),
            "lines": np.frombuffer(lines, LINE_DTYPE),
        }

    def disk(self) -> Disk:
        """The disk as it now is: the tracks given and every track written."""
        return _disk_out(self._core.disk())


def _disk_out(raw) -> Disk:
    tracks, rpm, seed, wp = raw
    return Disk(
        {
            (s, h): Track(
                np.frombuffer(c, np.uint8).copy(),
                np.frombuffer(w, np.uint8).copy() if w else None,
            )
            for s, h, c, w in tracks
        },
        rpm,
        seed,
        wp,
    )


def attach(
    machine,
    unit: int = 8,
    model: str = "1541",
    disk: Disk | dict | None = None,
    rom: Optional[bytes] = None,
) -> None:
    """Put a ``model`` drive on native ``machine``'s serial bus as ``unit``, ``disk`` in.

    The drive runs as from the machine's cycle 0, so its first run catches it up.
    """
    # pylint: disable-next=protected-access
    machine._attach_drive(*_drive_args(model, unit, disk, rom))


def disk_of(machine, unit: int = 8) -> Disk:
    """The disk in ``machine``'s drive ``unit`` as it now is."""
    return _disk_out(machine._drive_disk(unit))  # pylint: disable=protected-access


def _register(name: str):
    def get(self):
        return getattr(self._core, name)

    def put(self, value):
        setattr(self._core, name, int(value))

    return property(get, put, doc=f"The CPU's {name.upper()}.")


for _reg in ("pc", "a", "x", "y", "sp", "p"):
    setattr(Drive, _reg, _register(_reg))

__all__ = [
    "MARK",
    "MfmDisk",
    "MfmTrack",
    "WEAK",
    "attach",
    "disk_of",
    "ACCESS_DTYPE",
    "Disk",
    "Drive",
    "INST_DTYPE",
    "LINE_DTYPE",
    "MODELS",
    "RETURN_TRAP",
    "Track",
]
