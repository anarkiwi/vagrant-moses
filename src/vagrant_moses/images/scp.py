"""SuperCard Pro (.scp) flux images, and the flux track model shared with KryoFlux."""

from dataclasses import dataclass, field

import numpy as np
from retrochipformat import layout
from retrochipformat import scp as _scp
from retrochipformat.layout import FormatError

from .gcr import CLOCK_HZ
from .p64 import ROTATION_TICKS

_HEADER = layout("scp").root
(SCP_SIGNATURE,) = _HEADER.fields["magic"].allowed
SCP_TRACKS = _HEADER.fields["tracks"].count
SCP_BASE_HZ = _scp.CLOCK
FLAG_INDEXED, FLAG_TPI96 = _scp.FLAGS["indexed"], _scp.FLAGS["tpi_96"]


@dataclass
class FluxTrack:
    """Transition intervals and index instants in sample-clock units.

    ``index`` holds sample times measured from the start of the first
    interval; ``splice`` is an optional write-splice time.
    """

    intervals: np.ndarray
    index: np.ndarray
    sample_hz: float
    splice: float = None

    def ticks(self, normalize=True):
        """``(transition times, index times)`` in 16 MHz clocks.

        With ``normalize`` and two or more index pulses, time is scaled so
        the mean revolution lasts exactly 300 rpm.
        """
        scale = CLOCK_HZ / self.sample_hz
        if normalize and len(self.index) >= 2:
            scale = ROTATION_TICKS / np.diff(self.index).mean()
        times = np.cumsum(self.intervals, dtype=np.float64)
        return times * scale, np.asarray(self.index, np.float64) * scale

    def revolutions(self):
        """Interval arrays split at each index pulse (whole intervals only)."""
        edges = np.searchsorted(np.cumsum(self.intervals), self.index, side="right")
        return [self.intervals[a:b] for a, b in zip(edges[:-1], edges[1:])]


@dataclass
class SCP:
    """Flux tracks keyed by SCP track number, plus header fields."""

    tracks: dict = field(default_factory=dict)
    disk_type: int = 0
    flags: int = FLAG_INDEXED
    heads: int = 0

    @property
    def tpi96(self):
        """The capturing drive stepped at 96 tpi."""
        return bool(self.flags & FLAG_TPI96)


def is_scp(buf):
    """Whether ``buf`` starts like an SCP image: the signature, a whole track table and
    every track offset inside the file."""
    if len(buf) < _HEADER.size or bytes(buf[:3]) != SCP_SIGNATURE:
        return False
    offsets = np.array(_HEADER.field(buf, "tracks"))
    inside = (offsets >= _HEADER.size) & (offsets < len(buf))
    return bool(((offsets == 0) | inside).all())


def read_scp(buf):
    """Parse an SCP image; every revolution with flux becomes one index span of its
    track, and a track without any is left out."""
    found = _scp.read(buf)
    image = SCP({}, found.disk_type, found.flags, found.heads)
    sample_hz = SCP_BASE_HZ / (found.resolution + 1)
    for number, track in found.tracks.items():
        turns = [r for r in track.revolutions if r.words.size]
        if not turns:
            continue
        index = np.cumsum([r.ticks for r in turns], dtype=np.float64)
        if found.flags & FLAG_INDEXED:
            index = np.append(0.0, index)
        intervals = _scp.intervals(np.concatenate([r.words for r in turns]))
        splice = float(track.splice) if track.splice else None
        image.tracks[number] = FluxTrack(intervals, index, sample_hz, splice)
    return image


def _resampled(track, revs):
    """The first ``revs`` revolutions of ``track`` at 40 MHz."""
    scale = SCP_BASE_HZ / track.sample_hz
    ticks = np.rint(np.diff(track.index)[:revs] * scale).astype(np.int64).tolist()
    turns = (np.rint(r * scale) for r in track.revolutions()[:revs])
    words = (_scp.encode(np.maximum(turn, 1)) for turn in turns)
    splice = round((track.splice or 0) * SCP_BASE_HZ / track.sample_hz)
    return _scp.Track(tuple(map(_scp.Revolution, ticks, words)), splice)


def write_scp(image):
    """Serialise index-cued SCP tracks at 40 MHz (``sample_hz`` is rescaled), each with
    as many revolutions as the track with the fewest."""
    revs = min((len(t.index) - 1 for t in image.tracks.values()), default=0)
    if revs < 0:
        raise FormatError("an SCP track needs an index pulse")
    tracks = {number: _resampled(track, revs) for number, track in image.tracks.items()}
    flags = image.flags | FLAG_INDEXED
    return _scp.write(_scp.Scp(tracks, image.disk_type, flags, image.heads))
