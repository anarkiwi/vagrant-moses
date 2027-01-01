"""G64 (GCR-1541) and G71 (GCR-1571) version 0 raw GCR images, with the SPS EXT block."""

from dataclasses import dataclass, field

import numpy as np
from retrochipformat import g64 as _g64
from retrochipformat import layout

from .gcr import as_bytes

_LAYOUT = layout("g64")
G64_SIGNATURE, G71_SIGNATURE = _LAYOUT.root.fields["magic"].allowed
G64_HALFTRACKS, FIRST_HALFTRACK = _g64.SIDE, _g64.FIRST
SIDE1 = 0x80
EXT_DTYPE = _LAYOUT.records["ext"].dtype()
G64_MAX_TRACK = _LAYOUT.constant("usual_track_size")


@dataclass
class G64Track:
    """GCR bytes of one track; ``speed`` is a zone 0-3 or a per-byte zone array."""

    data: np.ndarray
    speed: object = 3


@dataclass
class G64:
    """Tracks keyed by halftrack number (2 = track 1, 3 = track 1.5).

    Second-side (G71) halftracks carry the ``SIDE1`` flag. ``ext`` holds the
    per-entry SPS mastering records (``EXT_DTYPE``) when present.
    """

    tracks: dict = field(default_factory=dict)
    max_track_size: int = G64_MAX_TRACK
    halftracks: int = G64_HALFTRACKS
    ext: np.ndarray = None


def table_entry(key):
    """G64/G71 table entry of a track key."""
    return (key & ~SIDE1) - FIRST_HALFTRACK + (G64_HALFTRACKS if key & SIDE1 else 0)


def read_g64(buf):
    """Parse a G64 image from bytes."""
    image, tracks = _g64.read(buf), {}
    for (side, halftrack), (data, speed) in image.tracks.items():
        if not isinstance(speed, int):
            speed = as_bytes(speed).copy()
        tracks[halftrack | side * SIDE1] = G64Track(as_bytes(data).copy(), speed)
    ext = image.ext
    if ext is not None:
        ext = np.array([tuple(row.values()) for row in ext], EXT_DTYPE)
    return G64(tracks, image.track_size, image.halftracks, ext)


def write_g64(image):
    """Serialise a G64, or a G71 when there are second-side entries.

    Tracks are padded to the maximum track size.
    """
    tracks = {}
    for key, track in image.tracks.items():
        zones = np.ndim(track.speed)
        speed = as_bytes(track.speed).tobytes() if zones else int(track.speed)
        tracks[divmod(key, SIDE1)] = _g64.Track(as_bytes(track.data).tobytes(), speed)
    ext = image.ext
    if ext is not None:
        ext = tuple(dict(zip(EXT_DTYPE.names, row)) for row in ext.tolist())
    return _g64.write(_g64.G64(tracks, image.max_track_size, image.halftracks, ext))
