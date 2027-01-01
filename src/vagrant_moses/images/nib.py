"""NIB and NB2 (MNIB-1541-RAW) raw drive captures.

A 0x100 byte header holds the signature, version and halftrack flag, then
(halftrack, density) pairs from 0x10; NIB stores one 0x2000 byte capture per
entry, NB2 sixteen (four passes at each of the four densities).
"""

import math
from dataclasses import dataclass, field

import numpy as np
from retrochipformat import layout
from retrochipformat import nib as _nib
from retrochipformat.layout import FormatError

from .gcr import as_bytes

_LAYOUT = layout("nib")
(NIB_SIGNATURE,) = _LAYOUT.root.fields["magic"].allowed
NIB_HEADER, NIB_TABLE = _LAYOUT.root.size, _LAYOUT.root.parts["entries"]["at"]
NIB_TRACK = _nib.CAPTURE
NIB_VERSION = 3
DENSITIES, NB2_PASSES = _LAYOUT.constant("densities"), _LAYOUT.constant("passes")
DENSITY_MASK, BM_MATCH, BM_NO_CYCLE, BM_NO_SYNC, BM_FF_TRACK = (
    _nib.FLAGS[k] for k in ("zone", "match", "no_cycle", "no_sync", "killer")
)


@dataclass
class NibEntry:
    """A captured halftrack: header density byte (with flags) and capture data.

    ``data`` is ``(0x2000,)`` for NIB or ``(densities, passes, 0x2000)`` for NB2.
    """

    halftrack: int
    density: int
    data: np.ndarray

    @property
    def zone(self):
        """Density zone (0-3) the halftrack was read at."""
        return self.density & DENSITY_MASK


@dataclass
class Nib:
    """A NIB (``passes`` None) or NB2 capture set."""

    entries: list = field(default_factory=list)
    version: int = NIB_VERSION
    halftracks: bool = False
    passes: int = None

    @property
    def shape(self):
        """Capture array shape of one entry."""
        if self.passes is None:
            return (NIB_TRACK,)
        return (DENSITIES, self.passes, NIB_TRACK)


def read_nib(buf, nb2=False):
    """Parse a NIB (or with ``nb2`` an NB2) image from bytes."""
    found = _nib.read(buf)
    image = Nib([], found.version, found.halftracks, NB2_PASSES if nb2 else None)
    data = as_bytes(b"".join(entry.data for entry in found.entries))
    shape = (len(found.entries), *image.shape)
    size = math.prod(shape)
    if data.size < size:
        raise FormatError("truncated MNIB-1541-RAW image")
    image.entries = [
        NibEntry(entry.halftrack, entry.density, capture.copy())
        for entry, capture in zip(found.entries, data[:size].reshape(shape))
    ]
    return image


def write_nib(image):
    """Serialise a NIB/NB2 image."""
    entries = []
    for entry in image.entries:
        data = as_bytes(entry.data).reshape(image.shape).tobytes()
        entries.append(_nib.Entry(entry.halftrack, entry.density, data))
    return _nib.write(_nib.Nib(tuple(entries), image.version, image.halftracks))
