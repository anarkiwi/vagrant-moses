"""Format-independent GCR disk captures: sniffing loader, analysis and conversion.

Every GCR format (:data:`disks.GCR_KINDS`) loads into a :class:`DiskImage`: per track
key (halftrack, with ``SIDE1`` for the second side) a list of :class:`Capture` bit
streams. MFM images load with :func:`mfmcap.load_disk`.
"""

import os
import pathlib
from dataclasses import dataclass, field, replace

import numpy as np
from tqdm import tqdm

from . import disks
from .capture import framed_capture, segments
from .convert import (
    d64_to_g64,
    d71_to_g64,
    g64_to_d64,
    revolution_bytes,
    score_cycle,
)
from .cycle import (
    NOMINAL_PERIOD,
    Cycle,
    TrackKind,
    extract_revolution,
    find_cycle,
    lag_window,
)
from .g64 import FIRST_HALFTRACK, G64, SIDE1, G64Track
from .gcr import runs_of_ones, sectors_per_track, to_bits
from .kryoflux import read_stream, read_streams, stream_name
from .p64 import (
    P64,
    P64_WEAK_REVOLUTIONS,
    ROTATION_TICKS,
    P64Track,
    decode_flux,
    estimate_zone,
    read_track_flux,
    track_from_bits,
)
from .sector import SectorError, decode_track, sync_headers

SIDE1_TRACK_BASE = 35
LAYOUTS = {
    "cylinders": lambda tnr: (2 * (tnr >> 1) + FIRST_HALFTRACK) | (SIDE1 * (tnr & 1)),
    "half-cylinders": lambda tnr: ((tnr >> 1) + FIRST_HALFTRACK) | (SIDE1 * (tnr & 1)),
    "halftracks": lambda tnr: tnr + FIRST_HALFTRACK,
}


@dataclass
class Capture:
    """One read of a track as a 0/1 bit stream at density ``zone``.

    ``circular``: the bits are exactly one revolution. ``index``: bit offsets
    of index pulses. Flux sources keep transition times (16 MHz clocks, one
    revolution normalised to 300 rpm) in ``flux`` and ``flux_index``. Byte-ready
    sources keep their sync-framed form in ``framed`` (``bits`` is its stream).
    """

    bits: np.ndarray
    zone: int
    circular: bool = False
    index: np.ndarray = None
    speed: object = None
    flux: np.ndarray = None
    flux_index: np.ndarray = None
    strengths: np.ndarray = None
    framed: object = None

    @property
    def revolutions(self):
        """Whole index-to-index revolutions in the capture."""
        return 0 if self.index is None else max(len(self.index) - 1, 0)


@dataclass
class DiskImage:
    """Captures per track key, the source format and its parsed form."""

    kind: str
    tracks: dict = field(default_factory=dict)
    source: object = None
    meta: dict = field(default_factory=dict)


def _one_revolution(bits):
    _, lengths = runs_of_ones(bits, circular=True)
    kind = TrackKind.KILLER if 2 * lengths.sum() > len(bits) else TrackKind.FORMATTED
    return bits, Cycle(kind, 0, len(bits), 1.0, 0.0)


def revolution(capture):
    """``(bits, cycle)`` of one revolution of a capture (cycle start 0)."""
    bits = capture.bits
    if capture.framed is not None:
        cycle = find_cycle(capture.framed, capture.zone)
        if cycle.kind != TrackKind.FORMATTED:
            return bits[: cycle.length], cycle
        rev = extract_revolution(capture.framed, cycle)
        return rev, replace(cycle, start=0, length=len(rev))
    if capture.revolutions == 1:
        return _one_revolution(bits[capture.index[0] : capture.index[1]])
    if capture.circular or len(bits) <= lag_window(capture.zone)[0]:
        return _one_revolution(bits)
    if capture.revolutions:
        bits = bits[capture.index[0] : capture.index[-1]]
        cycle = find_cycle(bits, capture.zone, NOMINAL_PERIOD, index_aligned=True)
    else:
        cycle = find_cycle(bits, capture.zone)
    if cycle.kind == TrackKind.KILLER:
        return bits[: cycle.length], cycle
    rev = extract_revolution(bits, cycle)
    return rev, Cycle(cycle.kind, 0, cycle.length, cycle.match, cycle.z)


def best_revolution(captures, key):
    """``(capture, bits, cycle)``: fewest sector errors, then highest repetition."""
    reads = [(cap, *revolution(cap)) for cap in captures]
    return min(reads, key=lambda r: score_cycle(r[1], r[2], key))


def header_track(bits):
    """Most common track number in the valid sector headers of ``bits``, or None."""
    rows = sync_headers(bits)[1]
    return int(np.bincount(rows[:, 3]).argmax()) if len(rows) else None


def _expected_tracks(key):
    half, base = key & ~SIDE1, SIDE1_TRACK_BASE if key & SIDE1 else 0
    return {half // 2 + base, (half + 1) // 2 + base}


def choose_layout(headers, candidates, fallback):
    """Layout mapping raw track numbers to keys that best explains sector headers.

    ``headers`` maps raw track number to its header track (or None); ties
    keep ``fallback`` when it is among the best.
    """
    votes = {
        name: sum(
            h in _expected_tracks(LAYOUTS[name](tnr))
            for tnr, h in headers.items()
            if h is not None
        )
        for name in candidates
    }
    top = max(votes.values())
    return fallback if votes[fallback] == top else max(votes, key=votes.get)


def flux_capture(times, index, zone=None):
    """Decode transition times (16 MHz clocks) into a :class:`Capture`."""
    if zone is None:
        zone = estimate_zone(np.diff(np.floor(times)))
    zone = 3 if zone is None else zone
    end = None if index is None or len(index) == 0 else index[-1]
    bits, index_bits = decode_flux(times, zone, index, end)
    return Capture(bits, zone, index=index_bits, flux=times, flux_index=index)


def _from_flux(kind, tracks, candidates, fallback, layout, progress, **meta):
    raw = {
        tnr: flux_capture(*track.ticks())
        for tnr, track in tqdm(
            sorted(tracks.items()),
            desc=f"{kind} flux",
            unit="trk",
            disable=not progress,
        )
    }
    if layout is None:
        headers = {tnr: header_track(cap.bits) for tnr, cap in raw.items()}
        layout = choose_layout(headers, candidates, fallback)
    image = DiskImage(kind, meta=dict(meta, layout=layout))
    for tnr, cap in raw.items():
        image.tracks.setdefault(LAYOUTS[layout](tnr), []).append(cap)
    return image


def from_scp(scp, layout=None, progress=False):
    """Captures of an SCP image; ``layout`` defaults to the header vote."""
    fallback = "half-cylinders" if scp.tpi96 else "cylinders"
    image = _from_flux(
        "scp",
        scp.tracks,
        tuple(LAYOUTS),
        fallback,
        layout,
        progress,
        splices={t: f.splice for t, f in scp.tracks.items() if f.splice is not None},
    )
    image.source = scp
    return image


def from_kryoflux(streams, layout=None, progress=False):
    """Captures of KryoFlux streams keyed by ``(cylinder, side)``."""
    tracks = {2 * cyl + side: track for (cyl, side), track in streams.items()}
    deep = max((cyl for cyl, _ in streams), default=0) > 42
    fallback = "half-cylinders" if deep else "cylinders"
    candidates = ("cylinders", "half-cylinders")
    return _from_flux("kryoflux", tracks, candidates, fallback, layout, progress)


def track_zone(speed):
    """Density of a G64 track: its zone, or the most common of a per-byte map."""
    speed = np.asarray(speed)
    return (
        int(np.bincount(speed.ravel(), minlength=4).argmax())
        if speed.ndim
        else int(speed)
    )


def from_g64(g64):
    """One circular capture per G64/G71 track."""
    image = DiskImage("g71" if g64.halftracks > 84 else "g64", source=g64)
    if g64.ext is not None:
        image.meta["ext"] = g64.ext
    for key, track in g64.tracks.items():
        image.tracks[key] = [
            Capture(
                to_bits(track.data), track_zone(track.speed), True, speed=track.speed
            )
        ]
    return image


def framed(data, zone):
    """Capture of a byte-ready raw track whose syncs are stored as one bits."""
    cap = framed_capture(data)
    return Capture(segments(cap).bits, zone, framed=cap)


def from_nib(nib, kind="nib"):
    """NIB entries, or the header-density passes of NB2 entries."""
    image = DiskImage(kind, source=nib)
    for entry in nib.entries:
        passes = entry.data[None] if nib.passes is None else entry.data[entry.zone]
        image.tracks.setdefault(entry.halftrack, []).extend(
            framed(p, entry.zone) for p in passes
        )
    return image


def from_p64(p64, revolutions=P64_WEAK_REVOLUTIONS, rng=0):
    """Decode P64 pulses; tracks with weak pulses read ``revolutions`` times."""
    image = DiskImage("p64", source=p64)
    for key, track in p64.tracks.items():
        bits, index, zone, times, ticks = read_track_flux(track, revolutions, rng)
        image.tracks[key] = [
            Capture(bits, zone, index is None, index, flux=times, flux_index=ticks)
        ]
        image.tracks[key][0].strengths = track.strengths
    return image


def from_d64(d64):
    """Standard formatting of a D64, one circular capture per track."""
    image = from_g64(d64_to_g64(d64, progress=False))
    image.kind, image.source = "d64", d64
    return image


def from_d71(d71):
    """Standard formatting of a D71, one circular capture per track of both sides."""
    image = from_g64(d71_to_g64(d71, progress=False))
    image.kind, image.source = "d71", d71
    return image


def _from_parsed(kind, parsed, options):
    if kind in ("g64", "g71"):
        return from_g64(parsed)
    if kind in ("nib", "nb2", "nbz"):
        image = from_nib(parsed, kind)
        image.meta["nb2"] = parsed.passes is not None
        return image
    if kind == "p64":
        return from_p64(parsed)
    if kind == "scp":
        return from_scp(parsed, **options)
    if kind == "kryoflux":
        return from_kryoflux(parsed, **options)
    if kind == "d64":
        return from_d64(parsed)
    if kind == "d71":
        return from_d71(parsed)
    raise ValueError(f"{kind} holds MFM tracks: read it with mfmcap.load_disk")


def loads(buf, name="", **options):
    """Sniff (:func:`disks.sniff`) and parse an image from bytes; ``name`` identifies
    a KryoFlux stream, which loads as a one-stream set."""
    buf = bytes(buf)
    kind = disks.signature_kind(buf)
    found = stream_name(name)
    if kind is None and found is not None:
        return from_kryoflux({found[1:]: read_stream(buf)}, **options)
    if kind is None:
        try:
            kind = disks.sniff(buf)
        except ValueError as exc:
            raise ValueError(f"{name or 'image'}: unrecognised format") from exc
    return _from_parsed(*disks.parse(buf, kind), options)


def load(path, **options):
    """Load any supported image file; a directory or a KryoFlux stream file loads as
    its stream set (:func:`kryoflux.read_streams`)."""
    path = pathlib.Path(os.fspath(path))
    if path.is_dir() or stream_name(path.name) is not None:
        return from_kryoflux(read_streams(path), **options)
    return loads(path.read_bytes(), path.name, **options)


def to_g64(image, progress=False, unformatted=None):
    """Best revolution of every track, as a G64/G71.

    Unformatted tracks are written as their capture cut to the nominal length
    and their keys appended to the ``unformatted`` list when one is given.
    """
    if isinstance(image.source, G64):
        return image.source
    out = G64()
    for key in tqdm(sorted(image.tracks), desc="g64", unit="trk", disable=not progress):
        cap, bits, cycle = best_revolution(image.tracks[key], key)
        if cycle.kind == TrackKind.UNFORMATTED and unformatted is not None:
            unformatted.append(key)
        speed = cap.speed if cap.speed is not None else cap.zone
        out.tracks[key] = G64Track(revolution_bytes(bits, cycle), speed)
    return out


def to_d64(image, progress=False, unformatted=None):
    """Decoded sectors (first side) with error bytes."""
    return g64_to_d64(to_g64(image, progress, unformatted), progress=progress)


def _flux_revolution(cap):
    lo, hi = cap.flux_index[0], cap.flux_index[1]
    pick = (cap.flux >= lo) & (cap.flux < hi)
    positions = np.floor((cap.flux[pick] - lo) * ROTATION_TICKS / (hi - lo))
    return P64Track(np.minimum(positions, ROTATION_TICKS - 1))


def to_p64(image, progress=False, unformatted=None):
    """Flux of the first indexed revolution where kept, else the best bit revolution.

    Unformatted tracks are kept as in :func:`to_g64`.
    """
    if isinstance(image.source, P64):
        return image.source
    out = P64()
    for key in tqdm(sorted(image.tracks), desc="p64", unit="trk", disable=not progress):
        caps = image.tracks[key]
        if caps[0].flux_index is not None and len(caps[0].flux_index) > 1:
            out.tracks[key] = _flux_revolution(caps[0])
            continue
        cap, bits, cycle = best_revolution(caps, key)
        if cycle.kind == TrackKind.UNFORMATTED and unformatted is not None:
            unformatted.append(key)
        zones = None
        if cap.circular and np.ndim(cap.speed):
            zones = np.repeat(cap.speed, 8)[: len(bits)]
        out.tracks[key] = track_from_bits(bits, zones=zones)
    return out


def track_name(key):
    """Track number of a key as text, ``.5`` for half tracks."""
    half = key & ~SIDE1
    return f"{half // 2}" + (".5" if half % 2 else "")


def info(image, progress=False):
    """Per-track summary of the best capture: kind, cycle, density and sector errors."""
    rows = []
    for key in tqdm(
        sorted(image.tracks), desc="info", unit="trk", disable=not progress
    ):
        cap, bits, cycle = best_revolution(image.tracks[key], key)
        half, side = key & ~SIDE1, int(bool(key & SIDE1))
        errors = None
        if half % 2 == 0 and cycle.kind == TrackKind.FORMATTED and half <= 84:
            track = half // 2 + (SIDE1_TRACK_BASE if side else 0)
            decoded = decode_track(bits, track, sectors=sectors_per_track(half // 2))
            errors = int((decoded.errors != SectorError.OK).sum())
        rows.append(
            {
                "track": track_name(key),
                "side": side,
                "captures": len(image.tracks[key]),
                "revolutions": cap.revolutions,
                "kind": cycle.kind.name,
                "length": cycle.length,
                "z": round(cycle.z, 1),
                "zone": cap.zone,
                "errors": errors,
            }
        )
    return rows
