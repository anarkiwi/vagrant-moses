"""Synthetic captured disks, and the survey stand-ins ``disk_map`` takes, for the
``vagrant_moses.images.diskmap`` tests."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from vagrant_moses.images import gcr
from vagrant_moses.images.capture import framed_capture, segments
from vagrant_moses.images.convert import score_cycle
from vagrant_moses.images.cycle import (
    NOMINAL_PERIOD,
    Cycle,
    TrackKind,
    extract_revolution,
    find_cycle,
    lag_window,
)
from vagrant_moses.images.diskmap import TRACK_SCENARIOS, disk_map, headers_ok
from vagrant_moses.images.g64 import SIDE1
from vagrant_moses.images.regions import parse
from vagrant_moses.images.sector import (
    DATA_GCR_BYTES,
    HEADER_GAP_BYTES,
    HEADER_GCR_BYTES,
    SECTOR_BYTES,
    SYNC_BYTES,
    SectorError,
    format_track,
    header_blocks,
)

SYNTH_ID = b"NY"
DATA_OFFSET = 2 * SYNC_BYTES + HEADER_GCR_BYTES + HEADER_GAP_BYTES
LONG_SYNC_BYTES = 100
WEAK_BITS = 2400
NO_FLUX_ONES = 1 / 8
ROW_DTYPE = np.dtype(
    [
        ("halftrack", "<u2"),
        ("kind", "u1"),
        ("rev_len", "<i4"),
        ("zone", "u1"),
        ("std_zone", "u1"),
    ]
)


@dataclass
class Capture:
    """One read of a track: bits at density ``zone``, index offsets, framed form."""

    bits: np.ndarray
    zone: int
    circular: bool = False
    index: np.ndarray = None
    framed: object = None

    @property
    def revolutions(self):
        """Whole index-to-index revolutions in the capture."""
        return 0 if self.index is None else max(len(self.index) - 1, 0)


@dataclass
class DiskImage:
    """Captures per track key and the source format."""

    kind: str
    tracks: dict = field(default_factory=dict)


@dataclass
class Measured:
    """What ``disk_map`` needs measured of an image."""

    rows: np.ndarray
    best: dict
    parsed: dict
    ids: tuple


def framed(data, zone):
    """Capture of a byte-ready raw track whose syncs are stored as one bits."""
    cap = framed_capture(data)
    return Capture(segments(cap).bits, zone, framed=cap)


def _one_revolution(bits):
    _, lengths = gcr.runs_of_ones(bits, circular=True)
    kind = TrackKind.KILLER if 2 * lengths.sum() > len(bits) else TrackKind.FORMATTED
    return bits, Cycle(kind, 0, len(bits), 1.0, 0.0)


def revolution(cap):
    """``(bits, cycle)`` of one revolution of a capture (cycle start 0)."""
    bits = cap.bits
    if cap.framed is not None:
        cycle = find_cycle(cap.framed, cap.zone)
        if cycle.kind != TrackKind.FORMATTED:
            return bits[: cycle.length], cycle
        rev = extract_revolution(cap.framed, cycle)
        return rev, replace(cycle, start=0, length=len(rev))
    if cap.revolutions == 1:
        return _one_revolution(bits[cap.index[0] : cap.index[1]])
    if cap.circular or len(bits) <= lag_window(cap.zone)[0]:
        return _one_revolution(bits)
    if cap.revolutions:
        bits = bits[cap.index[0] : cap.index[-1]]
        cycle = find_cycle(bits, cap.zone, NOMINAL_PERIOD, index_aligned=True)
    else:
        cycle = find_cycle(bits, cap.zone)
    if cycle.kind == TrackKind.KILLER:
        return bits[: cycle.length], cycle
    rev = extract_revolution(bits, cycle)
    return rev, Cycle(cycle.kind, 0, cycle.length, cycle.match, cycle.z)


def _disk_id(parsed):
    for rev in parsed.values():
        ok = headers_ok(rev.hdr, rev.valid)
        if ok.any():
            hdr = rev.hdr[np.flatnonzero(ok)[0]]
            return int(hdr[5]) << 8 | int(hdr[4])
    return -1


def measure(image):
    """:class:`Measured` of each track's capture with the fewest sector errors."""
    keys = sorted(image.tracks)
    best = {}
    rows = np.zeros(len(keys), ROW_DTYPE)
    for i, key in enumerate(keys):
        reads = [(cap, *revolution(cap)) for cap in image.tracks[key]]
        best[key] = min(reads, key=lambda r, k=key: score_cycle(r[1], r[2], k))
        cap, bits, cycle = best[key]
        half = key & ~SIDE1
        rows[i] = (half, cycle.kind, len(bits), cap.zone, gcr.speed_zone(half // 2))
    parsed = {k: parse(b[1]) for k, b in best.items()}
    return Measured(rows, best, parsed, (_disk_id(parsed),))


def scenarios(rows, linear, thr):
    """Whole-track masks: killers, densities off the standard and formatted halftracks."""
    del linear, thr
    whole = rows["halftrack"] % 2 == 0
    formatted = rows["kind"] == TrackKind.FORMATTED
    masks = {name: np.zeros(len(rows), bool) for name in TRACK_SCENARIOS}
    masks["killer"] = rows["kind"] == TrackKind.KILLER
    masks["nonstandard_density"] = (
        whole & formatted & (rows["zone"] != rows["std_zone"])
    )
    masks["half_track_data"] = ~whole & formatted
    masks["half_track_crosstalk"] = np.zeros(len(rows), bool)
    return masks


def synthetic_map(image, **kwargs):
    """``disk_map`` of a synthetic image with the stand-ins above."""
    return disk_map(image, measure=measure, scenarios=scenarios, **kwargs)


def _sector_offset(track, sector, capacity):
    """Byte offset of a sector's header sync in :func:`format_track` output."""
    n = gcr.sectors_per_track(track)
    return sector * (SECTOR_BYTES + (capacity - n * SECTOR_BYTES) // n)


def dos_track(track, rng, zone=None, errors=None, capacity=None):
    """GCR bytes of a DOS-formatted ``track`` of random sectors."""
    zone = gcr.speed_zone(track) if zone is None else zone
    data = rng.integers(0, 256, (gcr.sectors_per_track(track), 256), np.uint8)
    capacity = capacity or gcr.track_capacity(zone)
    return format_track(track, data, SYNTH_ID, errors, capacity)


def _long_sync(track, sector, rng):
    """A sync before a header lengthened by ``LONG_SYNC_BYTES`` taken from the gaps."""
    capacity = gcr.track_capacity(gcr.speed_zone(track)) - LONG_SYNC_BYTES
    out = dos_track(track, rng, capacity=capacity)
    at = _sector_offset(track, sector, capacity)
    out = np.insert(out, at, np.full(LONG_SYNC_BYTES, 0xFF, np.uint8))
    return out, (8 * at, 8 * (at + LONG_SYNC_BYTES + SYNC_BYTES))


def _renumbered(track, sector, rng):
    """A header carrying the next track's number (checksum kept valid)."""
    out = dos_track(track, rng)
    at = _sector_offset(track, sector, len(out)) + SYNC_BYTES
    hdr = header_blocks(track + 1, [sector], SYNTH_ID)
    out[at : at + HEADER_GCR_BYTES] = gcr.encode(hdr).ravel()
    return out, (8 * at, 8 * (at + HEADER_GCR_BYTES))


def _data_span(track, sector, offset, size):
    """Bit span ``offset`` bits into a sector's data block of a standard track."""
    start = _sector_offset(track, sector, gcr.track_capacity(gcr.speed_zone(track)))
    at = 8 * (start + DATA_OFFSET) + offset
    return at, at + size


def synthetic_disk(revolutions=4, rng=0):
    """Index-aligned reads of a DOS disk carrying one of each injected anomaly;
    the no-flux span reads as sparse random ones, different every revolution.

    Returns ``(DiskImage, truth)``; ``truth`` lists ``(key, kind name, start,
    end, revolution or None)`` with spans in bits from the index.
    """
    rng = np.random.default_rng(rng)
    tracks = {t: dos_track(t, rng) for t in range(1, 36)}
    truth = []
    tracks[3], span = _long_sync(3, 5, rng)
    truth.append((6, "SYNC_LONG", *span, None))
    errors = np.full(gcr.sectors_per_track(5), SectorError.OK, np.uint8)
    errors[2] = SectorError.DATA_CHECKSUM
    tracks[5] = dos_track(5, rng, errors=errors)
    truth.append((10, "DATA_CHECKSUM", *_data_span(5, 2, 0, 8 * DATA_GCR_BYTES), None))
    tracks[7], span = _renumbered(7, 3, rng)
    truth.append((14, "HDR_TRACK", *span, None))
    weak = _data_span(10, 4, 100, WEAK_BITS)
    truth.append((20, "NOFLUX_SPAN", *weak, None))
    slip = _data_span(12, 6, 800, 1)
    slipped = revolutions // 2
    truth.append((24, "DATA_GCR", *_data_span(12, 6, 0, 8 * DATA_GCR_BYTES), slipped))
    tracks[20] = dos_track(20, rng, zone=3)
    truth.append((40, "ZONE", 0, 8 * gcr.track_capacity(3), None))
    half = dos_track(20, rng)
    truth.append((41, "HALF_TRACK", 0, 8 * len(half), None))
    tracks[31] = np.full(gcr.track_capacity(gcr.speed_zone(31)), 0xFF, np.uint8)
    truth.append((62, "KILLER", 0, 8 * len(tracks[31]), None))
    image = DiskImage("synthetic")
    for key, data in [(2 * t, g) for t, g in tracks.items()] + [(41, half)]:
        bits = gcr.to_bits(data)
        revs = np.tile(bits, (revolutions, 1))
        if key == 20:
            revs[:, weak[0] : weak[1]] = (
                rng.random((revolutions, WEAK_BITS)) < NO_FLUX_ONES
            )
        revs = list(revs)
        if key == 24:
            revs[slipped] = np.delete(revs[slipped], slip[0])
        zone = 3 if key == 40 else gcr.speed_zone(key // 2)
        index = np.cumsum([0] + [len(r) for r in revs])
        image.tracks[key] = [Capture(np.concatenate(revs), zone, index=index)]
    return image, truth
