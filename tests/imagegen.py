"""Synthetic disk images and captures for the ``vagrant_moses.images`` tests."""

from __future__ import annotations

import numpy as np

from vagrant_moses.images import D64, D71, D81, gcr
from vagrant_moses.images.capture import SYNC_ERROR_BITS, ByteCapture
from vagrant_moses.images.gcr import SYNC_MIN_BITS, runs_of_ones
from vagrant_moses.images.sector import format_track

BAM = 357
NIB_BITS = 0x2000 * 8


def random_d64(sectors=683, seed=0, disk_id=b"XY"):
    """A D64 of random sectors with ``disk_id`` in its BAM."""
    image = D64(np.random.default_rng(seed).integers(0, 256, (sectors, 256), np.uint8))
    image.data[BAM, 0xA2:0xA4] = list(disk_id)
    return image


def random_d71(seed=0, disk_id=b"QZ"):
    """A D71 of random sectors with ``disk_id`` in its BAM."""
    image = D71(np.random.default_rng(seed).integers(0, 256, (1366, 256), np.uint8))
    image.data[BAM, 0xA2:0xA4] = list(disk_id)
    return image


def formatted_d81(name=b"NYBULAH", disk_id=b"QZ"):
    """A blank D81 laid out as the 1581 DOS new-disk code writes it."""
    image = D81(np.zeros((3200, 256), np.uint8))
    h = image.data[D81.index(40, 0)]
    h[:4] = [40, 3, ord("D"), 0]
    h[4:20] = 0xA0
    h[4 : 4 + len(name)] = list(name)
    h[20:22] = 0xA0
    h[22:24] = list(disk_id)
    h[24:29] = [0xA0, ord("3"), ord("D"), 0xA0, 0xA0]
    for s, link in ((1, (40, 2)), (2, (0, 0xFF))):
        b = image.data[D81.index(40, s)]
        b[:8] = [*link, ord("D"), ord("D") ^ 0xFF, *disk_id, 0xC0, 0]
        entries = b[16:].reshape(40, 6)
        entries[:, 0] = 40
        entries[:, 1:] = 0xFF
    used = image.data[D81.index(40, 1)][16:].reshape(40, 6)[39]
    used[0], used[1] = 36, 0xF0
    return image


def track_bits(track, seed=0, disk_id=b"ID", rpm=300.0, errors=None):
    """Cells of a DOS-formatted ``track`` of random sectors."""
    data = np.random.default_rng(seed).integers(
        0, 256, (gcr.sectors_per_track(track), 256), np.uint8
    )
    capacity = gcr.track_capacity(gcr.speed_zone(track), rpm)
    return gcr.to_bits(format_track(track, data, disk_id, errors, capacity))


def simulate_capture(track_bits_, length, start=0, noise=0.0, weak=None, rng=None):
    """``length`` bits of a circular track read from bit ``start``, each flipped with
    probability ``noise``; ``weak`` ``(offset, size)`` reads fresh random bits."""
    rng = np.random.default_rng(rng)
    track_bits_ = np.asarray(track_bits_, dtype=np.uint8)
    pos = (start + np.arange(length)) % len(track_bits_)
    out = track_bits_[pos]
    if weak is not None:
        offset, size = weak
        region = (pos - offset) % len(track_bits_) < size
        out[region] = rng.integers(0, 2, int(region.sum()), dtype=np.uint8)
    return out ^ (rng.random(length) < noise).astype(np.uint8)


def simulate_flux(track_bits_, zone, revolutions, jitter=0.0, rpm=300.0, rng=None):
    """Transition and index times (seconds) of a track written at ``zone`` and 300 rpm,
    read at ``rpm``; transitions sit a quarter cell into their cell plus Gaussian
    ``jitter`` (standard deviation in cells)."""
    rng = np.random.default_rng(rng)
    cell = 4 * (16 - zone) / gcr.CLOCK_HZ * 300.0 / rpm
    ones = np.flatnonzero(np.asarray(track_bits_, np.uint8))
    starts = len(track_bits_) * np.arange(revolutions)
    cells = (starts[:, None] + ones[None]).ravel().astype(np.float64)
    times = (cells + 0.25 + jitter * rng.standard_normal(len(cells))) * cell
    return np.sort(times), len(track_bits_) * cell * np.arange(revolutions + 1)


def _syncs(stream, start):
    """Complete sync runs ``(starts, lengths)`` after the capture starts, and that start."""
    starts, lengths = runs_of_ones(stream)
    whole = starts + lengths < len(stream)
    starts, lengths = starts[whole], lengths[whole]
    if start != "sync":
        return starts, lengths, 0
    frame = int(starts[starts > 0][0] + lengths[starts > 0][0])
    keep = starts >= frame
    return starts[keep], lengths[keep], frame


def byte_capture(stream, nbytes, start="sync", sync_error=SYNC_ERROR_BITS, rng=None):
    """What byte ready latches from a bit stream, with syncs measured to ``±sync_error``.

    Each sync restarts byte framing; bytes complete until SYNC asserts on the
    tenth one. ``start="sync"`` begins after the first complete sync.
    """
    rng = np.random.default_rng(rng)
    stream = np.asarray(stream, np.uint8)
    starts, lengths, frame = _syncs(stream, start)
    frames = np.concatenate(([frame], starts + lengths))
    counts = np.append(starts + SYNC_MIN_BITS - 1, len(stream)) - frames
    counts = np.maximum(counts, 0) // 8
    idx = np.concatenate([f + np.arange(8 * c) for f, c in zip(frames, counts)])
    data = np.packbits(stream[idx.astype(np.int64)])
    positions = np.cumsum(counts)[:-1]
    keep = positions < min(nbytes, len(data))
    error = rng.integers(-sync_error, sync_error + 1, int(keep.sum()))
    return ByteCapture(
        data[:nbytes],
        positions[keep],
        np.maximum(lengths[keep] + error, SYNC_MIN_BITS),
        start,
        sync_error,
    )
