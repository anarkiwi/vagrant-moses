"""Indexed GCR flux synthesis for SuperCard Pro and KryoFlux captures."""

from operator import index

import numpy as np
from tqdm import tqdm

from ..drive import Disk
from . import gcr, p64
from .capture import SYNC_ERROR_BITS, ByteCapture
from .gcr import SYNC_MIN_BITS, runs_of_ones
from .convert import d64_to_g64
from .d64 import D64
from .g64 import FIRST_HALFTRACK, G64, SIDE1, G64Track
from .scp import FLAG_INDEXED, FLAG_TPI96, SCP, SCP_BASE_HZ, SCP_TRACKS, FluxTrack


def _validate(revolutions, jitter, rpm):
    if index(revolutions) < 1:
        raise ValueError("at least one revolution required")
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and non-negative")
    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError("rpm must be finite and positive")


def simulate_flux(
    track_bits, zone, revolutions, jitter=0.0, rpm=300.0, rng=None, *, phase=0.25
):
    """Transition and index times in seconds of a bit track written at 300 rpm.

    Pulses sit phase cells into each one cell plus Gaussian jitter (standard
    deviation in cells). The rng argument accepts a seed or NumPy generator.
    """
    _validate(revolutions, jitter, rpm)
    rng = np.random.default_rng(rng)
    cell = gcr.NOMINAL_RPM / rpm / gcr.bit_rate(zone)
    ones = np.flatnonzero(track_bits)
    starts = len(track_bits) * np.arange(revolutions)
    cells = (starts[:, None] + ones).ravel()
    times = (cells + phase + jitter * rng.standard_normal(len(cells))) * cell
    return np.sort(times), len(track_bits) * cell * np.arange(revolutions + 1)


def _mask(size, spans):
    mask = np.zeros(size, bool)
    for start, length in spans:
        if not 0 <= start < size or not 0 < length <= size:
            raise ValueError("span start or length outside track")
        mask[start : start + length] = True
        if start + length > size:
            mask[: start + length - size] = True
    return mask


def _overlay(track, zone, weak, no_flux):
    """Replace only the requested cells of a pulse track."""
    cells, _ = p64.track_cells(track, zone)
    n = len(cells)
    random = _mask(n, weak)
    silent = _mask(n, no_flux)
    at = np.rint(track.positions * (n / p64.ROTATION_TICKS)).astype(np.int64) % n
    keep = ~(random | silent)[at]
    extra = p64.bits_to_times(random & ~silent)
    times = np.concatenate((track.positions[keep], extra))
    strengths = np.concatenate(
        (track.strengths[keep], np.full(len(extra), 1 << 31, np.uint32))
    )
    order = np.argsort(times)
    return p64.P64Track(times[order], strengths[order])


def _pulses(track, key, weak, no_flux):
    """One turn of pulses, with weak cells represented by half-strength pulses."""
    zones = None
    if isinstance(track, p64.P64Track):
        zone = p64.track_zone(track, key)
        if weak or no_flux:
            track = _overlay(track, zone, weak, no_flux)
        return track, 4 * p64.divider(zone)
    if isinstance(track, G64Track):
        cells, inherited = gcr.to_bits(track.data), None
        if np.ndim(track.speed):
            zones = np.repeat(track.speed, 8)
    else:
        cells, inherited = track.cells, track.weak
    n = len(cells)
    if not n:
        raise ValueError("empty cell track")
    random = _mask(n, weak)
    if inherited is not None:
        random |= inherited.astype(bool)
    active = (cells.astype(bool) | random) & ~_mask(n, no_flux)
    times = p64.bits_to_times(active, zones=zones)
    strengths = np.where(random[active], 1 << 31, p64.STRONG)
    return p64.P64Track(times, strengths), p64.ROTATION_TICKS / n


def _capture(pulses, pitch, revolutions, jitter, rpm, rng):
    times, edges = p64.track_times(pulses, revolutions, rng)
    times = times[times < edges[-1]].astype(np.float64)
    scale = SCP_BASE_HZ * 60 / rpm / p64.ROTATION_TICKS
    edges = np.rint(edges * scale).astype(np.int64)
    if jitter:
        times += rng.normal(0, jitter * pitch, len(times))
    samples = np.rint(times * scale).astype(np.int64)
    samples = np.unique(np.clip(samples, 1, edges[-1]))
    return FluxTrack(np.diff(samples, prepend=0), edges, SCP_BASE_HZ)


def synthesize_flux(
    source,
    revolutions=3,
    *,
    jitter=0.0,
    seed=0,
    rpm=None,
    weak=None,
    no_flux=None,
    progress=False,
):
    """Capture a Disk, D64, G64/G71 or P64 as an indexed SCP.

    Weak and no_flux map G64 halftrack keys to sequences of circular
    (start, length) spans in cells. Weak cells fire independently with
    probability 1/2 each turn. No-flux spans suppress all pulses. Jitter
    is the Gaussian standard deviation in cells. The default speed is the
    Disk's spindle speed or 300 rpm. Each track can be passed to write_stream.
    """
    rpm = getattr(source, "rpm", gcr.NOMINAL_RPM) if rpm is None else rpm
    _validate(revolutions, jitter, rpm)
    if revolutions > 255:
        raise ValueError("SCP holds at most 255 revolutions")
    if isinstance(source, D64):
        source = d64_to_g64(source, progress=progress)
    if isinstance(source, Disk):
        tracks = {
            half | (SIDE1 * side): track
            for (side, half), track in source.tracks.items()
        }
    elif isinstance(source, (G64, p64.P64)):
        tracks = source.tracks
    else:
        raise TypeError("expected a Disk, D64, G64 or P64")
    weak, no_flux = weak or {}, no_flux or {}
    missing = (weak.keys() | no_flux.keys()) - tracks.keys()
    if missing:
        raise ValueError(f"missing halftracks: {sorted(missing)}")
    half_steps = any(key & 1 for key in tracks)
    capture = SCP(flags=FLAG_INDEXED | (FLAG_TPI96 if half_steps else 0))
    rng = np.random.default_rng(seed)
    for key in tqdm(sorted(tracks), desc="flux", unit="trk", disable=not progress):
        offset = (key & ~SIDE1) - FIRST_HALFTRACK
        number = offset * (2 if half_steps else 1) + int(bool(key & SIDE1))
        if not 0 <= number < SCP_TRACKS:
            raise ValueError(f"halftrack {key} outside SCP geometry")
        pulses, pitch = _pulses(
            tracks[key], key, weak.get(key, ()), no_flux.get(key, ())
        )
        capture.tracks[number] = _capture(pulses, pitch, revolutions, jitter, rpm, rng)
    return capture


def simulate_capture(track_bits, length, start=0, noise=0.0, weak=None, rng=None):
    """``length`` bits of a circular track read from bit ``start``, each flipped with
    probability ``noise``; ``weak`` ``(offset, size)`` reads fresh random bits."""
    rng = np.random.default_rng(rng)
    track_bits = np.asarray(track_bits, dtype=np.uint8)
    pos = (start + np.arange(length)) % len(track_bits)
    out = track_bits[pos]
    if weak is not None:
        offset, size = weak
        region = (pos - offset) % len(track_bits) < size
        out[region] = rng.integers(0, 2, int(region.sum()), dtype=np.uint8)
    return out ^ (rng.random(length) < noise).astype(np.uint8)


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
