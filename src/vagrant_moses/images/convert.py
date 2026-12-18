"""Conversions between NIB/NB2 captures, G64/G71 and D64/D71 images."""

import numpy as np
from tqdm import tqdm

from .capture import framed_capture, segments
from .cycle import TrackKind, extract_revolution, find_cycle
from .gcr import sectors_per_track, speed_zone, to_bits, to_bytes, track_capacity
from .sector import SectorError, decode_track, format_track
from .d64 import BAM_TRACK, D64, track_offsets
from .d71 import D71, SIDE_TRACKS
from .g64 import G64, SIDE1, G64Track
from .nib import Nib

MAX_D64_TRACK = 42


def revolution_bytes(bits, cycle):
    """One revolution as bytes, its final partial byte completed circularly.

    An unformatted capture has no revolution: its first ``cycle.length`` bits
    (the nominal length) are kept as they were read.
    """
    if cycle.kind == TrackKind.KILLER:
        return np.full(-(-cycle.length // 8), 0xFF, np.uint8)
    if cycle.kind == TrackKind.UNFORMATTED:
        stream = segments(bits).bits if hasattr(bits, "positions") else bits
        return to_bytes(np.asarray(stream, np.uint8)[: cycle.length])
    rev = extract_revolution(bits, cycle)
    return to_bytes(np.concatenate((rev, rev[: -len(rev) % 8])))


def score_cycle(bits, cycle, halftrack):
    """Sort key of one read's revolution ``cycle``: its track kind, then (on a standard
    D64 track) its sector errors, then most repetition first."""
    if cycle.kind != TrackKind.FORMATTED:
        return (cycle.kind, 0, -cycle.match)
    errors = 0
    if halftrack % 2 == 0 and halftrack // 2 <= MAX_D64_TRACK:
        decoded = decode_track(extract_revolution(bits, cycle), halftrack // 2)
        errors = int((decoded.errors != SectorError.OK).sum())
    return (cycle.kind, errors, -cycle.match)


def nib_to_g64(
    image: Nib, period=None, index_aligned=False, progress=True, unformatted=None
):
    """Trim each capture to one revolution and store it in a G64.

    NB2 entries use the best pass (fewest sector errors, then most repetition) at
    the header density. An unformatted track is kept cut to the nominal length,
    its halftrack appended to the ``unformatted`` list when one is given.
    """
    out = G64()
    for entry in tqdm(image.entries, desc="nib->g64", unit="trk", disable=not progress):
        passes = entry.data[None] if image.passes is None else entry.data[entry.zone]
        reads = [framed_capture(capture) for capture in passes]
        reads = [(b, find_cycle(b, entry.zone, period, index_aligned)) for b in reads]
        bits, cycle = min(reads, key=lambda r, h=entry.halftrack: score_cycle(*r, h))
        if cycle.kind == TrackKind.UNFORMATTED and unformatted is not None:
            unformatted.append(entry.halftrack)
        out.tracks[entry.halftrack] = G64Track(
            revolution_bytes(bits, cycle), entry.zone
        )
    return out


def _decode(image, track, disk_id, side=0):
    """Decode physical ``track`` of ``side``; side 1 headers carry ``track + 35``."""
    entry = image.tracks.get(2 * track | (SIDE1 if side else 0))
    if entry is None:
        return None
    header = track + SIDE_TRACKS * side
    return decode_track(to_bits(entry.data), header, disk_id, sectors_per_track(track))


def _disk_id(image):
    """Header disk ID of the BAM sector (track 18 sector 0), or None if unreadable."""
    bam = _decode(image, BAM_TRACK, None)
    if bam is not None and bam.errors[0] == SectorError.OK:
        return bytes(bam.ids[0])
    return None


def g64_to_d64(image: G64, tracks=None, progress=True):
    """Decode the sectors of a G64 into a D64 with error info.

    ``tracks`` (35/40/42) defaults to 40 when a sector beyond track 35 reads.
    """
    disk_id = _disk_id(image)
    decoded = {}
    for track in tqdm(
        range(1, MAX_D64_TRACK + 1), desc="g64->d64", unit="trk", disable=not progress
    ):
        decoded[track] = _decode(image, track, disk_id)
    if tracks is None:
        extra = [d for t, d in decoded.items() if 35 < t <= 40 and d is not None]
        tracks = 40 if any((d.errors == SectorError.OK).any() for d in extra) else 35
    offsets = track_offsets(tracks)
    data = np.zeros((offsets[-1], 256), np.uint8)
    errors = np.full(offsets[-1], SectorError.NO_SYNC, np.uint8)
    for track in range(1, tracks + 1):
        if decoded[track] is not None:
            span = slice(offsets[track - 1], offsets[track])
            data[span] = decoded[track].data
            errors[span] = decoded[track].errors
    return D64(data, errors)


def d64_to_g64(image: D64, progress=True):
    """Format every D64 track as standard GCR, reproducing its error info."""
    out = G64()
    disk_id = image.disk_id
    for track in tqdm(
        range(1, image.tracks + 1), desc="d64->g64", unit="trk", disable=not progress
    ):
        span = image.span(track)
        gcr = format_track(track, image.data[span], disk_id, image.errors[span])
        out.tracks[2 * track] = G64Track(gcr, speed_zone(track))
    return out


def d71_to_g64(image: D71, progress=True):
    """Format both sides of a D71 as a G71; side 1 headers carry tracks 36-70."""
    out = G64()
    disk_id = image.disk_id
    for track in tqdm(
        range(1, image.tracks + 1), desc="d71->g71", unit="trk", disable=not progress
    ):
        side, phys = D71.side(track)
        span = image.span(track)
        capacity = track_capacity(speed_zone(phys))
        gcr = format_track(
            track, image.data[span], disk_id, image.errors[span], capacity
        )
        out.tracks[2 * phys | (SIDE1 if side else 0)] = G64Track(gcr, speed_zone(phys))
    return out


def g64_to_d71(image: G64, progress=True):
    """Decode the sectors of both sides of a G71 into a D71 with error info."""
    disk_id = _disk_id(image)
    out = D71(np.zeros((int(track_offsets(SIDE_TRACKS)[-1]) * 2, 256), np.uint8))
    out.errors[:] = SectorError.NO_SYNC
    for track in tqdm(
        range(1, out.tracks + 1), desc="g71->d71", unit="trk", disable=not progress
    ):
        side, phys = D71.side(track)
        decoded = _decode(image, phys, disk_id, side)
        if decoded is not None:
            out.data[out.span(track)] = decoded.data
            out.errors[out.span(track)] = decoded.errors
    return out
