"""Track statistics of GCR and MFM media: lengths, densities, syncs, headers, oddities.

:func:`disk_stats` surveys a :class:`~vagrant_moses.drive.Disk` and :func:`mfm_stats` an
:class:`~vagrant_moses.drive.MfmDisk`, each as numpy structured arrays: one row per track
and one record per sector header found.
"""

from __future__ import annotations

from enum import IntEnum, IntFlag

import numpy as np
from tqdm import tqdm

from . import mfm
from .gcr import decode_bits, density, runs_of_ones, sectors_per_track, speed_zone
from .sector import (
    DATA_GCR_BYTES,
    DATA_ID,
    HEADER_GAP_BYTES,
    HEADER_GCR_BYTES,
    HEADER_ID,
    SectorError,
    _read_errors,
    decode_track,
    windows,
)

SIDE1_TRACK_BASE = 35
BAM_TRACK = 18
HEADER_REGION = 8 * (HEADER_GCR_BYTES + HEADER_GAP_BYTES)
DATA_CELLS = 8 * DATA_GCR_BYTES
GAP_SLACK = 32


class TrackKind(IntEnum):
    """What a track holds."""

    FORMATTED = 0
    KILLER = 1
    NO_SYNC = 2
    UNFORMATTED = 3


class SectorFlag(IntFlag):
    """Nonstandard things about one sector header and the block after it."""

    BAD_HEADER = 1
    BAD_DATA = 2
    NO_DATA = 4
    DUPLICATE = 8
    FOREIGN = 16
    SHORT_DATA = 32
    ODD_GAP = 64


TRACK_DTYPE = np.dtype(
    [
        ("side", "u1"),
        ("halftrack", "u1"),
        ("half", "?"),
        ("cells", "<i4"),
        ("zone", "i1"),
        ("std_zone", "i1"),
        ("kind", "u1"),
        ("syncs", "<i4"),
        ("sync_min", "<i4"),
        ("sync_max", "<i4"),
        ("sync_cells", "<i4"),
        ("headers", "<i4"),
        ("header_track", "<i2"),
        ("sectors", "<i4"),
        ("expected", "<i4"),
        ("ok", "<i4"),
        ("bad_header", "<i4"),
        ("bad_data", "<i4"),
        ("no_data", "<i4"),
        ("duplicates", "<i4"),
        ("missing", "<i4"),
        ("foreign", "<i4"),
        ("odd", "<i4"),
        ("weak", "<i4"),
    ]
)
SECTOR_DTYPE = np.dtype(
    [
        ("side", "u1"),
        ("halftrack", "u1"),
        ("pos", "<i8"),
        ("track", "u1"),
        ("sector", "u1"),
        ("id", "u1", (2,)),
        ("header_cells", "<i4"),
        ("data_cells", "<i4"),
        ("error", "u1"),
        ("flags", "u1"),
    ]
)


def _expected_tracks(side, halftrack):
    base = SIDE1_TRACK_BASE if side else 0
    return [halftrack // 2 + base, (halftrack + 1) // 2 + base]


def _empty(side, halftrack, n, rpm):
    row = np.zeros(1, TRACK_DTYPE)
    row["side"], row["halftrack"], row["half"] = side, halftrack, halftrack % 2
    row["cells"], row["zone"] = n, density(n, rpm)
    row["std_zone"] = speed_zone(max(halftrack // 2, 1))
    row["header_track"] = -1
    if not halftrack % 2:
        row["expected"] = sectors_per_track(max(halftrack // 2, 1))
    return row


def _sectors(bits, starts, lengths, where, disk_id):
    """Each sync ending before a header block as a :data:`SECTOR_DTYPE` record, and
    whether a data block follows it."""
    n = len(bits)
    ends = (starts + lengths) % n
    nxt = np.roll(np.arange(len(ends)), -1)
    region = (starts[nxt] - ends) % n
    region[region == 0] = n - lengths[region == 0]
    hdr, hvalid = decode_bits(windows(bits, ends, 8 * HEADER_GCR_BYTES))
    blk, bvalid = decode_bits(windows(bits, ends, 8 * DATA_GCR_BYTES))
    is_hdr = (hdr[:, 0] == HEADER_ID) & hvalid[:, 0]
    err = _read_errors(hdr, hvalid, blk[nxt], bvalid[nxt], is_hdr[nxt], disk_id)
    rows = np.flatnonzero(is_hdr)
    rec = np.zeros(len(rows), SECTOR_DTYPE)
    rec["side"], rec["halftrack"] = where
    rec["pos"], rec["track"], rec["sector"] = ends[rows], hdr[rows, 3], hdr[rows, 2]
    rec["id"] = hdr[rows][:, [5, 4]]
    rec["header_cells"], rec["data_cells"] = region[rows], region[nxt[rows]]
    rec["error"] = err[rows]
    after = nxt[rows]
    return rec, (blk[after, 0] == DATA_ID) & bvalid[after, 0] & ~is_hdr[after]


def _flag(rec, data_found, side, halftrack):
    """Set each record's :class:`SectorFlag` bits."""
    err = rec["error"]
    bad_header = err == SectorError.HEADER_CHECKSUM
    bad_header |= (err == SectorError.BAD_GCR) & ~data_found
    good = ~bad_header
    key = rec["track"].astype(np.int64) << 8 | rec["sector"]
    _, inverse, counts = np.unique(key[good], return_inverse=True, return_counts=True)
    dup = np.zeros(len(rec), bool)
    dup[np.flatnonzero(good)] = counts[inverse] > 1
    phys = max((halftrack + 1) // 2, 1)
    foreign = ~np.isin(rec["track"], _expected_tracks(side, halftrack))
    foreign |= rec["sector"] >= sectors_per_track(phys)
    short = data_found & (rec["data_cells"] < DATA_CELLS)
    gap = data_found & (np.abs(rec["header_cells"] - HEADER_REGION) > GAP_SLACK)
    rec["flags"] = (
        np.where(bad_header, SectorFlag.BAD_HEADER, 0)
        | np.where(err == SectorError.DATA_CHECKSUM, SectorFlag.BAD_DATA, 0)
        | np.where(~data_found, SectorFlag.NO_DATA, 0)
        | np.where(dup, SectorFlag.DUPLICATE, 0)
        | np.where(good & foreign, SectorFlag.FOREIGN, 0)
        | np.where(short, SectorFlag.SHORT_DATA, 0)
        | np.where(gap, SectorFlag.ODD_GAP, 0)
    )


def _summarise(row, rec):
    """Fill a track row's sector counts from its records."""
    flags = rec["flags"]
    good = (flags & SectorFlag.BAD_HEADER) == 0
    row["headers"] = len(rec)
    row["bad_header"] = np.count_nonzero(~good)
    if not good.any():
        row["kind"] = TrackKind.UNFORMATTED
        row["missing"] = row["expected"]
        return
    row["header_track"] = np.bincount(rec["track"][good]).argmax()
    home = good & ((flags & SectorFlag.FOREIGN) == 0)
    if not row["half"][0]:
        home &= rec["track"] == row["header_track"][0]
    found = np.unique(rec["sector"][home])
    row["sectors"] = len(found)
    row["missing"] = max(int(row["expected"][0]) - len(found), 0)
    row["ok"] = len(np.unique(rec["sector"][home & (rec["error"] == SectorError.OK)]))
    for name, flag in (
        ("bad_data", SectorFlag.BAD_DATA),
        ("no_data", SectorFlag.NO_DATA),
        ("duplicates", SectorFlag.DUPLICATE),
        ("foreign", SectorFlag.FOREIGN),
    ):
        row[name] = np.count_nonzero(flags & flag)
    row["odd"] = np.count_nonzero(flags & (SectorFlag.SHORT_DATA | SectorFlag.ODD_GAP))


def track_stats(cells, side=0, halftrack=36, rpm=300.0, weak=None, disk_id=None):
    """``(track row, sector records)`` of one revolution of GCR ``cells``.

    ``disk_id`` (BAM order) marks headers with another ID as errors (29).
    """
    bits = np.asarray(cells, np.uint8)
    n = len(bits)
    row = _empty(side, halftrack, n, rpm)
    row["weak"] = 0 if weak is None else int(np.count_nonzero(weak))
    starts, lengths = runs_of_ones(bits, circular=True)
    row["syncs"] = len(starts)
    if len(starts):
        row["sync_min"], row["sync_max"] = lengths.min(), lengths.max()
        row["sync_cells"] = min(int(lengths.sum()), n)
        if 2 * int(row["sync_cells"][0]) > n:
            row["kind"] = TrackKind.KILLER
    else:
        row["kind"] = TrackKind.NO_SYNC
    if row["kind"][0] != TrackKind.FORMATTED:
        row["missing"] = row["expected"]
        return row, np.zeros(0, SECTOR_DTYPE)
    rec, data_found = _sectors(bits, starts, lengths, (side, halftrack), disk_id)
    _flag(rec, data_found, side, halftrack)
    _summarise(row, rec)
    return row, rec


def disk_id(disk):
    """The header ID (BAM order) of the BAM sector of side 0, or None if unreadable."""
    track = disk.tracks.get((0, 2 * BAM_TRACK))
    if track is None:
        return None
    dec = decode_track(track.cells, BAM_TRACK, sectors=1)
    return bytes(dec.ids[0]) if dec.errors[0] == SectorError.OK else None


def _survey(items, one, dtypes, progress):
    """Rows and records of ``one(key, track)`` over ``items``, concatenated."""
    rows, recs = [np.zeros(0, dtypes[0])], [np.zeros(0, dtypes[1])]
    for key, track in tqdm(items, desc="stats", unit="trk", disable=not progress):
        row, rec = one(key, track)
        rows.append(row)
        recs.append(rec)
    return np.concatenate(rows), np.concatenate(recs)


def disk_stats(disk, progress=False):
    """``(tracks, sectors)`` of every track of a :class:`Disk` by side and halftrack:
    :data:`TRACK_DTYPE` rows and :data:`SECTOR_DTYPE` records."""
    ident = disk_id(disk)
    return _survey(
        sorted(disk.tracks.items()),
        lambda k, t: track_stats(t.cells, *k, disk.rpm, t.weak, ident),
        (TRACK_DTYPE, SECTOR_DTYPE),
        progress,
    )


MFM_TRACK_DTYPE = np.dtype(
    [
        ("cylinder", "u1"),
        ("head", "u1"),
        ("bytes", "<i4"),
        ("kind", "u1"),
        ("marks", "<i4"),
        ("records", "<i4"),
        ("sectors", "<i4"),
        ("expected", "<i4"),
        ("ok", "<i4"),
        ("bad_id", "<i4"),
        ("bad_data", "<i4"),
        ("no_data", "<i4"),
        ("no_id", "<i4"),
        ("duplicates", "<i4"),
        ("missing", "<i4"),
        ("foreign", "<i4"),
        ("odd_size", "<i4"),
        ("deleted", "<i4"),
        ("odd_gap", "<i4"),
        ("weak", "<i4"),
    ]
)
MFM_SECTOR_DTYPE = np.dtype(
    [("cylinder", "u1"), ("head", "u1")] + mfm.SECTOR_DTYPE.descr
)
_MFM_ERRORS = (
    ("bad_id", SectorError.HEADER_CHECKSUM),
    ("bad_data", SectorError.DATA_CHECKSUM),
    ("no_data", SectorError.DATA_NOT_FOUND),
)
_MFM_FLAGS = (
    ("duplicates", mfm.Flag.DUPLICATE),
    ("foreign", mfm.Flag.FOREIGN),
    ("odd_size", mfm.Flag.ODD_SIZE),
    ("deleted", mfm.Flag.DELETED),
    ("odd_gap", mfm.Flag.GAP),
)


def mfm_track_stats(data, flags=None, cylinder=0, head=0):
    """``(track row, records)`` of one MFM revolution, ``flags`` as an ``MfmTrack``'s;
    ``head`` is the physical head (the IDs' side is ``1 - head``)."""
    data = np.asarray(data, np.uint8)
    flags = np.zeros(len(data), np.uint8) if flags is None else np.asarray(flags)
    dec = mfm.decode_track(
        data, (flags & 1) > 0, True, cylinder, mfm.head_side(head)
    ).sectors
    rec = np.zeros(len(dec), MFM_SECTOR_DTYPE)
    rec["cylinder"], rec["head"] = cylinder, head
    for name in mfm.SECTOR_DTYPE.names:
        rec[name] = dec[name]
    row = mfm_summary(rec, cylinder, head, len(data))
    row["marks"], row["weak"] = np.count_nonzero(flags & 1), np.count_nonzero(flags & 2)
    return row, rec


def mfm_summary(rec, cylinder, head, length, dtype=MFM_TRACK_DTYPE):
    """Summarise decoded sector records in a track row."""
    row = np.zeros(1, dtype)
    row["cylinder"], row["head"], row["bytes"] = cylinder, head, length
    row["records"], row["expected"] = len(rec), mfm.SECTORS
    row["kind"] = TrackKind.FORMATTED if len(rec) else TrackKind.UNFORMATTED
    has_id = rec["id_pos"] >= 0
    home = has_id & rec["id_ok"] & ((rec["flags"] & mfm.Flag.FOREIGN) == 0)
    found = np.unique(rec["r"][home])
    row["sectors"], row["missing"] = len(found), mfm.SECTORS - len(found)
    row["ok"] = len(np.unique(rec["r"][home & (rec["error"] == SectorError.OK)]))
    row["no_id"] = np.count_nonzero(~has_id)
    for name, err in _MFM_ERRORS:
        row[name] = np.count_nonzero(rec["error"] == err)
    for name, flag in _MFM_FLAGS:
        row[name] = np.count_nonzero(rec["flags"] & flag)
    return row


def mfm_stats(disk, progress=False):
    """``(tracks, sectors)`` of every track of an :class:`MfmDisk` by cylinder and head:
    :data:`MFM_TRACK_DTYPE` rows and :data:`MFM_SECTOR_DTYPE` records."""
    return _survey(
        sorted(disk.tracks.items()),
        lambda k, t: mfm_track_stats(t.data, t.flags, *k),
        (MFM_TRACK_DTYPE, MFM_SECTOR_DTYPE),
        progress,
    )
