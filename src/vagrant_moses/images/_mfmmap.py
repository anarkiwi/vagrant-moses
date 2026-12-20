"""Track and field classifications for 1581 media."""

import numpy as np
from tqdm import tqdm

from ..drive import MfmDisk, MARK, WEAK
from . import imd, mfm, mfmcap, stats
from .diskmap import Cls, DiskMap, Kind, REGION_DTYPE, Stability, _rows

_TRACK = np.dtype(
    stats.MFM_TRACK_DTYPE.descr
    + [
        ("rev_len", "i4"),
        ("mode", "i2"),
        ("bit_rate", "f8"),
        ("interleave", "?"),
        ("extra", "i4"),
        ("rnf", "i4"),
        ("standard", "?"),
    ]
)


def is_mfm(image):
    return isinstance(image, (MfmDisk, mfmcap.MfmDisk, imd.Imd))


def _fields(track, row, limits):
    rec = track.sectors
    n = max(1, track.n)
    intervals = []

    def add(start, length, kind, detail):
        start, length, kind, detail = np.broadcast_arrays(start, length, kind, detail)
        bit = (start.ravel() % n) * 8
        intervals.append(
            _rows(
                bit,
                bit + 8 * np.minimum(n, length.ravel()),
                kind.ravel(),
                detail.ravel(),
            )
        )

    def whole(kind, detail=0):
        add(0, n, kind, detail)

    whole(Kind.GAP if len(rec) else Kind.UNFORMATTED)
    if row["mode"] != limits["mode"] or row["bit_rate"] != limits["bit_rate"]:
        whole(Kind.ZONE, row["mode"])
    ids = rec[rec["id_pos"] >= 0]
    home = ids["id_ok"] & ((ids["flags"] & mfm.Flag.FOREIGN) == 0)
    numbers = ids["r"][home].astype(np.int64)
    missing = np.setdiff1d(
        np.arange(mfm.FIRST_SECTOR, mfm.FIRST_SECTOR + mfm.SECTORS), numbers
    )
    row["extra"] = len(ids) - row["sectors"] - row["bad_id"]
    row["rnf"] = row["missing"] + row["no_data"]
    if len(missing):
        whole(Kind.ID_MISSING, missing)
    if len(numbers) == mfm.SECTORS and not len(missing):
        row["interleave"] = np.any(
            (np.roll(numbers, -1) - numbers) % mfm.SECTORS != limits["interleave"]
        )
        if row["interleave"]:
            whole(Kind.INTERLEAVE)
    flags = ids["flags"]
    kind = np.select(
        [
            ~ids["id_ok"],
            (flags & mfm.Flag.FOREIGN) != 0,
            (flags & mfm.Flag.DUPLICATE) != 0,
            ids["data_pos"] < 0,
        ],
        [Kind.HDR_CHECKSUM, Kind.HDR_SECTOR, Kind.HDR_DUPLICATE, Kind.ID_NO_DATA],
        Kind.HEADER,
    )
    add(ids["id_pos"], mfm.ID_BYTES, kind, ids["r"])
    odd = ids[(flags & mfm.Flag.ODD_SIZE) != 0]
    add(odd["id_pos"], mfm.ID_BYTES, Kind.DATA_SIZE, odd["n"])
    data = rec[rec["data_pos"] >= 0]
    kind = np.select(
        [data["id_pos"] < 0, ~data["data_ok"], (data["flags"] & mfm.Flag.DELETED) != 0],
        [Kind.DATA_ORPHAN, Kind.DATA_CHECKSUM, Kind.DATA_DELETED],
        Kind.DATA,
    )
    add(data["data_pos"], data["size"] + 3, kind, data["r"])

    gap = rec["gap"]
    split = rec["split"]
    first = np.where(rec["id_pos"] >= 0, rec["id_pos"], rec["data_pos"])

    def gaps(end, length, expected, valid):
        delta = length - expected
        off = valid & (np.abs(delta) > limits["gap_slip"])
        size = np.maximum(length[off], 1)
        add(
            end[off] - mfm.SYNC_MARKS - size,
            size,
            np.where(delta[off] > 0, Kind.GAP_LONG, Kind.GAP_SHORT),
            length[off],
        )
        return off

    before = gaps(first, gap, rec["gap_std"], rec["gap_std"] >= 0)
    between = gaps(rec["data_pos"], split, mfm.GAP_AFTER_ID, split >= 0)
    row["odd_gap"] = np.count_nonzero(before | between)
    return np.concatenate(intervals)


def mfm_map(image, bins, thresholds, progress):
    if isinstance(image, imd.Imd):
        image = mfmcap.from_image("imd", image)
    media = isinstance(image, MfmDisk)
    modes = {}
    if not media and isinstance(image.source, imd.Imd):
        modes = {(t.cylinder, t.head): t.mode for t in image.source.tracks}
    keys = sorted(image.tracks)
    rows = np.zeros(len(keys), _TRACK)
    revs = np.ones(len(keys), np.int64)
    regions = []
    for i, key in enumerate(
        tqdm(keys, desc="MFM map", unit="trk", disable=not progress)
    ):
        source = image.tracks[key]
        if media:
            tracks = [
                mfm.decode_track(
                    source.data,
                    source.flags & MARK,
                    True,
                    key[0],
                    mfm.head_side(key[1]),
                )
            ]
        else:
            tracks = source
        revs[i] = len(tracks)
        mode = modes.get(key, imd.MODE_MFM_250)
        standard = True
        for rev, track in enumerate(tracks):
            row = stats.mfm_summary(track.sectors, *key, track.n, _TRACK)[0]
            row["rev_len"], row["mode"] = track.n * 8, mode
            row["bit_rate"] = track.n * 8 * (image.rpm if media else mfm.RPM) / 60
            if key in modes and mode in range(6):
                row["bit_rate"] = (500000, 300000, 250000)[mode % 3]
            if media:
                row["marks"] = np.count_nonzero(source.flags & MARK)
                row["weak"] = np.count_nonzero(source.flags & WEAK)
            regs = _fields(track, row, thresholds["mfm"])
            regs["track"], regs["rev"] = 2 * key[0] + key[1], rev
            regs["stability"] = Stability.UNCONFIRMED
            if rev == 0:
                rows[i] = row
            elif track.n:
                for name in ("start_bit", "end_bit"):
                    regs[name] = (regs[name].astype(np.int64) * tracks[0].n) // track.n
            standard &= not np.any(regs["cls"] > Cls.STANDARD)
            regions.append(regs)
        rows["standard"][i] = standard
    regions = np.concatenate(regions) if regions else np.zeros(0, REGION_DTYPE)
    indices = np.array([2 * c + h for c, h in keys], np.int64)
    return DiskMap(
        indices, rows, revs, np.ones(len(keys), bool), regions, bins, thresholds
    )
