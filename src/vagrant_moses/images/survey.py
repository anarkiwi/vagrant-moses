"""Per-track features of one disk image: the measurements a disk map and nybulah's
corpus survey are built on.

:func:`measure_image` picks each track's best revolution, parses it
(:func:`.regions.parse`) and fills one ``TRACK_DTYPE`` row per track.
"""

from dataclasses import dataclass

import numpy as np

from .cycle import TrackKind, lag_window
from .g64 import SIDE1
from .gcr import (
    bits_per_revolution,
    decode_bits,
    runs_of_ones,
    sectors_per_track,
    speed_zone,
)
from .image import SIDE1_TRACK_BASE, best_revolution
from .regions import (
    HEADER_BITS,
    ROTATION_CLASS,
    Block,
    agreement,
    canonical,
    headers_ok,
    longest_chain,
    parse,
    windows,
)
from .sector import DATA_ID, HEADER_GCR_BYTES, SectorError, decode_track

NIB_KINDS = {"nib", "nbz", "nb2"}
BAM_TRACK = 18
MAX_TRACK = 42
BAM_ID = slice(0xA2, 0xA4)
ERROR_CODES = 16
TRACK_DTYPE = np.dtype(
    [
        ("image", "<i4"),
        ("key", "<u2"),
        ("halftrack", "u1"),
        ("side", "u1"),
        ("density", "u1"),
        ("zone", "i1"),
        ("std_zone", "i1"),
        ("zones", "u1"),
        ("captures", "u1"),
        ("nbits", "<i4"),
        ("kind", "i1"),
        ("cycle_len", "<i4"),
        ("cycle_z", "<f4"),
        ("cycle_match", "<f4"),
        ("nominal", "<f4"),
        ("in_window", "?"),
        ("hdr_period", "<i4"),
        ("hdr_period_n", "<i2"),
        ("hdr_period_spread", "<i4"),
        ("rev_len", "<i4"),
        ("n_sync", "<i2"),
        ("sync_frac", "<f4"),
        ("sync_min", "<i4"),
        ("sync_max", "<i4"),
        ("zero_runs", "<i4"),
        ("zero_frac", "<f4"),
        ("zero_max", "<i4"),
        ("bad_span", "<i4"),
        ("n_hdr", "<i2"),
        ("n_hdr_bad", "<i2"),
        ("hdr_track", "<i2"),
        ("hdr_track_frac", "<f4"),
        ("n_sect", "<i2"),
        ("n_sect_cap", "<i2"),
        ("n_dupe", "<i2"),
        ("sect_max", "<i2"),
        ("n_extra", "<i2"),
        ("n_id_var", "<i2"),
        ("id_mis", "<i2"),
        ("n_data", "<i2"),
        ("n_data_nonstd", "<i2"),
        ("n_dataid_var", "<i2"),
        ("n_gcr_payload", "<i2"),
        ("n_gcr_tail", "<i2"),
        ("errors", "u1", (ERROR_CODES,)),
        ("errors_cap", "u1", (ERROR_CODES,)),
        ("gap_bytes", "<i4"),
        ("gap_entropy", "<f4"),
        ("gap_top", "<i2"),
        ("gap_top_frac", "<f4"),
        ("sim_half", "<f4"),
        ("sim_half_z", "<f4"),
        ("sim_next", "<f4"),
        ("sim_next_z", "<f4"),
        ("mp_disagree", "<f4"),
        ("mp_span", "<i4"),
        ("pair_agree", "<f4"),
        ("pair_len", "<i4"),
    ]
)
SPAN_FIELDS = {"sync": ("len",), "gap": ("len", "after", "top", "hits")}
SPAN_TYPES = {"sync": (np.int32,), "gap": (np.int32, np.uint8, np.int16, np.int16)}
GAP_FIELDS = ("gap_bytes", "gap_entropy", "gap_top", "gap_top_frac")


def linear_headers(bits):
    """Positions (sync ends) and bytes of the valid headers of a linear capture.

    Bit 0 counts as a sync end: captures usually start just after a sync.
    """
    starts, lengths = runs_of_ones(bits)
    ends = np.concatenate(([0], starts + lengths))
    ends = ends[ends + HEADER_BITS <= len(bits)]
    if len(ends) == 0:
        return ends, np.zeros((0, HEADER_GCR_BYTES * 4 // 5), np.uint8)
    hdr, valid = decode_bits(windows(bits, ends, HEADER_BITS))
    ok = headers_ok(hdr, valid)
    return ends[ok], hdr[ok]


def header_period(pos, hdr, nominal):
    """Revolution length from repeats of identical headers in a linear capture.

    Returns ``(median bits, repeats used, spread)``; repeats are kept within
    half a nominal revolution of ``nominal``. ``(-1, 0, 0)`` when none repeat.
    """
    keys = (hdr[:, 1:6].astype(np.int64) << (8 * np.arange(5))).sum(axis=1)
    order = np.lexsort((pos, keys))
    keys, pos = keys[order], pos[order]
    gaps = np.diff(pos)[keys[1:] == keys[:-1]]
    gaps = gaps[np.abs(gaps - nominal) < nominal / 2]
    if len(gaps) == 0:
        return -1, 0, 0
    return int(np.median(gaps)), len(gaps), int(np.ptp(gaps))


def _sectors(good):
    """Sector numbers of the headers carrying the most common track number."""
    if len(good) == 0:
        return np.zeros(0, np.uint8), -1
    mode = int(np.bincount(good[:, 3]).argmax())
    return good[good[:, 3] == mode, 2], mode


def _gap_stats(rev):
    """Whole gap bytes: count, entropy (bits/byte), and the dominant rotation
    class and its share (independent of bit framing)."""
    gap = rev.gaps.bytes
    if len(gap) == 0:
        return 0, 0.0, -1, 0.0
    hist = np.bincount(gap, minlength=256)
    p = hist[hist > 0] / len(gap)
    classes = np.bincount(ROTATION_CLASS[gap], minlength=256)
    top = int(np.argmax(classes))
    return len(gap), float(-(p * np.log2(p)).sum()), top, classes[top] / len(gap)


def zone_track(key):
    """Whole track number whose standard zone and sector count apply."""
    return (key & ~SIDE1) // 2


def physical_track(key):
    """Track number carried by the headers of a key's track (side 1 from 36)."""
    half = key & ~SIDE1
    return half // 2 + (SIDE1_TRACK_BASE if key & SIDE1 else 0)


def _header_features(row, rev, key, disk_id):
    hdr, valid = rev.hdr, rev.valid
    ok = headers_ok(hdr, valid)
    is_hdr = rev.block_kind == Block.HEADER
    good = hdr[ok]
    row["n_hdr"] = len(good)
    row["n_hdr_bad"] = int((is_hdr & valid[:, :6].all(axis=1) & ~ok).sum())
    if len(good):
        sectors, row["hdr_track"] = _sectors(good)
        row["hdr_track_frac"] = float((good[:, 3] == physical_track(key)).mean())
        unique = np.unique(sectors)
        row["n_sect"], row["n_dupe"] = len(unique), len(sectors) - len(unique)
        row["sect_max"] = int(unique.max())
        row["n_extra"] = int((unique >= sectors_per_track(zone_track(key))).sum())
        ids = good[:, 5].astype(np.int32) << 8 | good[:, 4]
        row["n_id_var"] = len(np.unique(ids))
        row["id_mis"] = int((ids != disk_id).sum()) if disk_id >= 0 else 0
    nxt = np.roll(np.arange(len(hdr)), -1)
    row["n_data"] = int(((hdr[:, 0] == DATA_ID) & valid[:, 0]).sum())
    follow = ok & ~is_hdr[nxt] & valid[nxt, 0]
    marks = hdr[nxt[follow], 0]
    row["n_data_nonstd"] = int((marks != DATA_ID).sum())
    row["n_dataid_var"] = len(np.unique(marks))


def _set(row, names, values):
    for name, value in zip(names, values):
        row[name] = value


def _run_features(row, rev):
    """Sync and illegal-GCR (three or more zero cells) run statistics."""
    n, lengths, zs, zl = rev.n, rev.sync_len, rev.zero_start, rev.zero_len
    row["rev_len"], row["n_sync"] = n, len(lengths)
    row["sync_frac"] = lengths.sum() / max(n, 1)
    row["sync_min"] = lengths.min() if len(lengths) else 0
    row["sync_max"] = lengths.max() if len(lengths) else 0
    row["zero_runs"], row["zero_frac"] = len(zs), zl.sum() / max(n, 1)
    row["zero_max"] = zl.max() if len(zl) else 0
    row["bad_span"] = longest_chain(zs, zs + zl)


def _data_gcr(row, rev):
    """Data blocks with invalid GCR in marker, payload or checksum, or only after it."""
    marked = rev.valid[rev.data.index, 0]
    payload, whole = rev.data.payload[marked], rev.data.whole[marked]
    row["n_gcr_payload"] = (~payload).sum()
    row["n_gcr_tail"] = (payload & ~whole).sum()


def _rev_features(row, rev, key, disk_id):
    """Sync, illegal-GCR, header, sector and gap features of a parsed revolution."""
    _run_features(row, rev)
    if rev.killer:
        return
    if len(rev.sync_len):
        _header_features(row, rev, key, disk_id)
        _data_gcr(row, rev)
    _set(row, GAP_FIELDS, _gap_stats(rev))
    if len(rev.sync_len) and _decodable(key):
        decoded = decode_track(rev.bits, *_decode_args(key, disk_id))
        row["errors"] = np.bincount(decoded.errors, minlength=ERROR_CODES)


def _decodable(key):
    return not key & 1 and zone_track(key) <= MAX_TRACK


def _decode_args(key, disk_id):
    disk_id = None if disk_id < 0 else bytes([disk_id >> 8, disk_id & 0xFF])
    return physical_track(key), disk_id, sectors_per_track(zone_track(key))


def _capture_features(row, caps, cap, cycle, key, disk_id):
    half = key & ~SIDE1
    speed = np.asarray(cap.speed) if cap.speed is not None else np.zeros(0)
    row["key"], row["halftrack"], row["side"] = key, half, int(bool(key & SIDE1))
    row["zone"], row["std_zone"] = cap.zone, speed_zone(half // 2)
    row["zones"] = len(np.unique(speed)) if speed.size > 1 else 1
    row["captures"], row["nbits"] = len(caps), len(cap.bits)
    row["kind"], row["cycle_len"] = cycle.kind, cycle.length
    row["cycle_z"], row["cycle_match"] = cycle.z, cycle.match
    row["nominal"] = bits_per_revolution(cap.zone)
    lo, hi = lag_window(cap.zone)
    row["in_window"] = lo <= cycle.length <= hi
    if _decodable(key) and len(cap.bits):
        errors = decode_track(cap.bits, *_decode_args(key, disk_id)).errors
        row["errors_cap"] = np.bincount(errors, minlength=ERROR_CODES)
    if cap.circular:
        row["n_sect_cap"] = row["n_sect"]
        return
    pos, good = linear_headers(cap.bits)
    row["hdr_period"], row["hdr_period_n"], row["hdr_period_spread"] = header_period(
        pos, good, row["nominal"]
    )
    row["n_sect_cap"] = len(np.unique(_sectors(good)[0]))


def _multipass(row, others, ref):
    """Disagreement of the other captures with the chosen revolution."""
    worst, span = [], 0
    for cap in others:
        agree, _, _, miss = agreement(ref, canonical(cap.bits))
        worst.append(1 - agree)
        hits = np.flatnonzero(miss)
        span = max(span, longest_chain(hits, hits + 1))
    row["mp_disagree"], row["mp_span"] = float(np.median(worst)), span


def disk_ids(revs):
    """``(format ID, BAM ID)`` as 16-bit values from track 18 sector 0, -1 if unread.

    ``revs`` maps track keys to ``(capture, revolution bits, ...)``.
    """
    if BAM_TRACK * 2 not in revs:
        return -1, -1
    decoded = decode_track(revs[BAM_TRACK * 2][1], BAM_TRACK)
    if decoded.errors[0] != SectorError.OK:
        return -1, -1
    fmt = int(decoded.ids[0, 0]) << 8 | int(decoded.ids[0, 1])
    bam = decoded.data[0, BAM_ID]
    return fmt, int(bam[0]) << 8 | int(bam[1])


def fast_size(n):
    """Smallest 5-smooth integer (2^a 3^b 5^c) of at least ``n``: a fast FFT length."""
    best, p5 = 1 << max(int(n - 1).bit_length(), 0), 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p235 = p35 << max(int(-(-n // p35) - 1).bit_length(), 0)
            best = min(best, p235)
            p35 *= 3
        p5 *= 5
    return best


class Spectra:
    """Best circular alignments between many tracks, each spectrum computed once.

    The longer track of a pair is the circular reference; the shorter one is
    slid over it whole. One FFT size per set keeps every spectrum reusable.
    """

    def __init__(self, tracks):
        self.tracks = {k: np.asarray(v, np.uint8) for k, v in tracks.items()}
        self.size = fast_size(
            3 * max((len(v) for v in self.tracks.values()), default=1)
        )
        self._ref, self._probe = {}, {}

    def _spectrum(self, cache, key, tiles):
        if key not in cache:
            signal = 2.0 * np.tile(self.tracks[key], tiles) - 1
            spec = np.fft.rfft(signal, self.size)
            cache[key] = spec if tiles == 2 else np.conj(spec)
        return cache[key]

    def agreement(self, a, b):
        """``(fraction of agreeing bits, z above chance)`` at the best alignment."""
        long, short = (a, b) if len(self.tracks[a]) >= len(self.tracks[b]) else (b, a)
        ref, probe = self.tracks[long], self.tracks[short]
        n = len(probe)
        if n == 0:
            return np.nan, np.nan
        spec = self._spectrum(self._ref, long, 2) * self._spectrum(
            self._probe, short, 1
        )
        corr = np.fft.irfft(spec, self.size)[: len(ref)].max()
        agree = (n + corr) / (2 * n)
        p, q = ref.mean(), probe.mean()
        chance = p * q + (1 - p) * (1 - q)
        z = (agree - chance) * np.sqrt(n / max(chance * (1 - chance), 1e-12))
        return float(agree), float(z)


def _similar(spectra, kinds, key, other):
    if other not in kinds or TrackKind.KILLER in (kinds[key], kinds[other]):
        return np.nan, np.nan
    return spectra.agreement(key, other)


def _density(image):
    if image.kind not in NIB_KINDS:
        return {}
    return {e.halftrack: e.density for e in image.source.entries}


def _compare(row, key, canon, kinds, pair):
    """Neighbour and paired-image similarity of one track's revolution."""
    row["sim_half"], row["sim_half_z"] = _similar(canon, kinds, key, key + 1)
    row["sim_next"], row["sim_next_z"] = _similar(canon, kinds, key, key + 2)
    if pair is not None and key in pair.tracks:
        bits = pair.tracks[key][0].bits
        row["pair_agree"] = agreement(canonical(bits), canon.tracks[key])[0]
        row["pair_len"] = len(bits)


def _track(row, caps, key, best, rev, disk_id):
    cap, _, cycle = best
    _rev_features(row, rev, key, disk_id)
    _capture_features(row, caps, cap, cycle, key, disk_id)
    others = [c for c in caps if c is not cap]
    if others:
        _multipass(row, others, canonical(rev.bits))


def spans(revs):
    """Per-sync and per-gap columns of parsed revolutions, with each one's row."""
    syncs = [r.sync_len for r in revs]
    gaps = [(r.gaps.length, r.gap_after, *r.gap_classes()) for r in revs]
    out = {}
    for prefix, cols in (("sync", [(s,) for s in syncs]), ("gap", gaps)):
        counts = [len(c[0]) for c in cols]
        out[f"{prefix}_row"] = np.repeat(np.arange(len(cols)), counts).astype(np.int32)
        for name, dtype, *parts in zip(SPAN_FIELDS[prefix], SPAN_TYPES[prefix], *cols):
            out[f"{prefix}_{name}"] = np.concatenate(
                [np.zeros(0, dtype), *parts]
            ).astype(dtype)
    return out


@dataclass
class Measured:
    """Measurements of one image: rows, each track's revolution and its parse, disk IDs."""

    rows: np.ndarray
    best: dict
    parsed: dict
    ids: tuple

    def spans(self):
        """Per-sync and per-gap columns (see :func:`spans`)."""
        return spans([self.parsed[k] for k in sorted(self.parsed)])


def measure_image(image, pair=None, revolution=best_revolution):
    """:class:`Measured` of a :class:`~.image.DiskImage`.

    ``pair`` is a G64/G71 image of the same disk to compare against;
    ``revolution(captures, key)`` returns the ``(capture, bits, cycle)`` measured.
    """
    keys = sorted(image.tracks)
    revs = {k: revolution(image.tracks[k], k) for k in keys}
    parsed = {k: parse(r[1]) for k, r in revs.items()}
    ids = disk_ids(revs)
    canon = Spectra({k: canonical(r[1]) for k, r in revs.items()})
    kinds = {k: r[2].kind for k, r in revs.items()}
    density = _density(image)
    rows = _empty_rows(len(keys))
    for i, key in enumerate(keys):
        rows[i]["density"] = density.get(key, revs[key][0].zone)
        _track(rows[i], image.tracks[key], key, revs[key], parsed[key], ids[0])
        _compare(rows[i], key, canon, kinds, pair)
    return Measured(rows, revs, parsed, ids)


def _empty_rows(n):
    """Feature rows with every measurement marked absent (nan or -1)."""
    rows = np.zeros(n, TRACK_DTYPE)
    for name in TRACK_DTYPE.names[1:]:
        if TRACK_DTYPE[name].kind == "f":
            rows[name] = np.nan
    rows[["hdr_track", "sect_max", "gap_top", "mp_span", "pair_len"]] = (-1,) * 5
    return rows
