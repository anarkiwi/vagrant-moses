"""1581 capture records (Read Track revolutions or Read Address ID lists), their
versioned npz form, and :class:`MfmDisk`, their decoded tracks by ``(cylinder, head)``
(not the drive's :class:`vagrant_moses.drive.MfmDisk` media).
"""

import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

from . import d81, disks, imd, mfm
from .sector import SectorError

VERSION = 1
MAGIC = "nybulah_mfm"
#: The WD1772 status CRC error bit (``wd1772.CRCE``), here without the native core.
ST_CRC = 0x08


_ARRAYS = {
    "data": (np.uint8, (0,)),
    "rev_offsets": (np.int64, (1,)),
    "rev_start_us": (np.float64, (0,)),
    "rev_end_us": (np.float64, (0,)),
    "rev_status": (np.uint8, (0,)),
    "ids": (np.uint8, (0, 6)),
    "id_status": (np.uint8, (0,)),
    "id_us": (np.float64, (0,)),
    "index_us": (np.float64, (0,)),
}


def decode_ids(ids, status, us, index_us=None, cylinder=None, side=None):
    """Read Address results (six ID bytes, WD1772 status, time in us) as records.

    Positions count :data:`mfm.BYTE_US` bytes from the first index edge; with no
    data field read the error is 27 or OK, from the CRC status bit.
    """
    ids = np.asarray(ids, np.uint8).reshape(-1, 6)
    status = np.asarray(status, np.uint8)
    us = np.asarray(us, np.float64)
    t0 = index_us[0] if index_us is not None and len(index_us) else 0.0
    rec = np.zeros(len(ids), mfm.SECTOR_DTYPE)
    for i, name in enumerate("chrn"):
        rec[name] = ids[:, i]
    rec["id_ok"] = (status & ST_CRC) == 0
    rec["id_pos"] = np.round((us - t0) / mfm.BYTE_US)
    rec["time_us"] = us
    rec["data_pos"], rec["split"], rec["gap"], rec["gap_std"] = -1, -1, -1, -1
    rec["size"] = mfm.sector_size(rec["n"])
    rec["error"] = np.where(rec["id_ok"], SectorError.OK, SectorError.HEADER_CHECKSUM)
    odd = np.where(rec["n"] != mfm.SIZE_CODE, mfm.Flag.ODD_SIZE, 0)
    rec["flags"] = odd | mfm.layout_flags(rec, np.ones(len(rec), bool), cylinder, side)
    return mfm.MfmTrack(rec, np.zeros(0, np.uint8), mfm.TRACK_BYTES)


class MfmCapture:
    """One capture of one track; ``kind`` "track" or "ids", ``head`` physical (1 - PA0).

    Read Track bytes of every revolution are concatenated in ``data`` and cut by
    ``rev_offsets``; Read Address results are ``ids`` ``(n, 6)``, ``id_status``, ``id_us``.
    """

    def __init__(self, kind, cylinder, head, side_select=None, meta=None, **arrays):
        if kind not in ("track", "ids"):
            raise ValueError(f"capture kind {kind!r}")
        if side_select is not None and side_select != mfm.head_side(head):
            raise ValueError(f"side_select {side_select} on head {head}")
        unknown = set(arrays) - set(_ARRAYS)
        if unknown:
            raise TypeError(f"unknown capture fields {sorted(unknown)}")
        self.kind, self.cylinder, self.head = kind, int(cylinder), int(head)
        self.meta = dict(meta or {})
        self.arrays = {
            name: np.asarray(arrays.get(name, np.zeros(shape)), dtype)
            for name, (dtype, shape) in _ARRAYS.items()
        }
        self.arrays["ids"] = self.arrays["ids"].reshape(-1, 6)

    def __getattr__(self, name):
        arrays = self.__dict__.get("arrays", {})
        if name in arrays:
            return arrays[name]
        raise AttributeError(name)

    @property
    def side_select(self):
        """CIA PA0 while capturing: the ID side H of a 1581 track on this head."""
        return mfm.head_side(self.head)

    @property
    def key(self):
        """``(cylinder, head)``."""
        return (self.cylinder, self.head)

    def revolutions(self):
        """Read Track bytes of each revolution."""
        cuts = self.rev_offsets
        return [self.data[a:b] for a, b in zip(cuts[:-1], cuts[1:])]

    def decode(self):
        """:class:`mfm.MfmTrack` per revolution, or one of the ID list."""
        args = {"cylinder": self.cylinder, "side": self.side_select}
        if self.kind == "ids":
            return [
                decode_ids(self.ids, self.id_status, self.id_us, self.index_us, **args)
            ]
        return [mfm.decode_track(rev, **args) for rev in self.revolutions()]

    @classmethod
    def from_media(cls, key, data, **meta):
        """One revolution of media bytes as a Read Track capture."""
        data = np.asarray(data, np.uint8)
        return cls("track", *key, meta=meta, data=data, rev_offsets=[0, len(data)])


def _record(prefix, cap):
    out = {f"{prefix}{name}": array for name, array in cap.arrays.items()}
    out[f"{prefix}head"] = np.array([cap.kind, json.dumps(cap.meta)])
    out[f"{prefix}geometry"] = np.array([cap.cylinder, cap.head], np.int64)
    return out


def save_captures(path, captures):
    """Write capture records into one npz."""
    arrays = {MAGIC: np.array([VERSION, len(captures)], np.int64)}
    for i, cap in enumerate(captures):
        arrays.update(_record(f"r{i}_", cap))
    with open(path, "wb") as fh:
        np.savez_compressed(fh, **arrays)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        if MAGIC not in z.files:
            return None
        version, count = (int(v) for v in np.asarray(z[MAGIC]))
        if version > VERSION:
            raise ValueError(f"{path}: capture version {version} > {VERSION}")
        out = []
        for i in range(count):
            p = f"r{i}_"
            kind, meta = (str(v) for v in np.asarray(z[f"{p}head"]))
            cyl, head = (int(v) for v in np.asarray(z[f"{p}geometry"]))
            arrays = {name: z[p + name] for name in _ARRAYS}
            out.append(MfmCapture(kind, cyl, head, meta=json.loads(meta), **arrays))
        return out


def load_captures(path):
    """Capture records of an npz, or of every capture npz in a directory; None if
    ``path`` holds none."""
    path = pathlib.Path(path)
    if path.is_dir():
        found = [_load_npz(p) for p in sorted(path.glob("*.npz"))]
        found = [c for c in found if c]
        return [c for caps in found for c in caps] or None
    if path.suffix.lower() != ".npz":
        return None
    return _load_npz(path)


@dataclass
class MfmDisk:
    """Captures of a 1581 disk by ``(cylinder, head)``, and their decodes.

    ``tracks`` holds Read Track (or media) revolutions, ``ids`` Read Address
    lists; ``circular`` media decode as whole revolutions with missing clocks.
    """

    kind: str
    captures: list
    tracks: dict = field(default_factory=dict)
    ids: dict = field(default_factory=dict)
    source: object = None

    @classmethod
    def from_captures(cls, captures, kind="capture", source=None):
        disk = cls(kind, list(captures), source=source)
        for cap in disk.captures:
            target = disk.ids if cap.kind == "ids" else disk.tracks
            target.setdefault(cap.key, []).extend(cap.decode())
        return disk

    @classmethod
    def from_media(cls, kind, media, source=None):
        """Disk of media ``{(cylinder, head): (data, mark)}``, one revolution each."""
        disk = cls(kind, [], source=source)
        for key, (data, mark) in sorted(media.items()):
            disk.captures.append(MfmCapture.from_media(key, data, source=kind))
            side = mfm.head_side(key[1])
            disk.tracks[key] = [
                mfm.decode_track(data, mark, True, cylinder=key[0], side=side)
            ]
        return disk

    def decodes(self):
        """Every decode by key, Read Track and Read Address together."""
        keys = sorted(set(self.tracks) | set(self.ids))
        return {k: self.tracks.get(k, []) + self.ids.get(k, []) for k in keys}


def load_disk(path, progress=False):
    """:class:`MfmDisk` of a D81, IMD or capture npz/directory; None otherwise."""
    path = pathlib.Path(path)
    captures = load_captures(path)
    if captures:
        return MfmDisk.from_captures(captures, source=path)
    if path.is_dir():
        return None
    head = path.read_bytes()
    try:
        kind = disks.sniff(head)
    except ValueError:
        return None
    if kind not in disks.MFM_KINDS:
        return None
    _, image = disks.parse(head, kind)
    return from_image(kind, image, progress)


def from_image(kind, image, progress=False):
    """Decode D81 or IMD for analysis, retaining the source rate and oversized layouts."""
    if kind == "imd":
        return MfmDisk.from_media("imd", imd.to_tracks(image, analysis=True), image)
    return MfmDisk.from_media("d81", d81.to_tracks(image, progress), image)


def _mode_rows(rows):
    """Per column, the most common value among the rows (first on ties)."""
    mode = rows[0].copy()
    changed = np.any(rows != mode, axis=0)
    col = np.arange(changed.sum())
    codes = col * 256 + rows[:, changed]
    counts = np.bincount(codes.ravel())
    mode[changed] = rows[np.argmax(counts[codes], axis=0), changed]
    return mode


AGREE_DTYPE = np.dtype(
    [
        ("c", "u1"),
        ("h", "u1"),
        ("r", "u1"),
        ("copy", "<i4"),
        ("reads", "<i4"),
        ("ok", "<i4"),
        ("variants", "<i4"),
        ("stable", "?"),
    ]
)
WEAK_DTYPE = np.dtype(
    [
        ("c", "u1"),
        ("h", "u1"),
        ("r", "u1"),
        ("copy", "<i4"),
        ("rev", "<i4"),
        ("record", "<i4"),
        ("start", "<i4"),
        ("end", "<i4"),
    ]
)


def _reads(tracks):
    """``{(c, h, r, copy): [(rev, record)]}`` of the good IDs of every revolution;
    ``copy`` numbers a revolution's IDs of one (C, H, R) in rotational order."""
    out = {}
    for rev, track in enumerate(tracks):
        rec = track.sectors
        good = np.flatnonzero(rec["id_ok"] & (rec["id_pos"] >= 0))
        seen = {}
        for i in good[np.argsort(rec["id_pos"][good], kind="stable")]:
            chr_ = (int(rec["c"][i]), int(rec["h"][i]), int(rec["r"][i]))
            seen[chr_] = seen.get(chr_, -1) + 1
            out.setdefault((*chr_, seen[chr_]), []).append((rev, int(i)))
    return out


def _weak(tracks, key, reads):
    """Distinct contents of whole same-size payloads and their minority byte runs."""
    whole = [
        (rev, i, tracks[rev].payload(i))
        for rev, i in reads
        if not tracks[rev].sectors["flags"][i] & mfm.Flag.TRUNCATED
    ]
    size = max((len(p) for _, _, p in whole), default=0)
    whole = [w for w in whole if size and len(w[2]) == size]
    variants = len({p.tobytes() for _, _, p in whole})
    if variants < 2:
        return variants, []
    rows = np.stack([p for _, _, p in whole])
    differ = rows != _mode_rows(rows)
    return variants, [
        (*key, rev, i, s, s + length)
        for (rev, i, _), row in zip(whole, differ)
        for s, length in disks.weak_spans(row)
    ]


def compare_revolutions(tracks):
    """Agreement of each good ID's sector over revolutions, and weak byte runs.

    ``agree`` per (C, H, R) and copy: revolutions read, error-free reads, distinct data and
    stability. ``weak``: payload runs differing from the per-byte mode (first read wins ties).
    Offsets are half-open and relative to the sector payload.
    """
    reads = _reads(tracks)
    agree = np.zeros(len(reads), AGREE_DTYPE)
    weak = []
    for j, key in enumerate(sorted(reads)):
        errors = [int(tracks[rev].sectors["error"][i]) for rev, i in reads[key]]
        revs = len({rev for rev, _ in reads[key]})
        variants, found = _weak(tracks, key, reads[key])
        weak += found
        stable = revs == len(tracks) and len(set(errors)) == 1 and variants <= 1
        agree[j] = (*key, revs, errors.count(SectorError.OK), variants, stable)
    return agree, np.array(weak, WEAK_DTYPE)
