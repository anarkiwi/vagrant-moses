"""ImageDisk (.IMD) images, from the format chapter of Dave Dunfield's IMD.TXT
(ImageDisk 1.18, chapter 6 "Image file format"), including the suggested 0xFF
per-sector size table extension."""

import datetime
from dataclasses import dataclass

import numpy as np
from retrochipformat import imd as _imd
from retrochipformat import layout

from . import mfm
from .gcr import as_bytes
from .mfm import size_code
from .sector import SectorError

_LAYOUT = layout("imd")
(MAGIC,) = _LAYOUT.root.fields["magic"].allowed
MODE_MFM_250 = _imd.MODES["mfm_250k"]
SIZE_TABLE = _LAYOUT.constant("size_table")
MIN_GAP = 2


@dataclass
class ImdTrack:
    """One track: per sector ID (``r``, ``c``, ``h``), size, data (None when
    unavailable), deleted-data mark and data error."""

    mode: int
    cylinder: int
    head: int
    r: np.ndarray
    c: np.ndarray
    h: np.ndarray
    sizes: np.ndarray
    data: list
    deleted: np.ndarray
    error: np.ndarray

    @property
    def size_code(self):
        """Header size value: the common code, or 0xFF for the size table."""
        sizes = set(self.sizes.tolist())
        if len(sizes) == 1 and sizes <= {*_imd.SIZES}:
            return _imd.SIZES.index(*sizes)
        return SIZE_TABLE


@dataclass
class Imd:
    """ASCII header and comment (everything before the 0x1A) and the tracks."""

    header: bytes
    tracks: list


def default_header(comment="", when=None):
    """``IMD 1.18: dd/mm/yyyy hh:mm:ss`` line and comment."""
    when = when or datetime.datetime.now()
    return f"IMD 1.18: {when:%d/%m/%Y %H:%M:%S}\r\n{comment}".encode("ascii")


def _columns(track):
    """The :class:`ImdTrack` of a track's sectors, its head only bit 0 of the number."""
    head = track.head & 1
    rows = zip(*track.sectors) if track.sectors else ((),) * 7
    r, c, h, sizes, data, deleted, error = rows
    h = [head if value == track.head else value for value in h]
    return ImdTrack(
        track.mode,
        track.cylinder,
        head,
        *(np.array(ids, np.uint8) for ids in (r, c, h)),
        np.array(sizes, np.int64),
        [None if d is None else as_bytes(d).copy() for d in data],
        *(np.array(marks, bool) for marks in (deleted, error)),
    )


def read_imd(buf):
    """Parse an IMD image from bytes."""
    image = _imd.read(buf)
    return Imd(image.header, [_columns(track) for track in image.tracks])


def _sectors(track):
    data = (None if d is None else as_bytes(d).tobytes() for d in track.data)
    ids = (v.tolist() for v in (track.r, track.c, track.h, track.sizes))
    marks = (v.tolist() for v in (track.deleted, track.error))
    return tuple(map(_imd.Sector, *ids, data, *marks))


def write_imd(image):
    """Serialise an IMD; sectors of one repeated byte are written compressed."""
    tracks = (_imd.Track(t.mode, t.cylinder, t.head, _sectors(t)) for t in image.tracks)
    return _imd.write(_imd.Imd(image.header, tuple(tracks)))


def _best(tracks):
    """Best record per good ID over revolutions, in rotational order."""
    best = {}
    for k, track in enumerate(tracks):
        rec = track.sectors
        rank = mfm.rank(rec)
        for i in np.flatnonzero(rec["id_ok"] & (rec["id_pos"] >= 0)):
            key = (int(rec["c"][i]), int(rec["h"][i]), int(rec["r"][i]))
            if key not in best or rank[i] < best[key][0]:
                best[key] = (rank[i], int(rec["id_pos"][i]), k, int(i))
    return sorted(best.values(), key=lambda b: b[1])


def track_from_decodes(key, tracks):
    """:class:`ImdTrack` of the decodes of one ``(cylinder, head)``;
    None without a readable ID. ID CRC errors are left out, as ImageDisk cannot read them.
    """
    chosen = _best(tracks)
    if not chosen:
        return None
    recs = [tracks[k].sectors[i] for _, _, k, i in chosen]
    readable = [r["error"] in (SectorError.OK, SectorError.DATA_CHECKSUM) for r in recs]
    return ImdTrack(
        MODE_MFM_250,
        key[0],
        key[1],
        np.array([r["r"] for r in recs], np.uint8),
        np.array([r["c"] for r in recs], np.uint8),
        np.array([r["h"] for r in recs], np.uint8),
        np.array([mfm.sector_size(r["n"]) for r in recs], np.int64),
        [
            tracks[k].payload(i).copy() if ok else None
            for (_, _, k, i), ok in zip(chosen, readable)
        ],
        np.array([bool(r["flags"] & mfm.Flag.DELETED) for r in recs], bool),
        np.array([r["error"] == SectorError.DATA_CHECKSUM for r in recs], bool),
    )


def from_decodes(decodes, header=None):
    """IMD of decoded tracks ``{(cylinder, head): [MfmTrack, ...]}``."""
    tracks = [track_from_decodes(k, decodes[k]) for k in sorted(decodes)]
    return Imd(header or default_header(), [t for t in tracks if t is not None])


def specs(track, *, analysis=False):
    """:class:`mfm.SectorSpec` layout of an IMD track: data errors as bad CRCs,
    unavailable data as a missing data field, gap3 shrunk (to at least
    :data:`MIN_GAP`, the WD1772 minimum) when the sectors overflow the track."""
    out = [
        mfm.SectorSpec(
            int(track.c[i]),
            int(track.h[i]),
            int(track.r[i]),
            size_code(track.sizes[i]),
            track.data[i],
            deleted=bool(track.deleted[i]),
            bad_data_crc=bool(track.error[i]),
        )
        for i in range(len(track.r))
    ]
    used = mfm.LEAD + sum(
        2 * (mfm.SYNC_ZEROS + mfm.SYNC_MARKS) + mfm.ID_BYTES + mfm.GAP2 + 3 + s
        for s in track.sizes
    )
    room = (mfm.TRACK_BYTES - used) // max(len(out), 1)
    gap3 = min(mfm.GAP3, room)
    if analysis:
        gap3 = max(MIN_GAP, gap3)
    if gap3 < MIN_GAP:
        raise ValueError(f"cylinder {track.cylinder}: sectors exceed the track")
    for spec in out:
        spec.gap3 = gap3
    return out


def to_tracks(image, *, analysis=False):
    """Media ``{(cylinder, head): (data, mark)}`` of an IMD's MFM tracks."""
    out = {}
    for track in image.tracks:
        if not analysis and track.mode != MODE_MFM_250:
            raise ValueError(f"IMD mode {track.mode} is not 250 kbps MFM")
        out[(track.cylinder, track.head)] = mfm.encode_track(
            specs(track, analysis=analysis), allow_long=analysis
        )
    return out
