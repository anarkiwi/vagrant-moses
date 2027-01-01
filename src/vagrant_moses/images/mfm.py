"""1581 MFM tracks as the WD177x reads and writes them.

Sources: WD1772 datasheet (J.L. Guerin edit v1.3: sector length table, Type II/III
commands, status register, MFM format); 1581 DOS 318045-01 (mrout.src ``fmtrk``,
dskint.src ``psetdef``, burstc.src ``nsecks``, msub.src ``trans_ts``/``wdstatus``).
"""

from dataclasses import dataclass, field
from enum import IntFlag

import numpy as np
from numba import njit
from retrochipformat import layout

from .crc import SYNC3, crc16
from .sector import SectorError

_LAYOUT = layout("mfm")
A1, C2 = _LAYOUT.constant("sync"), _LAYOUT.constant("index_sync")
WRITE_A1, WRITE_C2, WRITE_CRC = 0xF5, 0xF6, 0xF7
WRITE_CODES = (WRITE_A1, WRITE_C2, WRITE_CRC)
IDAM, INDEX_AM, DAM, DELETED_DAM = (
    _LAYOUT.values["mark"][k] for k in ("id", "index", "data", "deleted_data")
)
GAP_BYTE = _LAYOUT.constant("gap_byte")
LOGIC_ONES = 0xFF
SYNC_ZEROS, SYNC_MARKS = _LAYOUT.constant("sync_zeros"), _LAYOUT.constant("sync_count")
READ_SYNC = SYNC_MARKS - 1
ID_BYTES = _LAYOUT.records["id"].size
DAM_WINDOW = 43
SPLICE_SLIP = 1


LEAD = 32
GAP2 = _LAYOUT.constant("gap2")
GAP3 = 35
SECTORS = 10
FIRST_SECTOR = 1
SIZE_CODE = 2
SECTOR_BYTES = 128 << SIZE_CODE
BIT_RATE = 250_000
RPM = 300
TRACK_BYTES = BIT_RATE * 60 // RPM // 8
CYLINDERS = 80
LOGICAL_SECTORS = 40
HALF_SECTORS = LOGICAL_SECTORS // 2
LOGICAL_BYTES = 256

GAP_LEAD = LEAD + SYNC_ZEROS
GAP_AFTER_ID = GAP2 + SYNC_ZEROS
GAP_AFTER_DATA = GAP3 + SYNC_ZEROS
BYTE_US = 8 * 1_000_000 // BIT_RATE

_ID, _DATA, _INDEX = 1, 2, 3


class Flag(IntFlag):
    """Sector record flags beside the error byte."""

    DELETED = 1
    ODD_SIZE = 2
    DUPLICATE = 4
    FOREIGN = 8
    TRUNCATED = 16
    GAP = 32


SECTOR_DTYPE = np.dtype(
    [
        ("id_pos", "<i8"),
        ("c", "u1"),
        ("h", "u1"),
        ("r", "u1"),
        ("n", "u1"),
        ("id_ok", "?"),
        ("data_pos", "<i8"),
        ("dam", "u1"),
        ("size", "<i4"),
        ("data_ok", "?"),
        ("gap", "<i4"),
        ("gap_std", "<i4"),
        ("split", "<i4"),
        ("error", "u1"),
        ("flags", "u1"),
        ("time_us", "<f8"),
    ]
)


def sector_size(n):
    """Data bytes for size code ``n``; only its low two bits count (datasheet table)."""
    return 128 << (np.asarray(n, np.int64) & 3)


def size_code(size):
    """Size code of a 128/256/512/1024-byte sector."""
    code = int(size).bit_length() - 8
    if code not in range(4) or 128 << code != size:
        raise ValueError(f"{size} is not a WD sector size")
    return code


@dataclass
class MfmTrack:
    """Sector records of one revolution and the buffer their positions index.

    A data field occupies ``buf[data_pos]`` (the mark) to ``data_pos + 3 + size``;
    ``n`` is the revolution length in bytes, ``index_marks`` the C2 mark positions.
    """

    sectors: np.ndarray
    buf: np.ndarray
    n: int
    index_marks: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def payload(self, i):
        """Data bytes of record ``i`` (empty without a data field)."""
        rec = self.sectors[i]
        if rec["data_pos"] < 0:
            return np.zeros(0, np.uint8)
        start = int(rec["data_pos"]) + 1
        return self.buf[start : start + int(rec["size"])]


def _run(sync, depth, circular):
    """Length, up to ``depth``, of the run of True ending just before each position."""
    run = np.zeros(len(sync), np.int64)
    alive = np.ones(len(sync), bool)
    for k in range(1, depth + 1):
        alive &= np.roll(sync, k)
        if not circular:
            alive[:k] = False
        run += alive
    return run


#: A1 and C2 with their missing clock.
SYNC_CELLS = _LAYOUT.constant("sync_cells"), _LAYOUT.constant("index_sync_cells")
MISSING_CLOCK = (10, 8)  # cell of A1*, C2* left without its clock
SYNC_BYTE_CELLS = 7  # cells since the last byte or sync from which a sync delivers one
#: The bit weights of a 16-cell MFM word, first cell highest.
WEIGHTS = 1 << np.arange(15, -1, -1)


def cells(data, prev=0, mark=None):
    """MFM cells (clock, data per bit, most significant first) of bytes written after
    a byte ending in bit ``prev``; ``mark`` flags A1*/C2* missing a clock."""
    data = np.asarray(data, np.uint8)
    bits = np.unpackbits(data)
    before = np.concatenate(([prev & 1], bits[:-1]))
    c = np.stack((1 - (before | bits), bits), axis=1).ravel()
    if mark is not None:
        for v, k in zip((A1, C2), MISSING_CLOCK):
            c[16 * np.flatnonzero(np.asarray(mark, bool) & (data == v)) + k] = 0
    return c


@njit(cache=True)
def mfm_word(v, prev, mark):
    """16 MFM cells of byte v after data bit prev; a marked A1/C2 misses its clock."""
    x = 0
    for i in range(7, -1, -1):
        d = v >> i & 1
        x, prev = x << 2 | (1 - (prev | d)) << 1 | d, d
    if mark and v in (A1, C2):
        x &= ~(1 << 15 - MISSING_CLOCK[1 if v == C2 else 0])
    return x


@njit(cache=True)
def data_bits(x):
    """Data bits of 16 cells."""
    v = 0
    for i in range(7, -1, -1):
        v = v << 1 | x >> 2 * i & 1
    return v


@njit(cache=True)
def is_sync(x):
    """16 cells are an A1 or C2 sync word."""
    return x in SYNC_CELLS  # pylint: disable=unsupported-membership-test


def find_marks(data, mark=None, circular=False):
    """``(pos, cls)`` of the address marks: the byte after a run of sync bytes.

    With ``mark`` (media missing-clock flags) runs are exact. Read Track output
    resynchronises on each A1*/C2*, so the first sync byte may be misframed and
    :data:`READ_SYNC` A1 (C2) bytes before an ID/data mark ($FC) suffice.
    """
    data = np.asarray(data, np.uint8)
    if mark is not None:
        sync = np.asarray(mark, bool)
        ok = (_run(sync, 1, circular) > 0) & ~sync
        prev = np.roll(data, 1)
        a1, c2 = ok & (prev == A1), ok & (prev == C2)
    else:
        a1 = (_run(data == A1, READ_SYNC, circular) == READ_SYNC) & (data != A1)
        c2 = (_run(data == C2, READ_SYNC, circular) == READ_SYNC) & (data != C2)
    cls = np.select(
        [
            a1 & (data >= 0xFC),
            a1 & (data >= 0xF8) & (data <= 0xFB),
            c2 & (data == INDEX_AM),
        ],
        [_ID, _DATA, _INDEX],
        0,
    )
    pos = np.flatnonzero(cls)
    return pos, cls[pos]


@njit(cache=True)
def _accept(buf, pos, cls, orphan_n):  # pragma: no cover
    """Greedy WD field acceptance: marks inside an accepted field are data bytes;
    a data mark within :data:`DAM_WINDOW` bytes of an ID's CRC belongs to it."""
    m = len(pos)
    ids = np.full(m, -1, np.int64)
    dats = np.full(m, -1, np.int64)
    count, busy, pending = 0, 0, -1
    for j in range(m):
        p = pos[j]
        if p < busy:
            continue
        if cls[j] == _ID:
            ids[count] = p
            pending = count
            count += 1
            busy = p + ID_BYTES
        elif cls[j] == _DATA:
            n = orphan_n
            if pending >= 0 and p - (ids[pending] + ID_BYTES) < DAM_WINDOW:
                rec = pending
                n = buf[ids[pending] + 4]
            else:
                rec = count
                count += 1
            dats[rec] = p
            busy = p + 3 + (128 << (n & 3))
            pending = -1
        else:
            busy = p + 1
    return ids[:count], dats[:count]


def _crc_ok(buf, start, length, valid):
    """Whether each field's stored CRC matches the CRC over its mark and body."""
    out = np.zeros(len(start), bool)
    for i in np.flatnonzero(valid):
        s, k = int(start[i]), int(length[i])
        stored = int(buf[s + k]) << 8 | int(buf[s + k + 1])
        out[i] = crc16(buf[s : s + k], SYNC3) == stored
    return out


def _gaps(rec, has_id, has_data, circular, n):
    """Set the gap before each record's first field, its 1581 value and the ID to
    data split; returns which differ by more than a write splice slip."""
    first = np.where(has_id, rec["id_pos"], rec["data_pos"])
    end = np.where(
        has_data, rec["data_pos"] + 3 + rec["size"], rec["id_pos"] + ID_BYTES
    )
    prev = np.roll(end, 1)
    std = np.where(np.roll(has_data, 1), GAP_AFTER_DATA, GAP_AFTER_ID)
    if len(rec):
        prev[0] = prev[0] - n if circular else 0
        std[0] = -1 if circular else GAP_LEAD
    rec["gap"] = first - SYNC_MARKS - prev
    rec["gap_std"] = std
    both = has_id & has_data
    split = rec["data_pos"] - SYNC_MARKS - rec["id_pos"] - ID_BYTES
    rec["split"] = np.where(both, split, -1)
    off = (std >= 0) & (np.abs(rec["gap"] - std) > SPLICE_SLIP)
    return off | (both & (np.abs(rec["split"] - GAP_AFTER_ID) > SPLICE_SLIP))


def _errors(rec, has_id, has_data):
    """D64-style error byte of each record (see :func:`decode_track`)."""
    return np.select(
        [~has_id, ~rec["id_ok"], ~has_data, ~rec["data_ok"]],
        [
            SectorError.HEADER_NOT_FOUND,
            SectorError.HEADER_CHECKSUM,
            SectorError.DATA_NOT_FOUND,
            SectorError.DATA_CHECKSUM,
        ],
        SectorError.OK,
    )


def layout_flags(rec, has_id, cylinder, side):
    """Per record, :class:`Flag` ``DUPLICATE`` (an ID found twice) and ``FOREIGN`` (an
    ID outside the 1581 layout, or not of ``cylinder``/``side`` when given)."""
    ok = has_id & rec["id_ok"]
    key = rec["c"].astype(np.int64) << 16 | rec["h"].astype(np.int64) << 8 | rec["r"]
    _, inverse, counts = np.unique(key[ok], return_inverse=True, return_counts=True)
    dup = np.zeros(len(rec), bool)
    dup[np.flatnonzero(ok)] = counts[inverse] > 1
    foreign = (rec["r"] < FIRST_SECTOR) | (rec["r"] >= FIRST_SECTOR + SECTORS)
    if cylinder is not None:
        foreign |= rec["c"] != cylinder
    if side is not None:
        foreign |= rec["h"] != side
    return np.where(dup, Flag.DUPLICATE, 0) | np.where(ok & foreign, Flag.FOREIGN, 0)


def _records(buf, ids, dats, n, orphan_n):
    """Field contents and CRC checks; ``buf`` is padded past ``n``."""
    rec = np.zeros(len(ids), SECTOR_DTYPE)
    rec["id_pos"], rec["data_pos"], rec["time_us"] = ids, dats, np.nan
    has_id, has_data = ids >= 0, dats >= 0
    hdr = buf[np.where(has_id, ids, 0)[:, None] + np.arange(1, 5)]
    for i, name in enumerate("chrn"):
        rec[name] = np.where(has_id, hdr[:, i], 0)
    rec["size"] = sector_size(np.where(has_id & has_data, rec["n"], orphan_n))
    rec["dam"] = np.where(has_data, buf[np.maximum(dats, 0)], 0)
    rec["id_ok"] = _crc_ok(buf, ids, np.full(len(ids), 5), has_id)
    rec["data_ok"] = _crc_ok(buf, dats, 1 + rec["size"], has_data)
    id_cut = has_id & (ids + ID_BYTES > n)
    cut = id_cut | (has_data & (dats + 3 + rec["size"] > n))
    rec["id_ok"] &= ~id_cut
    rec["data_ok"] &= ~cut
    return rec, cut


def decode_track(data, mark=None, circular=False, cylinder=None, side=None):
    """:class:`MfmTrack` of one revolution of Read Track output or media.

    Errors: no ID before the data 20, ID CRC 27, no data mark within
    :data:`DAM_WINDOW` bytes of a good ID 22, data CRC 23. ``cylinder`` and
    ``side`` (the ID's H) enable FOREIGN; circular media decode from an ID sync.
    """
    data = np.asarray(data, np.uint8)
    n = len(data)
    pos, cls = find_marks(data, mark, circular)
    shift = 0
    if circular and len(pos):
        start = pos[cls == _ID] if (cls == _ID).any() else pos[cls != _INDEX]
        shift = int(start[0]) - SYNC_MARKS if len(start) else 0
        data = np.roll(data, -shift)
        mark = None if mark is None else np.roll(np.asarray(mark, bool), -shift)
        pos, cls = find_marks(data, mark, False)
    pad = 3 + int(sector_size(3)) + ID_BYTES
    tail = np.resize(data, pad) if circular and n else np.zeros(pad, np.uint8)
    buf = np.concatenate((data, tail))
    ids, dats = _accept(buf, pos, cls, SIZE_CODE)
    rec, cut = _records(buf, ids, dats, n, SIZE_CODE)
    has_id, has_data = ids >= 0, dats >= 0
    off = _gaps(rec, has_id, has_data, circular, n)
    rec["error"] = _errors(rec, has_id, has_data)
    rec["flags"] = (
        np.where(has_data & (rec["dam"] <= 0xF9), Flag.DELETED, 0)
        | np.where(has_id & (rec["n"] != SIZE_CODE), Flag.ODD_SIZE, 0)
        | np.where(cut, Flag.TRUNCATED, 0)
        | np.where(off, Flag.GAP, 0)
        | layout_flags(rec, has_id, cylinder, side)
    )
    if circular and n:
        for name in ("id_pos", "data_pos"):
            rec[name] = np.where(rec[name] >= 0, (rec[name] + shift) % n, -1)
        buf = np.roll(buf[:n], shift)
        buf = np.concatenate((buf, np.resize(buf, pad)))
    index = (pos[cls == _INDEX] + shift) % max(n, 1)
    return MfmTrack(rec, buf, n, index)


_PREFERENCE = (
    SectorError.OK,
    SectorError.DATA_CHECKSUM,
    SectorError.DATA_NOT_FOUND,
    SectorError.HEADER_CHECKSUM,
)
_RANK = np.full(256, len(_PREFERENCE), np.int64)
_RANK[list(_PREFERENCE)] = np.arange(len(_PREFERENCE))


def rank(rec):
    """Read preference of records (lower is better): OK, data CRC, no data, ID
    CRC, the rest; a field cut by the end of the read after a whole one."""
    return 2 * _RANK[rec["error"]] + ((rec["flags"] & Flag.TRUNCATED) > 0)


def best_sectors(tracks, cylinder, side):
    """Logical sectors ``(data (20, 256), errors (20,))`` of one side of a cylinder.

    Per R the best read over ``tracks``: OK, data CRC, no data, ID CRC, a cut
    field after a whole one. OK and data CRC reads keep 512 bytes (cut or padded).
    """
    data = np.zeros((SECTORS, SECTOR_BYTES), np.uint8)
    errors = np.full(SECTORS, SectorError.HEADER_NOT_FOUND, np.uint8)
    best = np.full(SECTORS, np.iinfo(np.int64).max, np.int64)
    for track in tracks:
        rec = track.sectors
        r = rec["r"].astype(np.int64) - FIRST_SECTOR
        mine = (rec["c"] == cylinder) & (rec["h"] == side) & (r >= 0) & (r < SECTORS)
        mine &= rec["error"] != SectorError.HEADER_NOT_FOUND
        order = rank(rec)
        for i in np.flatnonzero(mine):
            if order[i] < best[r[i]]:
                best[r[i]], errors[r[i]] = order[i], rec["error"][i]
                data[r[i]] = 0
                if _RANK[rec["error"][i]] <= _RANK[SectorError.DATA_CHECKSUM]:
                    payload = track.payload(i)[:SECTOR_BYTES]
                    data[r[i], : len(payload)] = payload
    return data.reshape(HALF_SECTORS, LOGICAL_BYTES), np.repeat(errors, 2)


def physical(track, sector):
    """``(cylinder, side, R, half)`` of logical ``track`` 1..80, ``sector`` 0..39
    (``trans_ts``: side is the ID's H and PA0; the physical head is ``1 - side``)."""
    track, sector = np.asarray(track, np.int64), np.asarray(sector, np.int64)
    bad = (track < 1) | (track > CYLINDERS) | (sector < 0)
    if (bad | (sector >= LOGICAL_SECTORS)).any():
        raise ValueError("logical track 1..80 and sector 0..39")
    side = sector // HALF_SECTORS
    return track - 1, side, (sector % HALF_SECTORS) // 2 + FIRST_SECTOR, sector % 2


def logical(cylinder, side, r, half):
    """``(track, sector)`` of a physical sector half (inverse of :func:`physical`)."""
    cylinder, side = np.asarray(cylinder, np.int64), np.asarray(side, np.int64)
    r, half = np.asarray(r, np.int64), np.asarray(half, np.int64)
    return cylinder + 1, side * HALF_SECTORS + 2 * (r - FIRST_SECTOR) + half


def head_side(head):
    """ID side H (and CIA PA0) of physical ``head``: PA0 = 0 selects head 1."""
    return 1 - head


@dataclass
class SectorSpec:
    """One sector of a track layout; ``data`` None leaves out the data field."""

    c: int
    h: int
    r: int
    n: int = SIZE_CODE
    data: np.ndarray = None
    has_id: bool = True
    deleted: bool = False
    bad_id_crc: bool = False
    bad_data_crc: bool = False
    gap2: int = GAP2
    gap3: int = GAP3


def _bad_crc(crc):
    """CRC bytes differing from ``crc`` that Write Track can write literally:
    per byte, ``^ $FF`` or ``^ $01`` leaves $F5-$F7."""
    for mask in (0xFFFF, 0xFF01, 0x01FF, 0x0101):
        out = np.array([(crc ^ mask) >> 8, (crc ^ mask) & 0xFF], np.uint8)
        if not np.isin(out, WRITE_CODES).any():
            return out
    raise AssertionError("unreachable")


def _cat(parts, dtype):
    return np.concatenate(parts).astype(dtype)


class _Builder:
    """Media bytes, missing-clock flags and Write Track register bytes side by side."""

    def __init__(self):
        self.media, self.mark, self.dr, self.cmd = [], [], [], []

    def put(self, media, mark=False, dr=None, cmd=False):
        media = np.atleast_1d(np.asarray(media, np.uint8))
        dr = media if dr is None else np.atleast_1d(np.asarray(dr, np.uint8))
        self.media.append(media)
        self.mark.append(np.full(len(media), mark))
        self.dr.append(dr)
        self.cmd.append(np.full(len(dr), cmd))

    def fill(self, value, count):
        self.put(np.full(count, value, np.uint8))

    def field(self, body, good):
        """Sync, mark and body, then the CRC (F7 when good, else literal bytes)."""
        self.fill(0, SYNC_ZEROS)
        self.put([A1] * SYNC_MARKS, True, [WRITE_A1] * SYNC_MARKS, True)
        body = np.asarray(body, np.uint8)
        crc = crc16(body, SYNC3)
        self.put(body)
        if good:
            self.put([crc >> 8, crc & 0xFF], dr=[WRITE_CRC], cmd=True)
        else:
            self.put(_bad_crc(crc))

    def arrays(self):
        return (
            _cat(self.media, np.uint8),
            _cat(self.mark, bool),
            _cat(self.dr, np.uint8),
            _cat(self.cmd, bool),
        )


def _sector(out, spec, payload):
    if spec.has_id:
        out.field([IDAM, spec.c, spec.h, spec.r, spec.n], not spec.bad_id_crc)
    else:
        out.fill(GAP_BYTE, SYNC_ZEROS + SYNC_MARKS + ID_BYTES)
    out.fill(GAP_BYTE, spec.gap2)
    if payload is None:
        out.fill(GAP_BYTE, SYNC_ZEROS + SYNC_MARKS + 3 + int(sector_size(spec.n)))
    else:
        payload = np.asarray(payload, np.uint8)
        if len(payload) != sector_size(spec.n):
            raise ValueError(f"sector {spec.r}: {len(payload)} bytes for N={spec.n}")
        mark = DELETED_DAM if spec.deleted else DAM
        out.field(np.concatenate(([mark], payload)), not spec.bad_data_crc)
    out.fill(GAP_BYTE, spec.gap3)


def build_track(specs, lead, payloads=None):
    """``(media, mark, dr, cmd)`` of ``lead`` gap bytes then each sector of ``specs``:
    media bytes, missing-clock flags, and the Write Track register bytes and commands.
    """
    out = _Builder()
    out.fill(GAP_BYTE, lead)
    for i, spec in enumerate(specs):
        _sector(out, spec, spec.data if payloads is None else payloads[i])
    return out.arrays()


def encode_track(specs, lead=LEAD, n=TRACK_BYTES, *, allow_long=False):
    """Media ``(data, mark)`` of a layout, ``$4E`` to the index; any byte values."""
    media, mark, _, _ = build_track(specs, lead)
    if len(media) > n:
        if allow_long:
            return media, mark
        raise ValueError(f"layout of {len(media)} bytes exceeds {n}")
    pad = n - len(media)
    return (
        np.concatenate((media, np.full(pad, GAP_BYTE, np.uint8))),
        np.concatenate((mark, np.zeros(pad, bool))),
    )


_NO_ID = (SectorError.HEADER_NOT_FOUND, SectorError.NO_SYNC)
_NO_DATA = (SectorError.DATA_NOT_FOUND, SectorError.NO_SYNC)
_ENCODABLE = (
    (SectorError.OK, SectorError.HEADER_CHECKSUM, SectorError.DATA_CHECKSUM)
    + _NO_ID
    + _NO_DATA
)


def standard_layout(cylinder, side, data=None, errors=None):
    """The ``fmtrk`` layout of one side (R 1..10, N 2, gap3 35) holding ``data``
    ``(10, 512)``; per physical sector error bytes 20 drop the ID, 22 the data,
    21 both, 27 and 23 write a wrong ID or data CRC."""
    data = np.zeros((SECTORS, SECTOR_BYTES), np.uint8) if data is None else data
    data = np.asarray(data, np.uint8).reshape(SECTORS, SECTOR_BYTES)
    errors = np.full(SECTORS, SectorError.OK) if errors is None else errors
    specs = []
    for i, err in enumerate(np.asarray(errors, np.uint8)):
        if err not in _ENCODABLE:
            raise ValueError(f"error byte {err} has no MFM form")
        specs.append(
            SectorSpec(
                cylinder,
                side,
                FIRST_SECTOR + i,
                data=None if err in _NO_DATA else data[i],
                has_id=err not in _NO_ID,
                bad_id_crc=err == SectorError.HEADER_CHECKSUM,
                bad_data_crc=err == SectorError.DATA_CHECKSUM,
            )
        )
    return specs
