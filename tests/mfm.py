"""1581 MFM tracks for the tests: tracks as the DOS formats them and a small disk.

Ten 512-byte sectors a track, ID side byte ``side`` on physical head ``1 - side``; logical
track ``t`` is cylinder ``t - 1``, logical sectors 0-19 side 0 and 20-39 side 1.
"""

from typing import Dict, Tuple

import numpy as np

from vagrant_moses.drive import MARK, MfmDisk, MfmTrack

TRACK_BYTES = 6250
SECTORS, SECTOR_BYTES, LOGICAL = 10, 512, 256
CYLINDERS, DIR_TRACK = 80, 40
GAP, FILL = 35, 0x4E


def _table() -> np.ndarray:
    c = np.arange(256, dtype=np.uint32) << 8
    for _ in range(8):
        c = np.where(c & 0x8000, (c << 1) ^ 0x1021, c << 1) & 0xFFFF
    return c.astype(np.uint16)


CRC_TABLE = _table()


def crc16(data, crc: int = 0xFFFF) -> int:
    """CRC-16-CCITT of ``data`` from ``crc``, as the WD1772 computes it."""
    for b in np.asarray(data, np.uint8).tolist():
        crc = (crc << 8 & 0xFFFF) ^ int(CRC_TABLE[(crc >> 8 ^ b) & 0xFF])
    return crc


def format_stream(cyl: int, side: int, sectors=None, literal: bool = False):
    """The Write Track bytes of ``fmtrk``: ``$F5`` writes A1*, ``$F7`` the CRC; with
    ``literal``, also a mask of the sector bytes, written as they are."""
    data = np.zeros((SECTORS, SECTOR_BYTES), np.uint8) if sectors is None else sectors
    out = [np.full(32, FILL, np.uint8)]
    for r, payload in enumerate(np.asarray(data, np.uint8), 1):
        out.append(np.array([0] * 12 + [0xF5] * 3 + [0xFE, cyl, side, r, 2, 0xF7]))
        out.append(np.array([FILL] * 22 + [0] * 12 + [0xF5] * 3 + [0xFB]))
        out += [payload, np.array([0xF7] + [FILL] * GAP)]
    stream = np.concatenate(out).astype(np.uint8)
    if not literal:
        return stream
    mask = np.concatenate([np.zeros(len(o), bool) for o in out])
    starts = np.cumsum([0] + [len(o) for o in out])
    for k in range(3, len(out), 4):
        mask[starts[k] : starts[k + 1]] = True
    return stream, mask


def write_track(stream, n: int = TRACK_BYTES, literal=None) -> MfmTrack:
    """The ``n``-byte track Write Track records from ``stream`` (bytes under ``literal``
    as they are), its last byte repeated to the index."""
    table, src = CRC_TABLE.tolist(), np.asarray(stream, np.uint8).tolist()
    lit = [False] * len(src) if literal is None else list(literal)
    data, flags = [], []
    crc, sync3 = 0xFFFF, crc16([0xA1] * 3)
    for v, plain in zip(src, lit):
        if v == 0xF7 and not plain:
            data += [crc >> 8, crc & 0xFF]
            flags += [0, 0]
            continue
        mark = v == 0xF5 and not plain
        data.append(0xA1 if mark else v)
        flags.append(MARK if mark else 0)
        crc = sync3 if mark else (crc << 8 & 0xFFFF) ^ table[(crc >> 8 ^ v) & 0xFF]
    data += [data[-1]] * (n - len(data))
    flags += [flags[-1]] * (n - len(flags))
    return MfmTrack(np.array(data[:n], np.uint8), np.array(flags[:n], np.uint8))


SYNC_CELLS = (0x4489, 0x5224)
MISSING_CLOCK = {0xA1: 10, 0xC2: 8}
SYNC_BYTE_CELLS = 7
_WEIGHTS = 1 << np.arange(15, -1, -1)


def cells(data, prev: int = 0, mark=None) -> np.ndarray:
    """MFM cells (clock, data per bit) of ``data`` after a bit ``prev``; marked A1/C2
    miss their clock."""
    data = np.asarray(data, np.uint8)
    bits = np.unpackbits(data)
    before = np.concatenate(([prev & 1], bits[:-1]))
    c = np.stack((1 - (before | bits), bits), axis=1).ravel()
    if mark is not None:
        for v, k in MISSING_CLOCK.items():
            c[16 * np.flatnonzero(np.asarray(mark, bool) & (data == v)) + k] = 0
    return c


def read_track_view(data, mark=None):
    """``(bytes, end cells)`` Read Track delivers over a turn from the index: a byte per
    16 cells, reframed at each sync word at any phase; a sync ``SYNC_BYTE_CELLS`` or more
    after the reframe first delivers the bits at the old phase."""
    data = np.asarray(data, np.uint8)
    n = 16 * len(data)
    mark = np.zeros(len(data), bool) if mark is None else np.asarray(mark, bool)
    c = cells(np.r_[data[-1:], data], data[-2 % len(data)], np.r_[mark[-1:], mark])
    words = np.lib.stride_tricks.sliding_window_view(c, 16) @ _WEIGHTS
    syncs = np.flatnonzero(np.isin(words, SYNC_CELLS))
    syncs = syncs[syncs > 0]
    starts = np.r_[0, syncs]
    count = (np.r_[syncs, n + 1] - starts - 1) // 16
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 1
    frames = np.repeat(starts, count) + 16 * k
    b = (syncs - starts[:-1] - 1) % 16 + 1
    keep = b >= SYNC_BYTE_CELLS
    ends = np.r_[frames, syncs[keep]]
    order = np.argsort(ends, kind="stable")
    src = np.r_[frames, syncs[keep] - (b[keep] & 1)][order]
    out = np.packbits((words[src, None] >> np.arange(14, -1, -2)) & 1, axis=1)
    return out.ravel(), ends[order]


def physical(track: int, sector: int) -> Tuple[int, int, int, int]:
    """``(cylinder, side, R, half)`` of logical ``track`` 1..80, ``sector`` 0..39."""
    return track - 1, sector // 20, sector % 20 // 2 + 1, sector % 2


def _pad(text: str, n: int) -> bytes:
    return text.encode("latin-1")[:n].ljust(n, b"\xa0")


def image(files: Dict[str, bytes], name: str = "VM", ident: str = "81") -> np.ndarray:
    """``(80, 40, 256)`` logical sectors: the header, BAM and directory on track 40, and
    each PRG in sectors from track 1 on."""
    img = np.zeros((CYLINDERS, 40, LOGICAL), np.uint8)
    used = np.zeros((CYLINDERS, 40), bool)
    used[DIR_TRACK - 1, :4] = True
    head = b"\x28\x03\x44\x00" + _pad(name, 16) + b"\xa0\xa0" + _pad(ident, 2)
    head += b"\xa0\x33\x44\xa0\xa0"
    img[DIR_TRACK - 1, 0, : len(head)] = list(head)
    entries, spot = [], 0
    for fname, data in files.items():
        blocks = [data[i : i + 254] for i in range(0, max(len(data), 1), 254)]
        first = (spot // 40 + 1, spot % 40)
        for i, chunk in enumerate(blocks):
            t, s = spot // 40 + 1, spot % 40
            spot += 1
            last = i + 1 == len(blocks)
            img[t - 1, s, :2] = (
                (0, len(chunk) + 1) if last else (spot // 40 + 1, spot % 40)
            )
            img[t - 1, s, 2 : 2 + len(chunk)] = list(chunk)
            used[t - 1, s] = True
        entry = bytes([0x82, *first]) + _pad(fname, 16) + bytes(9)
        entries.append(entry + bytes([len(blocks), 0]))
    directory = img[DIR_TRACK - 1, 3]
    directory[:2] = (0, 0xFF)
    for i, e in enumerate(entries[:8]):
        directory[32 * i + 2 : 32 * i + 32] = list(e)
    for k in (1, 2):
        bam = img[DIR_TRACK - 1, k]
        bam[:4] = [DIR_TRACK if k == 1 else 0, 2 if k == 1 else 0xFF, 0x44, 0xBB]
        bam[4:8] = [*_pad(ident, 2), 0xC0, 0]
        free = ~used[40 * (k - 1) : 40 * k]
        bits = np.packbits(free.astype(np.uint8), axis=1, bitorder="little")
        bam[16:256] = np.c_[free.sum(1), bits].ravel()
    return img


def disk(files: Dict[str, bytes], name: str = "VM", ident: str = "81", **kw) -> MfmDisk:
    """A formatted 1581 disk holding ``files`` (``kw`` for :class:`MfmDisk`)."""
    return from_image(image(files, name, ident), **kw)


def from_image(img: np.ndarray, **kw) -> MfmDisk:
    """The disk of ``(80, 40, 256)`` logical sectors (a D81 file's bytes, reshaped)."""
    img = np.asarray(img, np.uint8).reshape(CYLINDERS, 40, LOGICAL)
    tracks = {}
    for cyl in range(CYLINDERS):
        for side in (0, 1):
            halves = img[cyl, 20 * side : 20 * side + 20].reshape(SECTORS, SECTOR_BYTES)
            stream, literal = format_stream(cyl, side, halves, literal=True)
            tracks[(cyl, 1 - side)] = write_track(stream, literal=literal)
    return MfmDisk(tracks, **kw)
