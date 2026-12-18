"""Commodore GCR tracks for drive tests: the 4-to-5 code, sector header and data blocks,
SYNCs and gaps, and whole 1541 disks with a BAM, a directory and PRG files.

Tracks are numpy 0/1 cell arrays one revolution long at the track's density zone, keyed
``(side, halftrack)`` as :class:`vagrant_moses.drive.Disk` takes them.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

GCR = np.array(
    [0x0A, 0x0B, 0x12, 0x13, 0x0E, 0x0F, 0x16, 0x17]
    + [0x09, 0x19, 0x1A, 0x1B, 0x0D, 0x1D, 0x1E, 0x15],
    np.uint8,
)
DECODE = np.full(32, -1, np.int16)
DECODE[GCR] = np.arange(16)
SYNC_BYTES = 5
HEADER_GAP = 9
GAP = 0x55
TRACKS = 35
DIR_TRACK = 18
INTERLEAVE = 10
DIR_INTERLEAVE = 3
PRG = 0x82
PAD = 0xA0
ZONE_BOUNDARIES = (18, 25, 31)
SECTORS = (17, 18, 19, 21)


def speed_zone(track: int) -> int:
    """The density zone of whole track ``track`` (3 the fastest)."""
    return 3 - int(np.searchsorted(ZONE_BOUNDARIES, track, side="right"))


def sectors_per_track(track: int) -> int:
    """Sectors DOS formats on ``track``."""
    return SECTORS[speed_zone(track)]


def track_cells(track: int, rpm: float = 300.0) -> int:
    """Cells in one revolution of ``track`` at its zone's density."""
    rate = 16_000_000 / (4 * (16 - speed_zone(track)))
    return int(round(rate * 60.0 / rpm))


def raw_bits(data) -> np.ndarray:
    """Bytes as cells, MSB first, uncoded."""
    return np.unpackbits(np.asarray(bytearray(data), np.uint8))


def gcr_bits(data) -> np.ndarray:
    """Bytes GCR-coded: ten cells each, high nibble first."""
    d = np.asarray(bytearray(data), np.uint8)
    nib = np.stack((d >> 4, d & 15), axis=-1).reshape(-1)
    return (GCR[nib][:, None] >> np.arange(4, -1, -1) & 1).astype(np.uint8).ravel()


def gcr_decode(cells: np.ndarray) -> bytes:
    """GCR cells (ten per byte) back to bytes; raises on a code GCR never makes."""
    five = cells[: len(cells) // 10 * 10].reshape(-1, 5) @ (1 << np.arange(4, -1, -1))
    nib = DECODE[five]
    if (nib < 0).any():
        raise ValueError("not GCR")
    return bytes((nib[0::2] << 4 | nib[1::2]).astype(np.uint8))


def sync(n: int = SYNC_BYTES) -> np.ndarray:
    """A SYNC: ``n`` bytes of ones."""
    return np.ones(8 * n, np.uint8)


def header_block(track: int, sector: int, disk_id: bytes) -> bytes:
    """A sector header: ``$08``, checksum, sector, track, the ID's two bytes reversed."""
    id1, id2 = disk_id[0], disk_id[1]
    check = sector ^ track ^ id2 ^ id1
    return bytes([0x08, check, sector, track, id2, id1, 0x0F, 0x0F])


def data_block(data: bytes) -> bytes:
    """A data block: ``$07``, the 256 bytes, their XOR and two padding bytes."""
    if len(data) != 256:
        raise ValueError("a sector holds 256 bytes")
    check = int(np.bitwise_xor.reduce(np.frombuffer(data, np.uint8)))
    return bytes([0x07]) + bytes(data) + bytes([check, 0, 0])


def sector_cells(track: int, sector: int, data: bytes, disk_id: bytes) -> np.ndarray:
    """SYNC, header, header gap, SYNC and data block of one sector."""
    return np.concatenate(
        (
            sync(),
            gcr_bits(header_block(track, sector, disk_id)),
            raw_bits([GAP] * HEADER_GAP),
            sync(),
            gcr_bits(data_block(data)),
        )
    )


def track_bits(
    track: int, sectors: List[bytes], disk_id: bytes, rpm: float = 300.0
) -> np.ndarray:
    """A whole track: each sector then an even gap, padded to one revolution."""
    parts = [sector_cells(track, s, d, disk_id) for s, d in enumerate(sectors)]
    n = track_cells(track, rpm)
    spare = n - sum(len(p) for p in parts)
    if spare < 0:
        raise ValueError(f"track {track} overflows by {-spare} cells")
    gap = raw_bits([GAP] * (spare // 8 // len(parts)))
    cells = np.concatenate([c for p in parts for c in (p, gap)])
    return np.concatenate((cells, raw_bits([GAP] * (n // 8 + 1))))[:n]


def _petscii(text: str, n: int = 16) -> bytes:
    return text.upper().encode("ascii")[:n].ljust(n, bytes([PAD]))


class _Bam:
    """Free sectors per track, allocated as DOS does: from the directory track outwards."""

    def __init__(self):
        self.free = {t: set(range(sectors_per_track(t))) for t in range(1, TRACKS + 1)}

    def take(self, track: int, sector: int) -> None:
        self.free[track].discard(sector)

    def chain(self, blocks: int) -> List[Tuple[int, int]]:
        order = [t for d in range(1, TRACKS) for t in (DIR_TRACK - d, DIR_TRACK + d)]
        out = []
        for t in (t for t in order if 1 <= t <= TRACKS):
            s = 0
            while self.free[t] and len(out) < blocks:
                n = sectors_per_track(t)
                while s not in self.free[t]:
                    s = (s + 1) % n
                self.take(t, s)
                out.append((t, s))
                s = (s + INTERLEAVE) % n
            if len(out) == blocks:
                return out
        raise ValueError("disk full")

    def sector(self, name: str, disk_id: bytes) -> bytes:
        b = bytearray(256)
        b[0:4] = bytes([DIR_TRACK, 1, 0x41, 0])
        for t in range(1, TRACKS + 1):
            mask = sum(1 << s for s in self.free[t])
            b[4 * t : 4 * t + 4] = bytes([len(self.free[t])]) + mask.to_bytes(
                3, "little"
            )
        b[0x90:0xA0] = _petscii(name)
        b[0xA0:0xAB] = (
            bytes([PAD, PAD]) + disk_id + bytes([PAD]) + b"2A" + bytes([PAD] * 4)
        )
        return bytes(b)


def disk_1541(
    files: Dict[str, bytes],
    name: str = "TEST",
    id: str = "01",  # pylint: disable=redefined-builtin
) -> Dict[Tuple[int, int], np.ndarray]:
    """A formatted 1541 disk holding ``files`` as PRG files (each with its load address),
    its BAM and directory on track 18: ``{(0, halftrack): cells}``."""
    disk_id = id.encode("ascii")[:2].ljust(2, b" ")
    data = {t: [bytes(256)] * sectors_per_track(t) for t in range(1, TRACKS + 1)}
    bam = _Bam()
    bam.take(DIR_TRACK, 0)
    entries = []
    for fname, prg in files.items():
        blocks = [prg[i : i + 254] for i in range(0, max(len(prg), 1), 254)]
        chain = bam.chain(len(blocks))
        for k, ((t, s), body) in enumerate(zip(chain, blocks)):
            link = chain[k + 1] if k + 1 < len(chain) else (0, len(body) + 1)
            data[t][s] = bytes(link) + body.ljust(254, b"\0")
        entry = bytearray(32)
        entry[2:5] = bytes([PRG, *chain[0]])
        entry[5:21] = _petscii(fname)
        entry[30:32] = len(chain).to_bytes(2, "little")
        entries.append(bytes(entry))
    groups = [entries[i : i + 8] for i in range(0, max(len(entries), 1), 8)]
    dir_sectors = [1 + DIR_INTERLEAVE * k for k in range(len(groups))]
    for k, (s, group) in enumerate(zip(dir_sectors, groups)):
        bam.take(DIR_TRACK, s)
        block = bytearray(b"".join(group).ljust(256, b"\0"))
        nxt = (DIR_TRACK, dir_sectors[k + 1]) if k + 1 < len(groups) else (0, 0xFF)
        block[0:2] = bytes(nxt)
        data[DIR_TRACK][s] = bytes(block)
    data[DIR_TRACK][0] = bam.sector(name, disk_id)
    return {(0, 2 * t): track_bits(t, data[t], disk_id) for t in range(1, TRACKS + 1)}
