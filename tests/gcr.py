"""Commodore GCR tracks for drive tests: the 4-to-5 code, sector header and data blocks,
SYNCs and gaps, and whole 1541 disks with a BAM, a directory and PRG files.

Tracks are numpy 0/1 cell arrays one revolution long at the track's density zone, keyed
``(side, halftrack)`` as :class:`vagrant_moses.drive.Disk` takes them.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from vagrant_moses.images import d64 as d64fmt
from vagrant_moses.images.gcr import (
    GCR_DECODE as DECODE,
    GCR_ENCODE as GCR,
    bits_per_revolution,
    decode_bits,
    encode_bits as gcr_bits,
    sectors_per_track,
    speed_zone,
    to_bits,
)
from vagrant_moses.images.sector import (
    GAP_BYTE as GAP,
    HEADER_GAP_BYTES as HEADER_GAP,
    SYNC_BYTES,
    data_blocks,
    header_blocks,
)

TRACKS = 35
DIR_TRACK = 18
INTERLEAVE = 10
DIR_INTERLEAVE = 3
PRG = 0x82
PAD = 0xA0
__all__ = ["DECODE", "GCR", "gcr_bits", "speed_zone", "sectors_per_track"]


def track_cells(track: int, rpm: float = 300.0) -> int:
    """Cells in one revolution of ``track`` at its zone's density."""
    return int(round(bits_per_revolution(speed_zone(track), rpm)))


def raw_bits(data) -> np.ndarray:
    """Bytes as cells, MSB first, uncoded."""
    return to_bits(bytes(bytearray(data)))


def gcr_decode(cells: np.ndarray) -> bytes:
    """GCR cells (ten per byte) back to bytes; raises on a code GCR never makes."""
    data, valid = decode_bits(np.asarray(cells, np.uint8)[: len(cells) // 10 * 10])
    if not valid.all():
        raise ValueError("not GCR")
    return bytes(data)


def sync(n: int = SYNC_BYTES) -> np.ndarray:
    """A SYNC: ``n`` bytes of ones."""
    return np.ones(8 * n, np.uint8)


def header_block(track: int, sector: int, disk_id: bytes) -> bytes:
    """A sector header: ``$08``, checksum, sector, track, the ID's two bytes reversed."""
    return bytes(header_blocks(track, [sector], disk_id)[0])


def data_block(data: bytes) -> bytes:
    """A data block: ``$07``, the 256 bytes, their XOR and two padding bytes."""
    if len(data) != 256:
        raise ValueError("a sector holds 256 bytes")
    return bytes(data_blocks(np.frombuffer(bytes(data), np.uint8))[0])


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


def d64_image(
    files: Dict[str, bytes],
    name: str = "TEST",
    id: str = "01",  # pylint: disable=redefined-builtin
) -> d64fmt.D64:
    """A formatted 35-track D64 holding ``files`` as PRG files (each with its load
    address), its BAM and directory on track 18."""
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
    rows = [np.frombuffer(b, np.uint8) for t in range(1, TRACKS + 1) for b in data[t]]
    return d64fmt.D64(np.stack(rows))


def disk_1541(
    files: Dict[str, bytes],
    name: str = "TEST",
    id: str = "01",  # pylint: disable=redefined-builtin
) -> Dict[Tuple[int, int], np.ndarray]:
    """A formatted 1541 disk holding ``files`` as PRG files (each with its load address),
    its BAM and directory on track 18: ``{(0, halftrack): cells}``."""
    image = d64_image(files, name, id)
    disk_id = image.disk_id
    return {
        (0, 2 * t): track_bits(
            t, [bytes(r) for r in image.data[image.span(t)]], disk_id
        )
        for t in range(1, TRACKS + 1)
    }
