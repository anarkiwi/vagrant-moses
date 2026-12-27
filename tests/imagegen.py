"""Synthetic disk images and captures for the ``vagrant_moses.images`` tests."""

from __future__ import annotations

import io
import zipfile

import numpy as np

from vagrant_moses.images import D64, D71, D81, gcr
from vagrant_moses.images.sector import SectorError, format_track

BAM = 357
NIB_BITS = 0x2000 * 8


def _random(kind, sectors, seed, disk_id):
    image = kind(np.random.default_rng(seed).integers(0, 256, (sectors, 256), np.uint8))
    image.data[BAM, 0xA2:0xA4] = list(disk_id)
    return image


def random_d64(sectors=683, seed=0, disk_id=b"XY"):
    """A D64 of random sectors with ``disk_id`` in its BAM."""
    return _random(D64, sectors, seed, disk_id)


def random_d71(seed=0, disk_id=b"QZ"):
    """A D71 of random sectors with ``disk_id`` in its BAM."""
    return _random(D71, 1366, seed, disk_id)


def errored_d81():
    """A random D81 with each kind of sector error on a pair of rows, and the errors its
    tracks read back as."""
    image = D81(np.random.default_rng(5).integers(0, 256, (3200, 256), np.uint8))
    pairs = {
        100: SectorError.HEADER_NOT_FOUND,
        202: SectorError.HEADER_CHECKSUM,
        304: SectorError.DATA_NOT_FOUND,
        406: SectorError.DATA_CHECKSUM,
    }
    for row, err in pairs.items():
        image.errors[row : row + 2] = err
        if err != SectorError.DATA_CHECKSUM:
            image.data[row : row + 2] = 0
    image.errors[500], image.errors[501] = SectorError.OK, SectorError.DATA_CHECKSUM
    expect = image.errors.copy()
    expect[500] = SectorError.DATA_CHECKSUM
    return image, expect


def zipped(members):
    """The bytes of a zip archive of ``members`` (name: data)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buf.getvalue()


def formatted_d81(name=b"NYBULAH", disk_id=b"QZ"):
    """A blank D81 laid out as the 1581 DOS new-disk code writes it."""
    image = D81(np.zeros((3200, 256), np.uint8))
    h = image.data[D81.index(40, 0)]
    h[:4] = [40, 3, ord("D"), 0]
    h[4:20] = 0xA0
    h[4 : 4 + len(name)] = list(name)
    h[20:22] = 0xA0
    h[22:24] = list(disk_id)
    h[24:29] = [0xA0, ord("3"), ord("D"), 0xA0, 0xA0]
    for s, link in ((1, (40, 2)), (2, (0, 0xFF))):
        b = image.data[D81.index(40, s)]
        b[:8] = [*link, ord("D"), ord("D") ^ 0xFF, *disk_id, 0xC0, 0]
        entries = b[16:].reshape(40, 6)
        entries[:, 0] = 40
        entries[:, 1:] = 0xFF
    used = image.data[D81.index(40, 1)][16:].reshape(40, 6)[39]
    used[0], used[1] = 36, 0xF0
    return image


def track_bits(track, seed=0, disk_id=b"ID", rpm=300.0, errors=None):
    """Cells of a DOS-formatted ``track`` of random sectors."""
    data = np.random.default_rng(seed).integers(
        0, 256, (gcr.sectors_per_track(track), 256), np.uint8
    )
    capacity = gcr.track_capacity(gcr.speed_zone(track), rpm)
    return gcr.to_bits(format_track(track, data, disk_id, errors, capacity))
