"""1581 maps from logical sectors, ImageDisk records and drive bytes."""

import numpy as np

from vagrant_moses.drive import MfmDisk
from vagrant_moses.images import d81, image, imd, mfm, mfmcap
from vagrant_moses.images.diskmap import Cls, Kind, disk_map
from vagrant_moses.images.sector import SectorError


def test_clean_d81_as_imd_then_d81_with_two_errors():
    disk = d81.D81(np.zeros((3200, 256), np.uint8))
    clean = image.loads(d81.write_d81(disk))
    raw = imd.write_imd(imd.from_decodes(clean.tracks))
    mapped = disk_map(image.loads(raw), bins=100)
    assert mapped.grid.shape == (160, 100)
    assert np.all(mapped.grid == Cls.STANDARD)
    assert np.all(mapped.tracks["standard"])
    assert np.all(mapped.tracks["sectors"] == 10)
    assert np.all(mapped.tracks["expected"] == 10)
    disk.errors[d81.side_rows(3, 0)[:2]] = SectorError.DATA_CHECKSUM
    disk.errors[d81.side_rows(7, 1)[2:4]] = SectorError.NO_SYNC
    mapped = disk_map(image.loads(d81.write_d81(disk)))
    bad = mapped.tracks[~mapped.tracks["standard"]]
    assert list(zip(bad["cylinder"], bad["head"])) == [(3, 1), (7, 0)]
    assert bad["bad_data"].tolist() == [1, 0]
    assert bad["missing"].tolist() == bad["rnf"].tolist() == [0, 1]
    assert bad["sectors"].tolist() == [10, 9]
    assert mapped.keys[(mapped.grid > Cls.STANDARD).any(axis=1)].tolist() == [7, 14]
    assert {Kind.ID_MISSING, Kind.DATA_CHECKSUM} <= set(mapped.regions["kind"])


def test_media_layout_and_rate():
    specs = mfm.standard_layout(2, 1)
    specs[1], specs[2] = specs[2], specs[1]
    specs[3].gap2 += 2
    specs[4].gap3 -= 3
    specs[5].deleted = True
    specs[6].n = 1
    specs[6].data = specs[6].data[:256]
    disk = MfmDisk({(2, 0): mfm.encode_track(specs)}, rpm=360)
    mapped = disk_map(disk)
    row = mapped.tracks[0]
    assert row["interleave"] and row["odd_gap"] == 2 and row["bit_rate"] == 300000
    assert {
        Kind.ZONE,
        Kind.DATA_DELETED,
        Kind.DATA_SIZE,
        Kind.GAP_LONG,
        Kind.GAP_SHORT,
        Kind.INTERLEAVE,
    } <= set(mapped.regions["kind"])


def test_id_and_record_errors():
    specs = mfm.standard_layout(0, 0)
    specs[0].has_id = False
    specs[1].data = None
    specs[2].bad_id_crc = True
    specs[3].r = 5
    specs[5].r = 11
    media = {(0, 1): mfm.encode_track(specs)}
    mapped = disk_map(mfmcap.MfmDisk.from_media("test", media))
    row = mapped.tracks[0]
    assert row["bad_id"] == row["no_data"] == row["no_id"] == 1
    assert row["extra"] == row["duplicates"] == 2
    assert row["foreign"] == 1
    assert {
        Kind.HDR_CHECKSUM,
        Kind.HDR_DUPLICATE,
        Kind.HDR_SECTOR,
        Kind.ID_NO_DATA,
        Kind.DATA_ORPHAN,
    } <= set(mapped.regions["kind"])


def test_imd_rate_and_extra_sector():
    specs = mfm.standard_layout(0, 0)
    track = mfm.decode_track(*mfm.encode_track(specs), circular=True)
    source = imd.from_decodes({(0, 1): [track]})
    t = source.tracks[0]
    t.mode = 3
    for name in ("r", "c", "h", "sizes", "deleted", "error"):
        values = getattr(t, name)
        setattr(t, name, np.append(values, values[0]))
    t.data.append(t.data[0])
    mapped = disk_map(source)
    assert mapped.tracks[0]["bit_rate"] == 500000
    assert mapped.tracks[0]["extra"] == 1
    assert {Kind.ZONE, Kind.HDR_DUPLICATE} <= set(mapped.regions["kind"])
