"""ImageDisk (IMD) images, 1581 capture records (``images.mfmcap``) and their decoded
disks, and IMD as a drive disk."""

import datetime
import json

import numpy as np
import pytest
from imagegen import errored_d81, random_d64

from vagrant_moses.drive import MfmDisk as MediaDisk
from vagrant_moses.images import D81, d81, disks, imd, mfm, mfmcap, write_d64
from vagrant_moses.images.mfm import SectorSpec
from vagrant_moses.images.mfmcap import (
    MfmCapture,
    MfmDisk,
    decode_ids,
    load_captures,
    save_captures,
)
from vagrant_moses.images.sector import SectorError as E
from vagrant_moses.wd1772 import CRCE

HEADER = b"IMD 1.18: 09/10/2026 12:00:00\r\ntest"
CYL, HEAD = 3, 0
SIDE = mfm.head_side(HEAD)


def handmade():
    """Two tracks written byte by byte from the IMD.TXT chapter 6 layout."""
    t0 = bytes([5, 0, 1 | 0x40, 3, 2]) + bytes([1, 3, 2]) + bytes([0, 0, 0])
    t0 += bytes([1]) + bytes(range(256)) * 2
    t0 += bytes([4, 0xE5]) + bytes([0])
    t1 = bytes([5, 1, 0 | 0x80, 2, 0xFF]) + bytes([7, 9]) + bytes([3, 3])
    t1 += (256).to_bytes(2, "little") + (1024).to_bytes(2, "little")
    t1 += bytes([7]) + bytes([0x55]) * 256 + bytes([6, 0x11])
    return HEADER + b"\x1a" + t0 + t1


def test_parse_handmade():
    image = imd.read_imd(handmade())
    assert image.header == HEADER and len(image.tracks) == 2
    t0, t1 = image.tracks
    assert (t0.mode, t0.cylinder, t0.head) == (5, 0, 1)
    assert list(t0.r) == [1, 3, 2] and list(t0.h) == [0, 0, 0] and list(t0.c) == [0] * 3
    assert np.array_equal(t0.data[0], np.tile(np.arange(256, dtype=np.uint8), 2))
    assert (t0.data[1] == 0xE5).all() and t0.deleted[1] and not t0.error[1]
    assert t0.data[2] is None and t0.size_code == 2
    assert list(t1.c) == [3, 3] and list(t1.h) == [0, 0]
    assert list(t1.sizes) == [256, 1024]
    assert t1.deleted[0] and t1.error[0] and (t1.data[0] == 0x55).all()
    assert t1.error[1] and not t1.deleted[1] and (t1.data[1] == 0x11).all()
    assert t1.size_code == 0xFF


def test_write_is_inverse_of_read():
    raw = handmade()
    assert imd.write_imd(imd.read_imd(raw)) == raw.replace(
        bytes([7]) + bytes([0x55]) * 256, bytes([8, 0x55])
    )


@pytest.mark.parametrize(
    "raw",
    [
        b"IMX 1.18",
        b"IMD 1.18 no eof",
        HEADER + b"\x1a" + bytes([5, 0, 0, 1, 2, 1, 9]),
        HEADER + b"\x1a" + bytes([5, 0, 0, 1, 2, 1]),
    ],
)
def test_bad_images(raw):
    with pytest.raises(ValueError):
        imd.read_imd(raw)


def _imd_track(size, count=2, head=0):
    data = [np.arange(size, dtype=np.uint32).astype(np.uint8) + i for i in range(count)]
    ids = np.arange(1, count + 1, dtype=np.uint8), np.full(count, 7, np.uint8)
    flags = np.zeros(count, bool)
    heads, sizes = np.full(count, head, np.uint8), np.full(count, size)
    return imd.ImdTrack(5, 7, head, *ids, heads, sizes, data, flags, flags)


@pytest.mark.parametrize("size,code", [(128, 0), (16384, 7), (300, 0xFF), (64, 0xFF)])
def test_a_size_without_a_code_is_written_in_the_size_table(size, code):
    track = _imd_track(size)
    raw = imd.write_imd(imd.Imd(HEADER, [track, track]))
    assert raw[len(HEADER) + 5] == track.size_code == code
    table = size.to_bytes(2, "little") * 2 if code == 0xFF else b""
    assert raw[len(HEADER) + 8 :].startswith(table + b"\x01\x00\x01")
    back = imd.read_imd(raw).tracks
    assert len(back) == 2
    for got in back:
        assert got.sizes.tolist() == [size] * 2
        assert all(np.array_equal(a, b) for a, b in zip(got.data, track.data))


@pytest.mark.parametrize("code", [8, 25, 254])
def test_a_size_code_without_a_size_is_refused(code):
    """The compressed sector would fill as much memory as the code asks for."""
    raw = HEADER + b"\x1a" + bytes([5, 0, 0, 1, code, 1, 2, 0xE5])
    with pytest.raises(ValueError, match=f"sector size of {code}"):
        imd.read_imd(raw)


def test_a_head_is_one_bit_and_an_id_any_byte():
    start = HEADER + b"\x1a"
    (track,) = imd.read_imd(start + bytes([5, 0, 3, 1, 0, 1, 0])).tracks
    assert track.head == 1 and track.h.tolist() == [1]
    (track,) = imd.read_imd(start + bytes([5, 0, 0x41, 1, 0, 1, 9, 0])).tracks
    assert track.head == 1 and track.h.tolist() == [9]


def test_media_roundtrip():
    image = imd.read_imd(handmade())
    media = imd.to_tracks(image)
    data, mark = media[(0, 1)]
    rec = mfm.decode_track(data, mark, True).sectors
    assert list(rec["r"]) == [1, 3, 2] and list(rec["error"]) == [1, 1, 4]
    assert rec["flags"][1] & mfm.Flag.DELETED
    disk = MfmDisk.from_media("imd", media, image)
    back = imd.from_decodes(disk.tracks, HEADER)
    assert imd.write_imd(back) == imd.write_imd(image)
    assert imd.from_decodes({}).header.startswith(imd.MAGIC)


def test_from_decodes_skips_unreadable_ids():
    specs = mfm.standard_layout(4, 1, errors=[1, 9, 1, 2, 1, 1, 1, 1, 1, 1])
    data, mark = mfm.encode_track(specs)
    track = imd.track_from_decodes((4, 0), [mfm.decode_track(data, mark, True)])
    assert list(track.r) == [1, 3, 5, 6, 7, 8, 9, 10]
    assert list(track.h) == [1] * 8 and track.head == 0
    raw = imd.write_imd(imd.Imd(HEADER, [track]))
    assert raw[len(HEADER) + 3] == 0x40
    assert imd.track_from_decodes((4, 0), []) is None


def test_crowded_track_shrinks_gap():
    specs = [SectorSpec(0, 0, r, 1, np.full(256, r, np.uint8)) for r in range(1, 19)]
    data, mark = mfm.encode_track(specs, n=12000)
    track = imd.track_from_decodes((0, 1), [mfm.decode_track(data, mark, True)])
    layout = imd.specs(track)
    assert {s.gap3 for s in layout} == {
        (6250 - 32 - 18 * (2 * 15 + 7 + 22 + 3 + 256)) // 18
    }
    rec = mfm.decode_track(*mfm.encode_track(layout), True).sectors
    assert len(rec) == 18 and (rec["error"] == 1).all()
    track.sizes[:] = 1024
    track.data = [np.zeros(1024, np.uint8)] * 18
    with pytest.raises(ValueError, match="exceed the track"):
        imd.specs(track)


def test_non_mfm_mode_rejected():
    image = imd.read_imd(handmade())
    image.tracks[0].mode = 2
    with pytest.raises(ValueError, match="250 kbps MFM"):
        imd.to_tracks(image)
    with pytest.raises(ValueError, match="250 kbps MFM"):
        disks.to_disk("imd", image)


def test_default_header():
    when = datetime.datetime(2026, 10, 9, 8, 7, 6)
    assert imd.default_header("hi", when) == b"IMD 1.18: 09/10/2026 08:07:06\r\nhi"
    assert imd.default_header().startswith(imd.MAGIC)


def test_size_code():
    assert [mfm.size_code(s) for s in (128, 256, 512, 1024)] == [0, 1, 2, 3]
    for size in (300, 64, 2048):
        with pytest.raises(ValueError):
            mfm.size_code(size)


def test_imd_of_a_1581_disk_is_a_1581_drive_disk():
    image = D81(np.random.default_rng(9).integers(0, 256, (3200, 256), np.uint8))
    decodes = MfmDisk.from_media("d81", d81.to_tracks(image)).tracks
    raw = imd.write_imd(imd.from_decodes(decodes, HEADER))
    assert disks.sniff(raw) == "imd" and disks.DRIVE_MODELS["imd"] == "1581"
    disk = disks.load(raw)
    assert isinstance(disk, MediaDisk) and len(disk.tracks) == 160
    assert np.array_equal(d81.read_d81(disks.from_disk(disk, "d81")).data, image.data)


def test_d81_errors_roundtrip_through_a_disk_of_tracks():
    image, expect = errored_d81()
    back = d81.from_decodes(MfmDisk.from_media("d81", d81.to_tracks(image)).tracks)
    assert np.array_equal(back.errors, expect)
    assert np.array_equal(back.data, image.data)


def _revs(count=3):
    specs = mfm.standard_layout(CYL, SIDE, np.ones((10, 512), np.uint8))
    return [mfm.encode_track(specs)[0] for _ in range(count)]


def test_decode_ids():
    ids = np.array([[CYL, SIDE, r, 2, 0, 0] for r in (1, 2, 2, 12)], np.uint8)
    assert mfmcap.ST_CRC == CRCE
    status = np.array([0, CRCE, 0, 0], np.uint8)
    us = 1000.0 + mfm.BYTE_US * np.array([50, 659, 1268, 1877])
    track = decode_ids(ids, status, us, [1000.0, 201000.0], CYL, SIDE)
    rec = track.sectors
    assert list(rec["id_pos"]) == [50, 659, 1268, 1877]
    assert list(rec["error"]) == [E.OK, E.HEADER_CHECKSUM, E.OK, E.OK]
    assert rec["flags"][3] == mfm.Flag.FOREIGN and rec["flags"][2] == 0
    odd = decode_ids([[CYL, SIDE, 1, 3, 0, 0]], [0], [64.0])
    assert odd.sectors["id_pos"][0] == 2 and odd.sectors["flags"][0] & mfm.Flag.ODD_SIZE


def test_capture_save_load(tmp_path):
    revs = _revs()
    cap = MfmCapture(
        "track",
        CYL,
        HEAD,
        side_select=SIDE,
        data=np.concatenate(revs),
        rev_offsets=np.arange(4) * 6250,
        rev_start_us=[0, 200000, 400000],
        rev_end_us=[200000, 400000, 600000],
        rev_status=[0, 0, 0],
        meta={"rpm": 300.0},
    )
    ids = MfmCapture(
        "ids",
        CYL,
        HEAD,
        ids=[[CYL, SIDE, r, 2, 0, 0] for r in range(1, 11)],
        id_status=np.zeros(10),
        id_us=np.arange(10) * 19488.0 + 1600,
        index_us=[0.0, 200000.0],
    )
    assert cap.key == (CYL, HEAD) and len(cap.revolutions()) == 3
    save_captures(tmp_path / "a.npz", [cap])
    save_captures(tmp_path / "b.npz", [ids])
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    back = load_captures(tmp_path)
    assert len(back) == 2 and back[0].meta == {"rpm": 300.0}
    assert np.array_equal(back[0].data, cap.data) and back[0].side_select == SIDE
    assert back[1].ids.shape == (10, 6) and back[1].kind == "ids"
    assert load_captures(tmp_path / "other.npz") is None
    assert load_captures(tmp_path / "a.txt") is None
    disk = mfmcap.load_disk(tmp_path / "a.npz")
    assert len(disk.tracks[(CYL, HEAD)]) == 3 and not disk.ids
    disk = MfmDisk.from_captures(back)
    assert list(disk.ids[(CYL, HEAD)][0].sectors["id_pos"][:2]) == [50, 659]
    assert len(disk.decodes()[(CYL, HEAD)]) == 4
    media = MfmCapture.from_media((CYL, HEAD), revs[0], source="x")
    assert media.meta == {"source": "x"} and np.array_equal(
        media.revolutions()[0], revs[0]
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "flux"},
        {"side_select": SIDE ^ 1},
        {"bogus": [1]},
    ],
)
def test_capture_validation(bad):
    args = {"kind": "track", "cylinder": 0, "head": 0} | bad
    with pytest.raises((ValueError, TypeError)):
        MfmCapture(**args)
    with pytest.raises(AttributeError):
        _ = MfmCapture("track", 0, 0).nothing


def test_future_version_rejected(tmp_path):
    np.savez(tmp_path / "v.npz", nybulah_mfm=np.array([mfmcap.VERSION + 1, 0]))
    with pytest.raises(ValueError, match="version"):
        load_captures(tmp_path / "v.npz")


def test_load_disk_kinds(tmp_path):
    raw = imd.write_imd(imd.Imd(b"IMD 1.18: x", []))
    (tmp_path / "e.imd").write_bytes(raw)
    disk = mfmcap.load_disk(tmp_path / "e.imd")
    assert disk.kind == "imd" and not disk.tracks
    image = D81(np.random.default_rng(2).integers(0, 256, (3200, 256), np.uint8))
    (tmp_path / "x.d81").write_bytes(d81.write_d81(image))
    assert len(mfmcap.load_disk(tmp_path / "x.d81").tracks) == 160
    (tmp_path / "junk.bin").write_bytes(b"x" * 10)
    assert mfmcap.load_disk(tmp_path / "junk.bin") is None
    (tmp_path / "x.d64").write_bytes(write_d64(random_d64()))
    assert mfmcap.load_disk(tmp_path / "x.d64") is None
    assert mfmcap.load_disk(tmp_path) is None
    assert json.loads(json.dumps(MfmDisk("capture", []).decodes())) == {}
