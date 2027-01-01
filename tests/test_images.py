"""Disk images to the drives' media and back, sniffing, and track statistics."""

import socket
from urllib.parse import urlparse

import gcr
import numpy as np
import pytest
from imagegen import formatted_d81, random_d64, random_d71
from vagrant_moses.images.synth import simulate_capture

from vagrant_moses import images, media, roms
from vagrant_moses.drive import (
    MARK,
    MODELS,
    WEAK,
    Disk,
    Drive,
    MfmDisk,
    MfmTrack,
    Track,
)
from vagrant_moses.images import (
    D81,
    G64,
    G64Track,
    Nib,
    NibEntry,
    SectorError,
    d64_to_g64,
    disks,
    mfm,
    p64,
    stats,
    write_d64,
    write_d71,
    write_d81,
    write_g64,
    write_nbz,
    write_nib,
)
from vagrant_moses.images.g64 import SIDE1
from vagrant_moses.images.nib import NIB_TRACK
from vagrant_moses.images.sector import decode_track
from vagrant_moses.images.stats import SectorFlag, TrackKind

E = SectorError
PRG = b"\x01\x08" + bytes(range(200)) * 2
FILES = {"HELLO": PRG, "WORLD": b"\x00\xc0" + bytes(600)}


def _sectors(disk, track, side=0):
    """Decoded sectors of one whole track of a :class:`Disk`."""
    header = track + 35 * side
    cells = disk.tracks[(side, 2 * track)].cells
    return decode_track(cells, header, sectors=gcr.sectors_per_track(track))


def test_d64_through_disk_and_back():
    image = gcr.d64_image(FILES, "DISK", "AB")
    raw = write_d64(image)
    disk = Disk.from_image(raw)
    assert sorted(disk.tracks) == [(0, 2 * t) for t in range(1, 36)]
    for track in (1, 18, 25, 35):
        dec = _sectors(disk, track)
        assert (dec.errors == E.OK).all()
        assert np.array_equal(dec.data, image.data[image.span(track)])
        assert {bytes(i) for i in dec.ids} == {b"AB"}
    back = disk.to_image("d64")
    assert back == raw
    assert [(f.name, f.data) for f in media.read_disk(back)] == list(FILES.items())


def test_d64_error_info_becomes_bad_sectors():
    image = random_d64(768)
    image.errors[[5, 100, 400, 600]] = [E.DATA_CHECKSUM, E.HEADER_NOT_FOUND, 0x0B, 9]
    image.errors[image.span(33)] = E.NO_SYNC
    raw = write_d64(image)
    disk = Disk.from_image(raw, seed=3, write_protect=True)
    assert disk.seed == 3 and disk.write_protect and len(disk.tracks) == 40
    assert _sectors(disk, 1).errors[5] == E.DATA_CHECKSUM
    back = images.read_d64(disk.to_image("d64"))
    assert np.array_equal(back.errors, image.errors)
    good = image.errors == E.OK
    assert np.array_equal(back.data[good], image.data[good])


def test_d71_through_disk_and_back():
    image = random_d71()
    image.errors[900] = E.DATA_CHECKSUM
    raw = write_d71(image)
    disk = Disk.from_image(raw)
    assert len(disk.tracks) == 70 and (1, 36) in disk.tracks
    dec = _sectors(disk, 18, side=1)
    assert (dec.errors == E.OK).all()
    assert np.array_equal(dec.data, image.data[image.span(53)])
    assert disk.to_image("d71") == raw
    assert disk.to_image("g71")[:8] == b"GCR-1571"
    with pytest.raises(ValueError, match="one side"):
        disk.to_image("d64")
    with pytest.raises(ValueError, match="one side"):
        disk.to_image("nib")


def test_d81_through_mfm_disk_and_back():
    image = formatted_d81()
    image.data[D81.index(1, 0)] = 0x5A
    image.errors[[10, 11]] = E.DATA_CHECKSUM
    raw = write_d81(image)
    disk = MfmDisk.from_image(raw)
    assert len(disk.tracks) == 160 and isinstance(disk.tracks[(0, 1)], MfmTrack)
    assert (disk.tracks[(39, 0)].flags == MARK).sum() == 60
    assert disk.to_image() == raw
    assert disk.to_image("d81") == raw
    assert images.read_d81(disk.to_image()).info()["name"] == "NYBULAH"
    with pytest.raises(ValueError, match="MfmDisk"):
        Disk.from_image(raw)
    with pytest.raises(ValueError, match="not a MfmDisk"):
        MfmDisk.from_image(write_d64(random_d64()))


def test_g64_through_disk_is_byte_exact():
    g64 = d64_to_g64(random_d64(), progress=False)
    rng = np.random.default_rng(1)
    g64.tracks[37] = G64Track(rng.integers(0, 256, 7142, np.uint8), 2)
    raw = write_g64(g64)
    disk = Disk.from_image(raw)
    assert (0, 37) in disk.tracks and len(disk.tracks[(0, 37)].cells) == 8 * 7142
    assert disk.to_image("g64") == raw
    g71 = write_g64(G64({2: g64.tracks[2], 2 | SIDE1: g64.tracks[4]}))
    assert sorted(Disk.from_image(g71).tracks) == [(0, 2), (1, 2)]
    assert Disk.from_image(g71).to_image("g64") == g71


def test_odd_lengths_complete_their_last_byte_and_bad_halftracks_refuse():
    cells = np.tile([1, 0, 1], 20001)
    raw = Disk({(0, 2): cells}).to_image("g64")
    data = images.read_g64(raw).tracks[2].data
    assert len(data) == -(-len(cells) // 8)
    assert np.array_equal(gcr.raw_bits(data)[: len(cells)], cells)
    for half in (0, 1, 86):
        with pytest.raises(ValueError, match="no G64 entry"):
            Disk({(0, half): cells}).to_image("g64")
    with pytest.raises(ValueError, match="cannot write"):
        Disk({(0, 2): cells}).to_image("nb2")


def test_nib_and_nbz_through_disk():
    image = random_d64(seed=2)
    disk = Disk.from_image(write_d64(image))
    disk.tracks[(0, 72)] = Track(np.ones(50000, np.uint8))
    for kind in ("nib", "nbz"):
        raw = disk.to_image(kind)
        assert images.sniff(raw) == kind
        back = Disk.from_image(raw)
        assert (back.tracks[(0, 72)].cells == 1).all()
        del back.tracks[(0, 72)]
        assert (
            images.read_d64(back.to_image("d64")).data.tobytes() == image.data.tobytes()
        )
    nib = images.read_nib(disk.to_image("nib"))
    assert all(e.data.shape == (NIB_TRACK,) for e in nib.entries)
    assert [e.zone for e in nib.entries][:2] == [3, 3]


def test_nb2_is_sniffed_and_read():
    g64 = d64_to_g64(random_d64(), progress=False)
    bits = gcr.raw_bits(g64.tracks[36].data)
    cap = np.packbits(simulate_capture(bits, 8 * NIB_TRACK, 1234))
    nb2 = Nib([NibEntry(36, 2, np.tile(cap, (4, 4, 1)))], 2, True, 4)
    for raw, kind in ((write_nib(nb2), "nb2"), (write_nbz(nb2), "nbz")):
        assert images.sniff(raw) == kind
        disk = Disk.from_image(raw)
        dec = decode_track(disk.tracks[(0, 36)].cells, 18)
        assert (dec.errors == E.OK).all()
    assert not disks.is_nb2(write_nib(Nib([NibEntry(36, 2, cap)])))


def test_p64_through_disk_keeps_weak_cells():
    disk = Disk.from_image(write_d64(random_d64()), write_protect=True)
    weak = np.zeros(len(disk.tracks[(0, 2)].cells), np.uint8)
    weak[3000:3400] = 1
    disk.tracks[(0, 2)].weak = weak
    raw = disk.to_image("p64")
    assert images.sniff(raw) == "p64"
    back = Disk.from_image(raw)
    assert back.write_protect and back.tracks[(0, 4)].weak is None
    assert not Disk.from_image(raw, write_protect=False).write_protect
    for key, track in disk.tracks.items():
        got = back.tracks[key]
        firm = track.weak == 0 if track.weak is not None else slice(None)
        assert np.array_equal(got.cells[firm], track.cells[firm])
    assert np.array_equal(back.tracks[(0, 2)].weak, weak)
    del back.tracks[(0, 2)]
    side1 = Disk({(1, 2): disk.tracks[(0, 4)].cells})
    assert images.read_p64(side1.to_image("p64")).sides == 2
    cells, weak = p64.track_cells(images.P64Track(np.zeros(0, np.uint32)), 3)
    assert len(cells) == 61538 and not cells.any() and not weak.any()


def test_sniff_parse_and_load(tmp_path):
    raws = {
        "d64": write_d64(random_d64()),
        "d71": write_d71(random_d71()),
        "d81": write_d81(formatted_d81()),
    }
    for kind, raw in raws.items():
        assert images.sniff(raw) == kind and images.parse(raw)[0] == kind
        path = tmp_path / f"x.{kind}"
        path.write_bytes(raw)
        assert images.sniff(path) == kind
    assert isinstance(images.load(tmp_path / "x.d81"), MfmDisk)
    assert isinstance(images.load(str(tmp_path / "x.d64")), Disk)
    assert images.load(raws["d64"], "d64", rpm=310.0).rpm == 310.0
    with pytest.raises(ValueError, match="unrecognised"):
        images.sniff(b"\x07garbage")
    with pytest.raises(ValueError, match="unknown"):
        images.parse(raws["d64"], "t64")
    with pytest.raises(ValueError, match="unknown"):
        disks.to_disk("t64", None)


def _stats_disk():
    """A D64's disk with a killer, an unformatted, a half, a foreign and a
    duplicated track, bad checksums and weak cells."""
    image = random_d64(seed=4, disk_id=b"AB")
    image.errors[image.span(3).start + 2] = E.DATA_CHECKSUM
    image.errors[image.span(3).start + 4] = E.HEADER_CHECKSUM
    image.errors[image.span(4).start + 1] = E.ID_MISMATCH
    image.errors[image.span(4).start + 6] = E.DATA_NOT_FOUND
    disk = Disk.from_image(write_d64(image))
    n = len(disk.tracks[(0, 40)].cells)
    disk.tracks[(0, 40)] = Track(np.ones(n, np.uint8))
    disk.tracks[(0, 42)] = Track(np.zeros(n, np.uint8))
    disk.tracks[(0, 37)] = Track(disk.tracks[(0, 36)].cells)
    disk.tracks[(0, 14)] = Track(disk.tracks[(0, 16)].cells)
    secs = [image.data[image.span(5)][s].tobytes() for s in range(21)]
    parts = [gcr.sector_cells(5, s, secs[s], b"AB") for s in range(21)]
    parts.insert(5, gcr.sector_cells(5, 3, secs[3], b"AB"))
    gap = gcr.raw_bits([0x55] * 4)
    disk.tracks[(0, 10)] = Track(np.concatenate([c for p in parts for c in (p, gap)]))
    weak = np.zeros(len(disk.tracks[(0, 2)].cells), np.uint8)
    weak[100:150] = 1
    disk.tracks[(0, 2)].weak = weak
    return disk


def test_disk_stats():
    tracks, sectors = images.disk_stats(_stats_disk())
    row = {int(r["halftrack"]): r for r in tracks}
    assert len(tracks) == 36 and len(sectors) == int(tracks["headers"].sum())
    clean = row[2]
    assert clean["kind"] == TrackKind.FORMATTED and clean["weak"] == 50
    assert clean["zone"] == clean["std_zone"] == 3 and clean["cells"] == 8 * 7692
    assert (clean["sectors"], clean["ok"], clean["missing"]) == (21, 21, 0)
    assert clean["syncs"] == 42 and clean["sync_min"] >= 40 and not clean["odd"]
    assert row[70]["zone"] == 0 and row[70]["expected"] == 17
    assert row[40]["kind"] == TrackKind.KILLER and row[40]["missing"] == 19
    assert row[42]["kind"] == TrackKind.NO_SYNC and row[42]["syncs"] == 0
    assert row[37]["half"] and row[37]["header_track"] == 18
    assert row[37]["sectors"] == 19 and not row[37]["foreign"]
    assert row[14]["header_track"] == 8 and row[14]["foreign"] == 21
    assert row[14]["sectors"] == 0 and row[14]["missing"] == 21
    three = row[6]
    assert three["bad_data"] == 1 and three["bad_header"] == 1
    assert three["missing"] == 1 and three["ok"] == 19
    four = row[8]
    assert four["no_data"] == 1 and four["ok"] == 19 and four["sectors"] == 21
    dup = row[10]
    assert dup["duplicates"] == 2 and dup["sectors"] == 21 and dup["ok"] == 21
    assert dup["cells"] != 8 * 7692
    mine = sectors[sectors["halftrack"] == 8]
    assert mine["error"][mine["sector"] == 1][0] == E.ID_MISMATCH
    assert (mine["id"][mine["sector"] == 0][0] == list(b"AB")).all()
    flags = sectors["flags"][(sectors["halftrack"] == 6) & (sectors["sector"] == 2)]
    assert flags[0] == SectorFlag.BAD_DATA
    assert (sectors["data_cells"][sectors["halftrack"] == 2] >= 2600).all()


def test_track_stats_short_data_and_odd_gap():
    ok = gcr.sector_cells(1, 0, bytes(256), b"AB")
    short = np.concatenate((ok[:-400], gcr.sync(), gcr.raw_bits([0x55] * 300)))
    row, rec = stats.track_stats(short, halftrack=2)
    assert rec["flags"][0] & SectorFlag.SHORT_DATA and row["odd"][0] == 1
    hdr = 8 * gcr.SYNC_BYTES + 80
    wide = np.concatenate((ok[:hdr], gcr.raw_bits([0x55] * 20), ok[hdr:]))
    wide = np.concatenate((wide, gcr.raw_bits([0x55] * 400)))
    row, rec = stats.track_stats(wide, halftrack=2)
    assert rec["flags"][0] & SectorFlag.ODD_GAP and row["missing"][0] == 20
    row, rec = stats.track_stats(np.concatenate((gcr.sync(), gcr.raw_bits(bytes(800)))))
    assert row["kind"][0] == TrackKind.UNFORMATTED and len(rec) == 0
    assert stats.density(50000) == 0 and stats.density(61538) == 3
    assert stats.disk_id(Disk({})) is None
    assert len(images.disk_stats(Disk({}))[0]) == 0


def test_mfm_stats():
    image = formatted_d81()
    image.errors[[0, 1]] = E.DATA_CHECKSUM
    image.errors[[20, 21]] = E.HEADER_NOT_FOUND
    image.errors[[42, 43]] = E.HEADER_CHECKSUM
    disk = MfmDisk.from_image(write_d81(image))
    specs = mfm.standard_layout(5, 0)
    specs[2].r = 2
    specs[3] = mfm.SectorSpec(5, 0, 4, 1, np.zeros(256, np.uint8))
    data, mark = mfm.encode_track(specs)
    flags = mark.astype(np.uint8) * MARK
    flags[1000:1010] |= WEAK
    disk.tracks[(5, 1)] = MfmTrack(data, flags)
    disk.tracks[(6, 1)] = MfmTrack(np.full(6250, 0x4E, np.uint8))
    tracks, sectors = images.mfm_stats(disk)
    row = {(int(r["cylinder"]), int(r["head"])): r for r in tracks}
    assert len(tracks) == 160 and len(sectors) == int(tracks["records"].sum())
    clean = row[(10, 0)]
    assert (clean["sectors"], clean["ok"], clean["missing"]) == (10, 10, 0)
    assert clean["bytes"] == 6250 and clean["marks"] == 60
    head1, head0 = row[(0, 1)], row[(0, 0)]
    assert head1["bad_data"] == 1 and head1["ok"] == 9
    assert head0["no_id"] == 1 and head0["missing"] == 1
    assert row[(1, 1)]["bad_id"] == 1 and row[(1, 1)]["missing"] == 1
    odd = row[(5, 1)]
    assert odd["duplicates"] == 2 and odd["odd_size"] == 1 and odd["weak"] == 10
    assert odd["missing"] == 1 and odd["sectors"] == 9
    assert row[(6, 1)]["kind"] == TrackKind.UNFORMATTED and row[(6, 1)]["missing"] == 10
    assert len(images.mfm_stats(MfmDisk({}))[0]) == 0


@pytest.fixture(scope="session", name="dos1541")
def fixture_dos1541():
    """The real 1541 DOS ROM; skips only when its mirror is unreachable."""
    try:
        return roms.drive_rom("1541")
    except roms.RomFetchError as e:
        try:
            socket.getaddrinfo(urlparse(roms.DRIVE_ROM_MIRROR).hostname, 443)
        except OSError:
            pytest.skip(f"drive ROMs unavailable offline ({e})")
        raise


@pytest.mark.roms
def test_dos_reads_a_file_from_a_d64(dos1541):
    raw = write_d64(gcr.d64_image({"HELLO": PRG}, "DISK", "AB"))
    d = Drive("1541", rom=dos1541, disk=Disk.from_image(raw))
    d.run(1_500_000)

    def job(code, track, sector):
        d.write(6, bytes([track, sector]))
        d.poke(0, code)
        for _ in range(300):
            d.run(10_000)
            if not d.peek(0) & 0x80:
                break
        return d.peek(0)

    assert job(0xB0, 18, 0) == 1 and d.read(0x12, 2) == b"AB"
    assert job(0x80, 18, 1) == 1 and d.read(0x305, 5) == b"HELLO"
    track, sector = d.read(0x303, 2)
    assert job(0x80, track, sector) == 1 and d.read(0x302, 254) == PRG[:254]


@pytest.mark.parametrize("extra", [0, 1, 3])
@pytest.mark.parametrize("sig", [b"GCR-1541", b"GCR-1571"])
def test_a_truncated_g64_header_is_a_value_error(sig, extra):
    with pytest.raises(ValueError, match="header at 0 is outside"):
        disks.load(sig + bytes(extra))


def test_drive_models_name_each_kind_drive():
    assert set(disks.DRIVE_MODELS) == set(disks.KINDS)
    assert {k for k, m in disks.DRIVE_MODELS.items() if m != "1541"} == {
        "d71",
        "g71",
        "d81",
        "imd",
    }
    assert disks.DRIVE_MODELS["d81"] == "1581" and disks.DRIVE_MODELS["g71"] == "1571"
    assert set(disks.DRIVE_MODELS.values()) <= set(MODELS)
