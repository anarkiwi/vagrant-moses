"""SCP and KryoFlux flux images and the format-independent capture container
(``images.image``): loading, layout votes, revolutions and conversions."""

import numpy as np
import pytest
from imagegen import random_d64, random_d71, track_bits, zipped
from vagrant_moses.images.synth import simulate_capture

from vagrant_moses.images import (
    G64,
    P64,
    G64Track,
    Nib,
    NibEntry,
    d64_to_g64,
    disks,
    g64_to_d71,
    gcr,
    image as images,
    kryoflux,
    simulate_flux,
    write_d64,
    write_d71,
    write_g64,
    write_nbz,
    write_nib,
    write_p64,
)
from vagrant_moses.images.cycle import TrackKind
from vagrant_moses.images.g64 import EXT_DTYPE, SIDE1
from vagrant_moses.images.image import load, loads, to_d64, to_g64, to_p64
from vagrant_moses.images.kryoflux import read_stream, read_streams, write_stream
from vagrant_moses.images.nib import NIB_TRACK
from vagrant_moses.images.p64 import (
    ROTATION_TICKS,
    STRONG,
    estimate_zone,
    track_from_bits,
    track_times,
)
from vagrant_moses.images.scp import (
    FLAG_TPI96,
    SCP,
    FluxTrack,
    is_scp,
    read_scp,
    write_scp,
)
from vagrant_moses.images.sector import SectorError

ZONE_TRACK = {3: 1, 2: 20, 1: 26, 0: 31}
JITTER = 0.05


def _track_bits(track, seed=0):
    return track_bits(track, seed, b"ID")


def _flux_track(bits, zone, revs=3, rpm=300.0, seed=0, hz=40e6):
    times, index = simulate_flux(bits, zone, revs, JITTER, rpm, rng=seed)
    samples = np.rint(times * hz).astype(np.int64)
    return FluxTrack(np.diff(np.concatenate(([0], samples))), np.rint(index * hz), hz)


def _stream_files(cylinders=(17, 18)):
    return {
        f"track{cyl:02d}.0.raw": write_stream(_flux_track(_track_bits(cyl + 1), 2))
        for cyl in cylinders
    }


def test_nbz_and_nb2_load_as_captures():
    g64 = d64_to_g64(random_d64(), progress=False)
    entries = [
        NibEntry(
            key,
            track.speed,
            gcr.to_bytes(simulate_capture(gcr.to_bits(track.data), 8 * NIB_TRACK)),
        )
        for key, track in g64.tracks.items()
    ]
    image = loads(write_nbz(Nib(entries)), "x.nbz")
    assert image.kind == "nbz" and not image.meta["nb2"]
    d64 = to_d64(image)
    assert (d64.errors == SectorError.OK).all()
    assert np.array_equal(d64.data, random_d64().data)
    nb2 = Nib([NibEntry(36, 2, np.tile(entries[17].data, (4, 4, 1)))], 2, True, 4)
    assert loads(write_nib(nb2)).kind == "nb2"
    assert loads(write_nbz(nb2)).meta["nb2"]
    with pytest.raises(ValueError, match="x.bin: unrecognised"):
        loads(b"\x07garbage", "x.bin")


def test_g71_ext_loads_and_writes_back():
    rng = np.random.default_rng(2)
    ext = np.zeros(168, EXT_DTYPE)
    ext[0] = (100, 7000, 3250, 0x55, 0, 2, 1)
    tracks = {
        2: G64Track(rng.integers(0, 256, 7692, dtype=np.uint8), 3),
        3
        | SIDE1: G64Track(
            rng.integers(0, 256, 7000, dtype=np.uint8), rng.integers(0, 4, 7000)
        ),
    }
    raw = write_g64(G64(tracks, ext=ext))
    image = loads(raw)
    assert image.kind == "g71" and image.meta["ext"][0]["bitcell_ns"] == 3250
    assert (
        image.tracks[3 | SIDE1][0].zone == np.bincount(tracks[3 | SIDE1].speed).argmax()
    )
    assert write_g64(to_g64(image)) == raw


@pytest.mark.parametrize("zone", range(4))
@pytest.mark.parametrize("rpm", [297.0, 303.0])
def test_flux_bit_recovery_with_jitter(zone, rpm):
    """Intervals decode within half a cell; index normalisation removes the 1% speed error.

    Transition jitter of 0.05 cell gives intervals a 0.071 cell spread, so the
    half-cell margin is 7 standard deviations: about 2e-12 errors per interval.
    """
    bits = _track_bits(ZONE_TRACK[zone], zone)
    flux = _flux_track(bits, zone, rpm=rpm, seed=zone)
    assert estimate_zone(np.diff(flux.ticks()[0])) == zone
    cap = images.flux_capture(*flux.ticks())
    assert cap.zone == zone and cap.revolutions == 3
    for rev in range(1, 3):
        assert np.array_equal(cap.bits[cap.index[rev] : cap.index[rev + 1]], bits)
    rev, cycle = images.revolution(cap)
    assert cycle.kind == TrackKind.FORMATTED and cycle.length == len(bits)
    assert np.array_equal(
        np.roll(rev, -int(np.flatnonzero(rev)[0])),
        np.roll(bits, -int(np.flatnonzero(bits)[0])),
    )


def test_flux_ticks_without_two_index_pulses_use_the_sample_clock():
    flux = FluxTrack(np.array([40, 60]), np.array([0.0]), 40e6)
    times, index = flux.ticks()
    assert np.allclose(times, [16, 40]) and np.allclose(index, [0])
    assert len(flux.revolutions()) == 0


def test_scp_and_kryoflux_roundtrip(tmp_path):
    bits = _track_bits(18)
    flux = _flux_track(bits, 2)
    scp = read_scp(write_scp(SCP({34: flux})))
    back = scp.tracks[34]
    assert back.sample_hz == 40e6 and np.array_equal(back.index, flux.index)
    assert np.array_equal(back.intervals, flux.intervals[: len(back.intervals)])
    assert back.splice is None and not scp.tpi96
    flux.splice = 1234.0
    assert read_scp(write_scp(SCP({7: flux}))).tracks[7].splice == 1234.0
    long = FluxTrack(np.array([10, 70000, 65536, 5]), np.array([0.0, 135551]), 40e6)
    assert np.array_equal(
        read_scp(write_scp(SCP({0: long}))).tracks[0].intervals, [10, 70000, 65537, 5]
    )
    kf = FluxTrack(
        np.concatenate(([3, 13, 300, 70000], flux.intervals[4:])),
        flux.index + 7e4,
        24e6,
    )
    again = read_stream(write_stream(kf))
    assert again.sample_hz == 24e6 and np.array_equal(again.intervals, kf.intervals)
    assert np.allclose(again.index, kf.index, atol=1)
    for name, data in _stream_files().items():
        (tmp_path / name).write_bytes(data)
    (tmp_path / "other00.0.raw").write_bytes(b"\x0d\x0d\x0d\x0d")
    image = load(tmp_path / "track17.0.raw")
    assert image.kind == "kryoflux" and image.meta["layout"] == "cylinders"
    assert sorted(image.tracks) == [36, 38]
    assert [r["errors"] for r in images.info(image)] == [0, 0]
    assert len(load(tmp_path).tracks) == 3


def test_a_stream_without_index_or_info_keeps_the_default_clock():
    plain = FluxTrack(np.array([100, 200, 300]), np.zeros(0), kryoflux.SCK_HZ)
    raw = write_stream(plain)
    stripped = raw[4 + int.from_bytes(raw[2:4], "little") :]
    back = read_stream(stripped)
    assert back.sample_hz == kryoflux.SCK_HZ and list(back.intervals) == [100, 200, 300]
    assert len(back.index) == 0


@pytest.mark.parametrize("raw", [b"\x01", b"\x05\x01\x0c\x01", b"\x0d\x02"])
def test_a_truncated_stream_ends_at_its_last_whole_code(raw):
    assert len(read_stream(raw).intervals) == (1 if raw[0] == 5 else 0)


def test_scp_rejects_bad_images():
    good = write_scp(SCP({0: _flux_track(_track_bits(1), 3, revs=1)}))
    assert is_scp(good) and not is_scp(good[:100]) and not is_scp(b"XYZ" + good[3:])
    table = bytearray(good)
    table[0x10:0x14] = (len(good) + 5).to_bytes(4, "little")
    assert not is_scp(bytes(table))
    with pytest.raises(ValueError, match="outside the data"):
        read_scp(b"SCP")
    wide = bytearray(good)
    wide[9] = 12
    with pytest.raises(ValueError, match="words of 12 bits"):
        read_scp(bytes(wide))
    corrupt = bytearray(good)
    start = int.from_bytes(good[0x10:0x14], "little")
    corrupt[start : start + 3] = b"XXX"
    with pytest.raises(ValueError, match="track.magic"):
        read_scp(bytes(corrupt))


def test_scp_refuses_an_extended_image():
    """Its track table is not where the header's is."""
    raw = bytearray(write_scp(SCP({0: _flux_track(_track_bits(1), 3, revs=1)})))
    assert sorted(read_scp(bytes(raw)).tracks) == [0]
    raw[8] |= 0x40
    with pytest.raises(ValueError, match="SCP flags 0x41"):
        read_scp(bytes(raw))
    with pytest.raises(ValueError, match="SCP flags 0x41"):
        disks.load(bytes(raw))


def test_scp_writes_the_revolutions_every_track_has():
    turns = np.full(40, 1000)
    flux = [FluxTrack(turns, np.arange(n + 1) * 10000.0, 40e6) for n in (4, 2)]
    back = read_scp(write_scp(SCP({0: flux[0], 5: flux[1]}))).tracks
    assert [back[k].index.tolist() for k in (0, 5)] == [[0, 10000, 20000]] * 2
    zero = FluxTrack(np.array([10, 0, 5]), np.array([0.0, 15]), 40e6)
    assert read_scp(write_scp(SCP({0: zero}))).tracks[0].intervals.tolist() == [
        10,
        1,
        5,
    ]
    unindexed = FluxTrack(turns, np.zeros(0), 40e6)
    with pytest.raises(ValueError, match="index pulse"):
        write_scp(SCP({0: unindexed, 1: flux[0]}))


def test_scp_eight_bit_cells_carry_overflow():
    head = bytearray(
        write_scp(SCP({0: FluxTrack(np.array([1]), np.array([0, 1.0]), 40e6)}))
    )
    start = int.from_bytes(head[0x10:0x14], "little")
    data = bytes([5, 0, 7, 9])
    trk = b"TRK\0" + np.array([[300, len(data), 16]], "<u4").tobytes() + data
    head[9] = 8
    image = read_scp(bytes(head[:start]) + trk)
    assert list(image.tracks[0].intervals) == [5, 7 + 256, 9]


def test_scp_without_revolutions_skips_the_track():
    empty = bytearray(
        write_scp(SCP({0: FluxTrack(np.array([1]), np.array([0, 1.0]), 40e6)}))
    )
    start = int.from_bytes(empty[0x10:0x14], "little")
    empty[start + 8 : start + 12] = bytes(4)
    assert read_scp(bytes(empty)).tracks == {}


def test_read_streams_sources(tmp_path):
    files = _stream_files()
    files["dump/track17.0.raw"] = files["track17.0.raw"]
    files["notes.txt"] = b"hello"
    mapping = read_streams(files)
    assert sorted(mapping) == [(17, 0), (18, 0)]
    assert sorted(read_streams(files, prefix="dump/track")) == [(17, 0)]
    packed = zipped(files)
    assert sorted(read_streams(packed)) == [(17, 0), (18, 0)]
    (tmp_path / "set.zip").write_bytes(packed)
    assert sorted(read_streams(tmp_path / "set.zip", "track")) == [(17, 0), (18, 0)]
    assert kryoflux.stream_sets(files) == {
        "dump/track": {(17, 0): "dump/track17.0.raw"},
        "track": {(17, 0): "track17.0.raw", (18, 0): "track18.0.raw"},
    }
    with pytest.raises(ValueError, match="no KryoFlux"):
        read_streams({"a.txt": b""})
    with pytest.raises(ValueError, match="need their names"):
        read_streams(files["track17.0.raw"])
    assert not kryoflux.is_stream_set(b"PK\x03\x04 broken")
    assert not kryoflux.is_stream_set(tmp_path / "set.zip")
    assert kryoflux.is_stream_set(tmp_path / "track00.1.raw")


def test_flux_layout_vote():
    formatted = {
        t: _flux_track(_track_bits(t), gcr.speed_zone(t), revs=2) for t in (1, 2, 3)
    }
    half = SCP({2 * (t - 1) * 2: f for t, f in formatted.items()}, flags=0)
    assert loads(write_scp(half)).meta["layout"] == "half-cylinders"
    full = SCP({2 * (t - 1): f for t, f in formatted.items()}, flags=FLAG_TPI96)
    image = loads(write_scp(full))
    assert image.meta["layout"] == "cylinders" and sorted(image.tracks) == [2, 4, 6]
    assert loads(write_scp(full), layout="halftracks").meta["layout"] == "halftracks"
    blank = FluxTrack(np.full(40000, 400), np.array([0.0, 8e6, 16e6]), 40e6)
    assert (
        loads(write_scp(SCP({0: blank}, flags=FLAG_TPI96))).meta["layout"]
        == "half-cylinders"
    )


def test_p64_from_per_byte_speed():
    """Cells take their zone's duration: 52 clocks at zone 3, 64 at zone 0."""
    mixed = gcr.encode(np.arange(200, dtype=np.uint8))
    speed = np.repeat([3, 0], 125)
    pulses = to_p64(images.from_g64(G64({2: G64Track(mixed, speed)}))).tracks[2]
    gaps = np.diff(pulses.positions)
    assert gaps[:200].min() / gaps[-200:].min() == pytest.approx(52 / 64, abs=1e-3)


def test_g64_p64_roundtrip_and_weak_bits():
    d64 = random_d64(683, 3)
    g64 = d64_to_g64(d64, progress=False)
    image = loads(write_p64(to_p64(images.from_g64(g64))))
    assert image.kind == "p64" and to_p64(image) is image.source
    assert to_g64(images.from_g64(g64)) is g64
    for key, track in g64.tracks.items():
        cap = image.tracks[key][0]
        assert cap.circular and cap.zone == track.speed
        ref = gcr.to_bits(track.data)
        assert np.array_equal(cap.bits, np.roll(ref, -int(np.flatnonzero(ref)[0])))
    assert np.array_equal(to_d64(image).data, d64.data)
    bits = gcr.to_bits(g64.tracks[2].data)
    weak = track_from_bits(bits, weak=[(1000, 400)])
    assert (weak.strengths < STRONG).sum() == 400
    times, index = track_times(weak, 3, rng=1)
    assert len(index) == 4 and times[-1] >= 3 * ROTATION_TICKS
    cap = loads(write_p64(P64({2: weak}))).tracks[2][0]
    revs = [cap.bits[a:b] for a, b in zip(cap.index[:-1], cap.index[1:])]
    assert cap.revolutions == 5 and not all(np.array_equal(r, revs[0]) for r in revs)
    assert images.info(images.DiskImage("p64", {2: [cap]}))[0]["errors"] is not None


def test_nib_flux_and_d64_conversions():
    d64 = random_d64(683, 4)
    image = loads(write_d64(d64))
    assert image.kind == "d64" and np.array_equal(to_d64(image).data, d64.data)
    flux = {
        2 * (t - 1): _flux_track(_track_bits(t, t), gcr.speed_zone(t), revs=2)
        for t in (1, 18)
    }
    noise = np.random.default_rng(6).integers(100, 400, 30000)
    flux[4] = FluxTrack(noise, np.array([0, noise.sum() / 2, noise.sum()]), 40e6)
    scp_image = loads(write_scp(SCP(flux)))
    pulses = to_p64(scp_image)
    assert sorted(pulses.tracks) == [2, 6, 36]
    assert (pulses.tracks[2].positions < ROTATION_TICKS).all()
    rows = {r["track"]: r for r in images.info(scp_image, progress=False)}
    assert rows["1"]["errors"] == 0 and rows["1"]["revolutions"] == 2
    assert rows["3"]["kind"] == "UNFORMATTED" and rows["3"]["errors"] is None
    unformatted = []
    g64 = to_g64(scp_image, unformatted=unformatted)
    assert sorted(g64.tracks) == [2, 6, 36] and unformatted == [6]
    nib = Nib(
        [
            NibEntry(2, 3, np.full(NIB_TRACK, 0xFF, np.uint8)),
            NibEntry(3, 3, np.full(NIB_TRACK, 0x55, np.uint8)),
        ]
    )
    rows = images.info(loads(write_nib(nib)))
    assert [r["kind"] for r in rows] == ["KILLER", "UNFORMATTED"]
    assert rows[1]["track"] == "1.5"
    short = images.Capture(np.ones(100, np.uint8), 3)
    assert images.revolution(short)[1].kind == TrackKind.KILLER


def test_bit_captures_without_flux_go_to_p64_through_their_best_revolution():
    noise = images.Capture(np.random.default_rng(1).integers(0, 2, 70000, np.uint8), 3)
    unformatted = []
    out = to_p64(images.DiskImage("capture", {4: [noise]}), unformatted=unformatted)
    assert unformatted == [4] and len(out.tracks[4].positions) > 0
    bits = _track_bits(1)
    stream = np.concatenate((bits, bits, bits))
    indexed = images.Capture(stream, 3, index=np.array([0, len(bits), 2 * len(bits)]))
    assert indexed.revolutions == 2
    rev, cycle = images.revolution(indexed)
    assert cycle.kind == TrackKind.FORMATTED and len(rev) == len(bits)
    one = images.Capture(stream, 3, index=np.array([5, 5 + len(bits)]))
    assert len(images.revolution(one)[0]) == len(bits)
    assert images.header_track(bits) == 1 and images.header_track(bits * 0) is None
    assert images.choose_layout({0: 1, 2: None}, ("cylinders",), "cylinders") == (
        "cylinders"
    )
    assert images.track_name(3 | SIDE1) == "1.5"


def test_d71_and_empty_imd_load():
    d71 = random_d71(5)
    image = loads(write_d71(d71))
    assert image.kind == "d71" and any(k & SIDE1 for k in image.tracks)
    assert np.array_equal(g64_to_d71(to_g64(image), progress=False).data, d71.data)
    assert loads(b"IMD 1.18\x1a").kind == "imd"


def test_kryoflux_zip_and_stream_names_load(tmp_path):
    files = _stream_files()
    image = loads(zipped(files))
    assert image.kind == "kryoflux" and sorted(image.tracks) == [36, 38]
    one = loads(files["track17.0.raw"], "track17.0.raw")
    assert one.kind == "kryoflux" and sorted(one.tracks) == [36]
    (tmp_path / "x.scp").write_bytes(
        write_scp(SCP({0: _flux_track(_track_bits(1), 3)}))
    )
    assert load(tmp_path / "x.scp", layout="cylinders").kind == "scp"


def test_flux_images_sniff_parse_and_load_as_disks(tmp_path):
    flux = {2 * (t - 1): _flux_track(_track_bits(t), gcr.speed_zone(t)) for t in (1, 2)}
    raw = write_scp(SCP(flux))
    assert disks.sniff(raw) == "scp" and disks.DRIVE_MODELS["scp"] == "1541"
    disk = disks.load(raw)
    assert sorted(disk.tracks) == [(0, 2), (0, 4)]
    files = _stream_files((0, 1))
    assert disks.sniff(files) == "kryoflux" and disks.sniff(zipped(files)) == "kryoflux"
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    assert disks.sniff(tmp_path) == "kryoflux"
    assert disks.sniff(tmp_path / "track00.0.raw") == "kryoflux"
    kind, streams = disks.parse(tmp_path)
    assert kind == "kryoflux" and sorted(streams) == [(0, 0), (1, 0)]
    disk = disks.load(zipped(files))
    assert sorted(disk.tracks) == [(0, 2), (0, 4)]
    with pytest.raises(ValueError, match="no KryoFlux"):
        disks.sniff({"a.txt": b""})
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no KryoFlux"):
        disks.sniff(tmp_path / "empty")


def test_interpreted_stream_kernels_match_compiled(monkeypatch):
    """The numba kernels give the same results when run as plain Python."""
    rng = np.random.default_rng(7)
    stream = FluxTrack(
        np.concatenate(([5, 300, 70000], rng.integers(40, 400, 300))),
        np.array([10.0, 3e4]),
        24e6,
    )

    def case():
        return list(read_stream(write_stream(stream)).intervals)

    compiled = case()
    for name, obj in vars(kryoflux).items():
        if hasattr(obj, "py_func"):
            monkeypatch.setattr(kryoflux, name, obj.py_func)
    assert case() == compiled
