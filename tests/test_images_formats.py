"""The container codecs: D64, D71, D81, G64/G71, NIB/NB2, NBZ and P64, and conversions."""

import base64
import hashlib

import numpy as np
import pytest
from imagegen import BAM, errored_d81, formatted_d81, random_d64, random_d71
from vagrant_moses.images.synth import simulate_capture

from vagrant_moses.images import (
    D64,
    D71,
    D81,
    G64,
    G64Track,
    Nib,
    NibEntry,
    d64_to_g64,
    d71_to_g64,
    g64_to_d64,
    g64_to_d71,
    gcr,
    mfm,
    nib_to_g64,
    read_d64,
    read_d71,
    read_d81,
    read_g64,
    read_nib,
    revolution_bytes,
    sniff,
    write_d64,
    write_d71,
    write_d81,
    write_g64,
    write_nib,
)
from vagrant_moses.images import crc, d81, nbz, p64
from vagrant_moses.images.cycle import Cycle, TrackKind
from vagrant_moses.images.g64 import EXT_DTYPE, SIDE1
from vagrant_moses.images.nbz import lz_compress, lz_decompress, read_nbz, write_nbz
from vagrant_moses.images.nib import BM_FF_TRACK, NIB_TRACK
from vagrant_moses.images.p64 import (
    P64,
    ROTATION_TICKS,
    STRONG,
    P64Track,
    decode_flux,
    estimate_zone,
    interval_bits,
    read_p64,
    read_track,
    track_from_bits,
    track_times,
    write_p64,
)
from vagrant_moses.images.sector import SectorError

E = SectorError
D71_SIZE = 1366 * 256
D81_SIZE = 819200
# Produced by BCL 1.2.0 LZ_CompressFast from _BCL_PLAIN.
_BCL_PLAIN = b"nybulah " * 40 + bytes(range(256)) + bytes(300) + b"nybulah " * 3
_BCL_VECTOR = base64.b64decode(
    "AW55YnVsYWggAQgIARAQASAgAUBAAYEAgQABQEAAAQACAwQFBgcICQoLDA0ODxAREhMUFRYXGBka"
    "GxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4OTo7PD0+P0BBQkNERUZHSElKS0xNTk9QUVJT"
    "VFVWV1hZWltcXV5fYGFiY2RlZmdoaWprbG1ub3BxcnN0dXZ3eHl6e3x9fn+AgYKDhIWGh4iJiouM"
    "jY6PkJGSk5SVlpeYmZqbnJ2en6ChoqOkpaanqKmqq6ytrq+wsbKztLW2t7i5uru8vb6/wMHCw8TF"
    "xsfIycrLzM3Oz9DR0tPU1dbX2Nna29zd3t/g4eLj5OXm5+jp6uvs7e7v8PHy8/T19vf4+fr7/P3+"
    "/wAAAAABBAQBCAgBEBABICABQEABgQCBAAEsLAEYhEQ="
)
_P64_REFERENCE = "13d02c7f43b6121c2daa8d9d32db39ec714d3ef094929e842a657ccb967fe3bf"
_P64_PULSES = {
    2: ([100, 152, 204, 256, 3199990], [STRONG, STRONG, 1 << 31, STRONG, STRONG]),
    36: ([5000, 5052], [STRONG, 1]),
}


@pytest.mark.parametrize("sectors,size", [(683, 174848), (768, 196608), (802, 205312)])
def test_d64_sizes_and_roundtrip(sectors, size):
    image = random_d64(sectors)
    assert len(write_d64(image)) == size
    image.errors[3] = SectorError.DATA_CHECKSUM
    raw = write_d64(image)
    assert len(raw) == size + sectors and raw[size + 3] == 5
    back = read_d64(raw)
    assert np.array_equal(back.data, image.data)
    assert np.array_equal(back.errors, image.errors)
    assert write_d64(back) == raw
    assert len(write_d64(image, errors=False)) == size
    assert image.disk_id == b"XY"
    assert image.span(18) == slice(BAM, BAM + 19)


def test_d64_invalid():
    with pytest.raises(ValueError):
        read_d64(b"\0" * 1000)
    with pytest.raises(ValueError):
        D64(np.zeros((700, 256), np.uint8))


def test_g64_known_header_bytes():
    raw = write_g64(d64_to_g64(random_d64(), progress=False))
    assert raw[:12] == b"GCR-1541\x00\x54\xf8\x1e"
    offsets = np.frombuffer(raw, "<u4", 84, 12)
    speeds = np.frombuffer(raw, "<u4", 84, 12 + 336)
    assert offsets[0] == 0x2AC and offsets[1] == 0
    assert offsets[2] - offsets[0] == 7928 + 2
    assert raw[0x2AC:0x2AE] == (7692).to_bytes(2, "little")
    assert raw[0x2AE : 0x2AE + 5] == bytes([0xFF] * 5)
    assert speeds[[0, 34, 48, 60, 68]].tolist() == [3, 2, 1, 0, 0]
    assert len(raw) == 0x2AC + 35 * (7928 + 2)
    assert write_g64(read_g64(raw)) == raw


def test_g64_roundtrip_halftracks_and_speed_map():
    rng = np.random.default_rng(1)
    zones = rng.integers(0, 4, 7001, dtype=np.uint8)
    image = G64(
        {
            2: G64Track(rng.integers(0, 256, 7692, dtype=np.uint8), 3),
            3: G64Track(rng.integers(0, 256, 8000, dtype=np.uint8), 2),
            40: G64Track(rng.integers(0, 256, 7001, dtype=np.uint8), zones),
        }
    )
    raw = write_g64(image)
    assert int.from_bytes(raw[10:12], "little") == 8000
    back = read_g64(raw)
    assert sorted(back.tracks) == [2, 3, 40] and back.max_track_size == 8000
    for key, track in image.tracks.items():
        assert np.array_equal(back.tracks[key].data, track.data)
        assert np.array_equal(back.tracks[key].speed, track.speed)
    assert write_g64(back) == raw
    with pytest.raises(ValueError):
        read_g64(b"GCR-1581" + raw[8:])
    with pytest.raises(ValueError):
        read_g64(raw[:20])
    bad = bytearray(raw)
    bad[12:16] = (len(raw) + 10).to_bytes(4, "little")
    with pytest.raises(ValueError):
        read_g64(bytes(bad))


def test_g71_ext_roundtrip():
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
    assert raw[:8] == b"GCR-1571" and raw[9] == 168
    assert raw[12 + 168 * 8 : 12 + 168 * 8 + 4] == b"EXT\x01"
    back = read_g64(raw)
    assert np.array_equal(back.ext, ext) and sorted(back.tracks) == sorted(tracks)
    for key, track in tracks.items():
        assert np.array_equal(back.tracks[key].data, track.data)
        assert np.array_equal(back.tracks[key].speed, track.speed)
    assert write_g64(back) == raw
    single = write_g64(G64({2: tracks[2]}))
    assert single[:8] == b"GCR-1541" and read_g64(single).ext is None
    with pytest.raises(ValueError):
        read_g64(raw[:-1000])


def test_g64_refuses_what_its_layout_cannot_hold():
    raw = write_g64(G64({2: G64Track(np.arange(9, dtype=np.uint8), 1)}))
    for at, value in ((8, 1), (9, 169)):
        bad = bytearray(raw)
        bad[at] = value
        with pytest.raises(ValueError):
            read_g64(bytes(bad) + bytes(4096))
    for track, key in ((([1, 2], 4), 2), (([1, 2, 3], [0, 1]), 2), (([1], 0), 86)):
        with pytest.raises(ValueError):
            write_g64(G64({key: G64Track(*map(np.array, track))}))


def test_d64_g64_d64_with_errors():
    image = random_d64(768)
    image.data[700:] = 0
    for index, err in ((5, 5), (100, 2), (400, 0x0B), (450, 6), (600, 9), (700, 4)):
        image.errors[index] = err
    image.errors[image.span(33)] = SectorError.NO_SYNC
    g64 = read_g64(write_g64(d64_to_g64(image, progress=False)))
    back = g64_to_d64(g64, progress=False)
    assert back.tracks == 40
    assert np.array_equal(back.errors, image.errors)
    good = image.errors == SectorError.OK
    assert np.array_equal(back.data[good], image.data[good])
    assert np.array_equal(back.data[5], image.data[5])


def test_g64_to_d64_missing_tracks():
    image = random_d64()
    g64 = d64_to_g64(image, progress=False)
    del g64.tracks[2 * 5]
    back = g64_to_d64(g64, progress=False)
    assert back.tracks == 35
    assert (back.errors[image.span(5)] == SectorError.NO_SYNC).all()
    assert (back.errors[image.span(6)] == SectorError.OK).all()
    back = g64_to_d64(g64, tracks=40, progress=False)
    assert back.tracks == 40
    assert (back.errors[back.span(36).start :] == SectorError.NO_SYNC).all()


def _captures(image, seed=0):
    rng = np.random.default_rng(seed)
    g64 = d64_to_g64(image, progress=False)
    entries = []
    for halftrack, track in g64.tracks.items():
        bits = gcr.to_bits(track.data)
        cap = simulate_capture(bits, 8 * NIB_TRACK, int(rng.integers(0, len(bits))))
        entries.append(NibEntry(halftrack, track.speed, gcr.to_bytes(cap)))
    return g64, entries


def test_nib_header_roundtrip_and_conversion():
    image = random_d64()
    g64, entries = _captures(image)
    entries.append(NibEntry(72, BM_FF_TRACK, np.full(NIB_TRACK, 0xFF, np.uint8)))
    noise = np.random.default_rng(9).integers(0, 256, NIB_TRACK, dtype=np.uint8)
    entries.append(NibEntry(74, 0, noise))
    raw = write_nib(Nib(entries))
    assert raw[:16] == b"MNIB-1541-RAW\x03\x00\x00"
    assert raw[0x10:0x14] == bytes([2, 3, 4, 3])
    assert len(raw) == 0x100 + len(entries) * NIB_TRACK
    nib = read_nib(raw)
    assert write_nib(nib) == raw
    assert [(e.halftrack, e.density) for e in nib.entries] == [
        (e.halftrack, e.density) for e in entries
    ]
    assert nib.entries[-1].zone == 0 and nib.shape == (NIB_TRACK,)
    unformatted = []
    out = nib_to_g64(nib, progress=False, unformatted=unformatted)
    assert unformatted == [74]
    nominal = round(gcr.bits_per_revolution(0))
    assert nominal % 8 == 0 and len(out.tracks[74].data) == nominal // 8
    assert (out.tracks[74].data == noise[: nominal // 8]).all()
    assert (out.tracks[72].data == 0xFF).all() and out.tracks[72].speed == 0
    for halftrack, track in g64.tracks.items():
        assert len(out.tracks[halftrack].data) == len(track.data)
        assert out.tracks[halftrack].speed == track.speed
    back = g64_to_d64(out, progress=False)
    assert (back.errors == SectorError.OK).all()
    assert np.array_equal(back.data, image.data)


def test_nb2_selects_clean_pass():
    image = random_d64()
    _, entries = _captures(image)
    rng = np.random.default_rng(3)
    nb2 = []
    for entry in entries[17:19]:
        passes = rng.integers(0, 256, (4, 4, NIB_TRACK), dtype=np.uint8)
        for pass_ in range(4):
            passes[entry.density, pass_] = entry.data
        bits = gcr.to_bits(entry.data)
        bits[4000:4100] ^= 1
        passes[entry.density, 0] = gcr.to_bytes(bits)
        nb2.append(NibEntry(entry.halftrack, entry.density, passes))
    raw = write_nib(Nib(nb2, version=2, halftracks=True, passes=4))
    assert len(raw) == 0x100 + 2 * 16 * NIB_TRACK and raw[13] == 2 and raw[15] == 1
    back = read_nib(raw, nb2=True)
    assert back.entries[0].data.shape == (4, 4, NIB_TRACK)
    assert np.array_equal(back.entries[1].data, nb2[1].data)
    out = nib_to_g64(back, progress=False)
    assert sorted(out.tracks) == [36, 38]
    d64 = g64_to_d64(out, progress=False)
    for track in (18, 19):
        assert (d64.errors[image.span(track)] == SectorError.OK).all()
        assert np.array_equal(
            d64.data[image.span(track)], image.data[image.span(track)]
        )


def test_nib_invalid():
    with pytest.raises(ValueError):
        read_nib(b"NOTNIB" + bytes(0x200))
    raw = write_nib(Nib([NibEntry(2, 3, np.zeros(NIB_TRACK, np.uint8))]))
    for bad in ({"buf": raw[:-1]}, {"buf": raw, "nb2": True}):
        with pytest.raises(ValueError):
            read_nib(**bad)


def test_an_nb2_read_as_a_nib_gives_its_first_captures():
    passes = np.random.default_rng(5).integers(0, 256, (4, 4, NIB_TRACK), np.uint8)
    raw = write_nib(Nib([NibEntry(2, 3, passes), NibEntry(4, 3, passes)], passes=4))
    first, second = read_nib(raw).entries
    assert np.array_equal(first.data, passes[0, 0])
    assert np.array_equal(second.data, passes[0, 1]) and second.halftrack == 4


def test_revolution_bytes_completes_partial_byte():
    bits = np.random.default_rng(4).integers(0, 2, 1000, dtype=np.uint8)
    out = revolution_bytes(bits, Cycle(TrackKind.FORMATTED, 10, 21))
    expected = np.concatenate((bits[10:31], bits[10:13]))
    assert out.tolist() == gcr.to_bytes(expected).tolist()
    assert revolution_bytes(bits, Cycle(TrackKind.KILLER, 0, 17)).tolist() == [255] * 3


def test_bcl_known_vector_and_roundtrip():
    assert lz_decompress(_BCL_VECTOR).tobytes() == _BCL_PLAIN
    rng = np.random.default_rng(0)
    for data in (b"", b"a", b"\0\1", bytes(3), _BCL_PLAIN, rng.bytes(5000)):
        assert lz_decompress(lz_compress(data)).tobytes() == data
    runs = np.tile(rng.integers(0, 256, 700, dtype=np.uint8), 17).tobytes()
    assert len(lz_compress(runs)) < len(runs) // 4
    for bad in (b"\1\1", b"\1\1\x84", b"\1x\1\4\x09"):
        with pytest.raises(ValueError):
            lz_decompress(bad)


def test_bcl_prefix():
    packed = lz_compress(_BCL_PLAIN)
    for size in range(len(_BCL_PLAIN) + 2):
        assert lz_decompress(packed, size).tobytes() == _BCL_PLAIN[:size]


def test_sniff_decodes_only_the_signature():
    terabyte = b"\1x\1" + b"\xa0\x80\x80\x80\x80\x00" + b"\1"
    assert len(lz_decompress(terabyte, 100)) == 100
    with pytest.raises(ValueError, match="unrecognised"):
        sniff(terabyte)
    packed = write_nbz(Nib([NibEntry(2, 3, np.zeros(NIB_TRACK, np.uint8))]))
    assert sniff(packed) == "nbz"


def test_nbz_roundtrip():
    _, entries = _captures(random_d64())
    nib = Nib(entries[:6])
    packed = write_nbz(nib)
    assert len(packed) < len(write_nib(nib))
    back = read_nbz(packed)
    assert [e.halftrack for e in back.entries] == [e.halftrack for e in entries[:6]]
    assert lz_decompress(packed).tobytes() == write_nib(nib)


def test_d71_roundtrip_with_and_without_errors():
    image = random_d71()
    raw = write_d71(image)
    assert len(raw) == D71_SIZE
    back = read_d71(raw)
    assert np.array_equal(back.data, image.data)
    assert (back.errors == SectorError.OK).all()
    image.errors[1000] = SectorError.HEADER_NOT_FOUND
    raw = write_d71(image)
    assert len(raw) == D71_SIZE + 1366 and raw[D71_SIZE + 1000] == 2
    back = read_d71(raw)
    assert np.array_equal(back.errors, image.errors) and write_d71(back) == raw
    assert len(write_d71(image, errors=False)) == D71_SIZE
    assert len(write_d71(random_d71(), errors=True)) == D71_SIZE + 1366


@pytest.mark.parametrize("size", [0, 174848, D71_SIZE - 256, D71_SIZE + 1])
def test_d71_bad_sizes(size):
    with pytest.raises(ValueError):
        read_d71(b"\0" * size)


def test_d71_geometry_sides_and_span():
    with pytest.raises(ValueError):
        D71(np.zeros((683, 256), np.uint8))
    with pytest.raises(ValueError):
        D71(np.zeros((1366, 256), np.uint8), np.ones(683, np.uint8))
    with pytest.raises(ValueError):
        D71.side(71)
    image = random_d71()
    assert image.tracks == 70 and image.disk_id == b"QZ"
    assert D71.side(1) == (0, 1) and D71.side(36) == (1, 1) and D71.side(70) == (1, 35)
    assert image.span(36) == slice(683, 704) and image.span(70) == slice(1349, 1366)
    image.errors[700] = SectorError.DATA_CHECKSUM
    side0, side1 = image.sides()
    assert side0.tracks == side1.tracks == 35 and side0.disk_id == b"QZ"
    assert side1.errors[17] == SectorError.DATA_CHECKSUM
    back = D71.from_sides(side0, side1)
    assert np.array_equal(back.data, image.data)
    assert np.array_equal(back.errors, image.errors)
    with pytest.raises(ValueError):
        D71.from_sides(side0, D64(np.zeros((768, 256), np.uint8)))


def test_d71_g71_d71_with_errors():
    image = random_d71(3)
    image.errors[[10, 700, 1200]] = [E.DATA_CHECKSUM, E.HEADER_CHECKSUM, E.ID_MISMATCH]
    g71 = read_g64(write_g64(d71_to_g64(image, progress=False)))
    assert sorted(g71.tracks)[-1] == 70 | SIDE1 and len(g71.tracks) == 70
    back = g64_to_d71(g71, progress=False)
    assert np.array_equal(back.errors, image.errors)
    good = image.errors == E.OK
    assert np.array_equal(back.data[good], image.data[good])
    del g71.tracks[2 * 3 | SIDE1]
    assert (g64_to_d71(g71, progress=False).errors[image.span(38)] == E.NO_SYNC).all()


def test_d81_header_bam_and_bytes():
    info = formatted_d81().info()
    assert info["name"] == "NYBULAH" and info["id"] == "QZ"
    assert info["dos"] == "3" and info["format"] == "D"
    assert info["directory"] == (40, 3) and info["blocks_free"] == 3160
    assert info["bam_mismatch"] == [] and info["errors"] == 0
    image = formatted_d81()
    image.data[D81.index(40, 2)][16] = 39
    assert image.info()["bam_mismatch"] == [41]
    raw = write_d81(image)
    assert len(raw) == D81_SIZE and np.array_equal(read_d81(raw).data, image.data)
    image.errors[5] = E.DATA_CHECKSUM
    raw = write_d81(image)
    assert len(raw) == D81_SIZE + 3200 and raw[D81_SIZE + 5] == E.DATA_CHECKSUM
    assert write_d81(read_d81(raw)) == raw
    assert len(write_d81(image, errors=False)) == D81_SIZE
    for size in (0, 174848, D81_SIZE - 256, D81_SIZE + 1):
        with pytest.raises(ValueError):
            read_d81(bytes(size))
    with pytest.raises(ValueError):
        D81(np.zeros((3199, 256), np.uint8))
    with pytest.raises(ValueError):
        D81(np.zeros((3200, 256), np.uint8), np.zeros(5, np.uint8))


def test_d81_side_rows_follow_trans_ts():
    assert list(d81.side_rows(39, 1)) == list(range(39 * 40 + 20, 39 * 40 + 40))
    assert list(d81.side_rows(0, 0)) == list(range(20))


def test_d81_tracks_roundtrip_with_errors():
    image, expect = errored_d81()
    media = d81.to_tracks(image)
    assert len(media) == 160
    assert all(len(m[0]) == mfm.TRACK_BYTES for m in media.values())
    data, mark = media[(0, 1)]
    rec = mfm.decode_track(data, mark, True).sectors
    assert (rec["h"] == 0).all() and (rec["c"] == 0).all()
    decodes = {k: [mfm.decode_track(d, m, True)] for k, (d, m) in media.items()}
    back = d81.from_decodes(decodes)
    assert np.array_equal(back.errors, expect)
    assert np.array_equal(back.data, image.data)
    missing = d81.from_decodes({(0, 1): [], (99, 0): []})
    assert (missing.errors == E.HEADER_NOT_FOUND).all()
    image.errors[7] = E.ID_MISMATCH
    with pytest.raises(ValueError):
        d81.to_tracks(image)


def test_p64_reference_vector_and_errors():
    image = P64({k: P64Track(*v) for k, v in _P64_PULSES.items()})
    raw = write_p64(image)
    assert hashlib.sha256(raw).hexdigest() == _P64_REFERENCE
    back = read_p64(raw)
    for key, (positions, strengths) in _P64_PULSES.items():
        assert back.tracks[key].positions.tolist() == positions
        assert back.tracks[key].strengths.tolist() == strengths
    assert write_p64(back) == raw
    two = read_p64(write_p64(P64({2 | SIDE1: P64Track([1, 2, 3])}, write_protect=True)))
    assert two.sides == 2 and two.write_protect and list(two.tracks) == [2 | SIDE1]
    corrupt = bytearray(raw)
    corrupt[40] ^= 1
    for bad in (bytes(corrupt), raw[:-1], b"P64-1541" + bytes(4)):
        with pytest.raises(ValueError):
            read_p64(bad)


@pytest.mark.parametrize("zone", range(4))
def test_read_circuit_cell_windows(zone):
    quarter = 16 - zone
    for cells in range(1, 6):
        nominal = 4 * quarter * cells
        lo, hi = nominal - 2 * quarter + 1, nominal + 2 * quarter
        assert interval_bits([lo, hi, lo - 1, hi + 1], zone).tolist() == [
            cells,
            cells,
            cells - 1,
            cells + 1,
        ]
    times = np.cumsum([0, 5 * 4 * quarter, 4 * quarter, 4 * quarter])
    bits, index = decode_flux(times, zone, [0.0, times[1] + 1])
    assert bits.tolist() == [1, 0, 0, 0, 1, 1, 1] and index.tolist() == [0, 5]
    assert decode_flux([5.0], zone)[0].size == 0
    assert decode_flux([5.0], zone, [0.0])[1].tolist() == [0]
    assert estimate_zone(np.full(10, 4 * quarter)) == zone
    assert estimate_zone([]) is None


def test_p64_weak_pulses_read_differently():
    d64 = random_d64(seed=3)
    bits = gcr.to_bits(d64_to_g64(d64, progress=False).tracks[2].data)
    strong = track_from_bits(bits)
    once, index, zone = read_track(strong)
    assert index is None and zone == 3
    first = int(np.flatnonzero(bits)[0])
    assert np.array_equal(once[: len(bits) - first], bits[first:])
    weak = track_from_bits(bits, weak=[(1000, 400)])
    assert (weak.strengths < STRONG).sum() == 400
    times, index = track_times(weak, 3, rng=1)
    assert len(index) == 4 and times[-1] >= 3 * ROTATION_TICKS
    reads, index, _ = read_track(weak)
    revs = [reads[a:b] for a, b in zip(index[:-1], index[1:])]
    assert len(revs) == p64.P64_WEAK_REVOLUTIONS
    assert not all(np.array_equal(r, revs[0]) for r in revs)


def test_p64_flux_reads_carry_their_pulse_times_and_fit_the_fired_pulses():
    bits = gcr.to_bits(d64_to_g64(random_d64(seed=4), progress=False).tracks[60].data)
    weak = track_from_bits(bits, weak=[(500, 300)])
    out = p64.read_track_flux(weak, rng=2)
    times, index = track_times(weak, p64.P64_WEAK_REVOLUTIONS, rng=2)
    assert np.array_equal(out[3], times) and np.array_equal(out[4], index)
    assert out[2] == p64.estimate_zone(np.diff(np.floor(times)))
    read = read_track(weak, rng=2)
    assert np.array_equal(read[0], out[0]) and np.array_equal(read[1], out[1])
    assert read[2] == out[2]
    empty = P64Track(np.zeros(0, np.uint32), np.zeros(0, np.uint32))
    assert p64.read_track_flux(empty)[2] == 3


def test_p64_per_byte_zones_size_cells():
    """Cells take their zone's duration: 52 clocks at zone 3, 64 at zone 0."""
    bits = gcr.encode_bits(np.arange(200, dtype=np.uint8))
    zones = np.repeat([3, 0], len(bits) // 2)
    gaps = np.diff(track_from_bits(bits, zones=zones).positions)
    assert gaps[:200].min() / gaps[-200:].min() == pytest.approx(52 / 64, abs=1e-3)


@pytest.mark.parametrize("module", [nbz, p64, crc])
def test_interpreted_codecs_match_compiled(module, monkeypatch):
    """The numba kernels give the same results when run as plain Python."""
    rng = np.random.default_rng(7)
    data = np.tile(rng.integers(0, 256, 300, dtype=np.uint8), 7).tobytes()
    positions = np.sort(rng.choice(ROTATION_TICKS, 300, replace=False))
    pulses = P64({2: P64Track(positions, rng.integers(1, 2**32, 300))})
    cases = {
        nbz: lambda: lz_decompress(lz_compress(data + bytes(range(256)))).tobytes(),
        p64: lambda: write_p64(read_p64(write_p64(pulses)))[24:],
        crc: lambda: crc.crc16(np.frombuffer(data, np.uint8)),
    }
    compiled = cases[module]()
    for name, obj in vars(module).items():
        if hasattr(obj, "py_func"):
            monkeypatch.setattr(module, name, obj.py_func)
    assert cases[module]() == compiled
