"""Disk maps: classified regions of every revolution of every track (from nybulah)."""

import json

import numpy as np
import pytest

from vagrant_moses.images import gcr, regions
from vagrant_moses.images.cycle import TrackKind
from vagrant_moses.images.diskmap import (
    FAULT_MARK,
    KIND_CLASS,
    REGION_DTYPE,
    TRACK_SCENARIOS,
    UNSTABLE_MARK,
    WIDE,
    Cls,
    Kind,
    Stability,
    align,
    classify,
    disk_map,
    load_thresholds,
)
from vagrant_moses.images.g64 import SIDE1
from vagrant_moses.images.image import Capture, DiskImage, framed
from vagrant_moses.images.scenarios import ILLEGAL_FILL
from vagrant_moses.images.survey import measure_image, physical_track, zone_track
from vagrant_moses.images.regions import ILLEGAL_ZEROS, parse
from imagegen import NIB_BITS
from vagrant_moses.images.synth import simulate_capture
from trackmap import dos_track, synthetic_disk

REVS = 4
CIRCULAR = load_thresholds()["circular"]


@pytest.fixture(name="synthetic", scope="module")
def synthetic_fixture():
    image, truth = synthetic_disk(REVS)
    return image, truth, disk_map(image, bins=256)


def _found(dmap, key, kind):
    r = dmap.regions
    return r[(r["track"] == key) & (r["kind"] == kind)]


def test_injected_anomalies_recovered(synthetic):
    _, truth, dmap = synthetic
    assert dmap.aligned.all()
    for key, name, start, end, rev in truth:
        found = _found(dmap, key, Kind[name])
        once = rev is not None or WIDE[Kind[name]]
        assert len(found) == (1 if once else REVS), name
        assert (found["cls"] == KIND_CLASS[Kind[name]]).all()
        if rev is not None:
            assert found["rev"].tolist() == [rev]
        if name == "NOFLUX_SPAN":
            slack = ILLEGAL_ZEROS - 1
            assert (found["start_bit"] >= start - slack).all()
            assert (found["end_bit"] <= end + slack).all()
        else:
            assert (found["start_bit"] <= start).all() and (
                found["end_bit"] >= end
            ).all()
            assert (found["end_bit"] - found["start_bit"] <= end - start + 1).all()


def test_nothing_else_is_anomalous(synthetic):
    _, truth, dmap = synthetic
    r = dmap.regions
    odd = r[(r["cls"] > Cls.STANDARD)]
    assert set(odd["track"].tolist()) == {t[0] for t in truth}


def test_stability(synthetic):
    _, truth, dmap = synthetic
    for key, name, _, _, rev in truth:
        st = _found(dmap, key, Kind[name])["stability"]
        if name == "NOFLUX_SPAN":
            assert (st == Stability.UNSTABLE).all()
        elif rev is not None:
            assert (st == Stability.TRANSIENT).all()
        else:
            assert (st == Stability.INTRINSIC).all()
    weak = next(t for t in truth if t[1] == "NOFLUX_SPAN")
    dis = _found(dmap, weak[0], Kind.DISAGREE)
    assert sorted(dis["rev"].tolist()) == list(range(1, REVS))
    assert (dis["stability"] == Stability.UNSTABLE).all()
    assert (dis["start_bit"] >= weak[2]).all() and (dis["end_bit"] <= weak[3]).all()
    assert (dis["start_bit"] - weak[2] < regions.GROUP_BITS).all()
    assert (weak[3] - dis["end_bit"] < regions.GROUP_BITS).all()
    slip = next(t for t in truth if t[4] is not None)
    for kind in (Kind.CAPTURE_FAULT, Kind.DISAGREE):
        found = _found(dmap, slip[0], kind)
        assert found["rev"].tolist() == [slip[4]]
        assert (found["stability"] == Stability.TRANSIENT).all()
        assert slip[2] <= found["start_bit"][0] < slip[3]


def test_single_revolution_is_unconfirmed():
    image, truth = synthetic_disk(1)
    dmap = disk_map(image, bins=64)
    r = dmap.regions
    assert (dmap.revs == 1).all() and not (r["kind"] == Kind.DISAGREE).any()
    local = r[~WIDE[r["kind"]]]
    read = local["stability"] == Stability.TRANSIENT
    assert set(local["track"][read].tolist()) == {
        t[0] for t in truth if t[4] is not None
    }
    assert (local["stability"][~read] == Stability.UNCONFIRMED).all()
    assert {t[1] for t in truth if t[4] is None} <= {Kind(k).name for k in r["kind"]}


def test_raster(synthetic):
    _, truth, dmap = synthetic
    assert dmap.grid.shape == dmap.marks.shape == (len(dmap.keys), 256)
    row = {int(k): i for i, k in enumerate(dmap.keys)}
    assert (dmap.grid[row[62]] == Cls.SYNC).all()
    assert (dmap.grid[row[40]] == Cls.DENSITY).all()
    weak = next(t for t in truth if t[1] == "NOFLUX_SPAN")
    n = dmap.length[row[weak[0]]]
    inside = slice(weak[2] * 256 // n + 1, weak[3] * 256 // n)
    assert (dmap.grid[row[weak[0]], inside] == Cls.WEAK).all()
    assert (dmap.marks[row[weak[0]], inside] & UNSTABLE_MARK).all()
    slip = next(t for t in truth if t[4] is not None)
    assert (dmap.marks[row[slip[0]]] & FAULT_MARK).any()
    assert (dmap.grid[row[slip[0]]] == Cls.STANDARD).all()
    first, _ = dmap.raster(rev=0)
    assert not (first[row[weak[0]]] == Cls.WEAK).all()
    assert dmap.raster(bins=32)[0].shape == (len(dmap.keys), 32)
    assert len(dmap.select(REVS + 5)) == len(dmap.select(REVS - 1))
    assert dmap.thresholds == load_thresholds()


def test_extra_captures_add_revolutions():
    image, _ = synthetic_disk(1)
    again, _ = synthetic_disk(2, rng=5)
    dmap = disk_map(image, captures=[again], bins=32)
    assert (dmap.revs[dmap.keys != 62] == 3).all()


def test_thresholds_load(tmp_path):
    thr = load_thresholds()
    assert set(thr) == {"linear", "circular", "mfm"}
    assert thr["circular"]["fill_classes"] and np.isfinite(thr["linear"]["sync_long"])
    (tmp_path / "summary.json").write_text(json.dumps({"thresholds": thr}))
    assert load_thresholds(tmp_path / "summary.json") == thr
    (tmp_path / "bare.json").write_text(json.dumps(thr))
    assert load_thresholds(tmp_path / "bare.json") == thr


def test_track_numbers_and_fill_classes():
    assert zone_track(36) == physical_track(36) == 18
    assert zone_track(SIDE1 | 36) == 18 and physical_track(SIDE1 | 36) == 53
    assert not ILLEGAL_FILL[[0x55, 0xFF, 0x52, -1]].any()
    assert ILLEGAL_FILL[[0x00, 0x01, 0x80]].all()
    assert len(KIND_CLASS) == len(Kind) == len(WIDE)
    assert set(TRACK_SCENARIOS.values()) <= {Kind(k) for k in np.flatnonzero(WIDE)}
    assert np.zeros(0, REGION_DTYPE).dtype == REGION_DTYPE


def _slipped(bits, at):
    """``bits`` rotated by 1000 with the bit at reference position ``at`` deleted."""
    return parse(np.delete(np.roll(bits, -1000), at - 1000))


def test_align_maps_rotation_and_slip():
    rng = np.random.default_rng(3)
    image, _ = synthetic_disk(1, rng=rng)
    bits = image.tracks[18][0].bits
    ref = parse(bits)
    data = np.flatnonzero(ref.block_kind == regions.Block.DATA)[1]
    at = int(ref.block_start[data]) + regions.DATA_BITS // 2
    found = align(ref, _slipped(bits, at))
    assert found.to_ref(np.array([0, 3000])).tolist() == [1000, 4000]
    assert len(found.miss) and found.miss.min() >= at - regions.GROUP_BITS
    assert found.miss.max() < ref.block_start[data] + regions.DATA_BITS
    gap = int(ref.gaps.start[data]) + int(ref.gaps.length[data]) // 2
    found = align(ref, _slipped(bits, gap))
    assert len(found.miss) == 0
    assert found.to_ref(np.array([gap + 2000 - 1000]))[0] == gap + 2001
    assert found.from_ref(np.array([4000]))[0] == 3000


def test_align_follows_drift_between_syncs():
    image, _ = synthetic_disk(1, rng=np.random.default_rng(5))
    bits = image.tracks[18][0].bits
    ref = parse(bits)
    data = ref.block_kind[ref.gaps.block] == regions.Block.DATA
    at = ref.gaps.start[data] + 8 * (ref.gaps.length[data] // 16)
    fill = bits[at[0] : at[0] + 8]
    rev = parse(
        np.roll(np.insert(bits, np.repeat(at, len(fill)), np.tile(fill, len(at))), 777)
    )
    assert 2 * len(fill) * len(at) > np.diff(np.sort(ref.block_start)).min()
    found = align(ref, rev)
    assert len(found.miss) == 0
    mapped = np.sort(found.to_ref(rev.block_start.astype(np.int64)))
    assert mapped.tolist() == np.sort(ref.block_start).tolist()


def test_align_without_syncs_compares_whole_revolution():
    rng = np.random.default_rng(4)
    bits = (rng.random(4000) < 0.5).astype(np.uint8)
    bits[np.flatnonzero(bits[:-1] & bits[1:])] = 0
    ref = parse(bits)
    found = align(ref, parse(np.roll(bits, -300)))
    assert len(ref.sync_start) == 0 and len(found.miss) == 0
    assert found.to_ref(np.array([0]))[0] == 300


def _kinds(regs):
    return {Kind(k) for k in regs["kind"]}


def _put(bits, start, data):
    """``bits`` with the GCR of ``data`` (whole groups of four bytes) at ``start``."""
    out = bits.copy()
    cells = gcr.to_bits(gcr.encode(np.asarray(data, np.uint8)).ravel())
    out[start : start + len(cells)] = cells
    return out


def _first_bytes(rev, kind, count=8):
    """Decoded first bytes of the blocks of ``kind``, and those blocks' starts."""
    starts = rev.block_start[rev.block_kind == kind]
    return gcr.decode_bits(regions.windows(rev.bits, starts, 10 * count))[0], starts


def test_classify_syncs_and_gaps():
    rev = parse(gcr.to_bits(dos_track(1, np.random.default_rng(7))))
    plain = classify(rev, 2, -1, CIRCULAR, read=False)
    assert _kinds(plain) == {Kind.SYNC, Kind.HEADER, Kind.DATA, Kind.GAP}
    hdr = rev.hdr[rev.block_kind == regions.Block.HEADER][0]
    disk_id = int(hdr[5]) << 8 | int(hdr[4])
    assert _kinds(classify(rev, 2, disk_id, CIRCULAR, read=False)) == _kinds(plain)
    assert Kind.HDR_ID in _kinds(classify(rev, 2, disk_id ^ 1, CIRCULAR, False))
    assert Kind.HDR_TRACK in _kinds(classify(rev, 4, -1, CIRCULAR, read=False))
    strict = dict(CIRCULAR, sync_short=1000, fill_classes=[0])
    kinds = _kinds(classify(rev, 2, -1, strict, read=False))
    assert Kind.SYNC_SHORT in kinds and Kind.GAP_FILL in kinds
    long = dict(CIRCULAR, sync_long=5)
    assert Kind.SYNC_LONG in _kinds(classify(rev, 2, -1, long, read=False))
    loose = {k: v for k, v in CIRCULAR.items() if k != "fill_classes"}
    kinds = _kinds(classify(rev, 2, -1, dict(loose, gap_share=1.1), read=False))
    assert Kind.GAP_IRREGULAR in kinds and Kind.GAP_FILL not in kinds
    gaps = dict(loose, header_gap_long=1, data_gap_short=10**6)
    assert {Kind.GAP_LONG, Kind.GAP_SHORT} <= _kinds(classify(rev, 2, -1, gaps, False))
    nofill = rev.bits.copy()
    for start, length in zip(rev.gaps.start, rev.gaps.length):
        nofill[start : start + length] = 0
    assert Kind.GAP_NOFLUX in _kinds(classify(parse(nofill), 2, -1, CIRCULAR, False))


def test_classify_headers():
    rev = parse(gcr.to_bits(dos_track(1, np.random.default_rng(8))))
    hdr, starts = _first_bytes(rev, regions.Block.HEADER)
    bits = rev.bits
    bad_sum = hdr[0].copy()
    bad_sum[1] ^= 0xFF
    past = hdr[1].copy()
    past[2] = 30
    past[1] = np.bitwise_xor.reduce(past[2:6])
    dupe = hdr[2].copy()
    dupe[2], dupe[1] = hdr[3][2], hdr[3][1]
    bits = _put(_put(_put(bits, starts[0], bad_sum), starts[1], past), starts[2], dupe)
    bits[starts[4] + 12 : starts[4] + 17] = 0
    kinds = _kinds(classify(parse(bits), 2, -1, CIRCULAR, read=False))
    assert {
        Kind.HDR_CHECKSUM,
        Kind.HDR_SECTOR,
        Kind.HDR_DUPLICATE,
        Kind.HDR_GCR,
        Kind.DATA_ORPHAN,
    } <= kinds


def test_classify_data_blocks_and_marks():
    rev = parse(gcr.to_bits(dos_track(1, np.random.default_rng(9))))
    data, starts = _first_bytes(rev, regions.Block.DATA)
    hdr, hstarts = _first_bytes(rev, regions.Block.HEADER)
    mark = data[0].copy()
    mark[0] = 0x09
    lost = hdr[2].copy()
    lost[0] = 0x0A
    bits = _put(_put(rev.bits, starts[0], mark[:4]), hstarts[2], lost[:4])
    bits[starts[3] + 200 : starts[3] + 205] = 0
    bits[starts[5] + 400 : starts[5] + 412] = 1
    found = classify(parse(bits), 2, -1, CIRCULAR, read=False)
    assert {
        Kind.DATA_MARK,
        Kind.HDR_MARK,
        Kind.DATA_GCR,
        Kind.DATA_SHORT,
        Kind.SYNC_IN_BLOCK,
    } <= _kinds(found)
    other = _put(
        _put(rev.bits, hstarts[1], [0x30, 1, 2, 3]), starts[1], [0x30, 1, 2, 3]
    )
    assert Kind.BLOCK_OTHER in _kinds(classify(parse(other), 2, -1, CIRCULAR, False))


def test_capture_faults_only_in_reads():
    rng = np.random.default_rng(9)
    bits = gcr.to_bits(dos_track(1, rng))
    rev = parse(bits)
    at = int(rev.block_start[rev.block_kind == regions.Block.DATA][1]) + 900
    slipped = parse(np.delete(bits, at))
    found = classify(slipped, 2, -1, CIRCULAR)
    fault = found[found["kind"] == Kind.CAPTURE_FAULT]
    assert len(fault) == 1 and fault["cls"][0] == Cls.FAULT
    assert abs(int(fault["start_bit"][0]) - at) < regions.GROUP_BITS
    assert not (classify(slipped, 2, -1, CIRCULAR, read=False)["kind"] == 39).any()
    blank = parse((rng.random(6000) < 0.4).astype(np.uint8))
    assert Kind.CAPTURE_FAULT not in _kinds(classify(blank, 2, -1, CIRCULAR))


def _nib_image(passes=2):
    """Byte-ready reads of tracks 1 and 18 and a blank track 36."""
    rng = np.random.default_rng(11)
    image = DiskImage("capture")
    for track in (1, 18):
        bits = gcr.to_bits(dos_track(track, rng))
        zone = gcr.speed_zone(track)
        image.tracks[2 * track] = [
            framed(
                gcr.to_bytes(simulate_capture(bits, 3 * NIB_BITS, 8 * 977 * k)), zone
            )
            for k in range(passes)
        ]
    noise = (rng.random(NIB_BITS) < 0.3).astype(np.uint8)
    image.tracks[72] = [Capture(noise, 3)]
    return image


def test_linear_reads():
    image = _nib_image()
    dmap = disk_map(image, bins=64)
    assert not dmap.aligned.any() and dmap.thresholds == load_thresholds()
    row = {int(k): i for i, k in enumerate(dmap.keys)}
    assert dmap.revs[row[2]] > 2 and dmap.revs[row[36]] > 2
    r = dmap.regions
    for key in (2, 36):
        mine = r[r["track"] == key]
        assert _kinds(mine) <= {Kind.SYNC, Kind.HEADER, Kind.DATA, Kind.GAP}
        assert mine[mine["kind"] == Kind.SYNC]["start_bit"].min() == 0
    assert measure_image(image).rows["kind"][row[72]] == TrackKind.UNFORMATTED
    assert _kinds(r[r["track"] == 72]) == {Kind.EMPTY}


def test_unformatted_dos_track_and_index_reads_of_others():
    image, _ = synthetic_disk(2)
    rng = np.random.default_rng(12)
    noise = (rng.random(2 * 60000) < 0.3).astype(np.uint8)
    image.tracks[4] = [Capture(noise, 3, index=np.array([0, 60000, 120000]))]
    bits = image.tracks[2][0].bits
    image.tracks[2].append(Capture(np.concatenate((bits, bits)), 3))
    image.tracks[2].append(Capture(bits[: len(bits) // 2], 3, circular=True))
    dmap = disk_map(image, bins=32, thresholds=load_thresholds())
    r = dmap.regions
    assert _kinds(r[r["track"] == 4]) == {Kind.UNFORMATTED}
    row = {int(k): i for i, k in enumerate(dmap.keys)}
    assert dmap.revs[row[4]] == 2 and dmap.revs[row[2]] > 3
    assert (r[r["track"] == 4]["stability"] == Stability.INTRINSIC).all()
