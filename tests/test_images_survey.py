"""Per-track features of one image and its whole-track scenarios (from nybulah)."""

import io
import zipfile

import numpy as np
import pytest

from vagrant_moses.images import Nib, NibEntry, gcr, regions, write_g64, write_nib
from vagrant_moses.images import corpus as storage, corpus_stats, survey
from vagrant_moses.images.cycle import TrackKind
from vagrant_moses.images.diskmap import Kind, disk_map, load_thresholds
from vagrant_moses.images.image import loads, to_g64
from vagrant_moses.images.nib import NIB_TRACK
from vagrant_moses.images.scenarios import ILLEGAL_FILL, derive, neighbour, scenarios
from vagrant_moses.images.sector import (
    GAP_BYTE,
    HEADER_GAP_BYTES,
    HEADER_GCR_BYTES,
    SECTOR_BYTES,
    SYNC_BYTES,
    SectorError,
    format_track,
)
from imagegen import simulate_capture

DISK_ID = b"AB"
BAM_ID = b"XY"
ERROR_TRACK, TAIL_TRACK, FAT_TRACK = 5, 7, 34
KILLER_HT, NOISE_HT, NOSYNC_HT = 72, 74, 76
BLOCK_START = 2 * SYNC_BYTES + HEADER_GCR_BYTES + HEADER_GAP_BYTES


def _sectors(track, seed):
    data = np.random.default_rng(seed).integers(
        0, 256, (gcr.sectors_per_track(track), 256), np.uint8
    )
    if track == 18:
        data[0, 0xA2:0xA4] = list(BAM_ID)
    return data


def _sector_start(track, sector):
    n = gcr.sectors_per_track(track)
    gap = (gcr.track_capacity(gcr.speed_zone(track)) - n * SECTOR_BYTES) // n
    return sector * (SECTOR_BYTES + gap)


def _gcr(track):
    errors = None
    if track == ERROR_TRACK:
        errors = np.full(gcr.sectors_per_track(track), SectorError.OK, np.uint8)
        errors[[2, 4]] = SectorError.DATA_CHECKSUM, SectorError.HEADER_NOT_FOUND
    out = format_track(track, _sectors(track, track), DISK_ID, errors)
    if track == TAIL_TRACK:
        out[_sector_start(track, 1) + BLOCK_START + 323] = 0
    return out


def _nib_disk():
    """Standard tracks 1-35 with errors, a tail-only bad GCR block, a fat 34/34.5/35,
    a half track, a killer, a noise and a no-sync track."""
    rng = np.random.default_rng(1)
    entries = []
    for half in range(2, 78):
        track = half // 2
        zone = gcr.speed_zone(min(track, 35))
        if half in (KILLER_HT, NOISE_HT, NOSYNC_HT):
            bits = {
                KILLER_HT: np.ones(8 * NIB_TRACK, np.uint8),
                NOISE_HT: rng.integers(0, 2, 8 * NIB_TRACK, np.uint8),
                NOSYNC_HT: simulate_capture(
                    gcr.encode_bits(rng.integers(0, 256, 5000, np.uint8)), 8 * NIB_TRACK
                ),
            }[half]
        elif track > 35 or (half % 2 and track not in (1, FAT_TRACK)):
            continue
        else:
            source = FAT_TRACK if FAT_TRACK <= half / 2 <= FAT_TRACK + 1 else track
            bits = simulate_capture(gcr.to_bits(_gcr(source)), 8 * NIB_TRACK)
        entries.append(NibEntry(half, zone, gcr.to_bytes(bits)))
    return Nib(entries)


@pytest.fixture(name="measured", scope="module")
def measured_fixture():
    nib = loads(write_nib(_nib_disk()))
    return survey.measure_image(nib, pair=loads(write_g64(to_g64(nib))))


@pytest.fixture(name="rows", scope="module")
def rows_fixture(measured):
    return {int(r["key"]): r for r in measured.rows}


def test_disk_ids_and_spans(measured):
    assert measured.ids == (
        int.from_bytes(DISK_ID, "big"),
        int.from_bytes(BAM_ID, "big"),
    )
    cols = measured.spans()
    assert (
        len(cols["sync_len"]) == len(cols["sync_row"]) == measured.rows["n_sync"].sum()
    )
    assert len(cols["gap_len"]) == len(cols["gap_after"]) == len(cols["gap_top"])
    assert (
        sorted(measured.best) == sorted(measured.parsed) == list(measured.rows["key"])
    )
    assert survey.disk_ids({}) == (-1, -1)
    assert survey.spans([])["sync_len"].dtype == np.int32


def test_standard_tracks(rows):
    for track in (1, 18, 25, 31):
        row = rows[2 * track]
        bits = 8 * gcr.track_capacity(gcr.speed_zone(track))
        assert row["kind"] == TrackKind.FORMATTED and row["in_window"]
        assert row["hdr_period"] == row["cycle_len"] == row["rev_len"] == bits
        assert row["n_sect"] == row["n_sect_cap"] == gcr.sectors_per_track(track)
        assert row["n_sync"] == 2 * row["n_sect"] and row["sync_min"] >= 40
        assert row["errors_cap"][SectorError.OK] == row["n_sect"]
        assert row["gap_top"] == GAP_BYTE and row["n_extra"] == row["n_dupe"] == 0
        assert row["hdr_track"] == track and row["hdr_track_frac"] == 1
        assert row["pair_agree"] == 1 and row["pair_len"] == bits
        assert row["sim_next"] < 0.9 and row["bad_span"] == 0


def test_error_and_tail_tracks(rows):
    errors = rows[2 * ERROR_TRACK]["errors_cap"]
    assert (
        errors[SectorError.DATA_CHECKSUM] == errors[SectorError.HEADER_NOT_FOUND] == 1
    )
    tail = rows[2 * TAIL_TRACK]
    assert tail["errors"][SectorError.OK] == 21 and tail["n_gcr_tail"] == 1
    assert tail["errors_cap"][SectorError.OK] == 21 and tail["n_gcr_payload"] == 0


def test_protection_tracks(rows):
    assert rows[KILLER_HT]["kind"] == TrackKind.KILLER
    assert (
        rows[NOISE_HT]["kind"] == TrackKind.UNFORMATTED and rows[NOISE_HT]["n_hdr"] == 0
    )
    assert rows[NOISE_HT]["bad_span"] > 1000
    nosync = rows[NOSYNC_HT]
    assert nosync["kind"] == TrackKind.FORMATTED and nosync["n_sync"] == 0
    assert nosync["cycle_len"] == 5000 * 10 and nosync["gap_bytes"] > 0
    fat = rows[2 * FAT_TRACK]
    assert fat["sim_next"] == fat["sim_half"] == 1
    assert rows[2 * FAT_TRACK + 2]["hdr_track"] == FAT_TRACK
    assert rows[2]["sim_half"] == 1 and np.isnan(rows[3]["sim_next"])


def test_scenarios(measured):
    rows = measured.rows
    d = derive(rows, np.full(len(rows), "nib"))
    masks = scenarios(rows, d, load_thresholds())
    keys = {name: set(rows["key"][m].tolist()) for name, m in masks.items()}
    assert keys["killer"] == {KILLER_HT} and NOSYNC_HT in keys["no_sync"]
    assert keys["unformatted_36_42"] == {NOISE_HT}
    assert 2 * FAT_TRACK + 1 in keys["half_track_crosstalk"]
    assert 2 * FAT_TRACK in keys["fat_track"]
    assert 2 * (FAT_TRACK + 1) in keys["header_track_mismatch"]
    assert 2 * ERROR_TRACK in keys["dos_with_errors"]
    assert (
        2 * 18 in keys["standard_dos"] and 2 * ERROR_TRACK not in keys["standard_dos"]
    )
    assert (
        d["linear"].all()
        and (d["track"][d["whole"]] == rows["key"][d["whole"]] // 2).all()
    )
    sim = neighbour(rows, 2, "rev_len")
    at = {int(k): i for i, k in enumerate(rows["key"])}
    assert sim[at[2]] == rows["rev_len"][at[4]] and np.isnan(sim[at[NOSYNC_HT]])


def test_multipass_weak_region():
    track_bits = gcr.to_bits(_gcr(18))
    data = np.zeros((4, 4, NIB_TRACK), np.uint8)
    for k in range(4):
        cap = simulate_capture(track_bits, 8 * NIB_TRACK, weak=(20000, 400), rng=k)
        data[2, k] = gcr.to_bytes(cap)
    image = loads(write_nib(Nib([NibEntry(36, 2, data)], 2, False, 4)))
    rows = survey.measure_image(image).rows
    assert rows["captures"][0] == 4 and 0 < rows["mp_disagree"][0] < 0.01
    assert 300 <= rows["mp_span"][0] <= 400 + 2 * regions.GROUP_BITS


def test_primitives():
    empty = (np.zeros(0, np.int64), np.zeros((0, 8), np.uint8), 100)
    assert survey.header_period(*empty) == (-1, 0, 0)
    bits = gcr.to_bits(_gcr(18))
    pos, hdr = survey.linear_headers(np.concatenate((bits, bits)))
    assert len(pos) == 2 * gcr.sectors_per_track(18) and (hdr[:, 3] == 18).all()
    assert survey.header_period(pos, hdr, len(bits))[:2] == (len(bits), len(pos) // 2)
    assert len(survey.linear_headers(bits[:10])[0]) == 0
    assert survey.zone_track(survey.SIDE1 | 4) == 2
    assert survey.physical_track(survey.SIDE1 | 4) == 37
    rows = survey._empty_rows(2)  # pylint: disable=protected-access
    assert np.isnan(rows["cycle_z"]).all() and (rows["hdr_track"] == -1).all()


def test_illegal_fill_classes():
    fill = ILLEGAL_FILL
    assert fill[0x00] and fill[0x11] and fill[0x88] and not fill[-1]
    assert not fill[0x55] and not fill[0x52] and not fill[0xFF]


def _smooth(m):
    for p in (2, 3, 5):
        while m % p == 0:
            m //= p
    return m == 1


def test_fast_size_and_cached_alignment():
    smooth = [m for m in range(1, 2200) if _smooth(m)]
    for n in range(1, 2000):
        assert survey.fast_size(n) == next(m for m in smooth if m >= n)
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 3000, np.uint8)
    b = np.roll(a, 700)[:2500]
    spectra = survey.Spectra({0: a, 1: b, 2: a[:0]})
    agree, z = spectra.agreement(0, 1)
    assert agree == 1 and z > 40 and spectra.agreement(1, 0) == (agree, z)
    assert np.isnan(spectra.agreement(0, 2)[0])


def test_nib_and_g64_images():
    nib = loads(write_nib(_nib_disk()))
    for image in (nib, loads(write_g64(to_g64(nib)))):
        dmap = disk_map(image, bins=64)
        assert not dmap.aligned.any()
        kinds = {
            int(k): {Kind(x) for x in dmap.regions["kind"][dmap.regions["track"] == k]}
            for k in dmap.keys
        }
        assert Kind.KILLER in kinds[KILLER_HT] and Kind.NO_SYNC in kinds[NOSYNC_HT]
        assert Kind.DATA_CHECKSUM in kinds[2 * ERROR_TRACK]
        assert {Kind.FAT_TRACK} <= kinds[68] and Kind.HDR_TRACK in kinds[70]
        assert kinds[69] == {Kind.EMPTY}
    assert kinds[2] == {Kind.SYNC, Kind.HEADER, Kind.DATA, Kind.GAP}
    assert not (dmap.regions["kind"] == Kind.CAPTURE_FAULT).any()
    first = dmap.regions[
        (dmap.regions["track"] == 2) & (dmap.regions["kind"] == Kind.SYNC)
    ]
    assert first["start_bit"].min() == 0


def _zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buf.getvalue()


@pytest.fixture(name="corpus", scope="module")
def corpus_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    nib = write_nib(_nib_disk())
    g64 = write_g64(to_g64(loads(nib)))
    inner = _zip({"disk.nib": nib, "disk.g64": g64, "notes.txt": b"x"})
    (root / "outer.zip").write_bytes(_zip({"set/inner.zip": inner, "bad.zip": b"no"}))
    (root / "broken.nib").write_bytes(b"MNIB-1541-RAW" + bytes(19))
    (root / "corrupt.zip").write_bytes(b"PK no zip")
    return root


def test_listing_and_pairing(corpus):
    items = storage.list_items(corpus, progress=False)
    assert sorted(i[-1] for i in items) == ["broken.nib", "disk.g64", "disk.nib"]
    nested = next(i for i in items if i[-1] == "disk.nib")
    assert nested == ("outer.zip", "set/inner.zip", "disk.nib")
    assert storage.read_item(corpus, nested)[:13] == b"MNIB-1541-RAW"
    jobs = dict(storage.pair_jobs(items))
    assert jobs[nested][-1] == "disk.g64" and jobs[("broken.nib",)] is None
    meta = storage.run_job(str(corpus), ("broken.nib",))[0]
    assert meta["error"].startswith("ValueError") and meta["tracks"] == -1
    meta, rows, cols = storage.run_job(str(corpus), nested, jobs[nested])
    assert meta["error"] == "" and meta["fmt"] == "nib"
    assert meta["disk_id"] == int.from_bytes(DISK_ID, "big")
    assert meta["cosmetic_id"] == int.from_bytes(BAM_ID, "big")
    assert len(cols["sync_len"]) == len(cols["sync_row"]) == rows["n_sync"].sum()


def test_scan_resume_summary(corpus, tmp_path):
    out = tmp_path / "survey"
    assert storage.scan(corpus, out, workers=2, limit=1, progress=False) == 1
    assert storage.scan(corpus, out, workers=2, progress=False) == 2
    assert storage.scan(corpus, out, workers=2, progress=False) == 0
    data = storage.load_survey(out)
    assert len(data["image_key"]) == 3 and (data["image_error"] != "").sum() == 1
    assert data["sync_row"].max() < len(data["tracks"])
    nib = np.flatnonzero(data["image_fmt"] == "nib")[0]
    assert data["image_pair"][nib].endswith("disk.g64")

    summary = corpus_stats.summarise(data)
    assert summary["images"]["distinct"] == 2 and summary["images"]["failed"] == 1
    assert summary["disk_ids"] == {"track18_read": 2, "bam_id_differs": 2}
    found = {k: v["prevalence"]["tracks"] for k, v in summary["scenarios"].items()}
    assert (
        found["killer"] == 2
        and found["no_sync"] == 2
        and found["unformatted_36_42"] == 1
    )
    assert found["fat_track"] >= 2 and found["header_track_mismatch"] >= 2
    assert found["half_track_crosstalk"] == 4
    assert summary["scenarios"]["dos_with_errors"]["errors"] == {
        "0": 38,
        "20": 2,
        "23": 2,
    }
    assert summary["pairs"]["agreement"][0] == 1
    assert summary["cycle_all_linear"]["vs_period"]["exact"] == 1


def test_summarise_empty():
    assert corpus_stats.summarise({"tracks": np.zeros(0, survey.TRACK_DTYPE)}) == {
        "images": 0
    }
    assert (
        corpus_stats.cycle_stats(np.zeros(0, survey.TRACK_DTYPE), np.zeros(0, bool))
        is None
    )


def test_scan_failures_only(tmp_path):
    out = tmp_path / "output"
    (tmp_path / "broken.nib").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="workers"):
        storage.scan(tmp_path, out, workers=0)
    with pytest.raises(ValueError, match="limit"):
        storage.scan(tmp_path, out, limit=-1)
    assert storage.scan(tmp_path, out, progress=False) == 1
    report = corpus_stats.summarise(storage.load_survey(out))
    assert report["images"]["failed"] == 1
    assert report["images"]["tracks"] == 0
    assert report["gcr_dos_tracks"]["linear"]["data_blocks"] == 0
