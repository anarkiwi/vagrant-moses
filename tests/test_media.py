"""Release-media extraction: disk geometries, chains, tapes, nesting, and the CLI."""

from __future__ import annotations

import dataclasses
import gzip
import io
import os
import random
import subprocess
import zipfile
from pathlib import Path

import pytest

from mediagen import LOCKED_PRG, PRG, SEQ, build_disk, build_t64
from vagrant_moses import cartridge, cli, media
from vagrant_moses import tape as cassette
from vagrant_moses.media import (
    GEOMETRIES,
    GEOMETRY_BY_SIZE,
    SECTOR_SIZE,
    MediaError,
    MediaFile,
    iter_prgs,
    read_disk,
    read_p00,
    read_t64,
)

GEOM = {g.name: g for g in GEOMETRIES}
C1541 = Path(__file__).resolve().parents[1] / "tools/dev/c1541"


def prg(load: int, size: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return load.to_bytes(2, "little") + bytes(rng.randrange(256) for _ in range(size))


def zipped(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("sub/", b"")
        for name, data in members:
            zf.writestr(name, data)
    return buf.getvalue()


SAMPLE = [
    ("TUNE", prg(0x1000, 3000, 1), PRG),
    ("EDITOR V3.04", prg(0x0801, 254 * 3 - 2, 2), LOCKED_PRG),
    ("ONE", b"\x01", PRG),
    ("NOTES", b"seq data", SEQ),
] + [(f"F{i}", prg(0xC000 + i, i * 10, 10 + i), PRG) for i in range(7)]


@pytest.mark.parametrize(
    "size,name",
    [
        (174848, "d64"),
        (175531, "d64"),
        (196608, "d64-40"),
        (197376, "d64-40"),
        (205312, "d64-42"),
        (206114, "d64-42"),
        (349696, "d71"),
        (351062, "d71"),
        (819200, "d81"),
        (822400, "d81"),
    ],
)
def test_geometry_by_size(size, name):
    assert GEOMETRY_BY_SIZE[size].name == name


def test_offsets():
    d71, d81 = GEOM["d71"], GEOM["d81"]
    assert d71.offset(36, 0) == 683 * SECTOR_SIZE
    assert d81.offset(40, 3) == (39 * 40 + 3) * SECTOR_SIZE
    for bad in ((0, 0), (36, 0), (1, 21), (35, 17)):
        with pytest.raises(MediaError):
            GEOM["d64"].offset(*bad)


@pytest.mark.parametrize("geom", GEOMETRIES, ids=lambda g: g.name)
@pytest.mark.parametrize("error_block", [False, True])
def test_read_disk_roundtrip(geom, error_block):
    img, firsts = build_disk(geom, SAMPLE, error_block)
    assert firsts[0][0] == len(geom.sectors)
    files = read_disk(bytes(img))
    assert [(f.name, f.data) for f in files] == [(n, d) for n, d, _ in SAMPLE]
    assert [f.locked for f in files][:2] == [False, True]
    assert files[3].type_name == "SEQ"
    prgs = dict(iter_prgs("x.d64", bytes(img)))
    assert "x.d64/NOTES" not in prgs and prgs["x.d64/EDITOR V3.04"] == SAMPLE[1][1]


def test_open_and_deleted_entries_skipped():
    img, _ = build_disk(GEOM["d64"], [("OPEN", b"ab", 0x02), ("DEL", b"cd", 0x80)])
    assert not read_disk(bytes(img))


def test_short_terminal_sector_reads_whole():
    img, firsts = build_disk(GEOM["d64"], [("Z", b"", PRG)])
    assert read_disk(bytes(img))[0].data == bytes(254)
    off = GEOM["d64"].offset(*firsts[0])
    img[off + 1] = 0
    assert read_disk(bytes(img))[0].data == bytes(254)


def test_broken_chains_truncate():
    geom = GEOM["d64"]
    a, b = prg(1, 600, 3), prg(2, 10, 4)
    img, firsts = build_disk(geom, [("A", a, PRG), ("B", b, PRG), ("C", b, PRG)])
    second = geom.offset(*firsts[0])
    third = geom.offset(*img[second : second + 2])
    img[third : third + 2] = img[second : second + 2]
    files = read_disk(bytes(img))
    assert files[0].data == a[:508] and "loops at" in files[0].error
    img[third : third + 2] = b"\x24\x00"
    entry = geom.offset(18, 1) + 2 + 64
    img[entry + 1 : entry + 3] = b"\x99\x00"
    errors = []
    got = dict(iter_prgs("r.d64", bytes(img), lambda *e: errors.append(e)))
    assert got == {"r.d64/A": a[:508], "r.d64/B": b}
    assert [e[0] for e in errors] == ["r.d64/A", "r.d64/C"]
    assert "track out of range: 36" in str(errors[0][1])
    assert list(iter_prgs("r.d64", bytes(img))) == list(got.items())
    img[entry - 64 - 2 : entry - 64] = b"\x12\x01"
    assert len(read_disk(bytes(img))) == 3
    with pytest.raises(MediaError, match="no directory"):
        read_disk(bytes(img), dataclasses.replace(geom, dir_ts=(40, 0)))


def test_not_a_disk():
    with pytest.raises(MediaError, match="not a disk image"):
        read_disk(bytes(1000))
    errors = []
    assert not list(iter_prgs("short.d64", bytes(1000), lambda *a: errors.append(a)))
    assert errors[0][0] == "short.d64"
    with pytest.raises(MediaError):
        list(iter_prgs("short.D81", bytes(1000)))


def test_t64():
    a, b, c = prg(0x0801, 500, 5), prg(0x1000, 40, 6), prg(0x2000, 30, 7)
    tape = bytearray(build_t64([("A", a, -1), ("B", b, 0), ("C", c, 0xC3C6)], slots=4))
    tape[0x40 + 3 * 32] = 0
    files = read_t64(bytes(tape))
    assert [(f.name, f.data) for f in files] == [("A", a), ("B", b), ("C", c)]
    assert dict(iter_prgs("t.T64", bytes(tape)))["t.T64/B"] == b
    with pytest.raises(MediaError):
        read_t64(b"NOPE" + bytes(100))


def test_p00():
    payload = prg(0x0801, 20, 8)
    p00 = b"C64File\0" + b"HELLO".ljust(16, b"\0") + b"\0\0" + payload
    assert read_p00(p00) == MediaFile("HELLO", payload)
    assert list(iter_prgs("hello.p00", p00)) == [("hello.p00/HELLO", payload)]
    with pytest.raises(MediaError):
        read_p00(b"C64File")


def test_nested():
    img, _ = build_disk(GEOM["d64-40"], SAMPLE[:2], error_block=True)
    tape = build_t64([("T", prg(0x0801, 9, 9), 0)])
    inner = zipped([("disk.d64.gz", gzip.compress(bytes(img))), ("x.t64", tape)])
    outer = zipped([("release/inner.zip", inner), ("loose.prg", b"\x01\x08xy")])
    got = dict(iter_prgs("csdb.zip", outer))
    assert got == {
        "csdb.zip/release/inner.zip/disk.d64/TUNE": SAMPLE[0][1],
        "csdb.zip/release/inner.zip/disk.d64/EDITOR V3.04": SAMPLE[1][1],
        "csdb.zip/release/inner.zip/x.t64/T": prg(0x0801, 9, 9),
        "csdb.zip/loose.prg": b"\x01\x08xy",
    }
    whole = dict(iter_prgs("csdb.zip", outer, disks=False))
    assert whole["csdb.zip/release/inner.zip/disk.d64"] == img
    assert list(iter_prgs("a", gzip.compress(b"z"))) == [("a", b"z")]


def test_bad_containers():
    errors = []
    bad = zipped([("ok.prg", b"ok"), ("bad.gz", b"\x1f\x8bjunk")])
    got = list(iter_prgs("r.zip", bad, lambda *a: errors.append(a)))
    assert got == [("r.zip/ok.prg", b"ok")] and errors[0][0] == "r.zip/bad.gz"
    with pytest.raises(zipfile.BadZipFile):
        list(iter_prgs("r.zip", b"PK\x03\x04junk"))


def run_c1541(*args, cwd):
    env = dict(os.environ, HOME=str(cwd))
    subprocess.run([C1541, *args], cwd=cwd, env=env, capture_output=True, check=True)


C1541_FILES = {f"f{i}": prg(0x0800 + i, 1500 * i + 3, 20 + i) for i in range(1, 9)}


@pytest.mark.parametrize("kind", ["d64", "d71", "d81"])
def test_reads_c1541_images(tmp_path, kind):
    """Images formatted and written by VICE read back natively."""
    writes = []
    for name, data in C1541_FILES.items():
        (tmp_path / name).write_bytes(data)
        writes += ["-write", name, name]
    run_c1541("-format", "native,id", kind, "img", *writes, cwd=tmp_path)
    img = (tmp_path / "img").read_bytes()
    assert {f.name.lower(): f.data for f in read_disk(img)} == C1541_FILES


@pytest.mark.parametrize("geom", GEOMETRIES, ids=lambda g: g.name)
@pytest.mark.parametrize("error_block", [False, True])
def test_c1541_reads_ours(tmp_path, geom, error_block):
    """VICE extracts the same files from the synthetic images as the native reader."""
    files = [(n.upper(), d, PRG) for n, d in C1541_FILES.items()]
    img, _ = build_disk(geom, files, error_block)
    ext = geom.name[:3]
    (tmp_path / f"img.{ext}").write_bytes(img)
    out = tmp_path / "out"
    out.mkdir()
    run_c1541("-attach", f"../img.{ext}", "-extract", cwd=out)
    vice = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert vice == {f.name.lower(): f.data for f in read_disk(bytes(img))}
    assert vice == C1541_FILES


def test_cli(tmp_path, capsys):
    img, _ = build_disk(
        GEOM["d81"], [("A", b"\x00\x10abc", PRG), ("A", b"\x00\x20", PRG)]
    )
    src = tmp_path / "dl" / "250000"
    src.mkdir(parents=True)
    (src / "rel.zip").write_bytes(zipped([("x/../a b.d81", bytes(img))]))
    (tmp_path / "one").write_bytes(b"\x01")
    assert (
        cli.main(
            [
                "media",
                "extract",
                str(tmp_path / "dl"),
                str(tmp_path / "one"),
                "-o",
                str(tmp_path / "prg"),
            ]
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert [ln.split()[1:] for ln in lines] == [
        ["5", "$1000", "250000/rel.zip/x/_/a_b.d81/A"],
        ["2", "$2000", "250000/rel.zip/x/_/a_b.d81/A~2"],
        ["1", "-", "one"],
    ]
    assert (tmp_path / "prg/250000/rel.zip/x/_/a_b.d81/A~2").read_bytes() == b"\x00\x20"
    (src / "bad.d64").write_bytes(b"short")
    assert cli.main(["media", "extract", str(src), "-o", str(tmp_path / "o2")]) == 1
    assert "ERROR bad.d64" in capsys.readouterr().err


def test_charsets():
    assert media.decode_text(b"HELLO, World 1!", "ascii") == "HELLO, World 1!"
    assert media.decode_text(b"HELLO, World 1!") == "hello, wORLD 1!"
    assert media.decode_text(b"\xc8\xc9\x00\x7f\xa0") == "HI..."
    assert (
        media.decode_text(bytes([8, 9, 0x20, 0x30, 0x00, 0x88, 0x49, 0x60]), "screen")
        == "hi 0@hI."
    )
    for name, chars in media.CHARSETS.items():
        assert len(chars) == 256, name
        assert set(chars) <= {chr(c) for c in range(0x20, 0x7F)}, name
    assert media.SCREEN[:0x80] == media.SCREEN[0x80:]
    with pytest.raises(KeyError):
        media.decode_text(b"", "ebcdic")


@pytest.mark.parametrize(
    "geom,kind",
    [("d64", "g64"), ("d64", "p64"), ("d64", "nib"), ("d64", "nbz"), ("d71", "g71")],
)
def test_gcr_images_read_through_their_decoded_sectors(geom, kind):
    from vagrant_moses.images import disks  # pylint: disable=import-outside-toplevel

    img, _ = build_disk(GEOM[geom], SAMPLE)
    gcr = disks.from_disk(disks.load(bytes(img)), kind)
    want = {f"x.{kind}/{n}": d for n, d, t in SAMPLE if t & 0x0F == 2}
    assert dict(iter_prgs(f"x.{kind}", gcr)) == want
    if kind != "nbz":
        bare = {f"x/{k.split('/', 1)[1]}": d for k, d in want.items()}
        assert dict(iter_prgs("x", gcr)) == bare
    assert dict(iter_prgs(f"x.{kind}", gcr, disks=False)) == {f"x.{kind}": gcr}


def test_unreadable_gcr_images_are_media_errors():
    errors = []
    for name, data in (
        ("a.g64", b"GCR-1541"),
        ("b.p64", b"P64-1541\0"),
        ("c.nbz", b"z"),
    ):
        assert not list(iter_prgs(name, data, lambda *a: errors.append(a)))
    assert [e[0] for e in errors] == ["a.g64", "b.p64", "c.nbz"]
    assert all(isinstance(e[1], MediaError) for e in errors)
    with pytest.raises(MediaError, match="unreadable GCR image"):
        list(iter_prgs("a.g64", b"GCR-1571\0"))


def _flux_tracks(disk):
    """Two indexed revolutions of each track at 40 MHz."""
    from vagrant_moses.images import synthesize_flux

    return synthesize_flux(disk, 2).tracks


def test_flux_and_imd_images_read_through_their_decoded_sectors():
    # pylint: disable=import-outside-toplevel
    from vagrant_moses.drive import MARK
    from vagrant_moses.images import SCP, disks, imd, write_scp, write_stream
    from vagrant_moses.images.mfmcap import MfmDisk

    img, _ = build_disk(GEOM["d64"], SAMPLE)
    flux = _flux_tracks(disks.load(bytes(img)))
    want = {n: d for n, d, t in SAMPLE if t & 0x0F == 2}
    scp = write_scp(SCP(flux))
    assert dict(iter_prgs("x.scp", scp)) == {f"x.scp/{n}": d for n, d in want.items()}
    assert dict(iter_prgs("x", scp)) == {f"x/{n}": d for n, d in want.items()}
    assert dict(iter_prgs("x", scp, disks=False)) == {"x": scp}
    streams = [(f"dump/t{t // 2:02d}.0.raw", write_stream(f)) for t, f in flux.items()]
    packed = zipped(streams + [("readme.txt", b"hi")])
    got = dict(iter_prgs("r.zip", packed))
    assert got == {f"r.zip/dump/t/{n}": d for n, d in want.items()} | {
        "r.zip/readme.txt": b"hi"
    }
    assert len(dict(iter_prgs("r.zip", packed, disks=False))) == len(streams) + 1

    img81, _ = build_disk(GEOM["d81"], SAMPLE)
    mfm_disk = disks.load(bytes(img81))
    decodes = MfmDisk.from_media(
        "d81", {k: (t.data, t.flags & MARK > 0) for k, t in mfm_disk.tracks.items()}
    ).tracks
    raw = imd.write_imd(imd.from_decodes(decodes))
    assert dict(iter_prgs("y.imd", raw)) == {f"y.imd/{n}": d for n, d in want.items()}
    assert dict(iter_prgs("y", raw, disks=False)) == {"y": raw}


def test_unreadable_flux_and_imd_images_are_media_errors():
    errors = []
    bad_set = zipped([("t00.0.raw", b"\x0d\x02\x0c\x00\x00")])
    for name, data in (
        ("a.scp", b"SCP"),
        ("b.imd", b"IMD 1.18\x1a\x05"),
        ("c.zip", bad_set),
    ):
        assert not list(iter_prgs(name, data, lambda *a: errors.append(a)))
    assert [e[0] for e in errors] == ["a.scp", "b.imd", "c.zip/t"]
    assert all(isinstance(e[1], MediaError) for e in errors)
    with pytest.raises(MediaError, match="d64 is not an MFM image"):
        list(iter_prgs("x.imd", bytes(174848)))
    with pytest.raises(MediaError, match="unreadable GCR image"):
        list(iter_prgs("c.zip", bad_set))
    assert dict(iter_prgs("SCPLOAD", b"SCP" + bytes(10))) == {
        "SCPLOAD": b"SCP" + bytes(10)
    }


def test_whole_cartridge_and_tape_leaves():
    chip = cartridge.Chip(cartridge.ROM, 0, 0x8000, bytes([1]) * 8192)
    crt = cartridge.write_crt(
        cartridge.Cartridge(cartridge.NORMAL, 0, 1, "CART", (chip,))
    )
    program = prg(0x801, 17, 0)
    tap = cassette.write_tap(cassette.kernal_tape(program, b"PROGRAM"))
    for kind, data in (("crt", crt), ("tap", tap)):
        with pytest.raises(MediaError):
            read_t64(data)
        for path, payload, expected in (
            ("raw", data, "raw"),
            ("raw.gz", gzip.compress(data), "raw"),
            ("z", zipped([("raw.gz", gzip.compress(data))]), "z/raw"),
        ):
            assert list(media.iter_leaves(path, payload)) == [(expected, data, kind)]
    assert list(iter_prgs("cart", crt)) == [("cart", crt)]
    assert list(iter_prgs("tape", tap)) == [("tape/PROGRAM", program)]
    t64 = build_t64([("REAL", program, 0)])
    assert list(media.iter_leaves("t64", t64)) == [("t64/REAL", program, "prg")]


@pytest.mark.parametrize(
    "kind,repeats,free", [("d64", 400, 664), ("d71", 760, 1328), ("d81", 1600, 3160)]
)
def test_write_c1541_images(kind, repeats, free, tmp_path):
    """VICE 3.10 images with a file spanning both sides of the directory and ten entries."""
    img = media.format(kind, "TEST", "ID")
    files = []
    args = ["-format", "test,id", kind, "test." + kind]
    for i in range(10):
        data = bytes(range(256)) * (repeats if not i else 1) + b"X"
        name = f"f{i}"
        files.append(MediaFile(name.upper(), data))
        media.write_file(img, name.upper(), data)
        (tmp_path / name).write_bytes(data)
        args.extend(["-write", name, name])
    fixture = Path(__file__).with_name("data") / f"c1541.{kind}.gz"
    assert img == gzip.decompress(fixture.read_bytes())
    run_c1541(*args, cwd=tmp_path)
    assert img == (tmp_path / ("test." + kind)).read_bytes()
    assert media.read_disk(img) == files
    directory = media.read_directory(img)
    assert directory.blocks_free == free - sum(
        (len(f.data) + 253) // 254 for f in files
    )
    assert directory.name == "TEST" and directory.disk_id == "ID"
    assert directory.dos_type == ("3D" if kind == "d81" else "2A")


def test_extended_directory_metadata():
    img = media.format(GEOM["d64-40"], "DISK", "01")
    assert media.read_directory(img).blocks_free == 749
    pos = GEOM["d64"].offset(18, 1) + 2
    for i, kind in enumerate((0x80, 0xC2, 0x04, 0)):
        slot = pos + 32 * i
        img[slot : slot + 22] = (
            bytes((kind, 17, 10)) + b"NAME" + b"\xa0" * 12 + bytes((2, 8, 90))
        )
        img[slot + 28 : slot + 30] = b"\x23\x01"
    separator, locked, splat, scratched = media.read_directory(img).entries
    assert scratched.name == "NAME" and scratched.type_byte == 0
    assert separator.ftype == 0 and separator.closed
    assert locked.raw_name == b"NAME" + b"\xa0" * 12 and locked.locked
    assert (locked.track, locked.sector, locked.blocks) == (17, 10, 291)
    assert not splat.closed and splat.type_byte == 4
    assert (splat.side_track, splat.side_sector, splat.record_length) == (2, 8, 90)


def test_write_refusals_leave_disk_intact():
    image = media.format("d64", "DISK", "01")
    media.write_file(image, "NAME", b"A", "USR")
    before = bytes(image)
    for name, data in (
        ("NAME", b"B"),
        ("X" * 17, b"A"),
        ("FULL", bytes(664 * 254)),
        ("EMPTY", b""),
    ):
        with pytest.raises(MediaError):
            media.write_file(image, name, data)
        assert image == before
    media.write_file(image, "FULL", bytes(663 * 254), "SEQ")
    assert media.read_directory(image).blocks_free == 0
    with pytest.raises(MediaError, match="disk full"):
        media.write_file(image, "MORE", b"X")


def test_write_p00():
    prg_data = b"\x01\x08\x00\x00"
    wrapped = media.write_p00("DEMO", prg_data)
    assert wrapped == b"C64File\0DEMO" + bytes(14) + prg_data
    assert media.read_p00(wrapped) == MediaFile("DEMO", prg_data)


def test_directory_capacity_and_corrupt_bam():
    image = media.format("d64", "TEST", "ID")
    for index in range(144):
        media.write_file(image, str(index), b"X")
    before = bytes(image)
    with pytest.raises(MediaError, match="disk full"):
        media.write_file(image, "EXTRA", b"X")
    assert image == before
    image[GEOM["d64"].offset(18, 0) + 4] = 0
    with pytest.raises(MediaError, match="invalid BAM"):
        media.write_file(image, "EXTRA", b"X")


def test_format_validation():
    with pytest.raises(MediaError, match="geometry"):
        media.format("bad", "NAME", "ID")
    with pytest.raises(MediaError, match="disk ID"):
        media.format("d64", "NAME", "ABC")
    with pytest.raises(MediaError, match="file type"):
        media.write_file(media.format("d64", "NAME", "ID"), "FILE", b"X", "REL")


def test_encoded_text_decodes_to_itself():
    for name, chars in media.CHARSETS.items():
        text = "".join(sorted(set(chars)))
        assert media.decode_text(media.encode_text(text, name), name) == text
    assert media.encode_text("aZ.@") == b"\x41\xda.@"


def test_encoded_case_and_what_a_charset_lacks():
    codes = media.encode_text("Hi [@] 0-9.", "screen")
    assert codes == bytes((0x48, 9, 0x20, 0x1B, 0, 0x1D, 0x20)) + b"0-9."
    assert media.encode_text("Aa", "ascii") == b"Aa"
    with pytest.raises(ValueError, match=r"screen: '\{é'"):
        media.encode_text("aéb{", "screen")
