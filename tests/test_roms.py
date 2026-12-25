"""ROM fetch/cache/mapping (network monkeypatched) and sidplayfp's ROM-less set."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from fixturecache import fetch

from vagrant_moses import memmap as mm
from vagrant_moses import roms
from vagrant_moses import kernal
from vagrant_moses.kernal import JUMP_TABLE
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program
from vagrant_moses.roms import (
    BASIC_KEYWORDS,
    BASIC_ROUTINES,
    KERNAL_CALLS,
    KERNAL_ROUTINES,
    KERNAL_VECTORS,
    ROMS,
    RomFetchError,
    apply_roms,
    decode_poweron,
    default_rom_cache,
    fetch_rom,
    kernal_stub,
    load_roms,
    resolve_rom,
    rom_image,
    rom_less,
    roms_available,
)

FAKE = {
    name: bytes((i + 1,)) * spec.size for i, (name, spec) in enumerate(ROMS.items())
}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch, tmp_path):
    monkeypatch.setenv("FIXTURECACHE_DIR", str(tmp_path / "objects"))
    monkeypatch.setenv("FIXTURECACHE_SOURCES", "")
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "0")
    for var in ("C64_ROMS", "C64_ROM_MIRROR", "VAGRANT_MOSES_ROMCACHE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(roms, "VICE_DIRS", ())


@pytest.fixture
def served(monkeypatch):
    """Serve the fake ROM bytes under their real checksums; record the URLs."""
    for name, data in FAKE.items():
        digest = hashlib.sha256(data).hexdigest()
        monkeypatch.setitem(ROMS, name, ROMS[name]._replace(sha256=digest))
    calls = []

    def fake(url, output, **_kw):
        calls.append(url)
        output.write(next(FAKE[n] for n, s in ROMS.items() if url.endswith(s.filename)))

    monkeypatch.setattr(fetch, "download", fake)
    return calls


def test_kernal_stub_is_sidplayfps_rom_less_kernal():
    rom = kernal_stub()

    def word(addr):
        return rom[addr - 0xE000] | rom[addr - 0xDFFF] << 8

    assert (word(0xFFFA), word(0xFFFC), word(0xFFFE)) == (0xFE43, 0xFCE2, 0xFF48)
    assert rom[0xEA31 - 0xE000 : 0xEA34 - 0xE000] == b"\x4c\x7e\xea"
    assert rom[0xEA7E - 0xE000 : 0xEA81 - 0xE000] == b"\x0c\x0d\xdc"
    assert rom[0xFF48 - 0xE000 : 0xFF50 - 0xE000] == bytes.fromhex("488a4898486c1403")
    assert rom[0xFFD2 - 0xE000] == rom[0xF1CA - 0xE000] == 0x60
    assert rom[0xE100 - 0xE000] == 0xEA
    assert rom_less()[0xE000] == rom and not any(rom_less()[0xA000])


def test_kernal_vectors_are_restors_table():
    ((addr, data),) = roms.KERNAL_VECTORS
    assert addr == 0x0314 and len(data) == 0x20
    assert data[:6] == bytes.fromhex("31ea66fe47fe")


def test_rom_map_is_the_c64_layout():
    assert [(r.base, r.size) for r in ROMS.values()] == [
        (0xE000, 0x2000),
        (0xA000, 0x2000),
        (0xD000, 0x1000),
    ]
    assert roms.DEFAULT_ROMS == ("kernal", "basic")


def test_default_rom_cache_env_and_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_rom_cache() == tmp_path / "vagrant-moses" / "roms"
    monkeypatch.setenv("VAGRANT_MOSES_ROMCACHE", str(tmp_path / "r"))
    assert default_rom_cache() == tmp_path / "r"


def test_unknown_rom_raises():
    with pytest.raises(RomFetchError, match="unknown ROM"):
        fetch_rom("charen")


def test_fetch_rom_downloads_then_caches(served, tmp_path):
    dest = fetch_rom("kernal", cache_dir=tmp_path)
    assert dest.read_bytes() == FAKE["kernal"]
    assert fetch_rom("kernal", cache_dir=tmp_path) == dest
    assert len(served) == 1
    fetch_rom("kernal", cache_dir=tmp_path, force=True)
    assert len(served) == 2


def test_fetch_rom_repairs_a_corrupt_named_copy(served, tmp_path):
    fetch_rom("basic", cache_dir=tmp_path).write_bytes(bytes(ROMS["basic"].size))
    assert fetch_rom("basic", cache_dir=tmp_path).read_bytes() == FAKE["basic"]
    assert len(served) == 1


def test_fetch_rom_checksum_mismatch_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(
        fetch, "download", lambda url, out, **kw: out.write(b"\xea" * 0x2000)
    )
    with pytest.raises(RomFetchError, match="checksum mismatch"):
        fetch_rom("kernal", cache_dir=tmp_path)
    assert not (tmp_path / ROMS["kernal"].filename).exists()


def test_fetch_rom_honours_the_mirror_env(served, monkeypatch, tmp_path):
    monkeypatch.setenv("C64_ROM_MIRROR", "https://mirror.example/roms/")
    fetch_rom("kernal", cache_dir=tmp_path)
    assert served == ["https://mirror.example/roms/kernal-901227-03.bin"]


def test_resolve_rom_prefers_a_verified_local_dir(served, monkeypatch, tmp_path):
    local = tmp_path / "vice"
    local.mkdir()
    (local / ROMS["kernal"].filename).write_bytes(FAKE["kernal"])
    (local / "basic").write_bytes(FAKE["basic"])
    (local / "chargen").write_bytes(bytes(0x1000))
    monkeypatch.setenv("C64_ROMS", str(local))
    assert resolve_rom("kernal", cache_dir=tmp_path).parent == local
    assert resolve_rom("basic", cache_dir=tmp_path).name == "basic"
    assert resolve_rom("chargen", cache_dir=tmp_path).parent == tmp_path
    assert len(served) == 1


def test_resolve_rom_none_when_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "1")
    assert resolve_rom("kernal", cache_dir=tmp_path) is None
    assert roms_available(cache_dir=tmp_path) is False
    assert roms.poweron_writes(cache_dir=tmp_path) is None
    with pytest.raises(RomFetchError, match="unavailable"):
        rom_image(cache_dir=tmp_path)


@pytest.mark.usefixtures("served")
def test_rom_image_maps_kernal_and_basic(tmp_path):
    mem = rom_image(cache_dir=tmp_path)
    assert bytes(mem[0xE000:]) == FAKE["kernal"]
    assert bytes(mem[0xA000:0xC000]) == FAKE["basic"]
    assert (mem[0], mem[1]) == (0x2F, 0x37) and not any(mem[0xD000:0xE000])
    assert roms_available(cache_dir=tmp_path) is True


@pytest.mark.usefixtures("served")
def test_apply_roms_overlays_an_existing_image(tmp_path):
    mem = bytearray(b"\xaa" * 0x10000)
    assert apply_roms(mem, ("chargen",), cache_dir=tmp_path, bank=None) is mem
    assert bytes(mem[0xD000:0xE000]) == FAKE["chargen"]
    assert mem[1] == mem[0x9FFF] == 0xAA


def test_apply_roms_rejects_a_wrong_sized_image():
    with pytest.raises(RomFetchError, match="expected"):
        apply_roms(bytearray(16))


def test_poweron_decodes_libsidplayfps_rle(monkeypatch, tmp_path):
    text = (
        "/* addr, off, rle, values */\n"
        "/*$0003*/ 0x83, 0x01, 0xaa, 0xbb,\n"
        "/*$0008*/ 0x03,       0x4c,\n"
        "/*$000c*/ 0x83, 0x82, 0x00,\n"
    )
    assert decode_poweron(text) == [(3, b"\xaa\xbb"), (8, b"\x4c"), (12, bytes(3))]
    path = tmp_path / "poweron.bin"
    path.write_text(text)
    monkeypatch.setattr(roms, "resolve_rom", lambda *a, **k: path)
    assert roms.poweron_writes() == decode_poweron(text)


def test_poweron_is_pinned_to_the_oracles_libsidplayfp():
    spec = roms.ASSETS["poweron"]
    assert spec.url.endswith(f"/{spec.filename}") and "9c464110" in spec.url


def test_fresh_rom_directory_uses_shared_offline_cache(served, monkeypatch, tmp_path):
    fetch_rom("kernal", cache_dir=tmp_path / "first")
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "1")
    path = fetch_rom("kernal", cache_dir=tmp_path / "second")
    assert path.read_bytes() == FAKE["kernal"]
    assert len(served) == 1
    with pytest.raises(RomFetchError, match="unavailable"):
        fetch_rom("kernal", cache_dir=path.parent, force=True)


@pytest.mark.roms
def test_real_roms_fetch_verify_and_map(tmp_path):
    """Fetch the real ROMs and check they are the C64 ones (network)."""
    mem = rom_image(tuple(ROMS), cache_dir=tmp_path, bank=None)
    assert mem[0xFFFC] | mem[0xFFFD] << 8 == 0xFCE2
    assert mem[0xFFFE] | mem[0xFFFF] << 8 == 0xFF48
    assert mem[0xA000] | mem[0xA001] << 8 == 0xE394
    assert bytes(mem[0xD000:0xD008]) == bytes.fromhex("3c666e6e60623c00")
    ram = bytearray(0x400)
    for addr, data in roms.poweron_writes(cache_dir=tmp_path):
        ram[addr : addr + len(data)] = data
    assert ram[0x314:0x334] == roms.KERNAL_VECTORS[0][1]


@pytest.mark.roms
def test_a_cold_start_idles_at_ready(tmp_path):
    """The real KERNAL boots to :data:`kernal.READY` (network)."""
    real = load_roms(("basic", "chargen", "kernal"), cache_dir=tmp_path)
    m = Machine(roms=real)
    k = real[0xE000]
    m.reset(k[0xFFFC - 0xE000] | k[0xFFFD - 0xE000] << 8)
    out = m.run_program(Program(5_000_000).run_to([kernal.READY]))
    assert out.status == "halt" and m.mpu.pc == kernal.READY
    assert k[kernal.READY - 0xE000 : kernal.READY - 0xE000 + 2] == b"\xa5\xc6"


def test_resolve_rom_finds_an_installed_vice_offline(served, monkeypatch, tmp_path):
    vice = tmp_path / "share" / "vice" / "C64"
    vice.mkdir(parents=True)
    (vice / ROMS["basic"].filename).write_bytes(FAKE["basic"])
    (vice / ROMS["kernal"].filename).write_bytes(bytes(ROMS["kernal"].size))
    monkeypatch.setattr(roms, "VICE_DIRS", (str(vice),))
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "1")
    assert (
        resolve_rom("basic", cache_dir=tmp_path / "cache")
        == vice / "basic-901226-01.bin"
    )
    assert resolve_rom("kernal", cache_dir=tmp_path / "cache") is None
    assert not served


def test_local_rom_dirs_order(monkeypatch, tmp_path):
    monkeypatch.setattr(roms, "VICE_DIRS", ("~/vice",))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("C64_ROMS", "/a" + os.pathsep + "/b")
    assert roms.local_rom_dirs() == [
        Path("/a"),
        Path("/b"),
        tmp_path / "vice",
        tmp_path / "DRIVES",
    ]


def _word(mem, a):
    return mem[a] | mem[a + 1] << 8


@pytest.fixture(name="mem")
def fixture_mem(real):
    out = bytearray(0x10000)
    for base, data in real.items():
        out[base : base + len(data)] = data
    return out


def test_kernal_routines_are_the_jump_table_and_vector_targets(mem):
    for i, (name, entry) in enumerate(JUMP_TABLE.items()):
        assert entry == 0xFF81 + 3 * i
        if mem[entry] == 0x4C:
            body = _word(mem, entry + 1)
        else:
            assert mem[entry] == 0x6C
            vec = _word(mem, entry + 1)
            assert vec in mm.RAM_VECTORS.values()
            body = _word(KERNAL_VECTORS[0][1], vec - mm.RAM_IRQ_VECTOR_LO)
        assert body in KERNAL_ROUTINES, name
        assert (entry, body) == KERNAL_CALLS[2 * i : 2 * i + 2]
    for vec in range(0, len(KERNAL_VECTORS[0][1]), 2):
        assert _word(KERNAL_VECTORS[0][1], vec) in KERNAL_ROUTINES
    for name, at in mm.CPU_VECTORS.items():
        assert KERNAL_ROUTINES[_word(mem, at)] in ("NMI", "START", "PULS"), name
    assert len(JUMP_TABLE) == 39 and len(set(JUMP_TABLE.values())) == 39


def test_the_other_kernal_routines_are_called_in_the_rom(mem):
    """Each is the operand of a ``JSR`` or ``JMP`` in the KERNAL."""
    entries = set(KERNAL_CALLS) | {_word(mem, at) for at in mm.CPU_VECTORS.values()}
    entries |= {_word(KERNAL_VECTORS[0][1], vec) for vec in range(0, 32, 2)}
    others = KERNAL_ROUTINES.keys() - entries
    called = {
        _word(mem, a + 1) for a in range(0xE4D3, 0xFF81) if mem[a] in (0x20, 0x4C)
    }
    assert 0xE544 in others and others <= called
    assert len(set(KERNAL_ROUTINES.values())) == len(KERNAL_ROUTINES)


def test_basic_keywords_are_the_dispatch_tables(mem):
    stmts = [_word(mem, 0xA00C + 2 * k) + 1 for k in range(35)]
    funcs = [_word(mem, 0xA052 + 2 * k) for k in range(23)]
    assert set(BASIC_KEYWORDS.values()) == {
        a for a in stmts + funcs if a >= mm.BASIC_BASE
    }
    words, cur = [], b""
    for byte in mem[0xA09E:0xA19E]:
        cur += bytes((byte & 0x7F,))
        if byte & 0x80:
            words.append(cur.decode("ascii"))
            cur = b""
    by_addr = dict(zip(stmts, words[:35])) | dict(zip(funcs, words[52:75]))
    assert {by_addr[a]: a for a in BASIC_KEYWORDS.values()} == BASIC_KEYWORDS


def test_basic_routines_include_the_vectored_bodies(mem):
    for k, lo in enumerate(("IERROR", "IMAIN", "ICRNCH", "IQPLOP", "IGONE", "IEVAL")):
        assert mm.RAM_VECTORS[lo] == 0x0300 + 2 * k
        assert _word(mem, 0xE447 + 2 * k) in BASIC_ROUTINES
    assert BASIC_ROUTINES[_word(mem, 0xA000)] == "INIT"
    assert all(
        mm.BASIC_BASE <= a < 0xC000 or 0xE000 <= a < 0xE4D3 for a in BASIC_ROUTINES
    )
    assert all(0xE4D3 <= a for a in KERNAL_ROUTINES)


def test_drive_rom_fetches_verifies_and_refuses(monkeypatch, tmp_path):
    """Drive ROMs come from their pinned URL, verified; unknown and offline ones raise."""
    data = bytes(range(256)) * 64
    spec = roms.DRIVE_ROMS["dos1541"]
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(roms.DRIVE_ROMS, "dos1541", spec._replace(sha256=digest))
    urls = []
    monkeypatch.setattr(
        fetch, "download", lambda url, out, **_kw: urls.append(url) or out.write(data)
    )
    assert roms.drive_rom("1541", cache_dir=tmp_path) == data
    assert urls == [spec.url] and "/DRIVES/" in spec.url
    with pytest.raises(RomFetchError, match="no DOS ROM"):
        roms.drive_rom("1551")
    monkeypatch.setenv("FIXTURECACHE_OFFLINE", "1")
    with pytest.raises(RomFetchError, match="unavailable"):
        roms.drive_rom("1571", cache_dir=tmp_path)
