"""VIC scanout fixtures, with optional VICE binmon comparisons."""

import os
import struct
import zlib

import numpy as np
import pytest

from asm import assemble
from vagrant_moses.machine import Machine
from vagrant_moses.raster import capture
from vagrant_moses.video import PALETTE, render, screenshot

ORG = 0xC000
SETUP = """
 SEI
 LDA #$35
 STA $01
 LDA #$03
 STA $DD02
 STA $DD00
 LDA #$18
 STA $D018
 LDA #$1B
 STA $D011
 LDA #$08
 STA $D016
 LDA #$06
 STA $D021
 LDA #$02
 STA $D020
 LDA #$01
 STA $D800
 LDA #$07
 STA $D801
 LDA #$05
 STA $D027
 LDA #$28
 STA $D000
 LDA #$3C
 STA $D001
"""
WAIT = """
hi: BIT $D011
 BPL hi
lo: BIT $D011
 BMI lo
"""
FINISH = """
last: BIT $D011
 BPL last
stop: JMP stop
"""
SPLIT = """
 LDX #$02
 LDA #$78
wait: CMP $D012
 BNE wait
 STX $DD00
 LDX #$3B
 LDA #$79
mode: CMP $D012
 BNE mode
 STX $D011
 LDX #$05
 LDA #$7A
colour: CMP $D012
 BNE colour
 STX $D021
"""


def fixture(extra="", split="", ntsc=False, roms=None):
    machine = Machine(backend="native", ntsc=ntsc, roms=roms)
    program, labels = assemble(SETUP + extra + WAIT + split + FINISH, ORG)
    memory = {
        ORG: bytes(program),
        0x400: bytes([1, 2]) * 500,
        0x7F8: bytes([128]),
        0x2000: bytes([0xAA]) * 8 + bytes([0x80] * 8 + [0x44] * 8) + bytes(40),
        0x4400: bytes([0x71]) * 1000,
        0x6000: bytes([0xAA]) * 8000,
    }
    for addr, data in memory.items():
        machine.ram[addr : addr + len(data)] = data
    machine.reset(ORG)
    return machine, labels, memory


def run(extra="", split="", ntsc=False):
    m, _, _ = fixture(extra, split, ntsc)
    return render(capture(m, 1))


def test_sources():
    f = run()
    assert f.pixels[0, :16].tolist() == [1] + [6] * 7 + [6, 7, 6, 6] * 2
    info = f.pixel(0, 0)["sources"]
    assert info["screen"]["address"] == 0x400
    assert info["charset"]["address"] == 0x2008
    assert info["colour"]["writer"]["pc"] == ORG + 40
    assert info["charset"]["writer"] is None
    assert f.pixel(1, 0)["sources"]["palette"]["address"] == 0xD021
    with pytest.raises(ValueError):
        f.pixel(320, 0)


@pytest.mark.parametrize("ntsc", [False, True])
def test_split(ntsc):
    f = run(split=SPLIT, ntsc=ntsc)
    regions = list(f.intervals())
    assert f.pixel(0, 0)["sources"]["screen"]["address"] == 0x400
    assert f.pixel(0, 80)["sources"]["screen"]["address"] == 0x4400 + 400
    assert f.pixel(0, 80)["sources"]["bitmap"]["address"] == 0x6000 + 3200
    assert f.pixels[80, :4].tolist() == [7, 1, 7, 1]
    assert {e["role"] for e in regions} == {"screen", "charset", "bitmap"}
    assert any(e["addr"] == 0xDD00 and e["line"] == 120 for e in f.raster.changes())


@pytest.mark.skipif(
    not os.getenv("VICE_SCANOUT"), reason="set VICE_SCANOUT to the x64sc Docker image"
)
@pytest.mark.parametrize(
    "extra,split",
    [
        ("", ""),
        (" LDA #$0B\n STA $D016\n LDA #$1D\n STA $D011\n", ""),
        (" LDA #$01\n STA $D015\n", ""),
        ("", SPLIT),
    ],
)
def test_vice(extra, split):
    from vice_driver.vice import Vice
    from vice_driver.display import parse_display_response

    m, labels, memory = fixture(extra, split)
    memory[0xD800] = bytes([0]) * 1000
    with Vice(
        image=os.environ["VICE_SCANOUT"], extra=("-VICIIborders", "3"), warp=False
    ) as v:
        assert v.run_until(0, 0xE5CD, 5)
        for addr, data in memory.items():
            v.mon.mem_set(addr, data, side_effects=True)
        v.set_registers(0, pc=ORG)
        assert v.run_until(0, labels["stop"], 5)
        snap = parse_display_response(v.mon.display_get())
    x, y = snap.x_offset, snap.y_offset
    inner = np.frombuffer(snap.bitmap, np.uint8).reshape(snap.debug_height, -1)[
        y : y + 200, x : x + 320
    ]
    actual = render(capture(m, 1)).pixels
    np.testing.assert_array_equal(actual, inner)


def test_bus_cycles_and_progress():
    m, _, _ = fixture(" INC $D020\n")
    start = m.cycle
    ticks = []
    r = capture(m, 2, progress=lambda n, total: ticks.append((n, total)))
    assert ticks == [(1, 2), (2, 2)]
    writes = list(r.changes())
    assert writes[0]["cycle"] == start + 12
    assert [w["value"] & 15 for w in writes[-2:]] == [2, 3]
    assert writes[-1]["cycle"] == writes[-2]["cycle"] + 1
    assert writes[-1]["pc"] == writes[-2]["pc"]
    with pytest.raises(ValueError):
        capture(m, chargen=b"bad")


def test_sprite_pointer_expansion_priority():
    f = run(" LDA #$01\n STA $D015\n STA $D01D\n STA $D017\n")
    src = f.pixel(17, 11)["sources"]
    assert src["pointer"]["address"] == 0x7F8
    assert src["sprite"]["address"] == 0x2000
    assert src["palette"]["address"] == 0xD027
    assert f.pixels[10, 16:20].tolist() == [5, 5, 6, 6]
    f = run(" LDA #$01\n STA $D015\n STA $D01B\n")
    assert "sprite" not in f.pixel(16, 10)["sources"]
    assert "sprite" in f.pixel(18, 10)["sources"]


def test_rom_and_mirrors():
    m, _, _ = fixture(" LDA #$14\n STA $D058\n")
    m.ram[0x1008] = 0
    rom = bytearray(4096)
    rom[8] = 255
    f = render(capture(m, chargen=rom))
    assert f.pixels[0, :8].tolist() == [1] * 8
    src = f.pixel(0, 0)["sources"]
    assert src["charset"]["device"] == "chargen"
    assert src["layout"]["writer"]["addr"] == 0xD058


def test_badline_latch_and_post_fetch_writes():
    f = run(split=SPLIT)
    src = f.pixel(0, 70)["sources"]
    assert src["screen"]["address"] == 0x400 + 8 * 40
    assert src["bitmap"]["address"] == 0x6000 + 8 * 320 + 6
    assert src["bank"]["writer"]["cycle"] > src["screen"]["cycle"]
    assert src["screen_bank"]["value"] == 3


def test_multicolour_and_disabled():
    f = run(" LDA #$18\n STA $D016\n LDA #$0B\n STA $D800\n LDA #$04\n STA $D023\n")
    assert f.pixels[0, :4].tolist() == [4, 4, 6, 6]
    assert f.pixel(0, 0)["sources"]["palette"]["address"] == 0xD023
    blank = run(" LDA #$00\n STA $D011\n")
    assert not list(blank.intervals())
    assert np.all(blank.pixels == 2)


def test_extended_character_extent_and_colour():
    m, _, _ = fixture(" LDA #$5B\n STA $D011\n LDA #$03\n STA $D024\n")
    m.ram[0x400] = 0xC1
    f = render(capture(m))
    assert f.pixels[0, :3].tolist() == [1, 3, 3]
    assert f.pixel(0, 0)["sources"]["charset"]["address"] == 0x2008
    assert [r["size"] for r in f.intervals() if r["role"] == "charset"] == [512]


def test_bitmap_rom_interval():
    f = run(" LDA #$3B\n STA $D011\n LDA #$10\n STA $D018\n")
    spans = [r for r in f.intervals() if r["role"] == "bitmap"]
    assert {(r["device"], r["base"], r["size"]) for r in spans} == {
        ("ram", 0, 4096),
        ("chargen", 4096, 3904),
    }
    assert f.pixel(255, 96)["sources"]["bitmap"]["device"] == "ram"
    assert f.pixel(256, 96)["sources"]["bitmap"]["device"] == "chargen"


def test_the_machine_s_own_character_rom_is_drawn():
    """Glyph 1 at the ROM's window is the chargen's; a ``chargen`` argument replaces it."""
    glyphs = bytes(8) + b"\xf0" * 8 + bytes(4080)
    rows = {}
    for name, own, passed in (
        ("rom", glyphs, None),
        ("argument", bytes(4096), glyphs),
        ("none", None, None),
    ):
        images = None if own is None else {0xD000: own}
        m, _, _ = fixture(" LDA #$14\n STA $D018\n", roms=images)
        pixels = render(capture(m, 1, passed)).pixels
        rows[name] = pixels[0, :8] != pixels[0, 7]
    assert rows["rom"].tolist() == [True] * 4 + [False] * 4
    assert rows["argument"].tolist() == rows["rom"].tolist()
    assert not rows["none"].any()


def test_a_screenshot_leaves_the_machine_and_its_capture_alone(tmp_path):
    m, _, _ = fixture()
    m.access_arm(100_000)
    m.run(m.cycle + 30_000)
    kept, state = m.access_array(take=False)[0], m.digest()
    path = tmp_path / "frame.png"
    frame = screenshot(m, path)
    assert m.digest() == state and m.access_limit == 100_000
    assert np.array_equal(m.access_array(take=False)[0], kept) and kept.size
    assert np.array_equal(frame.pixels, render(capture(m)).pixels)
    assert _png(path).tolist() == PALETTE[frame.pixels].tolist()
    grey = np.repeat(np.arange(16, dtype=np.uint8)[:, None], 3, axis=1)
    frame.write_png(path, grey)
    assert np.array_equal(_png(path)[..., 1], frame.pixels)


def _png(path):
    """The pixels of an unfiltered 8-bit RGB PNG with one IDAT chunk."""
    data = path.read_bytes()
    width, height, depth, kind = struct.unpack(">IIBB", data[16:26])
    assert (width, height, depth, kind) == (320, 200, 8, 2)
    at = data.index(b"IDAT")
    size = int.from_bytes(data[at - 4 : at], "big")
    rows = np.frombuffer(zlib.decompress(data[at + 4 : at + 4 + size]), np.uint8)
    return rows.reshape(200, 961)[:, 1:].reshape(200, 320, 3)
