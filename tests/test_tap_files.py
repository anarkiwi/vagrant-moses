"""KERNAL programs and unreadable sections on standard and mixed TAP images."""

import gzip

import numpy as np
import pytest

from vagrant_moses import media, tape
from vagrant_moses.kernal import place_files

from tapegen import turbo_tape

PRG = b"\x01\x08" + bytes(range(255, -1, -1))
NAME = b"TAPE DEMO"


def _image(pulses, version=1):
    if version == 2:
        pulses = np.repeat(pulses // 2, 2)
    return tape.write_tap(pulses, version)


def _copies(payload):
    return np.concatenate(
        (
            tape.kernal_block(payload, False),
            np.full(tape.GAP, tape.SHORT),
            tape.kernal_block(payload, True),
        )
    )


HEADER = _copies(tape.kernal_header(2049, 2305, NAME))
BODY = _copies(PRG[2:])


@pytest.mark.parametrize("version", [0, 1, 2])
def test_programs_in_nested_tape(version):
    pulses = np.concatenate(
        (
            tape.kernal_tape(PRG, NAME),
            tape.kernal_tape(b"\x00\xc0second", b"OTHER", tape.ABSOLUTE),
        )
    )
    raw = _image(pulses, version)
    assert list(media.iter_prgs("demo.gz", gzip.compress(raw))) == [
        ("demo/TAPE DEMO", PRG),
        ("demo/OTHER", b"\x00\xc0second"),
    ]


def test_recover_from_either_copy_and_repair_disjoint_parity_failures():
    head = HEADER.copy()
    head[9 * 20 + 2 : 9 * 20 + 4] = tape.SHORT
    data = BODY.copy()
    data[-4:-2] = tape.LONG
    assert media.read_tap(_image(np.concatenate((head, data)))) == [
        media.MediaFile("TAPE DEMO", PRG)
    ]
    data = BODY.copy()
    data[9 * 20 + 18 : 9 * 20 + 20] = tape.SHORT
    data[-24:-22] = tape.MEDIUM
    assert media.read_tap(_image(np.concatenate((head, data)))) == [
        media.MediaFile("TAPE DEMO", PRG)
    ]


def test_missing_copy_and_ntsc_header():
    pulses = np.concatenate(
        (
            tape.kernal_block(tape.kernal_header(2049, 2305, NAME), True),
            tape.kernal_block(PRG[2:], False),
        )
    )
    assert list(media.iter_prgs("t", tape.write_tap(pulses, video=1))) == [
        ("t/TAPE DEMO", PRG)
    ]


def test_reject_corrupt_checksum_and_conflicting_checked_copies():
    bad = BODY.copy()
    first_end = len(tape.kernal_block(PRG[2:], False))
    bad[first_end - 22 : first_end - 2] = tape.kernal_byte(1)
    bad[-22:-2] = tape.kernal_byte(1)
    other = tape.kernal_block(bytes(256), True)
    clash = np.concatenate((BODY[: -len(other)], other))
    for body in (bad, clash, BODY[:120]):
        raw = _image(np.concatenate((HEADER, body)))
        (entry,) = media.read_tap(raw)
        assert entry.name == "TAPE DEMO" and entry.error and entry.data == PRG[:2]
        assert not list(media.iter_prgs("x.tap", raw))


def test_turbo_after_header_and_resumption():
    turbo = turbo_tape(0xC000, b"custom")
    raw = _image(np.concatenate((HEADER, turbo, tape.kernal_tape(PRG, b"LATER"))))
    errors = []
    assert list(
        media.iter_prgs("x.tap", raw, lambda name, exc: errors.append((name, exc)))
    ) == [("x.tap/LATER", PRG)]
    assert len(errors) == 1
    path, exc = errors[0]
    assert path == "x.tap/TAPE DEMO" and "turbo" in str(exc)
    (unknown,) = media.read_tap(_image(turbo))
    assert "unreadable" in unknown.error and not unknown.data
    (missing,) = media.read_tap(_image(HEADER))
    assert missing.name == "TAPE DEMO" and "missing" in missing.error


def test_bad_container():
    with pytest.raises(media.MediaError, match="not a TAP"):
        list(media.iter_prgs("broken.tap", b"bad"))


@pytest.mark.parametrize(
    "offset",
    [
        0,
        len(HEADER) - len(tape.kernal_block(bytes(192), True)),
        len(HEADER),
        len(HEADER) + len(BODY) - len(tape.kernal_block(PRG[2:], True)),
    ],
)
def test_damaged_countdown(offset):
    pulses = np.concatenate((HEADER, BODY))
    pulses[offset] = tape.SHORT
    assert media.read_tap(_image(pulses)) == [media.MediaFile("TAPE DEMO", PRG)]


def test_a_tape_s_programs_are_placed_in_turn_with_their_headers():
    second = (0x0803).to_bytes(2, "little") + b"later"
    files = media.read_tap(_image(tape.kernal_tape(PRG, NAME)))
    files += [
        media.MediaFile("", b"", error="noise"),
        media.MediaFile("B", second),
        media.MediaFile("C", b"\x00\xc0turbo"),
    ]
    ram = bytearray(0x10000)

    def store(addr, data):
        ram[addr : addr + len(data)] = data

    assert place_files(store, files) == 3
    want = bytearray(0x10000)
    want[0x033C : 0x033C + 192] = files[0].header
    want[0x0801 : 0x0801 + len(PRG) - 2] = PRG[2:]
    want[0x0803:0x0808] = b"later"
    want[0xC000:0xC005] = b"turbo"
    assert files[0].header[1:3] == PRG[:2] and ram == want
    with pytest.raises(ValueError, match="'CUT': half"):
        place_files(store, [media.MediaFile("CUT", second, error="half")])
