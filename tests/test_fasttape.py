"""Independent wire records for the MSB-first loader formats."""

import numpy as np
import pytest

from vagrant_moses.fasttape import programs


def _waves(data, short=0x2F, long=0x5A):
    return np.where(np.unpackbits(np.frombuffer(data, np.uint8)), long * 8, short * 8)


@pytest.mark.parametrize("padding", [0, 170])
def test_turbo(padding):
    sync = b"\x02" * 8 + bytes(range(9, 0, -1))
    header = sync + bytes.fromhex("02 00 c0 03 c0 00") + b"DEMO".ljust(16 + padding)
    block = sync + b"\0ABC\x40"
    pulses = np.r_[1000, _waves(header, 25, 40), 1000, 1000, _waves(block, 25, 40)]
    (record,) = programs(pulses)
    assert (record.start, record.end) == (1, len(pulses))
    assert (record.family, record.name, record.data) == (
        "Turbo Tape 250",
        "demo",
        b"\0\xc0ABC",
    )
    pulses[-1] = 320
    assert not list(programs(pulses))


def test_bleep():
    first = (
        bytes.fromhex("0f 0f f0 0f 29 00 00 02")
        + bytes(range(64))
        + bytes.fromhex("02 00 01 00 41 c0 00")
    )
    second = bytes.fromhex("29 29 d6 29 29 01 00 5a") + bytes(range(256)) + bytes(5)
    waves = np.r_[_waves(first), 20000, _waves(second)]
    a, b = programs(waves)
    assert a.family == b.family == "Bleepload"
    assert (a.start, a.end, b.start, b.end) == (
        0,
        len(first) * 8,
        len(first) * 8 + 1,
        len(waves),
    )
    assert a.data == b"\0\x02" + bytes(range(64))
    assert b.data == b"\0Z" + bytes(range(256))
    assert not list(programs(waves[: -len(second) * 8 - 2]))
    waves[8 * 8] = 720
    assert not list(programs(waves))


def test_special():
    sync = b"7" * 10 + b"\xc87"
    body = bytes(range(256))
    first = sync + bytes.fromhex("00 00 0d 00 0f 00 00") + body + b"\0"
    last = sync + bytes.fromhex("01 00 0e 00 0f 00 00") + body + b"\0"
    a, b = programs(_waves(first + last))
    assert a.family == b.family == "Bleepload Special"
    assert a.data == b"\0\r" + body and b.data == b"\0\x0e" + body
    assert not list(programs(_waves(first[:-1] + b"\1")))
    assert not list(programs(_waves(sync)))


def test_mixed_tape():
    from vagrant_moses import media, tape

    sync = b"\x02" * 8 + bytes(range(9, 0, -1))
    turbo = _waves(
        sync + bytes.fromhex("01 00 c0 03 c0 00") + bytes(16) + sync + b"\0ABC\x40",
        25,
        40,
    )
    first = tape.kernal_tape(b"\x01\x08OK", b"FIRST")
    last = tape.kernal_tape(b"\x01\x08END", b"LAST")
    raw = tape.write_tap(np.concatenate((first, turbo, [200, 720], turbo, last)))
    a, b, gap, c, d = media.read_tap(raw)
    assert a.header == tape.kernal_header(0x801, 0x803, b"FIRST")
    assert b.header == b""
    assert (a.name, d.name) == ("FIRST", "LAST")
    assert (b.family, b.start, b.end) == (
        "Turbo Tape 250",
        len(first),
        len(first) + len(turbo),
    )
    assert f"[{b.end}, {b.end+2})" in gap.error
    assert b.name and c.name and b.name != c.name
    assert list(media.iter_prgs("x.tap", raw)) == [
        (f"x.tap/{entry.name}", entry.data) for entry in (a, b, c, d)
    ]
