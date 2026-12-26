"""Checksum-verified PRGs from PAL full-wave tape pulses.

Wire formats and cycle thresholds from Final TAP's C64 Tape Formats documents:
https://github.com/Geert-Jan77/finaltap-console/tree/master/docs/C64%20Tape%20Formats
"""

from dataclasses import dataclass, field
from heapq import merge
from operator import attrgetter
from struct import Struct
from typing import Tuple

import numpy as np

from .media import decode_text

_TURBO = "Turbo Tape 250"
_TURBO_THRESHOLD = 0x107
_BLEEP = "Bleepload"
_SPECIAL = "Bleepload Special"
_BLEEP_THRESHOLD = 0x232
_COUNTDOWN = bytes(range(9, 0, -1))


@dataclass(frozen=True)
class Program:
    """A PRG including its load address and its half-open pulse range.

    Pulses of at least ``threshold`` cycles were read as long ones. ``parts`` are the
    pulse ranges a loader reads, where they are not the whole range.
    """

    family: str
    start: int
    end: int
    name: str
    data: bytes
    threshold: int = field(compare=False)
    parts: Tuple[Tuple[int, int], ...] = ()


def _phases(pulses, threshold, bitorder="big"):
    bits = pulses >= threshold
    for phase in range(8):
        size = (bits.size - phase) // 8
        if size > 0:
            yield phase, np.packbits(bits[phase : phase + size * 8], bitorder=bitorder)


def _checksum(data):
    return int(np.bitwise_xor.reduce(np.frombuffer(data, dtype=np.uint8)))


def _turbo_blocks(pulses):
    blocks = []
    for phase, packed in _phases(pulses, _TURBO_THRESHOLD):
        raw = packed.tobytes()
        sync = 0
        while (sync := raw.find(b"\x02" + _COUNTDOWN, sync)) >= 0:
            body = sync + 1 + len(_COUNTDOWN)
            while sync and raw[sync - 1] == 2:
                sync -= 1
            blocks.append((phase + 8 * sync, body, raw))
            sync = body
    return sorted(blocks)


def _turbo(pulses):
    header = None
    for start, at, raw in _turbo_blocks(pulses):
        if at >= len(raw):
            continue
        if raw[at] in (1, 2) and at + 22 <= len(raw):
            fields = start, start % 8 + 8 * (at + 22)
            header = fields, raw[at + 1 : at + 22]
        elif raw[at] == 0 and header:
            fields, meta = header
            header = None
            size = (
                int.from_bytes(meta[2:4], "little") - int.from_bytes(meta[:2], "little")
            ) & 0xFFFF
            end = at + 1 + size
            if size and end < len(raw):
                body = raw[at + 1 : end]
                if _checksum(body) == raw[end]:
                    name = decode_text(meta[5:].rstrip(b" \xa0\0"))
                    stop = start % 8 + 8 * (end + 1)
                    yield Program(
                        _TURBO,
                        fields[0],
                        stop,
                        name,
                        meta[:2] + body,
                        _TURBO_THRESHOLD,
                        (fields, (start, stop)),
                    )


def _bleep_syncs(pulses):
    candidates = []
    for phase, packed in _phases(pulses, _BLEEP_THRESHOLD):
        matches = (packed[:-2] == packed[2:]) & (packed[1:-1] == ~packed[2:])
        for index in np.flatnonzero(matches).tolist():
            at = index + 3
            pilot = int(packed[index])
            while index and packed[index - 1] == pilot:
                index -= 1
            candidates.append((phase + 8 * index, phase + 8 * at, pilot))
    return sorted(candidates)


def _bleep(pulses):
    expected = None
    boundary = 0
    for start, at, pilot in _bleep_syncs(pulses):
        if at - 24 < boundary:
            continue
        start = max(start, boundary)
        bits = pulses[at : at + (4 + 256 + 1 + 255 + 4) * 8]
        raw = np.packbits(bits[: bits.size // 8 * 8] >= _BLEEP_THRESHOLD).tobytes()
        if len(raw) < 5:
            continue
        if expected and pilot == expected[0]:
            _, number, family = expected
        elif pilot == 0x0F and raw[1] == 0 and raw[0]:
            number, family = 0, _BLEEP
        elif raw[0] == 0 and at - start >= (10 + 2) * 8:
            number, family = 0, _SPECIAL
        else:
            continue
        if family == _BLEEP:
            size = 64 if number == 0 else 256
            if raw[1] != number or len(raw) <= 4 + size:
                continue
            addr = raw[2:4]
            body = raw[4 : 4 + size]
            check = 5 + size + raw[4 + size]
            length = check + 4
            following = (raw[0], (number + 1) & 255, family)
        else:
            if raw[0] != number:
                continue
            addr = raw[1:3]
            body = raw[7:263]
            check, length = 263, 264
            following = (
                None
                if raw[4] == (raw[2] + 1) & 255
                else (pilot, (number + 1) & 255, family)
            )
        if len(raw) >= length and _checksum(body) == raw[check]:
            expected = following
            boundary = at + 8 * length
            yield Program(
                family,
                start,
                boundary,
                f"{family} {number:03d}",
                addr + body,
                _BLEEP_THRESHOLD,
            )


# Each group shares the same pulse discriminator and wire bit order.
_FIREBIRD = (("Firebird", b"\x02" * 254 + b"RB", Struct("<HH")),)
_HITEC = (("Hi-Tec or Virgin", b"\xaa" * 256 + b"\xa0", Struct("<xBHH2x")),)
_RECORDS = (
    (0x320, "little", _FIREBIRD),
    (0x29A, "little", _FIREBIRD),
    (0x17E, "big", _HITEC),
    (0x15E, "big", _HITEC),
    (
        0x14D,
        "little",
        (("Microload", b"\xa0" * 255 + bytes(range(10, 0, -1)), Struct("<HH")),),
    ),
    (
        0x168,
        "big",
        (
            ("Ace of Aces", b"\x80" * 256 + b"\xff", Struct("<HH16s")),
            ("US Gold", b"\x20" * 64 + b"\xff", Struct("<16sHH")),
            ("Freeload", b"\x40" * 64 + b"\x5a", Struct("<HH")),
        ),
    ),
    (0x118, "big", (("Flashload", b"\xff" * 255 + b"\xfe\x33", Struct("<HH")),)),
    (
        0x180,
        "little",
        (("Atlantis", b"\x02" * 256 + b"\x52\x42\x03\x6f", Struct(">HH")),),
    ),
)


def _single(raw, phase, threshold, family, marker, header):
    pos = 0
    while (start := raw.find(marker, pos)) >= 0:
        available = start - pos
        pos = start + len(marker)
        body = pos + header.size
        if body >= len(raw):
            break
        fields = header.unpack_from(raw, pos)
        name = b""
        if family == "Hi-Tec or Virgin":
            screen, load, end = fields
            if screen not in (0, 16):
                continue
        elif family == "US Gold":
            name, load, end = fields
        elif family == "Ace of Aces":
            load, end, name = fields
        elif family == "Atlantis":
            end, load = fields
        else:
            load, end = fields
            if family == "Microload":
                end = load + 65536 - end
                if end > 65536:
                    continue
            if (
                family == "Freeload"
                and available >= 64
                and raw[start - 64 : start] == b"@" * 64
            ):
                start -= 64
        check = body + end - load + (family == "Flashload")
        stop = check + 1 + (family == "Atlantis")
        if end <= load or stop > len(raw):
            continue
        if family == "Atlantis" and raw[check + 1]:
            continue
        data = raw[body:check]
        if _checksum(data) == raw[check]:
            yield Program(
                family,
                phase + start * 8,
                phase + stop * 8,
                decode_text(name.rstrip(b" \xa0\0")),
                load.to_bytes(2, "little") + data,
                threshold,
            )
            pos = stop


def _records(pulses):
    records = []
    for threshold, order, formats in _RECORDS:
        for phase, packed in _phases(pulses, threshold, order):
            raw = packed.tobytes()
            for fmt in formats:
                records.extend(_single(raw, phase, threshold, *fmt))
    # Compatible thresholds can describe the same physical record.
    unique = {}
    for record in records:
        key = record.family, record.start
        if key in unique and unique[key] != record:
            unique[key] = None
        else:
            unique[key] = record
    return sorted(filter(None, unique.values()), key=attrgetter("start"))


def programs(pulses):
    """Yield verified full programs and individual Bleepload blocks in tape order."""
    waves = np.asarray(pulses).reshape(-1)
    yield from merge(
        _turbo(waves), _bleep(waves), _records(waves), key=attrgetter("start")
    )
