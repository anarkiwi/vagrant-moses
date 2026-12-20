"""Checksum-verified PRGs from PAL full-wave tape pulses.

Wire formats and cycle thresholds from Final TAP's C64 Tape Formats documents:
https://github.com/Geert-Jan77/finaltap-console/tree/master/docs/C64%20Tape%20Formats
"""

from dataclasses import dataclass
from heapq import merge
from operator import attrgetter

import numpy as np

from .media import decode_text

_TURBO = "Turbo Tape 250"
_BLEEP = "Bleepload"
_SPECIAL = "Bleepload Special"
_COUNTDOWN = bytes(range(9, 0, -1))


@dataclass(frozen=True)
class Program:
    """A PRG including its load address and its half-open pulse range."""

    family: str
    start: int
    end: int
    name: str
    data: bytes


def _phases(pulses, threshold):
    bits = pulses >= threshold
    for phase in range(8):
        size = (bits.size - phase) // 8
        if size > 0:
            yield phase, np.packbits(bits[phase : phase + size * 8])


def _checksum(data):
    return int(np.bitwise_xor.reduce(np.frombuffer(data, dtype=np.uint8)))


def _turbo_blocks(pulses):
    blocks = []
    for phase, packed in _phases(pulses, 0x107):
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
            header = start, raw[at + 1 : at + 22]
        elif raw[at] == 0 and header:
            first, meta = header
            header = None
            size = (
                int.from_bytes(meta[2:4], "little") - int.from_bytes(meta[:2], "little")
            ) & 0xFFFF
            end = at + 1 + size
            if size and end < len(raw):
                body = raw[at + 1 : end]
                if _checksum(body) == raw[end]:
                    name = decode_text(meta[5:].rstrip(b" \xa0\0"))
                    yield Program(
                        _TURBO, first, start % 8 + 8 * (end + 1), name, meta[:2] + body
                    )


def _bleep_syncs(pulses):
    candidates = []
    for phase, packed in _phases(pulses, 0x232):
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
        raw = np.packbits(bits[: bits.size // 8 * 8] >= 0x232).tobytes()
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
                family, start, boundary, f"{family} {number:03d}", addr + body
            )


def programs(pulses):
    """Yield verified Turbo Tape files and individual Bleepload blocks in tape order."""
    waves = np.asarray(pulses).reshape(-1)
    yield from merge(_turbo(waves), _bleep(waves), key=attrgetter("start"))
