"""Cassette tapes: the TAP format and the KERNAL's tape encoding (``docs/devices.md``, Tape).

A pulse is the cycles from one falling edge of the read line to the next, as CIA 1's FLAG
sees them. :func:`read_tap` reads a TAP image as pulses, :func:`write_tap` makes one, and
:func:`kernal_tape` lays a PRG out as the KERNAL's ``SAVE`` writes it.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np

SIGNATURE = b"C64-TAPE-RAW"
HEADER_LEN = 20
#: Platforms of the TAP header's byte ``$0D``.
C64, VIC20, C16 = 0, 1, 2
#: Clock rates in Hz by platform, then video standard (PAL 0, NTSC 1).
CLOCKS = {
    C64: (985_248, 1_022_727),
    VIC20: (1_108_405, 1_022_727),
    C16: (886_724, 894_886),
}
#: The cycles a version 0 overflow byte (``0``) stands for: one more than a byte can hold.
V0_OVERFLOW = 256 * 8
_MAX_LONG = 1 << 24

#: The KERNAL's short, medium and long pulses in PAL cycles (TAP ``$30``, ``$42``, ``$56``).
SHORT, MEDIUM, LONG = 0x30 * 8, 0x42 * 8, 0x56 * 8
#: KERNAL file types of a header block.
RELOCATABLE, ABSOLUTE = 1, 3
HEADER_BYTES = 192
#: Short pulses before a header, before a data block, after a first copy and after a repeat.
LEADER, DATA_LEADER, GAP, TRAILER = 0x6A00, 0x1A00, 79, 78


class Tap(NamedTuple):
    """A TAP image as stored: ``durations`` in the platform's cycles, half waves in v2."""

    version: int
    platform: int
    video: int
    durations: np.ndarray

    @property
    def half(self) -> bool:
        """Whether each duration is a half wave (version 2)."""
        return self.version == 2


def parse_tap(data) -> Tap:
    """The header and durations of TAP image ``data``.

    A byte ``n`` is ``8n`` cycles; a zero byte is an overflow (:data:`V0_OVERFLOW`) in
    version 0, else a little-endian 24-bit cycle count follows it. The header's data
    length is trusted up to the image's end.
    """
    data = bytes(data)
    if len(data) < HEADER_LEN or not data.startswith(SIGNATURE):
        raise ValueError("not a TAP image")
    version, platform, video = data[12], data[13], data[14]
    if version > 2:
        raise ValueError(f"TAP version {version} is unknown")
    if platform not in CLOCKS or video > 1:
        raise ValueError(f"TAP platform {platform}, video {video} is unknown")
    length = int.from_bytes(data[16:20], "little")
    count = min(length, len(data) - HEADER_LEN)
    body = np.frombuffer(data, np.uint8, count, HEADER_LEN)
    durations = body.astype(np.int64) * 8
    zeros = np.flatnonzero(body == 0)
    if version == 0:
        durations[zeros] = V0_OVERFLOW
    elif zeros.size:
        keep = np.ones(body.size, bool)
        end = 0
        for z in zeros.tolist():
            if z < end:
                continue
            if z + 4 > body.size:
                raise ValueError(f"TAP data ends inside the long pulse at {z}")
            durations[z] = int.from_bytes(body[z + 1 : z + 4].tobytes(), "little")
            keep[z + 1 : z + 4] = False
            end = z + 4
        durations = durations[keep]
    return Tap(version, platform, video, durations)


def full_waves(tap: Tap) -> np.ndarray:
    """``tap``'s durations as full waves: v2's half waves summed in pairs (a lone last
    half wave alone), others as they are."""
    d = tap.durations
    if not tap.half:
        return d
    n = d.size - d.size % 2
    return np.concatenate([d[0:n:2] + d[1:n:2], d[n:]])


def read_tap(data, ntsc: Optional[bool] = None) -> np.ndarray:
    """TAP image ``data`` as full-wave pulses (``uint32``) in cycles of a PAL or NTSC C64
    (``None``: the header's), rescaled from the platform's clock where the two differ.
    """
    tap = parse_tap(data)
    src = CLOCKS[tap.platform][tap.video]
    if ntsc is None:
        ntsc = bool(tap.video)
    dst = CLOCKS[C64][int(ntsc)]
    pulses = full_waves(tap)
    if src != dst:
        pulses = np.rint(pulses * (dst / src)).astype(np.int64)
    return np.maximum(pulses, 1).astype(np.uint32)


def write_tap(
    durations: Sequence[int], version: int = 1, platform: int = C64, video: int = 0
) -> bytes:
    """A TAP image of ``durations`` (cycles; half waves for version 2).

    Versions 1 and 2 keep each exactly: a multiple of 8 up to ``8 * 255`` as one byte, else
    a zero byte and a 24-bit count. Version 0 rounds to 8 and overflows past ``8 * 255``.
    """
    d = np.asarray(durations, np.int64).reshape(-1)
    if version not in (0, 1, 2):
        raise ValueError(f"TAP version {version} is unknown")
    if d.size and (d.min() < 1 or d.max() >= _MAX_LONG):
        raise ValueError(f"durations must be in [1, {_MAX_LONG})")
    if version == 0:
        units = np.clip(np.rint(d / 8), 1, 255)
        body = np.where(d > 255 * 8, 0, units).astype(np.uint8)
    else:
        short = (d % 8 == 0) & (d <= 255 * 8)
        sizes = np.where(short, 1, 4)
        starts = np.cumsum(sizes) - sizes
        body = np.zeros(int(sizes.sum()), np.uint8)
        body[starts[short]] = d[short] // 8
        at, long = starts[~short], d[~short]
        for k in range(3):
            body[at + 1 + k] = (long >> (8 * k)) & 0xFF
    head = bytes([version, platform, video, 0]) + body.size.to_bytes(4, "little")
    return SIGNATURE + head + body.tobytes()


def as_pulses(tape, ntsc: bool = False) -> np.ndarray:
    """``tape`` as a machine's pulses (``uint32`` cycles, each at least 1): a TAP image
    read for a PAL or NTSC C64 (:func:`read_tap`), or pulses as they are."""
    if isinstance(tape, (bytes, bytearray, memoryview)):
        return read_tap(tape, ntsc)
    pulses = np.asarray(tape, np.int64).reshape(-1)
    if pulses.size and (pulses.min() < 1 or pulses.max() > 0xFFFFFFFF):
        raise ValueError("pulses must be in [1, 2**32)")
    return pulses.astype(np.uint32)


def written_pulses(edges: Sequence[Tuple[int, bool]]) -> np.ndarray:
    """The write line's changes (``Machine.tape_written``) as pulses: the cycles between
    successive rising edges, where the KERNAL starts each pulse."""
    if not edges:
        return np.zeros(0, np.int64)
    cycles = np.array([c for c, _ in edges], np.int64)
    levels = np.array([v for _, v in edges], bool)
    return np.diff(cycles[levels])


def kernal_byte(value: int) -> np.ndarray:
    """``value`` as the KERNAL writes a byte: the marker (long, medium), its bits from the
    lowest (0 short-medium, 1 medium-short), then the odd-parity check bit."""
    bits = [(value >> i) & 1 for i in range(8)]
    bits.append(1 ^ (sum(bits) & 1))
    out = [LONG, MEDIUM]
    for b in bits:
        out += [MEDIUM, SHORT] if b else [SHORT, MEDIUM]
    return np.array(out, np.int64)


_BYTES = np.stack([kernal_byte(v) for v in range(256)])


def kernal_block(payload: bytes, repeat: bool) -> np.ndarray:
    """A KERNAL block: the countdown (``$89-$81``, a repeat's ``$09-$01``), ``payload``,
    its XOR checksum and the end-of-data marker (long, short)."""
    top = 0x09 if repeat else 0x89
    body = np.frombuffer(bytes(payload), np.uint8)
    checksum = int(np.bitwise_xor.reduce(body)) if body.size else 0
    data = np.concatenate([np.arange(top, top - 9, -1), body, [checksum]])
    return np.concatenate([_BYTES[data.astype(np.uint8)].reshape(-1), [LONG, SHORT]])


def kernal_header(
    start: int, end: int, name: bytes = b"", kind: int = RELOCATABLE
) -> bytes:
    """A header block's payload: ``kind``, ``start``, ``end`` (one past the last byte) and
    ``name``, padded with spaces to 192 bytes."""
    if len(name) > 16:
        raise ValueError("a tape file name holds 16 bytes")
    head = bytes([kind]) + start.to_bytes(2, "little") + end.to_bytes(2, "little")
    return (head + name.ljust(16, b" ")).ljust(HEADER_BYTES, b" ")


def kernal_tape(  # pylint: disable=too-many-arguments
    prg: bytes,
    name: bytes = b"",
    kind: int = RELOCATABLE,
    *,
    leader: int = LEADER,
    data_leader: int = DATA_LEADER,
    gap: int = GAP,
    trailer: int = TRAILER,
) -> np.ndarray:
    """PRG ``prg`` (load address first) as ``SAVE`` writes it, in PAL cycles: per block
    (header, then data) its leader of shorts, the block, ``gap`` shorts, the repeat and
    ``trailer`` shorts."""
    start = prg[0] | prg[1] << 8
    body = bytes(prg[2:])
    end = start + len(body)
    if not body or end > 0x10000:
        raise ValueError("a PRG of 1 to 65536 - start bytes")
    header = kernal_header(start, end, name, kind)
    parts = []
    for payload, lead in ((header, leader), (body, data_leader)):
        parts += [
            np.full(lead, SHORT, np.int64),
            kernal_block(payload, False),
            np.full(gap, SHORT, np.int64),
            kernal_block(payload, True),
            np.full(trailer, SHORT, np.int64),
        ]
    return np.concatenate(parts)


__all__ = [
    "ABSOLUTE",
    "C16",
    "C64",
    "CLOCKS",
    "LONG",
    "MEDIUM",
    "RELOCATABLE",
    "SHORT",
    "SIGNATURE",
    "Tap",
    "V0_OVERFLOW",
    "VIC20",
    "as_pulses",
    "full_waves",
    "kernal_block",
    "kernal_byte",
    "kernal_header",
    "kernal_tape",
    "parse_tap",
    "read_tap",
    "write_tap",
    "written_pulses",
]
