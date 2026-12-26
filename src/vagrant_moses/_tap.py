"""KERNAL tape records recovered from full-wave TAP pulses."""

import re
from itertools import chain, pairwise

import numpy as np

from . import tape

_SHORT, _MEDIUM, _LONG = 1, 2, 3
_S, _M, _L = tape.SHORT, tape.MEDIUM, tape.LONG
# Nearest nominal duration, extending the outer bins by half their neighbour spacing.
_EDGES = np.array(
    [_S - (_M - _S) // 2, (_S + _M) // 2, (_M + _L) // 2, _L + (_L - _M) // 2],
    np.uint32,
)
_END = bytes((_LONG, _SHORT))
_IDLE = bytes((_SHORT, len(_EDGES)))
_FRAME = len(tape.kernal_byte(0))


def _symbols(pulses):
    return np.searchsorted(_EDGES, pulses).astype(np.uint8).tobytes()


def _countdown(top):
    return b"".join(_symbols(tape.kernal_byte(i)) for i in range(top, top - 9, -1))


# A countdown embedded in a program follows a parity bit instead of leader pulses.
_PARITY = bytes((_SHORT, _MEDIUM))
_SYNC = re.compile(_countdown(0x89) + b"|(" + _countdown(9) + b")")


def _syncs(symbols):
    for match in _SYNC.finditer(symbols):
        pos = match.start()
        if pos < 2 or symbols[pos - 2 : pos] not in (_PARITY, _PARITY[::-1]):
            yield match


def _decode(symbols, start, end):
    """Data and checksum bytes plus their per-byte framing and parity results."""
    if end <= start or (end - start) % _FRAME:
        return None
    frames = np.frombuffer(symbols, np.uint8, end - start, start).reshape(-1, _FRAME)
    left, right = frames[:, 2::2], frames[:, 3::2]
    bits = left == _MEDIUM
    valid = (frames[:, 0] == _LONG) & (frames[:, 1] == _MEDIUM)
    valid &= (((left == _SHORT) & (right == _MEDIUM)) | (bits & (right == _SHORT))).all(
        axis=1
    )
    valid &= np.logical_xor.reduce(bits, axis=1)
    return np.packbits(bits[:, :8], axis=1, bitorder="little").ravel(), valid


def _payload(copies):
    """Accept a checked copy or repair complementary framing errors across repeats."""
    good = [
        values
        for values, ok in copies
        if ok.all() and not np.bitwise_xor.reduce(values)
    ]
    if good:
        if all(np.array_equal(values, good[0]) for values in good[1:]):
            return good[0][:-1].tobytes()
    elif len(copies) == 2:
        (a, x), (b, y) = copies
        if len(a) == len(b) and (x | y).all() and not np.any(x & y & (a != b)):
            repaired = np.where(x, a, b)
            if not np.bitwise_xor.reduce(repaired):
                return repaired[:-1].tobytes()
    return None


def _duplicate(gap, field):
    """Recognise a copy with a damaged countdown by the exact payload and checksum."""
    if not field or not gap.endswith(field):
        return False
    lead = len(gap) - len(field) - 9 * _FRAME
    return lead >= 0 and not gap[:lead].strip(_IDLE)


def _blocks(symbols):
    """Yield pulse ranges and verified payloads, with None for unknown sections."""
    copies = []
    previous = 0
    previous_field = None
    for match, nxt in pairwise(chain(_syncs(symbols), [None])):
        limit = nxt.start() if nxt else len(symbols)
        end = symbols.find(_END, match.end(), limit)
        finish = limit if end < 0 else end + len(_END)
        field = symbols[match.end() : finish].rstrip(_IDLE) if end >= 0 else None
        if not copies:
            start = match.start()
            gap = symbols[previous:start].rstrip(_IDLE)
            if (
                gap
                and not _duplicate(gap, previous_field)
                and not (match[1] and _duplicate(gap, field))
            ):
                yield previous, start, None
        copies.append(_decode(symbols, match.end(), end))
        if nxt and nxt[1] and not match[1]:
            continue
        yield start, finish, _payload([c for c in copies if c is not None])
        copies.clear()
        previous = finish
        previous_field = field if not match[1] else None
    gap = symbols[previous:].rstrip(_IDLE)
    if (gap or (symbols and not previous)) and not _duplicate(gap, previous_field):
        yield previous, len(symbols), None


def _unreadable(span):
    start, end = span
    return b"", b"", f"turbo or unreadable TAP section at pulses [{start}, {end})", b""


def programs(pulses, offset=0):
    """Yield (raw name, PRG, error, raw header) records, keeping a header with an unreadable body."""
    header = None
    unread = []
    for start, end, body in _blocks(_symbols(pulses)):
        start += offset
        end += offset
        is_header = (
            body
            and len(body) == tape.HEADER_BYTES
            and body[0] in (tape.RELOCATABLE, tape.ABSOLUTE)
        )
        if header is not None:
            if body is None:
                unread.append((start, end))
                continue
            name, addr, size, at, raw = header
            header = None
            if len(body) == size and not (unread and is_header):
                yield name, addr + body, "", raw
                yield from map(_unreadable, unread)
                unread = []
                continue
            yield name, addr, f"turbo or unreadable TAP data after header at pulse {at}", raw
            # The error covers the first section after the header.
            yield from map(_unreadable, unread[1:])
            if not is_header and not unread:
                continue
            unread = []
        if is_header:
            addr = body[1:3]
            size = (
                int.from_bytes(body[3:5], "little") - int.from_bytes(addr, "little")
            ) & 0xFFFF
            header = (body[5:21].rstrip(b" \xa0\0"), addr, size, start, body)
        else:
            yield _unreadable((start, end))
    if header is not None:
        name, addr, _, at, raw = header
        problem = "turbo or unreadable" if unread else "missing"
        yield name, addr, f"{problem} TAP data after header at pulse {at}", raw
        yield from map(_unreadable, unread[1:])
