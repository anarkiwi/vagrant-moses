"""P64 (P64-1541 version 0) flux pulse images, from the VICE manual specification.

Each halftrack holds pulse positions within one revolution (16 MHz clocks at
300 rpm) and strengths (trigger probability out of 2**32), delta-coded with
an adaptive binary range coder (FPAQ0-style, 12-bit probabilities).
"""

import zlib
from dataclasses import dataclass, field

import numba
import numpy as np

from .g64 import FIRST_HALFTRACK, SIDE1
from .gcr import CLOCK_HZ, NOMINAL_RPM, speed_zone

P64_SIGNATURE = b"P64-1541"
LAST_HALFTRACK = 85
STRONG = 0xFFFFFFFF
FLAG_WRITE_PROTECT = 1
FLAG_DOUBLE_SIDED = 2
_HEADER = 24
_MASK = 0xFFFFFFFF
_TOP = 0xFF000000
_POSITION, _STRENGTH = 0, 4
_POSITION_FLAG, _STRENGTH_FLAG = 8 * 65536, 8 * 65536 + 4
_PROBS = 8 * 65536 + 8
ROTATION_TICKS = int(CLOCK_HZ * 60.0 / NOMINAL_RPM)
P64_WEAK_REVOLUTIONS = 5
ZONES = np.arange(4)


def divider(zone):
    """16 MHz clocks per divider carry: a quarter bit cell."""
    return 16 - zone


def interval_bits(ticks, zone):
    """Bits the 1541 read circuit clocks out over transition intervals of ``ticks``.

    Bit ``k`` after a transition is clocked at ``(2 + 4k)`` divider carries,
    so an interval of ``n`` cells decodes as ``n`` bits within half a cell.
    """
    quarter = divider(zone)
    ticks = np.asarray(ticks, np.int64)
    return np.maximum(0, (ticks - 2 * quarter - 1) // (4 * quarter) + 1)


def _bits_before(times, first, counts, zone, at):
    """Bits clocked out before 16 MHz instants ``at``."""
    quarter = divider(zone)
    at = np.asarray(at, np.float64)
    prev = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(counts) - 1)
    since = np.ceil((at - times[prev] - 2 * quarter) / (4 * quarter))
    done = first[prev] + np.clip(since, 0, counts[prev]).astype(np.int64)
    return np.where(at < times[0], 0, done)


def decode_flux(times, zone, index=None, end=None):
    """Decode absolute transition times (16 MHz clocks) read at ``zone``.

    Bits are clocked from the first transition until ``end`` (default: the last).
    Returns ``(bits, index_bits)``, the bit offset of each instant in ``index``.
    """
    times = np.floor(np.asarray(times, np.float64)).astype(np.int64)
    if len(times) and end is not None and end > times[-1]:
        times = np.append(times, np.floor(end))
    if len(times) < 2:
        empty = None if index is None else np.zeros(len(index), np.int64)
        return np.zeros(0, np.uint8), empty
    counts = interval_bits(np.diff(times), zone)
    first = np.concatenate(([0], np.cumsum(counts)))
    pos = np.arange(first[-1]) - np.repeat(first[:-1], counts)
    bits = (pos % 4 == 0).astype(np.uint8)
    if index is None:
        return bits, None
    return bits, _bits_before(times, first, counts, zone, np.floor(index))


def estimate_zone(intervals):
    """Density zone whose bit cell best fits whole-cell transition intervals.

    Least squares over the four zones of each interval's distance (16 MHz
    clocks) to its nearest whole number (at least one) of cells.
    """
    intervals = np.asarray(intervals, np.float64)
    if len(intervals) == 0:
        return None
    cells = intervals[:, None] / (4 * divider(ZONES))
    error = cells - np.maximum(np.rint(cells), 1)
    return int(np.argmin((error**2).mean(axis=0)))


def bits_to_times(bits, ticks=ROTATION_TICKS, zones=None):
    """Transition times spreading one revolution of ``bits`` over ``ticks`` clocks.

    ``zones`` (per bit) sizes each cell by its density; cells are equal without.
    """
    bits = np.asarray(bits, np.uint8)
    cells = (
        np.ones(len(bits)) if zones is None else divider(np.asarray(zones, np.float64))
    )
    starts = np.cumsum(cells) - cells
    return np.floor(starts[bits == 1] * ticks / max(cells.sum(), 1)).astype(np.int64)


@dataclass
class P64Track:
    """Pulse positions (ascending, < ``ROTATION_TICKS``) and strengths."""

    positions: np.ndarray
    strengths: np.ndarray = None

    def __post_init__(self):
        self.positions = np.asarray(self.positions, np.uint32)
        if self.strengths is None:
            self.strengths = np.full(len(self.positions), STRONG, np.uint32)
        self.strengths = np.asarray(self.strengths, np.uint32)


@dataclass
class P64:
    """Tracks keyed by halftrack (2 = track 1), side 1 with the ``SIDE1`` flag."""

    tracks: dict = field(default_factory=dict)
    write_protect: bool = False
    sides: int = 1


@numba.njit(cache=True)
def _decode_bit(state, buf, probs, slot):
    low, high, code, pos = state[0], state[1], state[2], state[3]
    prob = probs[slot]
    mid = low + ((high - low) >> 12) * prob
    if code <= mid:
        bit = 1
        probs[slot] = prob + ((0xFFF - prob) >> 4)
        high = mid
    else:
        bit = 0
        probs[slot] = prob - (prob >> 4)
        low = mid + 1
    while ((low ^ high) & _TOP) == 0:
        low = (low << 8) & _MASK
        high = ((high << 8) & _MASK) | 0xFF
        code = ((code << 8) & _MASK) | (buf[pos] if pos < len(buf) else 0)
        pos += 1
    state[0], state[1], state[2], state[3] = low, high, code, pos
    return bit


@numba.njit(cache=True)
def _decode_dword(state, buf, probs, ctx, model):
    value = 0
    for byte in range(4):
        context = 1
        for _ in range(8):
            slot = (model + byte) * 65536 + (
                ((ctx[model + byte] << 8) | context) & 0xFFFF
            )
            context = (context << 1) | _decode_bit(state, buf, probs, slot)
        ctx[model + byte] = context & 0xFF
        value |= (context & 0xFF) << (8 * byte)
    return value


@numba.njit(cache=True)
def _decode_flag(state, buf, probs, ctx, slot, model):
    ctx[model] = _decode_bit(state, buf, probs, slot + ctx[model])
    return ctx[model]


@numba.njit(cache=True)
def _decode_stream(buf, count):
    probs = np.full(_PROBS, 2048, np.int64)
    ctx = np.zeros(10, np.int64)
    state = np.array([0, _MASK, 0, 0], np.int64)
    for _ in range(4):
        state[2] = (state[2] << 8) | (buf[state[3]] if state[3] < len(buf) else 0)
        state[3] += 1
    positions = np.empty(count, np.int64)
    strengths = np.empty(count, np.int64)
    position, delta, strength = 0, 0, 0
    for i in range(count):
        if _decode_flag(state, buf, probs, ctx, _POSITION_FLAG, 8):
            delta = _decode_dword(state, buf, probs, ctx, _POSITION)
            if delta == 0:
                return positions[:i], strengths[:i]
        position = (position + delta) & _MASK
        if _decode_flag(state, buf, probs, ctx, _STRENGTH_FLAG, 9):
            strength = (
                strength + _decode_dword(state, buf, probs, ctx, _STRENGTH)
            ) & _MASK
        positions[i] = position
        strengths[i] = strength
    return positions, strengths


@numba.njit(cache=True)
def _encode_bit(state, out, probs, slot, bit):
    low, high, pos = state[0], state[1], state[3]
    prob = probs[slot]
    mid = low + ((high - low) >> 12) * prob
    if bit:
        probs[slot] = prob + ((0xFFF - prob) >> 4)
        high = mid
    else:
        probs[slot] = prob - (prob >> 4)
        low = mid + 1
    while ((low ^ high) & _TOP) == 0:
        out[pos] = high >> 24
        pos += 1
        low = (low << 8) & _MASK
        high = ((high << 8) & _MASK) | 0xFF
    state[0], state[1], state[3] = low, high, pos


@numba.njit(cache=True)
def _encode_dword(state, out, probs, ctx, model, value):
    for byte in range(4):
        byte_value = (value >> (8 * byte)) & 0xFF
        context = 1
        for shift in range(7, -1, -1):
            bit = (byte_value >> shift) & 1
            slot = (model + byte) * 65536 + (
                ((ctx[model + byte] << 8) | context) & 0xFFFF
            )
            _encode_bit(state, out, probs, slot, bit)
            context = (context << 1) | bit
        ctx[model + byte] = byte_value


@numba.njit(cache=True)
def _encode_flag(state, out, probs, ctx, slot, model, bit):
    _encode_bit(state, out, probs, slot + ctx[model], bit)
    ctx[model] = bit


@numba.njit(cache=True)
def _encode_stream(positions, strengths):
    probs = np.full(_PROBS, 2048, np.int64)
    ctx = np.zeros(10, np.int64)
    state = np.array([0, _MASK, 0, 0], np.int64)
    out = np.empty(16 * len(positions) + 64, np.uint8)
    last, previous, strength = 0, 0, 0
    for i, position in enumerate(positions):
        delta = (position - last) & _MASK
        if delta != previous:
            previous = delta
            _encode_flag(state, out, probs, ctx, _POSITION_FLAG, 8, 1)
            _encode_dword(state, out, probs, ctx, _POSITION, delta)
        else:
            _encode_flag(state, out, probs, ctx, _POSITION_FLAG, 8, 0)
        last = position
        if strengths[i] != strength:
            _encode_flag(state, out, probs, ctx, _STRENGTH_FLAG, 9, 1)
            _encode_dword(
                state, out, probs, ctx, _STRENGTH, (strengths[i] - strength) & _MASK
            )
        else:
            _encode_flag(state, out, probs, ctx, _STRENGTH_FLAG, 9, 0)
        strength = strengths[i]
    _encode_flag(state, out, probs, ctx, _POSITION_FLAG, 8, 1)
    _encode_dword(state, out, probs, ctx, _POSITION, 0)
    pos, high = state[3], state[1]
    for _ in range(4):
        out[pos] = high >> 24
        high = (high << 8) & _MASK
        pos += 1
    return out[:pos]


def _chunk(signature, data):
    head = (
        signature
        + np.array([len(data), zlib.crc32(data) if data else 0], "<u4").tobytes()
    )
    return head + data


def _chunks(body):
    pos = 0
    while pos + 12 <= len(body):
        signature = body[pos : pos + 4]
        size, crc = np.frombuffer(body, "<u4", 2, pos + 4)
        data = body[pos + 12 : pos + 12 + int(size)]
        if len(data) != size or (size and zlib.crc32(data) != crc):
            raise ValueError(f"P64 chunk {signature!r} is corrupt")
        yield signature, data
        pos += 12 + int(size)


def read_p64(buf):
    """Parse a P64 image, checking every CRC."""
    buf = bytes(buf)
    if buf[:8] != P64_SIGNATURE or len(buf) < _HEADER:
        raise ValueError("not a P64 image")
    version, flags, size, crc = np.frombuffer(buf, "<u4", 4, 8)
    body = buf[_HEADER : _HEADER + int(size)]
    if version != 0 or len(body) != size or zlib.crc32(body) != crc:
        raise ValueError("unsupported or corrupt P64 image")
    image = P64(
        {}, bool(flags & FLAG_WRITE_PROTECT), 2 if flags & FLAG_DOUBLE_SIDED else 1
    )
    for signature, data in _chunks(body):
        if signature[:3] != b"HTP" or len(data) < 8:
            continue
        count, coded = np.frombuffer(data, "<u4", 2)
        payload = np.frombuffer(data, np.uint8, int(coded), 8).astype(np.int64)
        positions, strengths = _decode_stream(payload, int(count))
        if len(positions) != count:
            raise ValueError(f"P64 chunk {signature!r} ends early")
        if count:
            image.tracks[signature[3]] = P64Track(positions, strengths)
    return image


def write_p64(image):
    """Serialise a P64 image with a chunk for every halftrack of every side."""
    sides = 2 if image.sides == 2 or any(k & SIDE1 for k in image.tracks) else 1
    empty = P64Track(np.zeros(0, np.uint32))
    chunks = []
    for side in range(sides):
        for halftrack in range(FIRST_HALFTRACK, LAST_HALFTRACK + 1):
            key = halftrack | (SIDE1 if side else 0)
            track = image.tracks.get(key, empty)
            coded = _encode_stream(
                track.positions.astype(np.int64), track.strengths.astype(np.int64)
            )
            head = np.array([len(track.positions), len(coded)], "<u4").tobytes()
            chunks.append(_chunk(b"HTP" + bytes([key]), head + coded.tobytes()))
    body = b"".join(chunks) + _chunk(b"DONE", b"")
    flags = FLAG_WRITE_PROTECT * image.write_protect + FLAG_DOUBLE_SIDED * (sides == 2)
    header = np.array([0, flags, len(body), zlib.crc32(body)], "<u4").tobytes()
    return P64_SIGNATURE + header + body


def track_from_bits(bits, weak=(), strength=1 << 31, zones=None):
    """One revolution of bits as pulses, cells sized by per-bit ``zones`` if given.

    ``weak`` ``(start, length)`` bit spans become a pulse per cell at
    ``strength`` (trigger probability out of 2**32).
    """
    bits = np.asarray(bits, np.uint8).copy()
    strong = np.ones(len(bits), bool)
    for start, length in weak:
        span = np.arange(start, start + length) % len(bits)
        bits[span], strong[span] = 1, False
    positions = bits_to_times(bits, zones=zones)
    ones = np.flatnonzero(bits)
    strengths = np.where(strong[ones], STRONG, strength).astype(np.uint32)
    return P64Track(positions, strengths)


def track_times(track, revolutions=1, rng=None):
    """Absolute pulse times over ``revolutions`` reads, weak pulses drawn at random.

    Returns ``(times, index)``: the transitions that fired (16 MHz clocks)
    and the index instants, one per revolution plus the end.
    """
    rng = np.random.default_rng(rng)
    n = len(track.positions)
    draws = rng.integers(0, 1 << 32, (revolutions, n), dtype=np.uint64)
    fired = (track.strengths == STRONG) | (draws < track.strengths)
    times = (
        track.positions[None].astype(np.int64)
        + ROTATION_TICKS * np.arange(revolutions)[:, None]
    )
    times = times[fired]
    first = track.positions[fired[0]][:1].astype(np.int64)
    times = np.concatenate((times, first + revolutions * ROTATION_TICKS))
    return times, ROTATION_TICKS * np.arange(revolutions + 1)


def track_zone(track, key=None):
    """Density zone of a track's pulses, else the standard zone of ``key``'s track."""
    zone = estimate_zone(np.diff(track.positions.astype(np.int64)))
    if zone is None:
        zone = speed_zone(max(((key or 2) & ~SIDE1) // 2, 1))
    return zone


def read_track(track, revolutions=P64_WEAK_REVOLUTIONS, rng=0, zone=None):
    """``(bits, index_bits, zone)`` the read circuit clocks out of a P64 track.

    One revolution when every pulse is strong, else ``revolutions`` reads with
    weak pulses drawn at random; ``index_bits`` is None for one revolution.
    """
    return read_track_flux(track, revolutions, rng, zone)[:3]


def read_track_flux(track, revolutions=P64_WEAK_REVOLUTIONS, rng=0, zone=None):
    """As :func:`read_track`, then the fired pulse ``times`` and the ``index`` instants
    (16 MHz clocks). ``zone`` None fits the fired pulses' intervals, else zone 3."""
    revs = 1 if (track.strengths == STRONG).all() else revolutions
    times, index = track_times(track, revs, rng)
    if zone is None:
        zone = estimate_zone(np.diff(np.floor(times)))
        zone = 3 if zone is None else zone
    bits, index_bits = decode_flux(times, zone, index, index[-1])
    return bits, (None if revs == 1 else index_bits), zone, times, index


def track_cells(track, zone=None):
    """``(cells, weak)``: one revolution of 0/1 cells from the index as the read circuit
    times each pulse interval at ``zone`` (default: the pulses' own), and weak cells."""
    zone = track_zone(track) if zone is None else zone
    pos = track.positions.astype(np.int64)
    if len(pos) == 0:
        n = int(round(ROTATION_TICKS / (4 * divider(zone))))
        return np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    gaps = np.diff(np.append(pos, pos[0] + ROTATION_TICKS))
    counts = np.maximum(interval_bits(gaps, zone), 1)
    first = np.concatenate(([0], np.cumsum(counts)[:-1]))
    n = int(counts.sum())
    cells = np.zeros(n, np.uint8)
    weak = np.zeros(n, np.uint8)
    cells[first] = 1
    weak[first[track.strengths != STRONG]] = 1
    lead = int(round(pos[0] * n / ROTATION_TICKS))
    return np.roll(cells, lead), np.roll(weak, lead)
