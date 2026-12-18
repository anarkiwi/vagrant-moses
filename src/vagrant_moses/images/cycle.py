"""Track revolution (cycle) detection on raw multi-revolution captures.

Bit streams: the possible lag whose bit agreement is most significant (FFT
autocorrelation). Byte-ready captures: the segment shift repeating most
significantly without two different sector headers a revolution apart.
"""

from dataclasses import dataclass, replace
from enum import IntEnum
from statistics import NormalDist

import numpy as np

from .capture import segments, uniform_sigma
from .gcr import NOMINAL_RPM, bit_rate, decode_bits, runs_of_ones
from .sector import HEADER_GCR_BYTES, valid_headers

NOMINAL_PERIOD = 60.0 / NOMINAL_RPM
UNMEASURED_TOLERANCE = 0.05
MEASURED_TOLERANCE = 0.02
DEFAULT_ALPHA = 1e-3


class TrackKind(IntEnum):
    """Capture classification."""

    FORMATTED = 0
    KILLER = 1
    UNFORMATTED = 2


@dataclass(frozen=True)
class Cycle:
    """One revolution within a capture: ``bits[start:start + length]``.

    ``match`` is the fraction of bits (bytes, for segmented captures) repeating
    one period later and ``z`` its significance above chance. Segmented captures
    also give the period in ``segments`` and the length's standard error ``sigma``.
    """

    kind: TrackKind
    start: int
    length: int
    match: float = 0.0
    z: float = 0.0
    sigma: float = 0.0
    segments: int = 0


def lag_window(zone, period=None, tolerance=None):
    """Inclusive ``(lo, hi)`` bits-per-revolution range for a density zone.

    Args:
        zone: density zone the track is read at (0-3).
        period: measured rotation period in seconds (default 0.2 s).
        tolerance: allowed relative speed difference between the writing
            drive and ``period``; defaults depend on whether it was measured.
    """
    if tolerance is None:
        tolerance = UNMEASURED_TOLERANCE if period is None else MEASURED_TOLERANCE
    bits = bit_rate(zone) * (NOMINAL_PERIOD if period is None else period)
    return int(np.floor(bits * (1 - tolerance))), int(np.ceil(bits * (1 + tolerance)))


def any_zone_window(period=None, tolerance=None):
    """Union of the lag windows of all four density zones (they overlap)."""
    windows = np.array([lag_window(zone, period, tolerance) for zone in range(4)])
    return int(windows[:, 0].min()), int(windows[:, 1].max())


def _headers_repeat(seg):
    """Whether some valid sector header occurs in two segments."""
    if len(seg) < 2:
        return False
    valid, key, _ = _segment_headers(seg)
    return len(np.unique(key[valid])) < int(valid.sum())


def _nominal(zone, period):
    return int(round(bit_rate(zone) * (period or NOMINAL_PERIOD)))


def _autocorrelation(x, lags):
    nfft = 1 << (2 * len(x) - 1).bit_length()
    spec = np.fft.rfft(x, nfft)
    return np.fft.irfft(spec * np.conj(spec), nfft)[lags]


def _zscore(agree, total, chance):
    return (agree - total * chance) / np.sqrt(
        np.maximum(total, 1) * chance * (1 - chance)
    )


def _threshold(alpha, tests):
    return NormalDist().inv_cdf(1 - alpha / max(tests, 1))


def _best_lag(bits, lo, hi, chance):
    """Lag in ``[lo, hi]`` whose bit agreement is most significant above chance.

    Returns ``(lag, agreement fraction, z score)``.
    """
    lags = np.arange(lo, hi + 1)
    overlap = len(bits) - lags
    agree = (overlap + _autocorrelation(2.0 * bits - 1.0, lags)) / 2
    z = _zscore(agree, overlap, chance)
    best = int(np.argmax(z))
    return int(lags[best]), float(agree[best] / overlap[best]), float(z[best])


def _anchor(bits, starts, ends, period):
    """Revolution start: the sync before a sector 0 header, else the longest sync.

    Syncs truncated by the start of the capture are ignored; None if no sync.
    """
    keep = (starts > 0) & (ends + 80 <= len(bits))
    starts, ends = starts[keep], ends[keep]
    if len(starts) == 0:
        return None
    hdr, valid = decode_bits(bits[ends[:, None] + np.arange(80)])
    sector0 = np.flatnonzero(valid_headers(hdr, valid) & (hdr[:, 2] == 0))
    ref = sector0[0] if len(sector0) else np.argmax(ends - starts)
    return int(starts[ref] % period)


def _segment_headers(seg):
    """Per segment: valid header flag and its (sector, track, id) as one integer."""
    width = 8 * HEADER_GCR_BYTES
    bits = np.concatenate((seg.bits, np.zeros(width, np.uint8)))
    hdr, valid = decode_bits(bits[seg.begin[:, None] + np.arange(width)])
    key = hdr[:, 2:6].astype(np.int64) @ (1 << np.arange(0, 32, 8))
    return valid_headers(hdr, valid), key, hdr[:, 2]


def _pairs(seg, lo, hi):
    """Segment pairs ``(i, j)`` whose distance can be one revolution, and that distance."""
    i, j = np.triu_indices(len(seg), 1)
    dist = seg.begin[j] - seg.begin[i]
    slack = seg.error * (j - i)
    keep = (dist + slack >= lo) & (dist - slack <= hi)
    return i[keep], j[keep], dist[keep]


def _segment_anchor(seg, sector0, period):
    """Run start of the measured sync before a sector 0 header, else of the longest."""
    measured = seg.run >= 0
    if not measured.any():
        return 0
    idx = np.arange(len(seg))
    near = sector0 | np.isin(idx, np.flatnonzero(sector0) + period)
    near |= np.isin(idx, np.flatnonzero(sector0) - period)
    found = np.flatnonzero(near & measured)
    if len(found):
        return int(seg.run[found[0]])
    return int(seg.run[measured][np.argmax((seg.begin - seg.run)[measured])])


@dataclass(frozen=True)
class _Pairs:
    """Segment pairs that may be one revolution apart and how their bytes agree."""

    i: np.ndarray
    j: np.ndarray
    dist: np.ndarray
    agree: np.ndarray
    total: np.ndarray
    chance: float

    @classmethod
    def compare(cls, seg, lo, hi):
        """Pairs in the window ``[lo, hi]``; ``chance`` is the byte coincidence rate."""
        mat = seg.matrix()
        present = mat >= 0
        freq = np.bincount(mat[present], minlength=256) / max(int(present.sum()), 1)
        i, j, dist = _pairs(seg, lo, hi)
        both = present[i] & present[j]
        agree = ((mat[i] == mat[j]) & both).sum(axis=1)
        return cls(i, j, dist, agree, both.sum(axis=1), float((freq**2).sum()))

    def z(self):
        """Per-pair significance of the agreement."""
        return _zscore(self.agree, self.total, self.chance)


def _overlaps(pairs, error, mask, other):
    """Which ``mask`` pairs have a distance some ``other`` pair could also span.

    Pair ``(i, j)`` spans ``dist`` within ``error * (j - i)``; two pairs can be
    the same revolution when their bounds overlap.
    """
    if not other.any():
        return np.zeros_like(mask)
    slack = error * (pairs.j - pairs.i)
    lo, hi = pairs.dist - slack, pairs.dist + slack
    order = np.argsort(lo[other])
    starts, reach = lo[other][order], np.maximum.accumulate(hi[other][order])
    k = np.searchsorted(starts, hi, "right") - 1
    return mask & (k >= 0) & (reach[np.maximum(k, 0)] >= lo)


def _clashes(pairs, error, lead, differ):
    """Whether a header pair that differs lies at a distance some ``lead`` pair
    could span and shares no segment with any of them: under that
    revolution the two headers would be one sector seen twice."""
    used = np.zeros(int(pairs.j.max(initial=0)) + 1, bool)
    used[pairs.i[lead]] = used[pairs.j[lead]] = True
    free = differ & ~used[pairs.i] & ~used[pairs.j]
    return _overlaps(pairs, error, lead, free).any()


def _best_shift(pairs, valid, key, error, alpha):
    """Pairs of the most significant shift no valid header pair contradicts.

    ``(measuring pairs, match, z, tests)``. Two valid, different headers contradict
    a shift in one of its pairs or in other segments at a distance its measuring
    pairs (:func:`_measuring`) could span, as a missed sync moves the pairs.
    """
    shifts, inv = np.unique(pairs.j - pairs.i, return_inverse=True)
    differ = valid[pairs.i] & valid[pairs.j] & (key[pairs.i] != key[pairs.j])
    strong = pairs.z() >= _threshold(alpha, 1)
    agree, total = np.bincount(inv, pairs.agree), np.bincount(inv, pairs.total)
    z = _zscore(agree, total, pairs.chance)
    z[(np.bincount(inv, differ, len(shifts)) > 0) | (total == 0)] = -np.inf
    for s in np.flatnonzero(np.isfinite(z)):
        if _clashes(pairs, error, _measuring(pairs, inv == s, strong, error), differ):
            z[s] = -np.inf
    best = int(np.argmax(z))
    return (
        _measuring(pairs, inv == best, strong, error),
        float(agree[best] / max(total[best], 1)),
        float(z[best]),
        len(shifts),
    )


def _measuring(pairs, sel, strong, error):
    """The pairs of ``sel`` that measure its length.

    Pairs whose own agreement is significant are preferred; distances beyond
    the sync-error bound of their median belong to misaligned pairs.
    """
    sel = sel & strong if (sel & strong).any() else sel.copy()
    shift = pairs.j - pairs.i
    middle = np.sort(pairs.dist[sel])[(sel.sum() - 1) // 2]
    return sel & (np.abs(pairs.dist - middle) <= 2 * error * shift)


def _revolution(seg, pairs, sel):
    """Length, its standard error and the segment period from measuring pairs."""
    shift = pairs.j - pairs.i
    cover = np.zeros(len(seg) + 1)
    np.add.at(cover, pairs.i[sel] + 1, 1)
    np.add.at(cover, pairs.j[sel] + 1, -1)
    weight = np.cumsum(cover) / sel.sum()
    sigma = uniform_sigma(seg.error) * float(np.sqrt((weight**2).sum()))
    return float(pairs.dist[sel].mean()), sigma, int(shift[sel][0])


def _segment_cycle(seg, lo, hi, alpha, nominal, index_aligned):
    """Cycle of a segmented capture (see :func:`find_cycle`)."""
    unformatted = Cycle(TrackKind.UNFORMATTED, 0, nominal)
    pairs = _Pairs.compare(seg, lo, hi)
    if pairs.chance >= 1 or not pairs.i.size:
        return unformatted
    valid, key, sector = _segment_headers(seg)
    sel, match, z, tests = _best_shift(pairs, valid, key, seg.error, alpha)
    if not z >= _threshold(alpha, tests):
        return replace(unformatted, match=match, z=max(z, 0.0))
    length, sigma, period = _revolution(seg, pairs, sel)
    if max(lo - length, length - hi) > _threshold(alpha, 1) * sigma:
        return replace(unformatted, match=match, z=z)
    start = 0 if index_aligned else _segment_anchor(seg, valid & (sector == 0), period)
    return Cycle(
        TrackKind.FORMATTED, start, int(round(length)), match, z, sigma, period
    )


def header_period(capture, zone=None, period=None, tolerance=None):
    """Revolution length from repeated sector headers alone, independent of content.

    The shortest in-window segment shift where some pair of valid headers is
    identical and none differ. Returns ``(bits, bound)`` with the worst-case
    error, or None.
    """
    seg = segments(capture)
    zone = getattr(capture, "density", None) if zone is None else zone
    if len(seg) < 2:
        return None
    i, j, dist = _pairs(seg, *lag_window(zone, period, tolerance))
    valid, key, _ = _segment_headers(seg)
    both = valid[i] & valid[j]
    shifts, inv = np.unique(j - i, return_inverse=True)
    same = np.bincount(inv, both & (key[i] == key[j]), len(shifts)) > 0
    differ = np.bincount(inv, both & (key[i] != key[j]), len(shifts)) > 0
    good = np.flatnonzero(same & ~differ)
    if not good.size:
        return None
    pick = (inv == good[0]) & both & (key[i] == key[j])
    k = np.flatnonzero(pick)[0]
    return int(dist[k]), int(seg.error * (j[k] - i[k]))


def _is_capture(x):
    return hasattr(x, "positions")


def _bit_cycle(bits, lo, hi, alpha, nominal, index_aligned):
    """Cycle of a continuous bit stream (see :func:`find_cycle`)."""
    chance = bits.mean() ** 2 + (1 - bits.mean()) ** 2
    if chance >= 1:
        return Cycle(TrackKind.UNFORMATTED, 0, nominal)
    lag, match, z = _best_lag(bits, lo, hi, chance)
    if z < _threshold(alpha, hi - lo + 1) or match <= (1 + chance) / 2:
        return Cycle(TrackKind.UNFORMATTED, 0, nominal, match, z)
    if index_aligned:
        return Cycle(TrackKind.FORMATTED, 0, lag, match, z)
    starts, lengths = runs_of_ones(bits)
    anchor = _anchor(bits, starts, starts + lengths, lag)
    return Cycle(TrackKind.FORMATTED, anchor or 0, lag, match, z)


def find_cycle(
    bits,
    zone=None,
    period=None,
    index_aligned=False,
    tolerance=None,
    alpha=DEFAULT_ALPHA,
):
    """Find one revolution in a capture of more than one revolution.

    Majority-sync captures are KILLER, else UNFORMATTED unless the best period is
    significant at Bonferroni level ``alpha``. Repeating headers with no period in
    ``zone``'s window search all zones; with no sync pair a revolution apart, bits.

    Args:
        bits: 0/1 array of a continuous capture, or a byte-ready capture
            (see :func:`capture.segments`), which is analysed by segment.
        zone: density zone the capture was read at (default: the capture's).
        period: rotation period in seconds (default: the capture's index
            period, if it has one).
        index_aligned: bit 0 of the capture is the index pulse.
        tolerance: see :func:`lag_window`.
        alpha: family-wise false-detection probability.
    """
    seg = None
    if _is_capture(bits):
        seg = segments(bits)
        zone = getattr(bits, "density", None) if zone is None else zone
        rpm = getattr(bits, "rpm", None)
        period = 60.0 / rpm if period is None and rpm else period
        bits = seg.bits
    bits = np.asarray(bits, dtype=np.uint8)
    lo, hi = lag_window(zone, period, tolerance)
    nominal = _nominal(zone, period)
    if 2 * runs_of_ones(bits)[1].sum() > len(bits):
        return Cycle(TrackKind.KILLER, 0, nominal)
    if seg is None and lo >= len(bits):
        raise ValueError(f"capture of {len(bits)} bits is shorter than {lo} bits")
    windows = [(lo, hi)]
    if seg is not None and _headers_repeat(seg):
        windows.append(any_zone_window(period, tolerance))
    found = [
        _window_cycle(bits, seg, wlo, whi, alpha, nominal, index_aligned)
        for wlo, whi in windows
    ]
    return next((c for c in found if c.kind == TrackKind.FORMATTED), found[0])


def _window_cycle(bits, seg, lo, hi, alpha, nominal, index_aligned):
    """Segment analysis where some sync pair can span ``[lo, hi]``, else bit level."""
    if seg is not None and _pairs(seg, lo, hi)[0].size:
        return _segment_cycle(seg, lo, hi, alpha, nominal, index_aligned)
    if lo >= len(bits):
        return Cycle(TrackKind.UNFORMATTED, 0, nominal)
    cycle = _bit_cycle(bits, lo, min(hi, len(bits) - 1), alpha, nominal, index_aligned)
    if seg is None or cycle.kind != TrackKind.FORMATTED:
        return cycle
    if _byte_z(bits, cycle.length) >= _threshold(alpha, hi - lo + 1):
        return cycle
    return Cycle(TrackKind.UNFORMATTED, 0, nominal, cycle.match, cycle.z)


def _byte_z(bits, lag):
    """Significance of 8-bit words repeating ``lag`` bits later.

    Chance is the coincidence rate of the two overlapping regions' own word
    frequencies, so a fill that repeats at every lag scores nothing.
    """
    n = (len(bits) - lag) // 8
    words = np.packbits(
        np.stack((bits[: 8 * n], bits[lag : lag + 8 * n])).reshape(2, n, 8), axis=2
    )[..., 0]
    freq = np.stack([np.bincount(w, minlength=256) for w in words]) / max(n, 1)
    chance = float((freq[0] * freq[1]).sum())
    if n == 0 or chance >= 1:
        return -np.inf
    return float(_zscore((words[0] == words[1]).sum(), n, chance))


def _sync_passes(seg, cycle):
    """Per measured sync: its run start, the measured sync nearest
    ``cycle.length`` bits on (index into the same runs), whether that is
    within the sync-error bound, whether it is also ``cycle.segments`` syncs
    on (no sync missed in between), and the miss in bits."""
    k = np.flatnonzero(seg.run >= 0)
    run = seg.run[k]
    if len(run) < 2:
        none = np.zeros(0, bool)
        return run[:0], k[:0], none, none, k[:0]
    m = np.clip(np.searchsorted(run, run + cycle.length), 1, len(run) - 1)
    m -= (run + cycle.length - run[m - 1]) < (run[m] - run - cycle.length)
    off = np.abs(run[m] - run - cycle.length)
    ok = (m > np.arange(len(run))) & (off <= seg.error * (k[m] - k))
    return run, m, ok, k[m] - k == cycle.segments, off


def _segment_revolution(seg, cycle):
    """Bits between a sync and the same sync one period later, rotated to ``cycle.start``.

    None when no measured sync has a pass (see :func:`revolution_spans`).
    """
    run, m, ok, exact, off = _sync_passes(seg, cycle)
    if not ok.any():
        return None
    inside = (run <= cycle.start) & (cycle.start < run[m])
    a = np.flatnonzero(ok)[np.lexsort((off[ok], ~inside[ok], ~exact[ok]))[0]]
    rev = seg.bits[run[a] : run[m[a]]]
    return np.roll(rev, -((cycle.start - run[a]) % len(rev)))


def revolution_spans(capture, cycle):
    """``(start, end)`` bits of successive whole revolutions of a byte-ready capture.

    Each runs from a measured sync to the measured sync nearest one
    ``cycle.length`` on, within the sync-error bound, chained from the first
    sync that has one; cuts fall inside syncs, so no framed bit is split.
    """
    run, m, ok, _, _ = _sync_passes(segments(capture), cycle)
    spans = []
    a = int(np.argmax(ok)) if ok.any() else -1
    while a >= 0 and ok[a]:
        spans.append((int(run[a]), int(run[m[a]])))
        a = int(m[a])
    return spans


def extract_revolution(bits, cycle):
    """The ``cycle.length`` bits of one revolution starting at ``cycle.start``.

    Bits past the end of the capture are taken from the previous revolution.
    Segmented captures give the exact bits between two passes of one sync,
    which may differ from ``cycle.length`` within the sync-length uncertainty.
    """
    if _is_capture(bits):
        seg = segments(bits)
        if cycle.segments and cycle.segments < len(seg):
            rev = _segment_revolution(seg, cycle)
            if rev is not None:
                return rev
        bits = seg.bits
    bits = np.asarray(bits, dtype=np.uint8)
    idx = cycle.start + np.arange(cycle.length)
    idx[idx >= len(bits)] -= cycle.length
    return bits[idx]


def index_align(captures):
    """One revolution per track, each starting at its index pulse.

    ``captures`` maps a key (e.g. halftrack) to ``(bits, cycle)`` where bit 0
    of every capture was taken at the index pulse.
    """
    return {
        key: extract_revolution(bits, replace(cycle, start=0))
        for key, (bits, cycle) in captures.items()
    }
