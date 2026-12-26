"""Damaged cassette recordings decoded with their loader's rules (``docs/tap-recovery.md``).

:func:`recover` keeps what :mod:`tapeaudio` reads whole. It searches the rest for the
sequence of a loader's pulses that best matches the waveform, following the tape's speed,
and replaces the parts whose checksums then pass. What a loader reads of a
verified program is written at that loader's own pulse widths.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from fractions import Fraction
from typing import Callable, List, NamedTuple, Optional, Tuple

import numpy as np
from numba import njit
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import _tap, fasttape, tapeaudio
from .tape import C64, CLOCKS, LONG, MEDIUM, SHORT

#: Samples in a model's shortest pulse at its working rate.
_GRID = 20
#: Relative spread of a pulse about the tape's speed, and of the speed from pulse to pulse.
_JITTER, _DRIFT = 0.05, 0.005
#: Furthest a pulse may be from the speed its path has followed.
_REACH = 0.25
#: Waveform error power the search expects, relative to the signal's.
_MISFIT = 0.1
#: Samples between commitments to a path; far longer than paths take to merge.
_WINDOW = 1 << 15


class Model(NamedTuple):
    """A loader's pulses as arcs ``(from, to, cycles)`` between ``states`` states.

    It may repair records of :mod:`fasttape`'s ``families``.
    """

    name: str
    families: Tuple[str, ...]
    states: int
    arcs: Tuple[Tuple[int, int, int], ...]


class Repair(NamedTuple):
    """Recovered samples ``[start, end)``, the model, and its pulses lost in the noise."""

    start: int
    end: int
    model: str
    pulses: int
    guessed: int


class Recovery(NamedTuple):
    """The tape's pulses in cycles and the parts that were repaired."""

    pulses: np.ndarray
    repairs: List[Repair]


def _kernal() -> Model:
    """Leader, then bytes of a marker, eight bits and odd parity."""
    ids = {}
    arcs = []

    def arc(a, b, cycles):
        arcs.append((ids.setdefault(a, len(ids)), ids.setdefault(b, len(ids)), cycles))

    arc("leader", "leader", SHORT)
    for state in ("leader", "byte"):
        arc(state, "mark", LONG)
    arc("mark", "leader", SHORT)
    arc("mark", (0, 0), MEDIUM)
    for k in range(9):
        for parity in (0, 1):
            for bit in (0, 1) if k < 8 else (1 - parity,):
                half = k, parity, bit
                arc((k, parity), half, MEDIUM if bit else SHORT)
                arc(half, (k + 1, parity ^ bit) if k < 8 else "byte", 1)
                arcs[-1] = arcs[-1][:2] + (SHORT if bit else MEDIUM,)
    return Model("KERNAL", ("KERNAL",), len(ids), tuple(arcs))


def _pair(name, short, long, *families):
    return Model(name, families or (name,), 1, ((0, 0, short * 8), (0, 0, long * 8)))


#: Final TAP's pulse widths of the loaders :mod:`fasttape` verifies.
MODELS = (
    _kernal(),
    _pair("Turbo Tape 250", 0x1A, 0x28),
    _pair("Freeload, US Gold", 0x24, 0x42, "Freeload", "US Gold"),
    _pair("Ace of Aces", 0x22, 0x47),
    _pair("Bleepload", 0x30, 0x5A, "Bleepload", "Bleepload Special"),
    _pair("Microload", 0x1C, 0x36),
    _pair("Firebird", 0x44, 0x7E),
    _pair("Hi-Tec", 0x25, 0x45, "Hi-Tec or Virgin"),
    _pair("Virgin", 0x21, 0x3B, "Hi-Tec or Virgin"),
    _pair("Flashload", 0x1F, 0x31),
    _pair("Atlantis", 0x1D, 0x42),
)


@njit(cache=True)
def _trace(n, state, floor, src, back_len, back_arc, ends, arcs):
    """The path into ``(n, state)`` back to ``floor``, last pulse first; its length."""
    size = back_len.shape[0]
    count = 0
    while n > floor and back_len[n % size, state]:
        arc = back_arc[n % size, state]
        ends[count], arcs[count] = n, arc
        count += 1
        n -= back_len[n % size, state]
        state = src[arc]
    return count


@njit(cache=True, fastmath=True, nogil=True)
def _search(x, trust, src, dst, width, states, jitter, gain, reach, window, done):
    """The best path of whole waves over ``x``: each pulse's end and arc.

    A path scores the correlation of each wave with one sine, less the penalty for its
    distance from the path's own speed. ``trust`` scales how far a pulse moves the speed.
    ``done[0]`` follows the sample reached.
    """
    n_max = x.size
    longest = int(width.max() * 2)
    size = 2 * window
    score = np.full((size, states), -np.inf, np.float32)
    speed = np.ones((size, states), np.float32)
    back_len = np.zeros((size, states), np.uint8)
    back_arc = np.zeros((size, states), np.uint8)
    sine = np.zeros((longest + 1, longest), np.float32)
    for d in range(2, longest + 1):
        for i in range(d):
            sine[d, i] = np.sin(2 * np.pi * (i + 0.5) / d)
    match = np.zeros(longest + 1, np.float32)
    seen = np.full(longest + 1, -1, np.int64)
    most = int(n_max / (width.min() * (1 - reach) * 0.5)) + 2
    ends, arcs = np.zeros(most, np.int64), np.zeros(most, np.uint8)
    path_end, path_arc = np.zeros(size, np.int64), np.zeros(size, np.uint8)
    total, floor = 0, 0
    score[0] = 0
    for n in range(1, n_max + 1):
        row = n % size
        score[row] = 0 if n < longest else -np.inf
        speed[row] = 1
        back_len[row] = 0
        for a in range(src.size):
            best, best_d, best_v = score[row, dst[a]], 0, np.float32(1)
            for d in range(
                max(2, int(width[a] * 0.6)), min(longest, n, int(width[a] * 1.6)) + 1
            ):
                before = (n - d) % size
                v = speed[before, src[a]]
                error = d / (width[a] * v) - 1
                if abs(error) > reach:
                    continue
                if seen[d] != n:
                    seen[d] = n
                    total_match = np.float32(0)
                    part, wave = x[n - d : n], sine[d]
                    for i in range(d):
                        total_match += part[i] * wave[i]
                    match[d] = total_match
                s = score[before, src[a]] + match[d] - 0.5 * (error / jitter) ** 2
                if s > best:
                    best, best_d = s, d
                    best_v = v * (1 + gain * trust[n - 1] * error)
            if best_d:
                score[row, dst[a]] = best
                speed[row, dst[a]] = min(max(best_v, 0.7), 1.4)
                back_len[row, dst[a]], back_arc[row, dst[a]] = best_d, a
        if n % window and n < n_max:
            continue
        done[0] = n
        top, at, state = -np.inf, n, 0
        for m in range(max(1, n - longest), n + 1):
            for k in range(states):
                if score[m % size, k] > top:
                    top, at, state = score[m % size, k], m, k
        count = _trace(at, state, floor, src, back_len, back_arc, path_end, path_arc)
        limit = n if n == n_max else n - window // 2
        for i in range(count - 1, -1, -1):
            if path_end[i] <= limit:
                ends[total], arcs[total] = path_end[i], path_arc[i]
                floor = path_end[i]
                total += 1
        for m in range(max(1, n - longest), n + 1):
            for k in range(states):
                score[m % size, k] -= top
    return ends[:total], arcs[:total]


def _level(x, span):
    """The amplitude of a sine with ``x``'s power within ``span`` samples."""
    power = np.cumsum(np.concatenate(([0.0], np.square(x, dtype=np.float64))))
    at = np.arange(x.size)
    lo, hi = np.maximum(at - span // 2, 0), np.minimum(at + span // 2 + 1, x.size)
    return np.sqrt(2 * (power[hi] - power[lo]) / (hi - lo))


def _followed(progress, scale, args):
    """:func:`_search` of ``args``, its samples over ``scale`` reported each second."""
    done = np.zeros(1, np.int64)
    told = 0
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(_search, *args, done)
        while not wait([job], timeout=1).done:
            now = int(done[0] / scale)
            progress(now - told)
            told = now
        progress(int(args[0].size / scale) - told)
        return job.result()


def decode(
    samples, rate: float, model: Model, clock: float = CLOCKS[C64][0], progress=None
):
    """``samples`` as ``model``'s pulses: their cycles, their ends in samples, and which
    of them have no more power than half the expected misfit."""
    cycles = np.array([a[2] for a in model.arcs])
    ratio = Fraction(_GRID * clock / (cycles.min() * rate)).limit_denominator(64)
    x = np.asarray(samples, np.float64)
    band = [clock / cycles.max() / 4, min(2 * clock / cycles.min(), 0.45 * rate)]
    sos = butter(2, band, "bandpass", fs=rate, output="sos")
    if x.size <= 64:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
    x = resample_poly(sosfiltfilt(sos, x), ratio.numerator, ratio.denominator)
    grid = rate * float(ratio)
    width = cycles * grid / clock
    level = _level(x, int(4 * width.max()))
    usual = np.median(level) or 1.0
    trust = np.minimum((level / usual) ** 2, 1)
    x = x * level / (_MISFIT * usual**2) * rate / max(grid, rate)
    src, dst = (np.array([a[i] for a in model.arcs]) for i in (0, 1))
    ends, arcs = _followed(
        progress or (lambda frames: None),
        float(ratio),
        (
            *(x.astype(np.float32), trust.astype(np.float32)),
            *(src, dst, width, model.states),
            *(_JITTER, _DRIFT / _JITTER, _REACH, _WINDOW),
        ),
    )
    return cycles[arcs], ends / float(ratio), trust[ends - 1] < _MISFIT / 2


class _Span(NamedTuple):
    """Pulses ``[start, end)`` of a program, the threshold that read it (0 for the KERNAL)
    and the ranges its loader reads."""

    start: int
    end: int
    family: str
    threshold: int
    parts: Tuple[Tuple[int, int], ...]


def _verified(pulses) -> List[_Span]:
    """The programs and blocks whose checksums pass, in order without overlap."""
    found = [
        _Span(p.start, p.end, p.family, p.threshold, p.parts or ((p.start, p.end),))
        for p in fasttape.programs(pulses)
    ]
    symbols = _tap._symbols(pulses)  # pylint: disable=protected-access
    blocks = _tap._blocks(symbols)  # pylint: disable=protected-access
    found += [
        _Span(start, end, "KERNAL", 0, ((start, end),))
        for start, end, body in blocks
        if body is not None
    ]
    out: List[_Span] = []
    for span in sorted(found):
        if not out or span.start >= out[-1].end:
            out.append(span)
    return out


def _widths(pulses, model, threshold):
    """``pulses`` at ``model``'s widths; one too long or short to be its own stays."""
    widths = np.unique([arc[2] for arc in model.arcs])
    edges = widths[0] // 2, threshold - 1, widths[-1] * 2
    if not threshold:
        edges = _tap._EDGES  # pylint: disable=protected-access
    fit = np.array([0, *widths, 0])[np.searchsorted(edges, pulses)]
    return np.where(fit, fit, pulses)


def _nominal(pulses):
    """``pulses`` with what loaders read of each verified program at their own widths."""
    out = pulses.copy()
    for span in _verified(pulses):
        at = np.concatenate([np.arange(*part) for part in span.parts])
        part = pulses[at]
        fits = [
            _widths(part, m, span.threshold)
            for m in MODELS
            if span.family in m.families
        ]
        out[at] = fits[np.argmin([np.abs(fit - part).sum() for fit in fits])]
    return out


def _gaps(ranges, size):
    at = 0
    for start, end in [*ranges, (size, size)]:
        if start > at:
            yield at, start
        at = max(at, end)


def recover(
    samples,
    rate: float,
    clock: float = CLOCKS[C64][0],
    models=MODELS,
    progress: Optional[Callable[[int], object]] = None,
) -> Recovery:
    """Mono ``samples`` as pulses, with damaged programs repaired where they verify.

    ``progress`` is called with samples as they are searched or skipped: ``samples`` times
    ``models`` of them in all.
    """
    x = np.asarray(samples, np.float32)
    progress = progress or (lambda frames: None)
    edges = np.concatenate(([0.0], tapeaudio.crossings(x)))
    marks = np.rint(edges * (clock / rate))
    tape = _Stream(edges, np.maximum(np.diff(marks), 1).astype(np.int64))
    repairs: List[Repair] = []
    known = [(edges[s.start], edges[s.end]) for s in _verified(tape.cycles)]
    for model in models:
        searched = 0

        def advance(frames):
            nonlocal searched
            searched += frames
            progress(frames)

        patches = []
        for start, end in _gaps(known, x.size):
            lo, hi = int(start), int(np.ceil(end))
            cycles, ends, weak = decode(x[lo:hi], rate, model, clock, advance)
            if cycles.size:
                patches.append(_Patch(start, ends + lo, cycles, weak))
        progress(x.size - searched)
        # Verified in place: a numbered block needs the one before it.
        trial = tape.patched(patches, clock / rate)
        found = [
            (trial.edges[s.start], trial.edges[s.end])
            for s in _verified(trial.cycles)
            if s.family in model.families
        ]
        found = [f for f in found if not any(_shares(f, k) for k in known)]
        kept = [part for patch in patches for part in patch.within(found)]
        tape = tape.patched(kept, clock / rate)
        for part in kept:
            span = int(part.start), int(np.ceil(part.ends[-1]))
            guessed = int(part.weak.sum())
            repairs.append(Repair(*span, model.name, part.cycles.size, guessed))
        known = sorted(known + [(part.start, part.ends[-1]) for part in kept])
    return Recovery(_nominal(tape.cycles), sorted(repairs))


def _shares(span, other) -> bool:
    """Whether ``other`` covers more than half of ``span``."""
    return min(span[1], other[1]) - max(span[0], other[0]) > (span[1] - span[0]) / 2


class _Patch(NamedTuple):
    """Decoded pulses from sample ``start``, each one's end, and which are weak."""

    start: float
    ends: np.ndarray
    cycles: np.ndarray
    weak: np.ndarray

    def within(self, spans):
        """The parts of this patch inside each of ``spans``."""
        starts = np.concatenate(([self.start], self.ends[:-1]))
        for lo, hi in spans:
            a = int(np.searchsorted(starts, lo))
            b = int(np.searchsorted(self.ends, hi, side="right"))
            if a < b:
                yield _Patch(
                    starts[a], self.ends[a:b], self.cycles[a:b], self.weak[a:b]
                )


class _Stream(NamedTuple):
    """Pulses in cycles and the samples they run between, one more than the pulses."""

    edges: np.ndarray
    cycles: np.ndarray

    def patched(self, patches, scale) -> "_Stream":
        """This stream with ``patches`` in place of what they span."""
        edges, cycles = [self.edges[:1]], [self.cycles[:0]]
        at, runt = self.edges[0], 0.0
        for patch in sorted(patches, key=lambda p: p.start):
            half = patch.cycles.min() / 2 / scale
            self._copy(edges, cycles, (at, patch.start), (runt, half), scale)
            edges.append(patch.ends)
            cycles.append(patch.cycles)
            at, runt = patch.ends[-1], half
        self._copy(edges, cycles, (at, self.edges[-1]), (runt, 0), scale)
        return _Stream(np.concatenate(edges), np.concatenate(cycles).astype(np.int64))

    def _copy(self, edges, cycles, span, runts, scale):
        """Append the pulses of ``span``, without edges a ``runts`` from either end."""
        start, end = span
        if end <= start or end - start < sum(runts):
            return
        a = int(np.searchsorted(self.edges, start + runts[0], side="right"))
        b = int(np.searchsorted(self.edges, end - runts[1], side="left"))
        b = max(a, b)
        ends = np.append(self.edges[a:b], end)
        own = np.append(self.cycles[a - 1 : b - 1], 0)
        marks = np.rint(np.concatenate(([start], ends)) * scale)
        fresh = np.maximum(np.diff(marks), 1)
        if self.edges[a - 1] != start:
            own[0] = fresh[0]
        whole = b < self.edges.size and self.edges[b] == end
        if whole and (b > a or self.edges[a - 1] == start):
            own[-1] = self.cycles[b - 1]
        else:
            own[-1] = fresh[-1]
        edges.append(ends)
        cycles.append(own)


__all__ = ["MODELS", "Model", "Recovery", "Repair", "decode", "recover"]
