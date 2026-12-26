"""Cassette recordings to and from tape pulses (``docs/tap-files.md``, Recordings).

A pulse is one wave of the recording, from one rising zero crossing to the next.
:func:`read_audio` takes a sound file to pulses, :func:`pulses` takes samples,
:func:`to_tap` stores them and :func:`render` draws them as a waveform.
"""

from __future__ import annotations

import numpy as np

from .tape import C64, CLOCKS, write_tap

_BLOCK = 1 << 20
_LONGEST = (1 << 24) - 1


def crossings(samples) -> np.ndarray:
    """Rising zero crossings of mono ``samples`` as interpolated sample positions."""
    x = np.asarray(samples, np.float64)
    at = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    return at + x[at] / (x[at] - x[at + 1])


def _durations(edges, rate, clock):
    cycles = np.rint(np.asarray(edges) * (clock / rate)).astype(np.int64)
    return np.maximum(np.diff(cycles, prepend=0), 1)


def pulses(samples, rate: float, clock: float = CLOCKS[C64][0]) -> np.ndarray:
    """Mono ``samples`` at ``rate`` Hz as pulses in cycles of ``clock`` Hz.

    The first pulse runs from the start of the recording to its first crossing.
    """
    return _durations(crossings(samples), rate, clock)


def read_audio(path, clock: float = CLOCKS[C64][0], progress=None) -> np.ndarray:
    """The sound file at ``path``, its channels averaged, as :func:`pulses`.

    The file is read in blocks; ``progress`` is called with the frames in each.
    """
    import soundfile

    edges = [np.zeros(0)]
    start, last = 0, np.zeros(0)
    with soundfile.SoundFile(path) as sound:
        for block in sound.blocks(_BLOCK, always_2d=True):
            x = np.concatenate((last, block.mean(axis=1)))
            edges.append(crossings(x) + start - last.size)
            start += len(block)
            last = x[-1:]
            if progress:
                progress(len(block))
        return _durations(np.concatenate(edges), sound.samplerate, clock)


def to_tap(durations, video: int = 0) -> bytes:
    """``durations`` in cycles as a version 1 C64 TAP image.

    Pulses a TAP byte can hold round to its 8-cycle unit. Longer ones stay exact, split
    where they pass the 24-bit limit.
    """
    d = np.asarray(durations, np.int64).reshape(-1)
    units = np.rint(d / 8).astype(np.int64)
    d = np.where(units <= 255, np.maximum(units, 1) * 8, d)
    extra = (d - 1) // _LONGEST
    out = np.full(d.size + int(extra.sum()), _LONGEST)
    out[np.cumsum(extra + 1) - 1] = d - extra * _LONGEST
    return write_tap(out, video=video)


def render(durations, rate: float, clock: float = CLOCKS[C64][0], square=False):
    """``durations`` as sine (or square) waves in [-1, 1] at ``rate`` Hz, one per pulse.

    A last sample at or above zero closes the final pulse.
    """
    edges = np.concatenate(([0.0], np.cumsum(durations, dtype=np.float64)))
    edges *= rate / clock
    n = np.arange(int(np.ceil(edges[-1])) + 1)
    phase = np.interp(n, edges, np.arange(edges.size)) % 1
    wave = np.where(phase < 0.5, 1, -1) if square else np.sin(2 * np.pi * phase)
    return wave.astype(np.float32)


def required_rate(short: int, margin: int, clock: float = CLOCKS[C64][0]) -> float:
    """The sample rate in Hz above which every clean pulse keeps its class.

    ``short`` is the shortest pulse and ``margin`` the least distance from a pulse width
    to a decision threshold, in cycles. A wave needs two samples, and each of a pulse's
    two crossings is placed to within one sample.
    """
    return 2 * clock / min(short, margin)


__all__ = ["crossings", "pulses", "read_audio", "render", "required_rate", "to_tap"]
