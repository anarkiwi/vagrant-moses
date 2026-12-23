"""Galway-style sample player (CPU-paced 4-bit ``$D418`` PCM)."""

from __future__ import annotations

from typing import List

import numpy as np

from .sid import Event, MODE_VOL, PAL_CLOCK, render_stream
from .wav import load_wav_mono, quantize_unsigned, resample_to

# Galway's two alternating per-sample cycle counts (busy-wait loop).
CYCLES_A = 125
CYCLES_B = 130
# Effective average sample rate (PAL clock / mean spacing).
NATIVE_RATE_HZ = PAL_CLOCK / ((CYCLES_A + CYCLES_B) / 2.0)


def pack_nibbles(codes: np.ndarray) -> List[int]:
    """Pack a 4-bit code stream into bytes (hi nibble first), as Galway stores."""
    if len(codes) % 2:
        codes = np.append(codes, 0)
    hi = codes[0::2] & 0x0F
    lo = codes[1::2] & 0x0F
    return ((hi << 4) | lo).tolist()


def unpack_nibbles(packed: List[int]) -> List[int]:
    """Recover the 4-bit sample stream (hi nibble then lo) from packed bytes."""
    values = np.asarray(packed, dtype=np.int64)
    return np.column_stack(((values >> 4) & 15, values & 15)).ravel().tolist()


def encode(wav_path: str) -> List[Event]:
    """Stream a WAV as packed 4-bit ``$D418`` writes at Galway's CPU cadence.

    Ticks are expressed in CPU cycles (PAL), alternating 125/130 like the
    busy-wait loop, so :func:`render` clocks the SID by real cycle gaps.
    """
    mono, sr = load_wav_mono(wav_path)
    res = resample_to(mono, sr, NATIVE_RATE_HZ)
    codes = quantize_unsigned(res, 4)
    packed = pack_nibbles(codes)
    samples = unpack_nibbles(packed)  # round-trip through the packed form

    pairs = np.arange(len(packed), dtype=np.int64) * (CYCLES_A + CYCLES_B)
    cycles = np.column_stack((pairs, pairs + CYCLES_A)).ravel()
    return list(zip(cycles.tolist(), [MODE_VOL] * len(samples), samples))


def render(stream, chip_model: str = "6581") -> np.ndarray:
    """Drive a real SID; ticks are CPU cycles, so rate == clock frequency."""
    return render_stream(
        stream, rate_hz=PAL_CLOCK, model=chip_model, clock_frequency=PAL_CLOCK
    )
