"""4-bit ``$D418`` volume-register PCM (the classic SID digi)."""

from __future__ import annotations

from typing import List

import numpy as np

from .sid import Event, MODE_VOL, render_stream
from .wav import load_wav_mono, quantize_unsigned, resample_to

NATIVE_RATE_HZ = 8000.0  # representative NMI/CIA streaming cadence


def encode(wav_path: str, rate_hz: float = NATIVE_RATE_HZ) -> List[Event]:
    """Stream a WAV as 4-bit codes written to ``$D418`` at ``rate_hz``.

    Returns ``(tick, reg, val)`` events: one ``$D418`` write per output sample,
    ``val`` carrying a 4-bit PCM code in its low nibble.
    """
    mono, sr = load_wav_mono(wav_path)
    res = resample_to(mono, sr, rate_hz)
    codes = quantize_unsigned(res, 4)  # 0..15
    return [(i, MODE_VOL, int(c) & 0x0F) for i, c in enumerate(codes)]


def render(stream, chip_model="6581", rate_hz: float = NATIVE_RATE_HZ) -> np.ndarray:
    """Drive a real SID with the ``$D418`` stream; return int16 PCM."""
    return render_stream(stream, rate_hz=rate_hz, model=chip_model)
