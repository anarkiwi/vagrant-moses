"""test-bit / pulse-width DC "pseudo-sample"."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np

from .sid import (
    ATTACK_DECAY,
    CONTROL,
    Event,
    MODE_VOL,
    PW_HI,
    PW_LO,
    SUSTAIN_RELEASE,
    dc_levels,
)
from .wav import calibrated

NATIVE_RATE_HZ = 11025.0

# Voice 1: pulse waveform (bit6) + TEST (bit3) + GATE (bit0) so the envelope
# opens to sustain and holds the frozen DC.
CTRL_VAL = 0x49 | 0x01  # pulse + test + gate
PRESET: Tuple[Tuple[int, int], ...] = (
    (ATTACK_DECAY, 0x00),
    (SUSTAIN_RELEASE, 0xF0),  # sustain=15
    (MODE_VOL, 0x0F),  # full master volume, no filter
    (CONTROL, CTRL_VAL),
)

_PW_STEPS = 256  # candidate pulse-width values (high nibble sweep)


@lru_cache(maxsize=4)
def calibrate(chip_model: str = "8580") -> Tuple[np.ndarray, np.ndarray]:
    """Measure DC output vs 12-bit pulse width (sampled across its range)."""
    pws = np.linspace(0, 0x0FFF, _PW_STEPS).astype(np.int32)
    candidates = np.stack(
        [
            np.stack([np.full(_PW_STEPS, PW_LO), pws & 0xFF], axis=-1),
            np.stack([np.full(_PW_STEPS, PW_HI), (pws >> 8) & 0x0F], axis=-1),
        ],
        axis=1,
    )
    levels = dc_levels(chip_model, PRESET, candidates, dwell_s=0.5e-3)
    order = np.argsort(levels, kind="stable")
    return pws[order].copy(), levels[order].copy()


def encode(
    wav_path: str, chip_model: str = "8580", rate_hz: float = NATIVE_RATE_HZ
) -> List[Event]:
    """Stream a WAV as per-sample pulse-width writes on a TEST-frozen voice."""
    pw = calibrated(wav_path, rate_hz, calibrate(chip_model))
    stream: List[Event] = []
    for i, p in enumerate(pw):
        stream.append((i, PW_LO, int(p) & 0xFF))
        stream.append((i, PW_HI, (int(p) >> 8) & 0x0F))
    return stream


def render(
    stream, chip_model: str = "8580", rate_hz: float = NATIVE_RATE_HZ
) -> np.ndarray:
    from .sid import render_stream

    return render_stream(stream, rate_hz=rate_hz, model=chip_model, preset=PRESET)
