"""Mahoney 8-bit (the "Musik Run/Stop" / 8bitDigi technique, 8580)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np

from .sid import (
    ATTACK_DECAY,
    CONTROL,
    Event,
    FC_HI,
    FC_LO,
    MODE_VOL,
    RES_FILT,
    SUSTAIN_RELEASE,
    dc_levels,
    voice_reg,
)
from .wav import calibrated

NATIVE_RATE_HZ = 32000.0  # representative high sub-frame cadence

# Static setup, exactly per Mahoney's white paper (reg address, value).
PRESET: Tuple[Tuple[int, int], ...] = (
    *((voice_reg(v, CONTROL), 0x49) for v in range(3)),
    *((voice_reg(v, ATTACK_DECAY), 0x0F) for v in range(3)),
    *((voice_reg(v, SUSTAIN_RELEASE), 0xFF) for v in range(3)),
    (FC_LO, 0xFF),
    (FC_HI, 0xFF),
    (RES_FILT, 0x03),
)


@lru_cache(maxsize=4)
def calibrate(chip_model: str = "8580") -> Tuple[np.ndarray, np.ndarray]:
    """Measure the emulated SID's DC output level for all 256 ``$D418`` bytes.

    This is the software analogue of Mahoney measuring real silicon: apply the
    static setup, write each candidate byte to ``$D418``, let it settle, and
    record the mean output level.  Returns ``(writes, levels)`` where
    ``writes[k]`` is a ``$D418`` byte and ``levels[k]`` the corresponding DC output,
    sorted by increasing level (monotone) for use as a translation table.
    """
    bytes_ = np.arange(256, dtype=np.int32)
    candidates = np.stack([np.full(256, MODE_VOL), bytes_], axis=-1)[:, None, :]
    levels = dc_levels(chip_model, PRESET, candidates, dwell_s=1e-3)

    order = np.argsort(levels, kind="stable")
    return bytes_[order].copy(), levels[order].copy()


def encode(
    wav_path: str, chip_model: str = "8580", rate_hz: float = NATIVE_RATE_HZ
) -> List[Event]:
    """Stream a WAV as 8-bit codes mapped through the calibrated ``$D418`` table."""
    writes = calibrated(wav_path, rate_hz, calibrate(chip_model))
    return [(i, MODE_VOL, int(w)) for i, w in enumerate(writes)]


def render(
    stream, chip_model: str = "8580", rate_hz: float = NATIVE_RATE_HZ
) -> np.ndarray:
    """Drive a real SID with the Mahoney static setup + ``$D418`` stream."""
    from .sid import render_stream

    return render_stream(stream, rate_hz=rate_hz, model=chip_model, preset=PRESET)
