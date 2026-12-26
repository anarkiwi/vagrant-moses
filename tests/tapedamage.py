"""Tape damage for recordings: transport speed, the head's band, dropouts, hum and noise."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from vagrant_moses import tape, tapeaudio

CLOCK = tape.CLOCKS[tape.C64][0]


def play(
    pulses,
    rate,
    rng,
    *,
    speed=0.0,
    wow=0.0,
    stretch=0.0,
    noise_db=40.0,
    hum=0.0,
    dropouts=(),
):
    """``pulses`` recorded and played back at ``rate``.

    ``speed`` lengthens every pulse by that fraction, ``wow`` varies it periodically and
    ``stretch`` adds one brief bump. ``dropouts`` are ``(dB, seconds)`` at random places.
    ``noise_db`` is the signal over white noise and ``hum`` the mains amplitude.
    """
    times = np.cumsum(pulses) / CLOCK
    grid = np.linspace(0, times[-1], int(times[-1] * 1000) + 2)
    slow = (
        1
        + speed
        + sum(
            depth * np.sin(2 * np.pi * (hz * grid + rng.random()))
            for depth, hz in ((wow, 1.3), (wow / 2, 9))
        )
    )
    centre = rng.uniform(0.3, 0.7) * times[-1]
    slow += stretch * np.exp(-0.5 * ((grid - centre) / 0.05) ** 2)
    steps = (slow[1:] + slow[:-1]) / 2 * np.diff(grid)
    played = np.interp(times, grid, np.concatenate(([0], np.cumsum(steps))))
    wave = tapeaudio.render(np.diff(played, prepend=0) * CLOCK, rate, square=True)
    head = butter(1, [300, 11000], "bandpass", fs=rate, output="sos")
    x = sosfiltfilt(head, wave.astype(np.float64))
    x /= np.sqrt(2) * x.std()
    t = np.arange(x.size) / rate
    for depth, length in dropouts:
        away = np.abs(t - rng.uniform(0.05, 0.95) * t[-1]) / (length / 2)
        dip = np.sqrt(0.5 + 0.5 * np.cos(np.pi * np.clip(away, 0, 1)))
        x *= 1 - (1 - 10 ** (-depth / 20)) * dip
    x += hum * np.sin(2 * np.pi * 50 * t)
    return x + rng.normal(0, 10 ** (-noise_db / 20) / np.sqrt(2), x.size)
