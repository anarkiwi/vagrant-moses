"""Indexed synthetic media round trips and injected defects."""

import numpy as np
import pytest

from imagegen import random_d64, track_bits
from vagrant_moses.drive import Disk, Track
from vagrant_moses.images import (
    G64,
    G64Track,
    P64,
    P64Track,
    SectorError,
    gcr,
    image,
    read_stream,
    simulate_flux,
    synthesize_flux,
    write_scp,
    write_stream,
)
from vagrant_moses.images.diskmap import Cls, Kind, disk_map
from vagrant_moses.images.g64 import SIDE1
from vagrant_moses.images.p64 import ROTATION_TICKS, STRONG
from vagrant_moses.images.scp import SCP_BASE_HZ


def test_three_revolutions_decode():
    source = random_d64()
    scp = synthesize_flux(source, 3, jitter=0.05, seed=14)
    captured = image.loads(write_scp(scp))
    assert all(t[0].revolutions == 3 for t in captured.tracks.values())
    decoded = image.to_d64(captured)
    assert (decoded.errors == SectorError.OK).all()
    np.testing.assert_array_equal(decoded.data, source.data)


def test_weak_location():
    bits = track_bits(1)
    source = G64({2: G64Track(gcr.to_bytes(bits), 3)})
    start, length = 512, 1024
    scp = synthesize_flux(source, 3, weak={2: [(start, length)]}, seed=73)
    captured = image.loads(write_scp(scp))
    regions = disk_map(captured).regions
    diff = regions[regions["kind"] == Kind.DISAGREE]
    assert len(diff) and (diff["cls"] == Cls.WEAK).all()
    assert (diff["track"] == 2).all()
    assert (diff["start_bit"] >= start).all()
    assert (diff["end_bit"] <= start + length).all()
    assert (diff["start_bit"] < start + length // 2).any()
    assert (diff["end_bit"] > start + length // 2).any()


def test_disk_weak_and_wrapping_no_flux():
    cells = np.ones(128, np.uint8)
    weak = np.zeros_like(cells)
    weak[32:96] = 1
    source = Disk({(1, 3): Track(cells, weak)}, rpm=295.0)
    scp = synthesize_flux(source, 4, no_flux={SIDE1 | 3: [(120, 16)]})
    assert scp.tpi96
    track = scp.tracks[3]
    stream = read_stream(write_stream(track))
    np.testing.assert_array_equal(stream.intervals, track.intervals)
    np.testing.assert_allclose(
        stream.index, np.rint(np.arange(5) * SCP_BASE_HZ * 60 / source.rpm)
    )
    times = np.cumsum(track.intervals)
    ids = np.rint(times * source.rpm * len(cells) / (60 * SCP_BASE_HZ)).astype(int)
    active = np.bincount(ids, minlength=512).reshape(4, -1)
    assert not active[:, :8].any() and not active[:, 120:].any()
    assert active[:, 8:32].all() and active[:, 96:120].all()
    assert (active[1:, 32:96] != active[0, 32:96]).any()
    assert cells.all()


def test_pulse_strengths_and_seed():
    source = P64({2: P64Track([100, 200, 300], [STRONG, 0, STRONG])})
    track = synthesize_flux(source, 2).tracks[0]
    np.testing.assert_array_equal(
        np.cumsum(track.intervals),
        np.array([100, 300, ROTATION_TICKS + 100, ROTATION_TICKS + 300]) * 2.5,
    )

    def capture(seed):
        return write_scp(synthesize_flux(source, jitter=0.05, seed=seed))

    assert capture(1) == capture(1) != capture(2)


@pytest.mark.parametrize(
    "options",
    [
        {"revolutions": 0},
        {"revolutions": 256},
        {"jitter": -1},
        {"rpm": 0},
        {"weak": {4: [(1, 2)]}},
        {"no_flux": {2: [(8, 1)]}},
    ],
)
def test_invalid(options):
    with pytest.raises(ValueError):
        synthesize_flux(G64({2: G64Track(np.array([255], np.uint8))}), **options)


def test_p64_overlay_keeps_original_strengths_and_timing():
    source = P64({2: P64Track([64, 128, 192, 256], [STRONG, 0, STRONG, STRONG])})
    scp = synthesize_flux(source, 1, no_flux={2: [(3, 1)]})
    np.testing.assert_array_equal(np.cumsum(scp.tracks[0].intervals), [160, 640])


def test_variable_speed_g64():
    track = G64Track(np.array([128, 128], np.uint8), np.array([0, 3]))
    pulses = synthesize_flux(G64({2: track}), 1).tracks[0]
    assert len(pulses.intervals) == 2
    assert np.sum(pulses.intervals) == round(int(ROTATION_TICKS * 16 / 29) * 2.5)


def test_transition_phase_shifts_only_pulses():
    bits = np.array([1, 0, 0, 1], np.uint8)
    pulses, marks = simulate_flux(bits, 3, 2, phase=0.5)
    cell = 1.0 / gcr.bit_rate(3)
    np.testing.assert_allclose(pulses, np.array([0.5, 3.5, 4.5, 7.5]) * cell)
    np.testing.assert_allclose(marks, np.array([0, 4, 8]) * cell)
