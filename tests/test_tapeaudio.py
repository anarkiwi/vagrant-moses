"""Cassette recordings: programs to audio and back through the tape decoders."""

import numpy as np
import pytest
import soundfile

from vagrant_moses import cli, media, tape, tapeaudio

from tapegen import FAST, PRG, fast_tape

KERNAL = tape.kernal_tape(PRG, b"DEMO", leader=300, data_leader=300)


def _files(samples, rate):
    return media.read_tap(tapeaudio.to_tap(tapeaudio.pulses(samples, rate)))


@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("family", ["", *FAST])
def test_programs_survive_audio_at_the_required_rate(family, square):
    pulses, short, margin = (
        fast_tape(family)
        if family
        else (KERNAL, tape.SHORT, (tape.MEDIUM - tape.SHORT) // 2)
    )
    rate = np.ceil(tapeaudio.required_rate(short, margin)) + 1
    (entry,) = _files(tapeaudio.render(pulses, rate, square=square), rate)
    assert (entry.family, entry.data, entry.error) == (family, PRG, "")
    slow = tapeaudio.CLOCKS[0][0] / short
    assert all(f.error for f in _files(tapeaudio.render(pulses, slow), slow))


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_render_and_pulses_are_inverse_within_the_sample_clock(rate):
    want = np.random.default_rng(1).integers(200, 900, 5000)
    want[2500] = 3_000_000
    got = tapeaudio.pulses(tapeaudio.render(want, rate), rate)
    assert got.size == want.size
    drift = np.cumsum(got) - np.cumsum(want)
    assert np.abs(drift).max() <= tapeaudio.CLOCKS[0][0] / rate + 1


def test_the_sign_alone_carries_the_program():
    wave = np.where(tapeaudio.render(KERNAL, 48000) < 0, -1, 1)
    (entry,) = _files(wave, 48000)
    assert entry.data == PRG


def test_no_crossing_is_an_empty_tape():
    assert tapeaudio.pulses(np.zeros(100), 48000).size == 0
    assert tapeaudio.pulses([], 48000).size == 0


def test_to_tap_rounds_pulses_and_keeps_pauses():
    limit = (1 << 24) - 1
    image = tapeaudio.to_tap([1, 383, 2043, 2045, limit, limit + 1, 3 * limit], video=1)
    parsed = tape.parse_tap(image)
    assert (parsed.version, parsed.video) == (1, 1)
    assert (
        parsed.durations.tolist()
        == [8, 384, 2040, 2045] + [limit] * 2 + [1] + [limit] * 3
    )


@pytest.mark.parametrize("ntsc", [False, True])
def test_convert_a_stereo_file_in_blocks(tmp_path, capsys, monkeypatch, ntsc):
    monkeypatch.setattr(tapeaudio, "_BLOCK", 997)
    clock = tape.CLOCKS[tape.C64][ntsc]
    wave = tapeaudio.render(KERNAL, 48000, clock)
    path = tmp_path / "side.a.wav"
    soundfile.write(path, np.stack((wave, wave / 2), axis=1), 48000, "PCM_16")
    assert cli.main(["tape", "convert", str(path)] + ["--ntsc"] * ntsc) == 0
    image = (tmp_path / "side.a.tap").read_bytes()
    assert tape.parse_tap(image).video == ntsc
    assert [f.data for f in media.read_tap(image)] == [PRG]
    assert f"{KERNAL.size} pulses" in capsys.readouterr().out
    whole = tapeaudio.pulses(soundfile.read(path)[0].mean(axis=1), 48000, clock)
    assert np.array_equal(tapeaudio.read_audio(path, clock), whole)


def test_convert_never_replaces_the_recording(tmp_path):
    path = tmp_path / "a.tap"
    soundfile.write(path, np.zeros(10), 8000, format="WAV")
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["tape", "convert", str(path)])
    assert path.read_bytes() == before
