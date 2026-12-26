"""Programs recovered from damaged recordings without naming their loader."""

# pylint: disable=protected-access
import numpy as np
import pytest
import soundfile

from vagrant_moses import cli, media, tape, tapeaudio, taperecover

from tapedamage import play
from tapegen import FAST, PRG, fast_tape

RATE = 48000
KERNAL = tape.kernal_tape(PRG, b"DEMO", leader=60, data_leader=60)
DAMAGE = {
    "stretch": {"stretch": 0.25},
    "noise": {"noise_db": 10},
    "dropouts": {"dropouts": [(30, 0.003)] * 3, "noise_db": 30},
    "mixed": {
        **{"speed": 0.05, "wow": 0.01, "stretch": 0.08, "noise_db": 22, "hum": 0.2},
        "dropouts": [(18, 0.003)] * 2,
    },
}


def _programs(pulses):
    files = media.read_tap(tapeaudio.to_tap(pulses))
    return [f.data for f in files if not f.error]


@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("seed", range(3))
def test_turbo_damage_is_repaired(damage, seed):
    pulses = fast_tape("Turbo Tape 250")[0]
    x = play(pulses, RATE, np.random.default_rng(seed), **DAMAGE[damage])
    assert not _programs(tapeaudio.pulses(x, RATE))
    recovery = taperecover.recover(x, RATE)
    assert _programs(recovery.pulses) == [PRG]
    (repair,) = recovery.repairs
    assert repair.model == "Turbo Tape 250"
    assert (repair.guessed > 0) == (damage in ("dropouts", "mixed"))


@pytest.mark.parametrize("family", FAST)
def test_each_loader_is_found(family):
    x = play(fast_tape(family)[0], RATE, np.random.default_rng(1), **DAMAGE["noise"])
    assert _programs(taperecover.recover(x, RATE).pulses) == [PRG]


@pytest.mark.parametrize("damage", [{"speed": 0.15}, {"speed": -0.12}, DAMAGE["mixed"]])
def test_kernal_damage_is_repaired(damage):
    x = play(KERNAL, RATE, np.random.default_rng(0), **damage)
    assert not _programs(tapeaudio.pulses(x, RATE))
    recovery = taperecover.recover(x, RATE, models=taperecover.MODELS[:1])
    assert _programs(recovery.pulses) == [PRG]


def test_only_the_damaged_program_changes():
    turbo = fast_tape("Freeload")[0]
    x = play(np.concatenate((turbo, turbo, turbo)), RATE, np.random.default_rng(0))
    third = x.size // 3
    burst = np.random.default_rng(1).normal(0, 0.6, 480)
    x[third + third // 2 :][: burst.size] += burst
    measured = tapeaudio.pulses(x, RATE)
    seen = []
    pulses, repairs = taperecover.recover(x, RATE, progress=seen.append)
    assert len(_programs(measured)) == 2 and _programs(pulses) == [PRG] * 3
    assert len(repairs) == 1
    assert third * 0.99 < repairs[0].start < repairs[0].end < 2 * third * 1.01
    assert np.array_equal(pulses[8 : turbo.size - 9], turbo[8 : turbo.size - 9])
    assert np.array_equal(pulses[9 - turbo.size :], turbo[9 - turbo.size :])
    assert sum(seen) == x.size * len(taperecover.MODELS) and min(seen) >= 0


@pytest.mark.parametrize("seed", range(5))
def test_a_pulse_near_the_threshold_survives_a_tap(seed):
    x = play(fast_tape("Flashload")[0], 44100, np.random.default_rng(seed), noise_db=15)
    assert _programs(taperecover.recover(x, 44100).pulses) == [PRG]


@pytest.mark.parametrize("family", [*FAST, "KERNAL"])
def test_programs_are_written_at_their_loaders_widths(family):
    clean = KERNAL if family == "KERNAL" else fast_tape(family)[0]
    worn = clean + np.random.default_rng(3).integers(-15, 16, clean.size)
    span, *_ = taperecover._verified(worn)
    out = taperecover._nominal(worn)
    read = np.concatenate([np.arange(*part) for part in span.parts])
    assert np.array_equal(out[read], clean[read])
    rest = np.setdiff1d(np.arange(span.end), read)
    assert np.array_equal(out[rest], worn[rest])


def test_a_program_keeps_what_its_loader_does_not_read():
    pulses = fast_tape("Turbo Tape 250")[0]
    # Pilot, countdown, type, addresses, relocation byte and 16 bytes of name.
    read = 8 * (8 + 9 + 1 + 4 + 1 + 16)
    paused = np.concatenate((pulses[:read], [264, 50000, 200], pulses[read:]))
    out = taperecover._nominal(paused)
    assert np.array_equal(out, paused) and _programs(out) == [PRG]
    worn = np.where(paused < 400, paused + 6, paused)
    out = taperecover._nominal(worn)
    assert np.array_equal(out[read : read + 3], worn[read : read + 3])
    assert np.array_equal(np.delete(out, slice(read, read + 3)), pulses)


@pytest.mark.parametrize("size", [0, 10, 3 * RATE])
def test_noise_holds_no_programs(size):
    x = np.random.default_rng(5).normal(size=size)
    recovery = taperecover.recover(x, RATE)
    assert recovery.repairs == []
    assert np.array_equal(recovery.pulses, tapeaudio.pulses(x, RATE))


def test_a_numbered_block_is_verified_after_the_one_before_it():
    def block(number, pilot, following):
        body = bytes(i * 7 + number & 255 for i in range(64 if number == 0 else 256))
        check = int(np.bitwise_xor.reduce(np.frombuffer(body, np.uint8)))
        sync = bytes(
            [pilot, pilot, pilot ^ 255, pilot, following, number, 0, 16 + number]
        )
        return sync + body + bytes([0, check, 0, 0, 0, 0])

    data = [block(0, 0x0F, 0x29), block(1, 0x29, 0x31), block(2, 0x31, 0x29)]
    waves = [
        np.where(np.unpackbits(np.frombuffer(b, np.uint8)), 0x5A, 0x30) * 8
        for b in data
    ]
    x = play(np.concatenate(waves), RATE, np.random.default_rng(0))
    middle = int(waves[0].sum() + waves[1].sum() / 2) * RATE // 985248
    x[middle : middle + 480] += np.random.default_rng(1).normal(0, 0.8, 480)
    assert len(_programs(tapeaudio.pulses(x, RATE))) == 1
    recovery = taperecover.recover(x, RATE)
    assert [p[:2] for p in _programs(recovery.pulses)] == [
        b"\0\x10",
        b"\0\x11",
        b"\0\x12",
    ]
    assert {r.model for r in recovery.repairs} == {"Bleepload"}


def test_other_recording_rates():
    pulses = fast_tape("Turbo Tape 250")[0]
    for rate in (44100, 96000):
        x = play(pulses, rate, np.random.default_rng(2), **DAMAGE["mixed"])
        assert _programs(taperecover.recover(x, rate).pulses) == [PRG]


def test_convert_repairs_on_request(tmp_path, capsys):
    x = play(
        fast_tape("Turbo Tape 250")[0],
        RATE,
        np.random.default_rng(0),
        **DAMAGE["mixed"],
    )
    path = tmp_path / "side.wav"
    soundfile.write(path, x / np.abs(x).max(), RATE, "PCM_16")
    assert not cli.main(["tape", "convert", str(path)])
    image = path.with_suffix(".tap")
    assert all(f.error for f in media.read_tap(image.read_bytes()))
    assert not cli.main(["tape", "convert", "--repair", str(path)])
    assert [f.data for f in media.read_tap(image.read_bytes()) if not f.error] == [PRG]
    assert "Turbo Tape 250" in capsys.readouterr().out


def test_a_header_waits_past_an_unreadable_section():
    header = tape.kernal_header(2049, 2049 + len(PRG) - 2, b"DEMO")
    junk = np.full(300, tape.MEDIUM)
    data = tape.kernal_block(PRG[2:], False)
    pulses = np.concatenate((tape.kernal_block(header, False), junk, data))
    found, gap = media.read_tap(tape.write_tap(pulses))
    assert (found.data, found.error) == (PRG, "") and "unreadable" in gap.error
    other = tape.kernal_block(b"other size", False)
    lost, rest = media.read_tap(
        tape.write_tap(np.concatenate((pulses[: -data.size], other)))
    )
    assert lost.name == "DEMO" and lost.error and rest.error
