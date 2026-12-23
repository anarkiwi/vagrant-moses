"""Cross-check synthesis boundaries and sidtrace interchange."""

import numpy as np
import pytest
import soundfile
from pysidtracker.oracle import read_sidtrace

from vagrant_moses import sidstream
from vagrant_moses.digi import TECHNIQUES
from vagrant_moses.digi.__main__ import main


@pytest.mark.parametrize("technique", TECHNIQUES)
def test_wav_cli(technique, tone_wav, tmp_path):
    output = tmp_path / "out.wav"
    args = [technique, tone_wav[0], str(output)]
    if technique == "d418_4bit":
        args.extend(("--rate", "8000"))
    assert main(args) == 0
    samples, rate = soundfile.read(output, dtype="int16")
    assert rate == 44100
    assert np.ptp(samples.astype(int)) > 0


def test_fixed_rate():
    with pytest.raises(SystemExit):
        main(["galway", "in", "out", "--rate", "50"])


@pytest.mark.parametrize("suffix", [".csv", ".csv.zst"])
def test_trace_roundtrip(suffix, tmp_path):
    path = tmp_path / ("tune" + suffix)
    raw = [(12, None, None, "nmi"), (19, None, None, "nmi_entry"), (21, 1, 24, 5)]
    sidstream.write_trace(path, iter(raw))
    assert read_sidtrace(path) == [
        (12, 0, None, None, None, None, "nmi"),
        (19, 7, None, None, None, None, "nmi_entry"),
        (21, 9, None, None, 1, 24, 5),
    ]
    with pytest.raises(FileExistsError):
        sidstream.write_trace(path, [])


def test_split_render():
    writes = [(500, 24, 15), (1000, 24, 3)]
    chip = sidstream.new_sid("6581")
    actual = np.concatenate(
        [
            sidstream.render(chip, rows, end)
            for rows, end in [(writes[:1], 800), ([], 1000), (writes[1:], 8000)]
        ]
    )
    np.testing.assert_array_equal(actual, sidstream.new_sid("6581").run(writes, 8000))


@pytest.mark.parametrize(
    "rows,end",
    [
        ([(0, 0)], 9),
        ([], -1),
        ([(3, 0, 1), (1, 1, 0)], 10),
        ([(1, 32, 0)], 8),
        ([(3, 1, 256)], 10),
    ],
)
def test_invalid_stream(rows, end):
    with pytest.raises(ValueError):
        sidstream.render(sidstream.new_sid("8580"), rows, end)
