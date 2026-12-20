"""Mechanical trace timing and sync boundaries."""

import numpy as np
import pytest

from vagrant_moses.drive import MECH_BYTE, MECH_SYNC, MECH_DTYPE, log_bytes, true_syncs


def test_mechanical_trace_capture():
    log = np.array(
        [
            (MECH_BYTE, 0, 0, 7),
            (MECH_SYNC, 1, 2, 13),
            (MECH_BYTE, 3, 3, 8),
            (MECH_SYNC, 4, 5, 300),
            (MECH_BYTE, 6, 6, 9),
            (MECH_SYNC, 7, 8, 11),
        ],
        dtype=MECH_DTYPE,
    )
    data, times = log_bytes(log)
    assert data == bytes([7, 8, 9])
    np.testing.assert_array_equal(times, [0, 3, 6])
    pos, runs = true_syncs(log, data[1:])
    assert pos.tolist() == [1] and runs.tolist() == [300]
    with pytest.raises(ValueError, match="contiguous"):
        true_syncs(log, bytes([7, 9]))
