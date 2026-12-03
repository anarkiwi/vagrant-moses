"""vagrant_moses.psid: a synthetic PSID under sidplayfp's driver, its state, machine and P."""

from __future__ import annotations

import struct

import pytest

from vagrant_moses import machine as vm

pytest.importorskip("jennings")
pytest.importorskip("pysidtracker")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="needs the native core")

from vagrant_moses import psid as P  # pylint: disable=wrong-import-position
from vagrant_moses.devices import Device  # pylint: disable=wrong-import-position

LOAD = 0x1000
INIT = bytes([0xA9, 0x00, 0x85, 0xFB, 0x60])
PLAY = bytes([0xAD, 0x12, 0xD0, 0x8D, 0x20, 0xD0, 0xE6, 0xFB, 0x60])


def _psid(songs=1):
    """A PSID v2 whose init clears ``$FB`` and whose play reads ``$D012`` into ``$D020``."""
    head = bytearray(0x7C)
    head[0:4] = b"PSID"
    play = LOAD + len(INIT)
    struct.pack_into(">HHHHHHHI", head, 4, 2, 0x7C, 0, LOAD, play, songs, 1, 0)
    return bytes(head) + struct.pack("<H", LOAD) + INIT + PLAY


@pytest.fixture(scope="module")
def tune():
    from pysidtracker.image import SidImage  # pylint: disable=import-outside-toplevel

    data = _psid()
    image = SidImage.from_bytes(data)
    run, log, driver = P.reference(image, 0, 20, 2_000_000)
    return data, image, run, log, driver


def test_reference_records_calls(tune):
    _, image, run, log, driver = tune
    assert len(run["returns"]) == 21 and len(run["entries"]) >= 21
    assert run["ret_pc"] in driver and image.header.play_address not in driver
    reads = [a for _, a, _, w, pc in log if not w and pc not in driver]
    assert reads and set(reads) == {0xD012}


def test_driven_device_replays_the_machine(tune):
    _, image, run, log, driver = tune
    entries, returns = run["entries"], run["returns"]
    inst = Device(P.driven(image, 0, run)).instance()
    mem = bytearray(run["ram"])
    rows = sorted((c, a, v, w) for c, a, v, w, pc in log if pc not in driver)
    for k in range(len(returns) - 1):
        inst.enter(entries[k])
        assert inst.entry_regs(entries[k]) == run["entry_regs"][k]
        for c, a, v, w in rows:
            if entries[k] <= c < returns[k]:
                if w:
                    inst.write(a, v, c)
                else:
                    assert inst.read(a, c) == v
        inst.leave(returns[k], mem)
        assert inst.next_entry(returns[k]) == entries[k + 1]


def test_states_machine_and_play_p(tune):
    data, image, run, _, _ = tune
    play, states = P.psid_states(data)
    assert play == image.header.play_address and len(states) == 1
    mpu = states[0]
    assert (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p) == run["regs"]
    machine = P.psid_machine(data, play)
    assert machine.entry == run["entries"][0]
    end, calls, _, _ = mpu.orbit(
        play, 0, 2_000_000, 10, volatile=machine.volatile(), machine=machine
    )
    assert end in ("open", "closed") and calls >= 2
    assert P.psid_play_p(data, 0) == run["entry_regs"][1][3]
    with pytest.raises(ValueError):
        P.psid_machine(data, play + 1)


def test_missing_pieces_are_named(monkeypatch, tune):
    with pytest.raises(ImportError, match="psid"):
        P._need("vagrant_moses_no_such_module")  # pylint: disable=protected-access
    _, image, run, _, _ = tune
    monkeypatch.setattr(vm, "NATIVE", False)
    with pytest.raises(ImportError, match="native"):
        P.driven(image, 0, run)


def test_a_tune_that_never_plays_is_refused():
    data = bytearray(_psid())
    struct.pack_into(">H", data, 0x0C, 0)
    with pytest.raises(ValueError):
        P._run(bytes(data), 0)  # pylint: disable=protected-access
