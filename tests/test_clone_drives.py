"""``Machine.clone`` and ``Machine.digest`` with a 1541 and a 1581 on the serial bus."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import kernal, roms
from vagrant_moses.drive import Disk, disk_of
from vagrant_moses.machine import Machine

import gcr
import mfm

pytestmark = pytest.mark.roms

PRG = (
    b"\x00\xc0" + np.random.default_rng(1581).integers(0, 256, 300, np.uint8).tobytes()
)
#: Cycles after typing the LOAD: by unit, partway through the file's transfer; the end.
MID = {8: 3_000_000, 9: 2_000_000}
END = 5_000_000


@pytest.fixture(scope="module", name="doses")
def fixture_doses():
    """The 1541's and 1581's DOS ROMs, fetched and verified."""
    try:
        return roms.drive_rom("1541"), roms.drive_rom("1581")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")


def _typed(real, doses, text):
    """A booted C64 with a 1541 as 8 and a 1581 as 9, each with a disk holding the file,
    ``text`` typed; and the cycle it was typed on."""
    m = kernal.boot(Machine(roms=real, backend="native"))
    disk = Disk(gcr.disk_1541({"HELLO": PRG}, "GCR", "41"))
    m.attach_drive(8, "1541", disk, rom=doses[0])
    m.attach_drive(9, "1581", mfm.disk({"HELLO": PRG}, "MFM", "81"), rom=doses[1])
    kernal.type(m, text)
    return m, m.cycle


def _loading(real, doses, unit):
    """As :func:`_typed`, a LOAD of the file from ``unit`` typed."""
    return _typed(real, doses, f'LOAD"HELLO",{unit},1\r')


def _disk(m, unit):
    """Drive ``unit``'s disk as comparable values: each track's arrays as bytes."""
    d = disk_of(m, unit)
    tracks = tuple(
        (k, tuple(None if a is None else a.tobytes() for a in vars(t).values()))
        for k, t in sorted(d.tracks.items())
    )
    return tracks, tuple(v for k, v in vars(d).items() if k != "tracks")


def _state(m):
    """Everything compared between runs: the C64, both drives and their disks."""
    drives = tuple(
        (m.drive_cpu(u), m.drive_read(u, 0, 0x800), _disk(m, u)) for u in (8, 9)
    )
    return m.cycle, m.digest(), bytes(m.ram), m.iec_low, drives


def _loaded(m) -> int:
    """How many of the file's leading bytes are in memory."""
    got = np.frombuffer(bytes(m.ram[0xC000 : 0xC000 + len(PRG) - 2]), np.uint8)
    wrong = np.flatnonzero(got != np.frombuffer(PRG[2:], np.uint8))
    return int(wrong[0]) if len(wrong) else len(got)


@pytest.fixture(scope="module", name="ends")
def fixture_ends(real, doses):
    """Per unit, the state after a run to ``END`` that was never cloned."""
    out = {}
    for unit in (8, 9):
        m, t0 = _loading(real, doses, unit)
        m.run(t0 + MID[unit])
        assert _loaded(m) not in (0, len(PRG) - 2)
        m.run(t0 + END)
        assert _loaded(m) == len(PRG) - 2
        out[unit] = _state(m)
    return out


@pytest.mark.parametrize("unit", [8, 9])
def test_a_clone_mid_load_ends_as_a_run_never_cloned(real, doses, ends, unit):
    m, t0 = _loading(real, doses, unit)
    m.run(t0 + MID[unit])
    before = _state(m)
    c = m.clone()
    assert c.drives == [8, 9] and c.digest() == m.digest()
    c.run(t0 + END)
    assert _state(m) == before
    assert _state(c) == ends[unit]
    m.run(t0 + END)
    assert _state(m) == ends[unit]


def test_a_clone_of_a_clone_ends_as_a_run_never_cloned(real, doses, ends):
    m, t0 = _loading(real, doses, 9)
    m.run(t0 + MID[9])
    c = m.clone()
    c.run(t0 + MID[9] + 200_000)
    cc = c.clone()
    assert cc.digest() == c.digest() != m.digest()
    cc.run(t0 + END)
    assert _state(cc) == ends[9]
    c.run(t0 + END)
    assert _state(c) == ends[9]


def test_clones_at_bus_changes_end_as_a_run_never_cloned(real, doses, ends):
    m, t0 = _loading(real, doses, 8)
    m.run(t0 + MID[8])
    clones = []
    for _ in range(6):
        why, _, _ = m.run_until_lines(["clk", "data"], t0 + END)
        assert why == "changed"
        clones.append(m.clone())
    for c in clones:
        c.run(t0 + END)
        assert _state(c) == ends[8]


@pytest.mark.parametrize("unit", [8, 9])
def test_the_digest_follows_a_save_written_to_disk(real, doses, unit):
    """A machine digested all through a SAVE digests as its clone that never was, so the
    digest takes in each write to the media as it is made."""
    m, t0 = _typed(real, doses, f'SAVE"NEW",{unit}\r')
    before = _disk(m, unit)
    c = m.clone()
    seen = set()
    for t in range(t0, t0 + 4_500_000, 125_000):
        m.run(t)
        c.run(t)
        seen.add(m.digest())
    assert _disk(m, unit) != before
    assert len(seen) > 30 and _state(c) == _state(m)


def test_running_the_original_leaves_the_clone(real, doses, ends):
    m, t0 = _loading(real, doses, 8)
    m.run(t0 + MID[8])
    c = m.clone()
    before = _state(c)
    m.run(t0 + END)
    assert _state(c) == before
    c.run(t0 + END)
    assert _state(c) == ends[8]


def test_the_digest_covers_drive_memory(real, doses):
    m, t0 = _loading(real, doses, 8)
    m.run(t0 + MID[8])
    for unit, addr in ((8, 0x0300), (9, 0x1000)):
        c = m.clone()
        old = c.drive_read(unit, addr, 1)[0]
        c.drive_write(unit, addr, bytes([old ^ 0x40]))
        assert c.digest() != m.digest()
        assert c.canonical_state()[:0x10000] == m.canonical_state()[:0x10000]
        c.drive_write(unit, addr, bytes([old]))
        assert c.digest() == m.digest()


def test_the_digest_covers_the_bus(real, doses):
    m, t0 = _loading(real, doses, 8)
    m.run(t0 + MID[8])
    c = m.clone()
    c.set_bus(rise_us=1.0)
    assert c.digest() != m.digest()
    c.set_bus(rise_us=0.0)
    assert c.digest() == m.digest()


def test_a_drive_digests_apart_from_none(real, doses):
    m = kernal.boot(Machine(roms=real, backend="native"))
    plain = m.clone()
    m.attach_drive(8, "1541", None, rom=doses[0])
    assert m.digest() != plain.digest()
    assert m.canonical_state().startswith(plain.canonical_state())
    assert Machine.digest_bytes(m.canonical_state()) == m.digest()


def test_cloning_with_drives_while_running_is_refused(real, doses):
    m, _ = _loading(real, doses, 8)
    seen = []

    def trap(mm):
        for f in (mm.clone, mm.digest):
            with pytest.raises(RuntimeError):
                f()
        seen.append(mm.cycle)
        mm.stop = True
        return False

    m.set_trap(trap, {0xEA31})
    m.run(m.cycle + 200_000)
    assert seen
