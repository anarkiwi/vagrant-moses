"""nybulah's ``simdisk`` tests (the mechanism, VIA2 and the 1571's WD1770) on the native
1541/1571, through registers, runs and the trace."""

from __future__ import annotations

import numpy as np

from asm import assemble
from test_drive import CODE, drive
from vagrant_moses.drive import MECH_BYTE, Disk, Drive

HT_STOP, HT_MAX = 0, 84


def test_stepper_stops_on_the_detent_of_its_phase():
    d = drive()
    for phase in (3, 2, 1, 0) * 30:
        d.poke(0x1C00, phase)
    assert HT_STOP <= d.halftrack < HT_STOP + 4 and d.bumps > 0
    assert (d.halftrack + 2) & 3 == 0
    for k in range(200):
        d.poke(0x1C00, (k + 1) & 3)
    assert HT_MAX - 3 <= d.halftrack <= HT_MAX and d.inner_stops > 0
    assert (d.halftrack + 2) & 3 == d.peek(0x1C00) & 3


def noise_bytes(seed, halftrack=70, cycles=100_000):
    d = drive(disk=Disk(seed=seed), trace=True)
    d.halftrack = halftrack
    d.poke(0x1C00, 0x04)
    d.run(cycles)
    mech = d.take_trace()["mech"]
    return mech["value"][mech["kind"] == MECH_BYTE]


def test_media_noise_and_g64():
    back = Disk.from_image(Disk({(0, 4): np.ones(80)}).to_image("g64"))
    assert back.tracks[(0, 4)].cells.all() and len(back.tracks[(0, 4)].cells) == 80
    noise = noise_bytes(3)
    ones = np.unpackbits(noise.astype(np.uint8)).mean()
    assert len(noise) > 1000 and 0.4 < ones < 0.6
    assert np.array_equal(noise_bytes(3), noise)
    assert not np.array_equal(noise_bytes(4)[:100], noise[:100])


def test_io_decoding():
    d = drive("1571")
    d.poke(0x2000, 0xD0)
    d.poke(0x3FFD, 0x12)
    assert d.peek(0x2001) == 0x12
    d.poke(0x1C0E, 0x7F)
    assert d.peek(0x1C0E) == 0x80
    assert d.peek(0x1C12) == d.peek(0x1C02) == 0x6F and d.peek(0x1C0D) == 0


def test_motor_off_stops_byte_ready():
    d = drive(trace=True)
    d.poke(0x1C00, 0x04)
    d.run(1000)
    assert (d.take_trace()["mech"]["kind"] == MECH_BYTE).any()
    d.poke(0x1C00, 0x00)
    d.cpu_read(0x1C01)
    d.run(20_000)
    assert len(d.take_trace()["mech"]) == 0 and not d.peek(0x1C0D) & 0x02


def test_run_until_halted_keeps_its_budget():
    d = Drive("1541", rom=bytes(0x4000))
    d.write(CODE, assemble("l: JMP l\n", CODE)[0])
    assert d.read(CODE, 3) == bytes([0x4C, 0x00, 0x03])
    d.call(CODE)
    assert not d.run_until_halted(100) and d.cycles - 100 < 3


def wd_index_seen(d, polls=400):
    """Whether WD1770 status bit 1 rises over polls spread across a revolution."""
    d.poke(0x1C00, 0x04)
    seen = 0
    for _ in range(polls):
        d.run(600)
        seen |= d.peek(0x2000)
    return bool(seen & 0x02)


def test_wd1770_index_only_in_type_i_status():
    """A force interrupt ends a running command but keeps its status type; written
    idle it shows type I, as does any type I command (a Seek loads TR from DR)."""
    d = drive("1571")
    assert wd_index_seen(d)
    d.poke(0x2000, 0x80)
    assert d.peek(0x2000) & 1 and not wd_index_seen(d)
    d.poke(0x2001, 5)
    assert d.peek(0x2001) == 0
    d.poke(0x2000, 0xD0)
    assert not d.peek(0x2000) & 1 and not wd_index_seen(d)
    d.poke(0x2000, 0xD0)
    assert wd_index_seen(d)
    d.poke(0x2000, 0xE0)
    d.poke(0x2000, 0xD0)
    d.poke(0x2003, 9)
    d.poke(0x2000, 0x18)
    assert d.peek(0x2001) == 9 and wd_index_seen(d)
