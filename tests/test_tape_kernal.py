"""The real KERNAL on the datasette: LOAD from a tape this suite encodes, SAVE onto one."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import kernal, tape
from vagrant_moses.machine import Machine

from asm import basic

pytestmark = pytest.mark.roms

READY = bytes([18, 5, 1, 4, 25, 46])
BODY = np.random.default_rng(1531).integers(0, 256, 400, np.uint8).tobytes()
PRG = b"\x00\xc0" + BODY


def _readies(m) -> int:
    return bytes(m.ram[0x400:0x7E8]).count(READY)


def _until_ready(m, before: int, budget: int = 80_000_000) -> int:
    start = m.cycle
    while _readies(m) <= before:
        assert m.cycle - start < budget, bytes(m.ram[0x400:0x7E8])
        m.run(m.cycle + 250_000)
    return m.cycle


def _loading(real, pulses):
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.insert_tape(pulses)
    m.tape_play()
    before = _readies(m)
    kernal.type(m, 'LOAD"",1,1\r')
    return m, before


def test_load_reads_a_kernal_tape_byte_exact(real):
    pulses = tape.kernal_tape(PRG, b"TAPE TEST", leader=4000, data_leader=1500)
    m, before = _loading(real, tape.write_tap(pulses))
    _until_ready(m, before)
    assert bytes(m.ram[0xC000 : 0xC000 + len(BODY)]) == BODY
    assert not m.tape_motor and 0 < m.tape_position <= m.tape_length


def test_a_clone_mid_load_ends_in_the_same_state(real):
    pulses = tape.kernal_tape(PRG, b"TWIN", leader=4000, data_leader=1500)
    m, before = _loading(real, pulses)
    m.run(m.cycle + 3_000_000)
    assert m.tape_motor
    twin = m.clone()
    done = _until_ready(m, before)
    twin.run(done)
    assert twin.digest() == m.digest()
    assert bytes(twin.ram[0xC000 : 0xC000 + len(BODY)]) == BODY


def test_save_writes_a_tape_load_reads_back(real):
    m = kernal.boot(Machine(roms=real, backend="native"))
    kernal.load_prg(m, b"\x01\x08" + basic((10, b'\x99"TAPE"'), (20, b"\x80")))
    program = bytes(m.ram[0x0801:0x0816])
    m.insert_tape([])
    m.tape_record()
    before = _readies(m)
    kernal.type(m, 'SAVE"BACK",1\r')
    _until_ready(m, before)
    pulses = tape.written_pulses(m.tape_written())
    short, medium, long_ = np.percentile(pulses, [10, 70, 99.9])
    assert pulses.size > 20_000 and short < medium < long_
    fresh, before = _loading(real, pulses)
    _until_ready(fresh, before)
    assert bytes(fresh.ram[0x0801:0x0816]) == program
