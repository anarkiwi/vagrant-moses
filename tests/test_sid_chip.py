"""The libresidfp chip behind NativeSid against pysidtracker's SidReads path, read for read."""

from __future__ import annotations

import os
import random
import sys

import pytest

from vagrant_moses import machine as vm
from vagrant_moses.cpu import flat_mpu
from vagrant_moses.machine import Machine
from vagrant_moses.sid import BUS_TTL, PyNativeSid, ResidChip, sid_addresses, sid_at

from asm import assemble, place

pytest.importorskip("pylibresidfp")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import sid_crosscheck  # pylint: disable=wrong-import-position

MODELS = ("6581", "8580")
CLASSES = [PyNativeSid] + [vm.NativeSid] * vm.NATIVE
native = pytest.mark.skipif(not vm.NATIVE, reason="needs the native core")


@pytest.fixture(params=CLASSES, ids=lambda c: c.__module__)
def sid_cls(request):
    return request.param


def _random_schedule(seed: int, n: int):
    rng = random.Random(seed)
    t, out = 0, []
    for _ in range(n):
        t += rng.choice((0, 1, 2, 3, 7, 40, 300, 5000, 0x2000))
        if rng.random() < 0.6:
            reg = rng.choice((rng.randrange(0x19), 0x12, 0x0F, 0x13, 0x14, 0x0B))
            out.append(("w", t, reg, rng.randrange(256)))
        else:
            reg = rng.choice((0x1B, 0x1C, 0x1B, 0x1C, 0x19, 0x1A, 0x1D, 0x04, 0x1F))
            out.append(("r", t, reg, None))
    return out


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("seed", range(4))
def test_random_schedules_read_as_sidreads(sid_cls, model, seed):
    schedule = _random_schedule(seed, 3000)
    got = sid_crosscheck.replay(sid_cls(model), schedule)
    want = sid_crosscheck.replay(sid_crosscheck.reference(model), schedule)
    assert got == want
    assert len(set(v for v, (k, _, reg, _) in zip(got, schedule) if reg == 0x1B)) > 8


@pytest.mark.parametrize("model", MODELS)
def test_every_waveform_reads_its_table(sid_cls, model):
    """Voice 3 steps one 12-bit table index per cycle under every waveform, ring and sync."""
    schedule, t = [], 100
    for control in range(0, 0x100, 0x02):
        for reg, value in ((0x0E, 0), (0x0F, 0x10), (0x10, control), (0x11, 0x08)):
            schedule.append(("w", t, reg, value))
        schedule.append(("w", t, 0x12, control | 0x08))
        schedule.append(("w", t + 3, 0x12, control & 0xF7))
        schedule += [("r", t + 4 + k, 0x1B, None) for k in range(0, 4096, 5)]
        schedule.append(("r", t + 4100, 0x1C, None))
        t += 4200
    got = sid_crosscheck.replay(sid_cls(model), schedule)
    assert got == sid_crosscheck.replay(sid_crosscheck.reference(model), schedule)


@pytest.mark.parametrize("model", MODELS)
def test_envelope_three_reads_as_sidreads(sid_cls, model):
    rng = random.Random(7)
    schedule, t = [], 0
    for _ in range(60):
        schedule.append(("w", t, 0x13, rng.randrange(256)))
        schedule.append(("w", t, 0x14, rng.randrange(256)))
        schedule.append(("w", t, 0x12, 0x11))
        schedule += [("r", t + k, 0x1C, None) for k in range(1, 30000, 97)]
        schedule.append(("w", t + 30000, 0x12, 0x10))
        schedule += [("r", t + 30000 + k, 0x1C, None) for k in range(1, 30000, 89)]
        t += 60000
    got = sid_crosscheck.replay(sid_cls(model), schedule)
    assert got == sid_crosscheck.replay(sid_crosscheck.reference(model), schedule)


def test_against_pysidtracker_sidreads_when_installed(sid_cls):
    emu = pytest.importorskip("pysidtracker.emu")
    schedule = _random_schedule(11, 2000)
    for model in MODELS:
        got = sid_crosscheck.replay(sid_cls(model), schedule)
        assert got == sid_crosscheck.replay(emu.SidReads(model), schedule)


def test_late_writes_land_on_the_chip_cycle(sid_cls):
    schedule = [
        ("r", 1000, 0x1B, None),
        ("w", 10, 0x0F, 0x40),
        ("w", 5, 0x12, 0x20),
        ("r", 900, 0x1B, None),
        ("r", 4000, 0x1B, None),
    ]
    got = sid_crosscheck.replay(sid_cls("6581"), schedule)
    assert got == sid_crosscheck.replay(sid_crosscheck.reference("6581"), schedule)


def test_chip_is_lazy_and_on_read_still_wins(sid_cls):
    sid = sid_cls("8580")
    assert sid.chip and sid.pending == 0
    sid.write(10, 0x0F, 0x20)
    sid.write(11, 0x12, 0x20)
    assert sid.pending == 2
    sid.read(20, 0x1B)
    assert sid.pending == 0
    hosted = sid_cls("8580", lambda cycle, reg: 0x5A)
    hosted.write(10, 0x0F, 0x20)
    assert not hosted.chip and hosted.pending == 0
    assert hosted.read(30, 0x1B) == 0x5A


def test_a_fork_carries_the_chip():
    schedule = _random_schedule(3, 800)
    head, tail = schedule[:400], schedule[400:]
    sid = PyNativeSid("6581")
    sid_crosscheck.replay(sid, head)
    fork = sid.fork()
    assert sid_crosscheck.replay(fork, tail) == sid_crosscheck.replay(sid, tail)


def test_sid_at_maps_as_sidplayfp():
    a, b, c = object(), object(), object()
    sids = {0xD400: a, 0xD420: b, 0xDE00: c}
    assert sid_at(sids, 0xD41B) is a and sid_at(sids, 0xD43B) is b
    assert sid_at(sids, 0xD53B) is a and sid_at(sids, 0xD7FF) is a
    assert sid_at(sids, 0xDE1F) is c and sid_at(sids, 0xDE20) is None
    assert sid_at({0xD500: b}, 0xD41B) is None
    addrs = sid_addresses(sids)
    assert len(addrs) == 0x400 + 0x20 and 0xDE00 in addrs and 0xDE20 not in addrs


_PROGRAM = """
  LDA #$00
  STA $D40E
  STA $D42E
  STA $DE0E
  LDA #$31
  STA $D40F
  LDA #$07
  STA $D42F
  LDA #$83
  STA $DE0F
  LDA #$21
  STA $D412
  LDA #$41
  STA $D432
  LDA #$81
  STA $DE12
  LDX #$00
loop: LDA $D41B
  STA $2000,X
  LDA $D43B
  STA $2100,X
  LDA $DE1B
  STA $2200,X
  LDA $D55C
  STA $2300,X
  INX
  BNE loop
  .byte 00
"""


def _three_sids(cls):
    return {0xD400: cls("6581"), 0xD420: cls("8580"), 0xDE00: cls("6581")}


@pytest.mark.parametrize("backend", ["python"] + ["native"] * vm.NATIVE)
def test_three_sids_in_a_machine_read_their_own_chips(backend):
    pytest.importorskip("jennings")
    cls = vm.NativeSid if backend == "native" else PyNativeSid
    sids = _three_sids(cls)
    machine = Machine(sids=sids, backend=backend)
    code, _ = assemble(_PROGRAM, 0x1000)
    machine.ram[0x1000 : 0x1000 + len(code)] = code
    machine.run(machine.reset(0x1000) + 60000)
    got = bytes(machine.ram[0x2000:0x2400])
    machine2 = Machine(sids=_logging_sids(), backend="python")
    machine2.ram[0x1000 : 0x1000 + len(code)] = code
    machine2.run(machine2.reset(0x1000) + 60000)
    assert got == bytes(machine2.ram[0x2000:0x2400])
    assert len(set(got[:0x100])) > 16 and got[0x100:0x200] != got[:0x100]


class _Logged:
    """A device answering every read from a pylibresidfp reference chip."""

    def __init__(self, model):
        self.ref = sid_crosscheck.reference(model)
        self.bus = PyNativeSid(model, lambda cycle, reg: self.ref.read(cycle, reg))

    def write(self, cycle, reg, value):
        self.ref.write(cycle, reg, value)
        self.bus.write(cycle, reg, value)

    def read(self, cycle, reg):
        return self.bus.read(cycle, reg)


def _logging_sids():
    return {0xD400: _Logged("6581"), 0xD420: _Logged("8580"), 0xDE00: _Logged("6581")}


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__module__)
def test_flat_mpu_reads_the_sids(cls):
    pytest.importorskip("jennings")
    code, _ = assemble(_PROGRAM, 0x1000)
    runs = []
    for sids in (_three_sids(cls), _logging_sids()):
        ram = bytearray(0x10000)
        ram[0x1000 : 0x1000 + len(code)] = code
        ram[1] = 0x37
        mpu, mem = flat_mpu(ram, sids=sids)
        mpu.pc = 0x1000
        while mem[mpu.pc] != 0x00:
            mpu.step()
        runs.append(bytes(mem[a] for a in range(0x2000, 0x2400)))
    assert runs[0] == runs[1] and len(set(runs[0][:0x100])) > 16


@native
def test_machine_clone_carries_the_chip():
    pytest.importorskip("jennings")
    machine = Machine(sids=_three_sids(vm.NativeSid))
    place(machine.ram, _PROGRAM, 0x1000)
    start = machine.reset(0x1000)
    machine.run(start + 2000)
    fork = machine.clone()
    machine.run(start + 60000)
    fork.run(start + 60000)
    assert bytes(machine.ram[0x2000:0x2400]) == bytes(fork.ram[0x2000:0x2400])


@native
@pytest.mark.parametrize("model", MODELS)
def test_state_bytes_decide_later_reads(model):
    schedule = _random_schedule(5, 600)
    a, b = vm.NativeSid(model), vm.NativeSid(model)
    sid_crosscheck.replay(a, schedule)
    sid_crosscheck.replay(b, schedule)
    end = schedule[-1][1] + 10
    assert a.state_bytes(end) == b.state_bytes(end)
    b.write(end, 0x0F, 0x99)
    assert a.state_bytes(end + 1) != b.state_bytes(end + 1)
    assert len(a.state_bytes(end + 1)) > 200


@native
def test_state_bytes_hold_the_bus_relative_to_the_cycle():
    a, b = vm.NativeSid("6581", print), vm.NativeSid("6581", print)
    a.write(100, 0x00, 0x42)
    b.write(1100, 0x00, 0x42)
    assert a.state_bytes(150) == b.state_bytes(1150)
    assert a.state_bytes(100 + 0x1D00) == b.state_bytes(1100 + 0x1D00)
    assert a.state_bytes(100 + 0x1D00)[1] == 0
    py = PyNativeSid("6581", print)
    py.write(100, 0x00, 0x42)
    assert py.state_bytes(150) == a.state_bytes(150)
    with pytest.raises(NotImplementedError):
        PyNativeSid("6581").state_bytes(0)


def test_resid_chip_queue():
    chip = ResidChip("8580")
    chip.write(3, 0x2F, 1)
    assert chip.queue == [(3, 0x0F, 1)]
    chip.read(10, 0x1B)
    assert chip.queue == []


@native
@pytest.mark.parametrize("model", MODELS)
def test_a_monitor_peek_has_no_effect(model):
    """A machine peeked at every stop and one never peeked keep every saved form of
    their state, their clones and their reads alike; a peek is what a read would give.
    """

    def machine():
        m = Machine(sids={0xD400: vm.NativeSid(model)})
        place(m.ram, _PROGRAM.replace("LDX #$00", "again: LDX #$00"), 0x1000)
        m.reset(0x1000)
        return m

    def peek(m):
        return m._monitor_read(0, 0xD000, 0x1000, 3, False)

    rng = random.Random(1)
    peeked, plain = machine(), machine()
    for _ in range(40):
        cycle = peeked.cycle + rng.choice((1, 2, 3, 50, 900, 0x1D00, 70_000))
        for m in (peeked, plain):
            m.run(cycle)
        page = peek(peeked)
        assert peek(peeked) == page
        for reg in (*range(32), 0x3FB):
            assert page[0x400 + reg] == plain.clone().io_read(0xD400 + reg)
        fork = peeked.clone()
        lazy = plain.clone()
        assert fork.state_bytes() == peeked.state_bytes() == lazy.state_bytes()
        assert peeked.canonical_state() == plain.clone().canonical_state()
        assert peek(plain.restored(peeked.state_bytes())) == page
        fork.run(cycle + 5000)
        twin = plain.clone()
        twin.run(cycle + 5000)
        assert fork.digest() == twin.digest()
        if rng.random() < 0.3:
            reg = rng.choice((0x1B, 0x1C, 0x05))
            assert peeked.io_read(0xD400 + reg) == plain.io_read(0xD400 + reg)
        reg, value = rng.randrange(25), rng.randrange(256)
        for m in (peeked, plain):
            m.io_write(0xD400 + reg, value)
    assert peeked.ram[0x2000:0x2400] == plain.ram[0x2000:0x2400]
    assert peeked.digest() == plain.digest()


def test_a_bus_value_halved_to_no_time_stays(sid_cls):
    sid = sid_cls("6581", print)
    sid.write(0, 0, 0xAB)
    last = BUS_TTL["6581"] - 1
    assert sid.read(last, 0) == 0xAB
    assert sid.state_bytes(last + 9) == bytes((0, 0xAB)) + bytes(8)
    assert sid.read(last + 9, 0) == 0xAB
