"""Machine.digest: the canonical state on both backends, clones, divergence and the cycle."""

from __future__ import annotations

import random
import timeit

import pytest

from vagrant_moses import digest as dg
from vagrant_moses import machine as vm
from vagrant_moses import memmap as mm
from vagrant_moses.machine import Machine, boot_cycle

pytest.importorskip("jennings")

# pylint: disable=wrong-import-position
import machine_diff as md
from asm import place, timer_irq
from backends import BACKENDS

native = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")
ORG = 0x1000
BUSY = f"""
  SEI
  LDA #$7F
  STA $DC0D
{timer_irq(0x0200)}  LDA #$01
  STA $D01A
  LDA #$80
  STA $D012
  CLI
spin: INC $C000
  LDA $DC01
  STA $C001
  JMP spin
"""


def _busy(backend, **kwargs):
    m = Machine(backend=backend, **kwargs)
    place(m.ram, BUSY, ORG)
    m.reset(ORG)
    m.run(m.t + 20_000)
    return m


@native
@pytest.mark.parametrize("size", [0, 1, 15, 16, 17, 31, 32, 33, 1000, 0x10000 + 7])
def test_the_python_hash_is_the_native_one(size):
    data = random.Random(size).randbytes(size)
    native_hash = vm._core.Machine.digest_bytes(
        data
    )  # pylint: disable=protected-access
    assert dg.hash_bytes(data) == native_hash and len(native_hash) == 16


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_digest_hashes_the_canonical_state(backend):
    m = _busy(backend, reu=128)
    state = m.canonical_state()
    assert m.digest() == Machine.digest_bytes(state)
    assert state[0] == dg.VERSION and len(state) % 16 == 0
    assert state.endswith(bytes(m.colour) + bytes(m.ram))


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_clone_digests_equal_and_diverges_on_any_change(backend):
    m = _busy(backend)
    base = m.digest()
    assert m.clone().digest() == base and m.digest() == base
    changes = {
        "key": lambda c: c.set_key(1, 2, True),
        "joystick": lambda c: c.set_joystick(2, 1),
        "cia timer latch": lambda c: c.io_write(0xDC06, 0x34),
        "cia2 register": lambda c: c.io_write(0xDD02, 0x3F),
        "vic register": lambda c: c.io_write(0xD020, 5),
        "colour": lambda c: c.io_write(0xD800, 7),
        "scheduled input": lambda c: c.schedule_inputs([(c.t + 500, "joy", 1, 2)]),
        "ram byte": lambda c: c.ram.__setitem__(0x2000, c.ram[0x2000] ^ 1),
        "register": lambda c: setattr(c.mpu, "x", c.mpu.x ^ 1),
    }
    seen = {base}
    for name, change in changes.items():
        c = m.clone()
        change(c)
        got = c.digest()
        assert got not in seen, name
        seen.add(got)
    a, b = m.clone(), m.clone()
    b.ram[0xC000] ^= 0x40
    a.run(m.t + 5000)
    b.run(m.t + 5000)
    assert a.digest() != b.digest()


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_scheduled_input_counts_from_now(backend):
    m = _busy(backend)
    a, b = m.clone(), m.clone()
    a.schedule_inputs([(m.t + 100, "key", 0, 1, True)])
    b.schedule_inputs([(m.t + 101, "key", 0, 1, True)])
    c = m.clone()
    c.schedule_inputs([(m.t - 5, "key", 0, 1, True)])
    d = m.clone()
    d.schedule_inputs([(m.t, "key", 0, 1, True)])
    assert a.digest() != b.digest() and c.digest() == d.digest()


@pytest.mark.parametrize("backend", BACKENDS)
def test_taking_a_digest_changes_nothing(backend):
    a, b = _busy(backend), _busy(backend)
    for _ in range(40):
        a.digest()
        a.canonical_state()
        a.run(a.t + 997)
    b.run(a.t)
    assert md.state(a) == md.state(b) and a.digest() == b.digest()


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_absolute_cycle_is_left_out(backend):
    """Machines a whole number of frames apart behave alike and digest equal; a cycle
    apart they differ in the beam and digest differently."""
    frame = mm.PAL.lines * mm.PAL.cycles_per_line
    runs = []
    for shift in (0, frame, 3 * frame, 1):
        m = Machine(backend=backend)
        place(m.ram, BUSY, ORG)
        start = m.reset(ORG, boot_cycle(False) + shift)
        digests = []
        for _ in range(4):
            m.run(m.t + 9_000)
            digests.append(m.digest())
        runs.append((digests, bytes(m.ram), m.t - start))
    assert runs[0] == runs[1] == runs[2]
    assert runs[3][0][0] != runs[0][0][0]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("logged", [False, True])
def test_both_backends_build_the_same_canonical_state(seed, logged):
    assert md.digest_divergence(seed, 200_000, logged) is None


@native
def test_digest_timing_is_reported(record_property):
    """Native digest cost, reported (``-rP``) and recorded, not asserted."""
    for reu in (None, 512):
        m = Machine(backend="native", reu=reu)
        m.reset(ORG)
        n = 2000
        each = timeit.timeit(m.digest, number=n) / n
        record_property(f"digest_us_reu_{reu}", round(each * 1e6, 2))
        print(f"native digest, REU {reu}: {each * 1e6:.2f} us")
