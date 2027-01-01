"""retrochipmap's C64 read model against the emulated chips: every read a random program
makes lies in the model's set for the state the program's writes leave."""

from __future__ import annotations

import random

import pytest
from retrochipmap import State, c64, machine

from vagrant_moses import machine as vm

pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="needs the native machine")

MODEL = machine("c64").spaces["memory"].devices
ORG, OUT = 0x1000, 0x3000
#: CPU cycles of the instructions the programs use; an absolute access is in the last.
LDA_IMM, ABS, NOP = 2, 4, 2
SIDS = ("6581", "8580")

SID_CTRL = [
    w | t for w in (0x10, 0x20, 0x40, 0x80, 0x30, 0x00) for t in (0, 0x08, 0x04, 0x0C)
]
#: ``(address, values)`` a program writes, ``None`` for any byte.
WRITES = (
    [(c64.SID_BASE + r, None) for r in (0x0E, 0x0F, 0x10, 0x11, 0x2E)]
    + [(c64.SID_BASE + r, SID_CTRL) for r in (0x12, 0x32)]
    + [(c64.VIC_BASE + r, None) for r in range(0x2F) if r not in (0x19, 0x1E, 0x1F)]
    + [
        (c64.VIC_SPENA, [0, 0xFF]),
        (c64.VIC_SCROLY, [0x1B, 0x0B, 0x9B]),
        (c64.VIC_IRQMSK, [0, 1]),
    ]
    + [(c64.CIA1_BASE + r, None) for r in range(2, 8)]
    + [
        (c64.CIA1_CRA, [0x01, 0x11, 0x09, 0x21, 0]),
        (c64.CIA1_CRB, [0x01, 0x11, 0x41, 0]),
        (c64.CIA1_ICR, [0x7F, 0x81, 0x01, 0x82]),
        (c64.CIA2_ICR, [0x7F, 0x01]),
    ]
    + [(c64.CIA2_BASE + r, None) for r in (2, 3, 0x0E, 0x0F)]
    + [(c64.COLOUR_RAM + r, None) for r in (0, 1, 0x3E7)]
    + [(c64.CPU_DDR, None), (c64.CPU_PORT, [0x35, 0x36, 0x37, 0x07, 0x05])]
)
READS = sorted(
    set(
        MODEL.described([(c64.VIC_BASE, c64.SID_END), (c64.CIA1_BASE, c64.CIA2_END)])
    ).difference([c64.CIA2_PRB])
    | {c64.SID_OSC3, c64.SID_OSC3 + c64.SID_SIZE}
    | {c64.CPU_DDR, c64.CPU_PORT, c64.COLOUR_RAM, c64.COLOUR_RAM + 1}
)


class Code:
    """A program after ``SEI``: its bytes and, by CPU cycle, its device accesses ``ops``,
    ``(write, address, value written or address the read is stored at, cycle)``."""

    def __init__(self):
        self.code, self.ops, self.t = [0x78], [], 2

    def write(self, addr, value):
        """``LDA #value``, ``STA addr``."""
        self.code += [0xA9, value, 0x8D, addr & 0xFF, addr >> 8]
        self.t += LDA_IMM + ABS
        self.ops.append((True, addr, value, self.t - 1))

    def read(self, addr, out):
        """``LDA addr``, ``STA out``."""
        self.code += [0xAD, addr & 0xFF, addr >> 8, 0x8D, out & 0xFF, out >> 8]
        self.ops.append((False, addr, out, self.t + ABS - 1))
        self.t += 2 * ABS

    def wait(self, nops):
        """``nops`` times ``NOP``."""
        self.code += [0xEA] * nops
        self.t += NOP * nops

    def run(self, model, ntsc):
        """RAM after the program, ending in a jump to itself, ran with a SID ``model``."""
        m = vm.Machine(ntsc=ntsc, sids={c64.SID_BASE: vm.NativeSid(model)})
        end = ORG + len(self.code)
        image = bytes([*self.code, 0x4C, end & 0xFF, end >> 8])
        m.ram[ORG : ORG + len(image)] = image
        m.run(m.reset(ORG) + 8 * self.t + 2000)
        return m.ram

    def answers(self, ram):
        """The size of the model's set for each read, whose value in ``ram`` it must hold."""
        state, sizes = State(MODEL), []
        for write, addr, v, at in self.ops:
            if write:
                state.write(addr, v, at)
                continue
            want = state.read(addr, at)
            assert ram[v] in want, (hex(addr), ram[v], sorted(want)[:8])
            sizes.append(len(want))
        return sizes


def program(rng, n):
    """``n`` random writes, reads (each stored to ``OUT`` on) and waits."""
    code = Code()
    for k in range(n):
        pick = rng.random()
        if pick < 0.45:
            addr, values = rng.choice(WRITES)
            code.write(addr, rng.choice(values) if values else rng.randrange(256))
        elif pick < 0.85:
            code.read(rng.choice(READS), OUT + k)
        else:
            code.wait(rng.randrange(1, 12))
    return code


def voice3(rng):
    """The VIC's display and sprites set at random, voice 3's frequency written, its
    oscillator held by the test bit and released to a waveform, then reads of its output
    between waits and writes."""
    code = Code()
    code.write(c64.VIC_SCROLY, rng.choice([0x1B, 0x0B, 0x13]))
    code.write(c64.VIC_SPENA, rng.choice([0, 0xFF]))
    for i in range(8):
        code.write(c64.VIC_SP0Y + 2 * i, rng.randrange(256))
    freq = c64.SID_V_FREQ_LO + 2 * c64.SID_VOICE_STRIDE
    ctrl = c64.SID_V_CTRL + 2 * c64.SID_VOICE_STRIDE
    code.write(freq, rng.randrange(256))
    code.write(freq + 1, rng.choice([0xFF, 0x80, 0x10, 1, 0]))
    wave = rng.choice([0x10, 0x20, 0x40, 0x14, 0x12, 0x30])
    code.write(ctrl, wave | c64.SID_V_TEST | rng.choice([0, 1]))
    code.write(ctrl, wave | rng.choice([0, 1]))
    for k in range(rng.randrange(1, 6)):
        code.wait(rng.choice([0, 0, 1, 3, 10, 40]))
        if rng.random() < 0.1:
            code.write(*rng.choice([(freq, rng.randrange(256)), (ctrl, wave)]))
        code.read(c64.SID_OSC3, OUT + k)
    return code


@pytest.mark.parametrize("ntsc", [False, True], ids=["pal", "ntsc"])
@pytest.mark.parametrize("model", SIDS)
def test_emulated_reads_lie_in_the_models_sets(model, ntsc):
    """Each read of a random program of writes, reads and waits lies in the set the model
    gives for the state the writes before it leave, at its CPU cycle."""
    rng = random.Random(f"{model}{ntsc}")
    sizes = []
    for _ in range(60):
        code = program(rng, 40)
        sizes += code.answers(code.run(model, ntsc))
    assert min(sizes) == 1 and max(sizes) == 256


@pytest.mark.timeout(120)
@pytest.mark.parametrize("model", SIDS)
def test_released_oscillator_reads_lie_in_the_models_sets(model):
    """Voice 3 released from the test bit under the VIC's DMA reads values in the model's
    sets, most of them a few values."""
    rng = random.Random(model)
    sizes = []
    for _ in range(300):
        code = voice3(rng)
        sizes += code.answers(code.run(model, rng.random() < 0.5))
    assert sum(size < 256 for size in sizes) > 300


@pytest.mark.parametrize("model,want", [("6581", 3), ("8580", 2)])
def test_released_sawtooth_reads_a_few_values_either_model(model, want):
    """Voice 3's sawtooth released from the test bit at full frequency reads a few values,
    the 6581's and the 8580's both among them; with time unknown it reads any."""
    code = Code()
    for addr, value in ((0xD40E, 0xFF), (0xD40F, 0xFF), (0xD412, 0xFF), (0xD412, 0x20)):
        code.write(addr, value)
    code.read(c64.SID_OSC3, OUT)
    assert code.run(model, False)[OUT] == want
    state = State(MODEL)
    for _, addr, value, at in code.ops[:-1]:
        state.write(addr, value, at)
    got = state.read(c64.SID_OSC3, code.ops[-1][3])
    assert want in got and 2 < len(got) < 256
    state.wait()
    assert state.read(c64.SID_OSC3, code.t) == frozenset(range(256))
