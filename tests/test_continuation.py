"""Differential continuation across native mid-instruction and device snapshots."""

import pytest
from jennings import acme

from cartgen import bank, crt
from test_drive_steps import _stepper
from vagrant_moses import cartridge, machine

pytestmark = pytest.mark.skipif(not machine.NATIVE, reason="native machine required")


def _source(ntsc=False):
    m = machine.Machine(ntsc=ntsc, reu=128, sids={0xD400: machine.NativeSid("6581")})
    m.attach_cartridge(
        crt(cartridge.MAGIC_DESK, [(0, 0x8000, bank(1)), (1, 0x8000, bank(42))])
    )
    m.insert_tape([800, 1600, 3200])
    code, _ = acme.assemble("""*=$1000
 sei
 lda #1
 sta $de00
 lda #$17
 sta $01
 lda #$40
 sta $df07
 lda #0
 sta $df08
 lda #$91
 sta $df01
loop inc $0200
 lda $8000
 sta $d400
 lda $dc04
 sta $0400
 jmp loop
""")
    m.ram[0x1000 : 0x1000 + len(code)] = code
    m.reset(0x1000)
    m.reu.ram[:64] = bytes(range(64))
    m.tape_play()
    m.schedule_inputs(
        [(m.cycle + 500, "key", 2, 3, True), (m.cycle + 953, "joy", 1, 4)]
    )
    return m


def _compare(m, template, count):
    raw = m.state_bytes()
    original = template.digest()
    fresh = template.restored(raw)
    assert template.digest() == original
    assert m.digest() == fresh.digest()
    for delta in (1, 3, 13, count):
        m.run(m.cycle + delta)
        fresh.run(fresh.cycle + delta)
        assert m.cycle == fresh.cycle and m.digest() == fresh.digest()
    return fresh


@pytest.mark.parametrize("ntsc", [False, True])
@pytest.mark.parametrize("cycles", [1, 38, 120, 899])
def test_mid_cycle(ntsc, cycles):
    m = _source(ntsc)
    m.run(m.cycle + cycles)
    fresh = _compare(m, _source(ntsc), 20000)
    assert m.tape_position == fresh.tape_position
    assert m.ram[0x20:0x40] == bytes(range(32, 64))
    assert fresh.ram[0x200] == m.ram[0x200]


def test_drive_clock():
    m = _stepper()
    m.run(m.cycle + 1234)
    fresh = _compare(m, _stepper(), 2000)
    assert m.drive_cpu(8) == fresh.drive_cpu(8)


def test_rejects_mismatch():
    m = _source()
    raw = m.state_bytes()
    for broken in (b"", raw[:-1], raw + b"!", raw[:100] + b"X" + raw[101:]):
        with pytest.raises(ValueError, match="checksum"):
            m.restored(broken)
    for other in (_source(True), machine.Machine()):
        with pytest.raises(ValueError, match="mismatch"):
            other.restored(raw)
