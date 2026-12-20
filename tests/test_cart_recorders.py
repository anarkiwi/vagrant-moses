"""Cartridge selection at fetch, load and store boundaries."""

import pytest

from vagrant_moses import cartridge, smc
from vagrant_moses.machine import Machine, NATIVE
from asm import place
from cartgen import bank, crt

pytestmark = pytest.mark.skipif(not NATIVE, reason="native recorders required")


def test_bank_identity_across_recorders():
    banks = [(i, 0x8000, bank(0x40 + i, code=b"\xea\x60")) for i in range(4)]
    m = Machine(backend="native")
    m.attach_cartridge(crt(cartridge.MAGIC_DESK, banks))
    place(
        m.ram,
        """
        SEI
        LDX #2
        STX $DE00
        JSR $8000
        LDA $8100
        PHA
        LDX #3
        STX $DE00
        PLA
        STA $C000
        JSR $8000
        LDA #$83
        STA $DE00
idle:   JMP idle
    """,
        0x1000,
    )
    start = m.reset(0x1000)
    rec = smc.Recorder(m, bytes(m.ram))
    tr = smc.Tracer(rec, smc.trace_table(), 0xFFFF, (0xD000, 0xE000))
    rec.begin()
    tr.phase(tr.CALL, m.mpu.sp)
    m.copies_arm()
    m.profile_segments(max_insns=1)
    m.run(start + 200)
    banks = dict(tr.facts().banks)
    mappings = [cartridge.mapping(v) for v in banks[0x8000]]
    assert mappings == [cartridge.Mapping(7, i, True, False, False) for i in (2, 3)]
    assert any(not cartridge.mapping(v).exrom for row in banks.values() for v in row)
    copy = next(c for c in m.copies() if c.dst == 0xC000)
    assert (copy.src, copy.src_chip, copy.src_bank, m.ram[0xC000]) == (
        0x8100,
        "roml",
        2,
        0x42,
    )
    assert copy.dst_bank is None
    assert cartridge.mapping(copy.dst_mapping) == mappings[1]
    rows = [r for r in m.segment_profile(top=100)["top"] if r["pc"] == 0x8000]
    assert [row["bank"] for row in rows] == [2, 3]
    assert [cartridge.mapping(row["mapping"]) for row in rows] == mappings
    assert cartridge.mapping(7) is None


def test_ultimax_copy_across_windows():
    m = Machine(backend="native")
    high = bank(0x55, code=bytes.fromhex("ad 00 e1 8d 00 81 4c 06 e0"))
    m.attach_cartridge(
        crt(
            cartridge.NORMAL,
            [(0, 0x8000, bank(0xAA)), (0, 0xE000, high)],
            exrom=1,
            game=0,
        )
    )
    m.reset(0xE000, 0)
    m.copies_arm()
    m.run(100)
    copy = m.copies()[0]
    assert (copy.src_chip, copy.src_bank, copy.chip, copy.dst_bank) == (
        "romh",
        0,
        "roml",
        0,
    )
    assert cartridge.mapping(copy.dst_mapping) == cartridge.Mapping(
        7, 0, False, True, False
    )
