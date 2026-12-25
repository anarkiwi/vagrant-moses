"""kernal.boot, load_prg and type on a Machine: BASIC's pointers, the keyboard buffer and keys."""

from __future__ import annotations

import pytest

from vagrant_moses import inputs, kernal
from vagrant_moses.kernal import (
    ARYTAB,
    EAL,
    FRETOP,
    KEYD,
    MEMSIZ,
    NDX,
    READY,
    STREND,
    TXTTAB,
    VARTAB,
    KernalHostError,
)
from vagrant_moses.machine import Machine
from vagrant_moses.monitor import EmuMon
from vagrant_moses.program import Program, R

pytest.importorskip("jennings")

# pylint: disable=wrong-import-position
from asm import basic
from backends import BACKENDS

MARK = 0xC000
UNSHIFTED_TABLE, SHIFTED_TABLE = 0xEB81, 0xEBC2


def _word(ram, at):
    return ram[at] | ram[at + 1] << 8


def _stub(value):
    """``10 POKE 49152,value`` at ``$0801`` as a PRG, its link pointer broken."""
    body = bytearray(basic((10, b"\x97 49152," + str(value).encode())))
    body[0:2] = b"\x00\x09"
    return b"\x01\x08" + bytes(body)


def test_place_prg_wraps_and_returns_load_s_end():
    mem = bytearray(0x10000)

    def store(addr, data):
        mem[addr : addr + len(data)] = data

    assert kernal.place_prg(store, b"\xfe\xff\x01\x02\x03") == (0xFFFE, 0x0001)
    assert mem[0xFFFE:] == b"\x01\x02" and mem[0] == 3
    assert kernal.place_prg(store, b"\x00\x10\x09", start=0x2000) == (0x2000, 0x2001)
    assert mem[0x2000] == 9 and mem[0x1000] == 0
    with pytest.raises(ValueError):
        kernal.place_prg(store, b"\x01")


def test_link_lines_relinks_as_linkprg():
    ram = bytearray(0x10000)
    ram[TXTTAB], ram[TXTTAB + 1] = 0x01, 0x08
    good = basic((10, b"\x99 1"), (20, b"\x80"))
    second = good[0] | good[1] << 8
    broken = bytearray(good)
    broken[0:2] = broken[second - 0x0801 : second - 0x0800 + 1] = b"\x55\x55"
    ram[0x0801 : 0x0801 + len(good)] = broken
    kernal.link_lines(ram)
    assert ram[0x0801 : 0x0801 + len(good)] == good
    ram[0x0801:0x0901] = bytes([1]) * 0x100
    kernal.link_lines(ram)
    assert ram[0x0801] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_load_prg_sets_the_pointers_basic_sets(backend):
    m = Machine(backend=backend)
    m.ram[TXTTAB : TXTTAB + 2] = b"\x01\x08"
    m.ram[MEMSIZ : MEMSIZ + 2] = b"\x00\xa0"
    prg = _stub(42)
    end = kernal.load_prg(m, prg)
    assert end == 0x0801 + len(prg) - 2
    for at in (EAL, VARTAB, ARYTAB, STREND):
        assert _word(m.ram, at) == end
    assert _word(m.ram, FRETOP) == 0xA000
    assert bytes(m.ram[0x0801:end]) == basic((10, b"\x97 49152,42"))


def test_petscii_and_key_events():
    assert inputs.petscii("run\n") == b"RUN\r" == inputs.petscii(b"RUN\r")
    assert inputs.PETSCII_KEYS[ord("A")] == (1, 2, False)
    assert inputs.PETSCII_KEYS[0xC1] == (1, 2, True)
    assert inputs.PETSCII_KEYS[ord("0")] == (4, 3, False)
    for bad in ("{", "é", b"\x00"):
        with pytest.raises(ValueError):
            inputs.petscii(bad)
    assert inputs.key_events(b'A"', 10, 5, 7) == [
        (10, "key", 1, 2, True),
        (15, "key", 1, 2, False),
        (22, "key", 1, 7, True),
        (22, "key", 7, 3, True),
        (27, "key", 1, 7, False),
        (27, "key", 7, 3, False),
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_type_fills_the_buffer_or_schedules_keys(backend):
    m = Machine(backend=backend)
    m.reset(0x1000)
    m.ram[NDX] = 2
    assert kernal.type(m, "ab") == m.cycle
    assert m.ram[NDX] == 4 and bytes(m.ram[KEYD + 2 : KEYD + 4]) == b"AB"
    end = kernal.type_text(m, "x" * 7, hold=100)
    assert m.ram[NDX] == 4 and len(m.inputs) == 14
    assert m.inputs[0][0] == m.cycle and end == m.inputs[-1][0] == m.cycle + 1300
    again = kernal.type(m, "!")
    assert again == end + 4 * kernal.jiffy(m)
    assert [e[2:4] for e in m.inputs[-4:]] == [(1, 7), (7, 0), (1, 7), (7, 0)]


@pytest.mark.roms
def test_the_key_tables_are_the_kernal_s(real):
    rom = real[0xE000]
    for table, at in (
        (inputs.UNSHIFTED, UNSHIFTED_TABLE),
        (inputs.SHIFTED, SHIFTED_TABLE),
    ):
        got = rom[at - 0xE000 : at - 0xE000 + 64]
        for row, codes in enumerate(table):
            for col, code in enumerate(codes):
                if code is not None:
                    assert got[row * 8 + col] == code, (row, col)


def _until_marked(m, value, budget):
    p = Program(budget).label("w").run_to(READY, leave=True).ldr(R[0], MARK)
    return m.run_program(p.bne(R[0], value, "w"))


@pytest.mark.roms
@pytest.mark.parametrize("backend", BACKENDS)
def test_boot_load_and_run(real, backend):
    m = kernal.boot(Machine(roms=real, backend=backend))
    assert m.mpu.pc == READY
    kernal.load_prg(m, _stub(42))
    kernal.type(m, "RUN\r")
    assert _until_marked(m, 42, 2_000_000).reached
    with pytest.raises(KernalHostError):
        kernal.boot(Machine(roms=real, backend=backend), budget=1000)


@pytest.mark.roms
def test_long_text_is_typed_through_the_keyboard(real):
    m = kernal.boot(Machine(roms=real))
    text = '10 POKE 49152,7:REM SHIFTED "Q"\rRUN\r'
    end = kernal.type(m, text)
    assert len(m.inputs) == 2 * len(text) + 4
    o = _until_marked(m, 7, end - m.cycle + 2_000_000)
    assert o.reached and m.ram[MARK] == 7 and len(m.inputs) <= 1


def test_call_registers_cover_the_jump_table():
    calls = kernal.CALL_REGISTERS
    assert list(calls) == list(kernal.JUMP_TABLE.values())
    assert calls[0xFFD2] == (frozenset("A"), frozenset("A"))
    assert all(r <= set("AXY") for call in calls.values() for r in call)


@pytest.mark.roms
def test_the_rom_keeps_the_registers_a_call_does_not_write(real):
    """Each routine but TKSA, which waits for a talker, with RETURN typed, no file open
    and no device on the bus. An error return of CHKIN or CHKOUT also changes Y
    (``docs/c64.md``, KERNAL I/O). Carry set has VECTOR, MEMTOP, MEMBOT and PLOT read out,
    and no IRQ goes through the vectors RAMTAS clears."""
    booted = kernal.boot(Machine(roms=real, backend="native"))
    kernal.type(booted, "\r")
    beyond = {}
    for name, addr in kernal.JUMP_TABLE.items():
        if name == "TKSA":
            continue
        changed = set()
        for value in (0x5A, 0xC3):
            m = booted.clone()
            call = b"\x78\x38\x20" + addr.to_bytes(2, "little")  # SEI, SEC, JSR
            m.ram[MARK : MARK + 5] = call
            m.mpu.a = m.mpu.x = m.mpu.y = value
            m.mpu.pc = MARK
            EmuMon(m).run_until_pc(MARK + 5, 10)
            changed |= {r for r in "AXY" if getattr(m.mpu, r.lower()) != value}
        if extra := changed - kernal.CALL_REGISTERS[addr].writes:
            beyond[name] = extra
    assert beyond == {"CHKIN": {"Y"}, "CHKOUT": {"Y"}}
