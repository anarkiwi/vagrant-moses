"""Cartridges on the expansion port: the CRT format, the PLA's EXROM/GAME mapping, bank
switching, cartridge RAM and the freezer, on original images (``docs/devices.md``,
Cartridges)."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import cartridge as vc
from vagrant_moses import kernal
from vagrant_moses import machine as vm
from vagrant_moses.machine import Machine

from asm import assemble, place
from cartgen import BANK, bank, cbm80, crt, vectors
from test_drive_stops import _counter

native = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")

ORG = 0x0800
QUIET = "  SEI\n  LDA #$7F\n  STA $DC0D\n  STA $DD0D\n  LDA $DC0D\n  LDA $DD0D\n"
DONE = "done: JMP done\n"


def _run(cart, src, cycles=20_000, ram=None):
    """A ROM-less native machine with ``cart`` attached running ``src`` at :data:`ORG`."""
    m = Machine(backend="native")
    m.attach_cartridge(cart)
    for addr, value in (ram or {}).items():
        m.ram[addr] = value
    place(m.ram, QUIET + src + DONE, ORG)
    m.reset(ORG)
    m.run(m.cycle + cycles)
    return m


def _basic_a000() -> int:
    return Machine(backend="native")[0xA000]


# The CRT format.


def test_crt_round_trips_and_keeps_its_fields():
    chips = (
        vc.Chip(vc.ROM, 0, 0x8000, bytes(range(256)) * 32),
        vc.Chip(vc.FLASH, 1, 0xA000, b"\x01" * BANK),
    )
    cart = vc.Cartridge(vc.EASYFLASH, 1, 0, "ORIGINAL", chips, 0x0101, 2)
    data = vc.write_crt(cart)
    assert data[:16] == vc.SIGNATURE and len(data) == 0x40 + 2 * (0x10 + BANK)
    assert vc.read_crt(data) == cart
    assert vc.read_crt(bytearray(data)) == cart
    assert vc.cartridge_of(cart) is cart and vc.cartridge_of(data) == cart


def test_crt_ram_chips_carry_no_bytes_and_long_packets_are_skipped():
    data = bytearray(
        vc.write_crt(
            vc.Cartridge(1, 0, 1, "", (vc.Chip(vc.RAM, 0, 0x8000, b"\0" * 16),))
        )
    )
    assert vc.read_crt(data).chips == (vc.Chip(vc.RAM, 0, 0x8000, b""),)
    data[0x44:0x48] = (0x10 + 16 + 4).to_bytes(4, "big")
    data += b"\xee" * 4
    assert len(vc.read_crt(data).chips) == 1


@pytest.mark.parametrize(
    "mangle, why",
    [
        (lambda d: b"C64 CARTRIDGX   " + d[16:], "not a CRT"),
        (lambda d: d[:0x20], "outside the data"),
        (lambda d: d[:0x10] + (0x30).to_bytes(4, "big") + d[0x14:], "header"),
        (lambda d: d[:0x10] + (0x9999).to_bytes(4, "big") + d[0x14:], "header"),
        (lambda d: d + b"CHI", "outside the data"),
        (lambda d: d + b"CHOP" + bytes(12), "chip.magic"),
        (lambda d: d[:-1], "truncated CHIP packet"),
        (lambda d: d[:0x44] + bytes(4) + d[0x48:], "truncated CHIP packet"),
    ],
)
def test_crt_damage_is_refused(mangle, why):
    good = crt(vc.NORMAL, [(0, 0x8000, bank(0))])
    with pytest.raises(vc.CrtError, match=why):
        vc.read_crt(mangle(good))


@native
def test_unsupported_types_and_bad_chips_are_refused():
    m = Machine(backend="native")
    with pytest.raises(vc.CrtError, match="type 3"):
        m.attach_cartridge(crt(3, [(0, 0x8000, bank(0))]))
    with pytest.raises(ValueError, match="chip at"):
        m.attach_cartridge(crt(vc.NORMAL, [(0, 0x9000, bank(0))]))
    with pytest.raises(ValueError, match="no ROM"):
        m.attach_cartridge(vc.Cartridge(0, 0, 1, "", ()))
    assert m.cart_state() is None
    with pytest.raises(ValueError, match="no cartridge"):
        m.cart_bank("roml", 0)
    with pytest.raises(ValueError, match="freeze"):
        m.cartridge_freeze()


def test_the_python_machine_has_no_cartridge_port():
    m = Machine(backend="python")
    with pytest.raises(NotImplementedError):
        m.attach_cartridge(b"")
    with pytest.raises(NotImplementedError):
        m.cartridge_freeze()
    m.detach_cartridge()
    assert m.cart_state() is None


# Normal cartridges: the PLA's 8K, 16K and Ultimax maps.


@native
def test_8k_maps_roml_with_loram_and_hiram_and_writes_reach_ram():
    src = """
  LDA $8000
  STA $0400
  LDA #$36
  STA $01
  LDA $8000
  STA $0401
  LDA #$37
  STA $01
  LDA #$99
  STA $8001
  LDA $A000
  STA $0402
"""
    m = _run(crt(vc.NORMAL, [(0, 0x8000, bank(0x81))]), src, ram={0x8000: 0x55})
    assert bytes(m.ram[0x400:0x403]) == bytes([0x81, 0x55, _basic_a000()])
    assert m.ram[0x8001] == 0x99 and m[0x8001] == 0x81
    assert m.pages[8] is None and m.pages[0xA] is not None
    state = m.cart_state()
    assert (state["mode"], state["exrom"], state["game"], state["bank"]) == (
        "8k",
        0,
        1,
        0,
    )
    assert m.cart_bank("roml", 0) == bank(0x81)
    with pytest.raises(ValueError, match="romh bank 1"):
        m.cart_bank("romh", 1)


@native
def test_16k_maps_romh_with_hiram_and_keeps_io_with_loram():
    src = """
  LDA $A000
  STA $0400
  LDA #$36
  STA $01
  LDA $8000
  STA $0401
  LDA $A000
  STA $0402
  LDA #$03
  STA $D020
  LDA #$35
  STA $01
  LDA $A000
  STA $0403
  LDA $D020
  AND #$0F
  STA $0404
  LDA #$37
  STA $01
"""
    image = bank(0x81) + bank(0xA1)
    ram = {0x8000: 0x55, 0xA000: 0x66, 0xD020: 0x77}
    m = _run(crt(vc.NORMAL, [(0, 0x8000, image)], game=0), src, ram=ram)
    assert bytes(m.ram[0x400:0x405]) == bytes([0xA1, 0x55, 0xA1, 0x66, 0x03])
    assert m.cart_state()["mode"] == "16k"
    assert m.cart_bank("romh", 0) == bank(0xA1)


@native
def test_ultimax_boots_from_romh_and_leaves_most_pages_open():
    code, labels = assemble(
        f"""
start: LDA #$42
  STA $0400
  LDA $2000
  STA $0401
  LDA #$77
  STA $2000
  LDA $8000
  STA $0402
  LDA $C000
  STA $0403
{DONE}""",
        0xF000,
    )
    rom = vectors(bank(0xEA, 0x1000, 0, code), 0xF000, labels["start"], 0xF000)
    m = Machine(backend="native")
    m.attach_cartridge(crt(vc.NORMAL, [(0, 0xF000, rom)], exrom=1, game=0))
    m.ram[0x2000] = 0x33
    vector = m[0xFFFC] | m[0xFFFD] << 8
    assert vector == labels["start"] and m[0xE000] == m[0xF000] == 0xA9
    m.reset(vector)
    m.run(m.cycle + 5000)
    assert bytes(m.ram[0x400:0x404]) == bytes([0x42, 0xFF, 0xFF, 0xFF])
    assert m.ram[0x2000] == 0x33
    assert m.pages[1] is None and m.pages[0] is not None
    assert m.cart_state()["mode"] == "ultimax"


# Bank-switched types.


@native
def test_ocean_switches_both_windows_by_bank_number():
    chips = [(b, 0x8000 if b < 2 else 0xA000, bank(0x10 | b)) for b in range(4)]
    src = """
  LDX #$00
loop: TXA
  ORA #$80
  STA $DE00
  LDA $8000
  STA $0400,X
  LDA $A000
  STA $0410,X
  INX
  CPX #$04
  BNE loop
"""
    m = _run(crt(vc.OCEAN, chips), src)
    assert bytes(m.ram[0x400:0x404]) == bytes([0x10, 0x11, 0x12, 0x13])
    assert bytes(m.ram[0x410:0x414]) == bytes([0x10, 0x11, 0x12, 0x13])
    state = m.cart_state()
    assert (state["bank"], state["banks"], state["mode"], state["reg"]) == (
        3,
        4,
        "16k",
        0x83,
    )
    assert m.cart_bank("roml", 2) == m.cart_bank("romh", 2) == bank(0x12)


@native
def test_magic_desk_banks_and_bit_7_returns_the_ram():
    chips = [(b, 0x8000, bank(0x20 | b)) for b in range(8)]
    src = """
  LDX #$07
loop: STX $DE00
  LDA $8000
  STA $0400,X
  DEX
  BPL loop
  LDA #$80
  STA $DE00
  LDA $8000
  STA $0408
  LDA $A000
  STA $0409
"""
    m = _run(crt(vc.MAGIC_DESK, chips), src, ram={0x8000: 0x55})
    assert bytes(m.ram[0x400:0x408]) == bytes(range(0x20, 0x28))
    assert (m.ram[0x408], m.ram[0x409]) == (0x55, _basic_a000())
    state = m.cart_state()
    assert (state["mode"], state["enabled"], state["exrom"]) == ("off", False, 1)
    assert m.pages[8] is not None


def _easyflash(extra_roml=None):
    """Four EasyFlash banks: ROML ``$20|b``, ROMH ``$30|b``, bank 0's ROMH booting to
    :data:`ORG`, ``extra_roml`` ``(bank, offset, code)``."""
    boot, _ = assemble(f"  JMP ${ORG:04X}\n", 0xE000)
    chips = []
    for b in range(4):
        lo = bank(0x20 | b)
        if extra_roml and extra_roml[0] == b:
            lo[extra_roml[1] : extra_roml[1] + len(extra_roml[2])] = extra_roml[2]
        hi = bank(0x30 | b)
        if b == 0:
            hi = vectors(bank(0x30, BANK, 0, boot), 0xE000, 0xE000, 0xE000)
            hi[0x1000] = 0x30
        chips += [(b, 0x8000, lo), (b, 0xA000, hi)]
    return crt(vc.EASYFLASH, chips, exrom=1, game=0)


EF_SRC = """
  LDA #$5A
  STA $DF10
  LDA $DF10
  STA $0400
  LDX #$00
bl: STX $DE00
  LDA $8000
  STA $0410,X
  LDA $F000
  STA $0420,X
  INX
  CPX #$04
  BNE bl
  LDA #$77
  STA $2000
  LDA $2000
  STA $0401
  LDA #$07
  STA $DE02
  LDA $B000
  STA $0402
  LDA $2000
  STA $0403
  LDA #$06
  STA $DE02
  LDA $A000
  STA $0404
  LDA $8000
  STA $0405
  LDA #$04
  STA $DE02
  LDA $8000
  STA $0406
  LDA #$05
  STA $DE02
  LDA $F000
  STA $0407
"""


@native
def test_easyflash_boots_in_ultimax_switches_banks_modes_and_keeps_its_ram():
    m = Machine(backend="native")
    m.attach_cartridge(_easyflash())
    assert m.cart_state()["mode"] == "ultimax"
    vector = m[0xFFFC] | m[0xFFFD] << 8
    assert vector == 0xE000
    m.ram[0x2000], m.ram[0x8000] = 0x44, 0x55
    place(m.ram, QUIET + EF_SRC + DONE, ORG)
    m.reset(vector)
    m.run(m.cycle + 20_000)
    assert m.ram[0x400] == 0x5A and m.cart_bank("ram", 0)[0x10] == 0x5A
    assert bytes(m.ram[0x410:0x414]) == bytes([0x20, 0x21, 0x22, 0x23])
    assert bytes(m.ram[0x420:0x424]) == bytes([0x30, 0x31, 0x32, 0x33])
    assert bytes(m.ram[0x401:0x404]) == bytes([0xFF, 0x33, 0x44])
    assert bytes(m.ram[0x404:0x408]) == bytes([_basic_a000(), 0x23, 0x55, 0x33])
    state = m.cart_state()
    assert (state["bank"], state["ctrl"], state["mode"], state["ram_size"]) == (
        3,
        5,
        "ultimax",
        256,
    )


@native
def test_the_access_after_the_write_sees_the_new_bank():
    """``STA $DE00`` then ``LDA $8000``: the read's cycle already has the bank written on
    the cycle before it ended, and a watchpoint on it reports ROML and that bank."""
    m = Machine(backend="native")
    m.attach_cartridge(_easyflash())
    place(
        m.ram,
        QUIET
        + "  LDA #$07\n  STA $DE02\n  LDA #$02\n  STA $DE00\n  LDA $8000\n  STA $0400\n"
        + DONE,
        ORG,
    )
    m.reset(ORG)
    m.watchpoint(0x8000, 0x8000, "r")
    m.run(m.cycle + 2000)
    stop = m.last_stop
    assert (stop.reason, stop.chip, stop.bank, stop.value) == ("watch", "roml", 2, 0x22)
    m.run(m.cycle + 2000)
    assert m.ram[0x400] == 0x22


@native
def test_host_io_writes_and_peeks_reach_the_cartridge():
    m = Machine(backend="native")
    m.attach_cartridge(_easyflash())
    m.io_write(0xDE00, 2)
    m.io_write(0xDE02, 7)
    assert (m[0x8000], m[0xA000], m.cart_state()["bank"]) == (0x22, 0x32, 2)
    m.io_write(0xDF20, 0x66)
    assert m.io_read(0xDF20) == 0x66
    before = m.digest()
    m.io_write(0xDE00, 1)
    assert m.digest() != before
    m.detach_cartridge()
    assert m.cart_state() is None and m.pages[8] is not None


# Clones and stops inside banked code.

ROUTINE = 0x0100  # offset in ROML bank 3 of `LDA $A000; STA $0408; RTS`
CALL = """
  LDA #$07
  STA $DE02
  LDA #$03
  STA $DE00
loop: JSR $8100
  INC $0409
  JMP loop
"""


def _banked_machine():
    code, _ = assemble("  LDA $A000\n  STA $0408\n  RTS\n", 0x8100)
    m = Machine(backend="native")
    m.attach_cartridge(_easyflash((3, ROUTINE, code)))
    place(m.ram, QUIET + CALL, ORG)
    m.reset(ORG)
    return m


@native
def test_a_breakpoint_in_banked_code_reports_its_bank_and_a_clone_replays():
    m = _banked_machine()
    bp = m.breakpoint(0x8100)
    m.run(m.cycle + 5000)
    stop = m.last_stop
    assert (stop.reason, stop.pc, stop.bank) == ("break", 0x8100, 3)
    assert m.cart_state()["bank"] == 3
    twin = m.clone()
    assert twin.digest() == m.digest() and twin.cart_state() == m.cart_state()
    m.clear_breakpoint(bp)
    end = m.cycle + 30_000
    m.run(end)
    twin.run(end)
    assert twin.digest() == m.digest() and twin.ram[0x408] == m.ram[0x408] == 0x33
    assert m.ram[0x409] > 2


@native
def test_a_romh_watchpoint_reports_romh_and_the_bank():
    m = _banked_machine()
    m.watchpoint(0xA000, 0xA000, "r")
    m.run(m.cycle + 5000)
    stop = m.last_stop
    assert (stop.chip, stop.bank, stop.value) == ("romh", 3, 0x33)


@native
def test_a_ram_breakpoint_has_no_bank():
    m = _banked_machine()
    m.breakpoint(ORG)
    m.reset(ORG)
    m.run(m.cycle + 100)
    assert m.last_stop.bank is None


@native
def test_cartridge_and_drives_survive_a_clone():
    m = _banked_machine()
    m.attach_drive(8, "1541", None, rom=_counter(0x0400))
    m.run(m.cycle + 20_000)
    twin = m.clone()
    end = m.cycle + 50_000
    m.run(end)
    twin.run(end)
    assert twin.digest() == m.digest() and twin.cart_state() == m.cart_state()
    assert m.drive_read(8, 0x400, 1) == twin.drive_read(8, 0x400, 1)


# The Action Replay-style freezer.


def _freezer():
    """A 32K freezer: bank ``b`` filled with ``$40|b``; bank 0 holds a cold start at
    ``$8000`` and the freeze handler at ``$E100``, which counts the freeze, keeps a byte
    in its RAM, then returns through a trampoline it copies to ``$0340``."""
    handler, labels = assemble(
        """
nmi: PHA
  TXA
  PHA
  INC $0402
  LDA $8000
  STA $0403
  LDA $F000
  STA $0404
  LDA #$5A
  STA $8000
  LDX #$00
cp: LDA tramp,X
  STA $0340,X
  INX
  CPX #$09
  BNE cp
  JMP $0340
tramp: LDA #$40
  STA $DE00
  PLA
  TAX
  PLA
  RTI
""",
        0xE100,
    )
    assert labels["nmi"] == 0xE100
    rom = bytearray()
    for b in range(4):
        rom += bank(0x40 | b)
    rom[0x0100 : 0x0100 + len(handler)] = handler
    rom[0x1FFA:0x2000] = bytes([0x00, 0xE1] * 3)
    return crt(vc.ACTION_REPLAY, [(0, 0x8000, rom)])


AR_REGS = """
  LDA $9000
  STA $0400
  LDA #$08
  STA $DE00
  LDA $9000
  STA $0401
  LDA $DF00
  STA $0402
  LDA #$09
  STA $DE00
  LDA $B000
  STA $0403
  LDA #$20
  STA $DE00
  LDA #$66
  STA $8005
  LDA $8005
  STA $0404
  LDA #$67
  STA $DF05
  LDA #$00
  STA $DE00
  LDA $DF05
  STA $0405
  LDA #$06
  STA $DE00
  LDA $8005
  STA $0406
  LDA #$00
  STA $DE00
  LDA $8005
  STA $0407
"""


@native
def test_freezer_register_banks_ram_and_disable():
    m = _run(_freezer(), AR_REGS)
    assert bytes(m.ram[0x400:0x408]) == bytes(
        [0x40, 0x41, 0x41, 0x41, 0x66, 0x40, 0x66, 0x66]
    )
    ram = m.cart_bank("ram", 0)
    assert (ram[5], ram[0x1F05], len(ram)) == (0x66, 0x67, BANK)
    state = m.cart_state()
    assert (state["enabled"], state["mode"], state["reg"]) == (False, "off", 0x06)


@native
def test_freeze_enters_the_handler_in_ultimax_and_returns():
    m = _run(
        _freezer(),
        "main: INC $0400\n  JMP main\n",
        cycles=5000,
        ram={0x8000: 0x55, 0x402: 0},
    )
    assert m.cart_state()["mode"] == "8k"
    count = m.ram[0x400]
    m.breakpoint(0xE100)
    m.watchpoint(0xF000, 0xF000, "r")
    m.cartridge_freeze()
    assert m.cart_state()["freezing"] and m.cart_state()["nmi"]
    m.run(m.cycle + 200)
    stop = m.last_stop
    assert (stop.reason, stop.pc, stop.bank) == ("break", 0xE100, 0)
    state = m.cart_state()
    assert (state["mode"], state["ram"], state["freezing"], state["nmi"]) == (
        "ultimax",
        True,
        False,
        True,
    )
    twin = m.clone()
    m.run(m.cycle + 200)
    stop = m.last_stop
    assert (stop.reason, stop.chip, stop.bank, stop.value) == ("watch", "romh", 0, 0x40)
    end = m.cycle + 20_000
    for machine in (m, twin):
        while machine.cycle < end:
            machine.run(end)
    assert m.digest() == twin.digest()
    assert m.ram[0x402] == 1 and m.ram[0x403] == 0 and m.ram[0x404] == 0x40
    assert m.cart_bank("ram", 0)[0] == 0x5A and m.ram[0x8000] == 0x55
    state = m.cart_state()
    assert (state["mode"], state["ram"], state["nmi"]) == ("8k", False, False)
    assert m.ram[0x400] != count
    m.reset(ORG)
    assert m.cart_state()["reg"] == 0


@native
def test_freeze_reenables_a_disabled_freezer():
    m = _run(
        _freezer(),
        "  LDA #$06\n  STA $DE00\nmain: INC $0400\n  JMP main\n",
        cycles=5000,
        ram={0x402: 0},
    )
    assert not m.cart_state()["enabled"]
    m.cartridge_freeze()
    m.run(m.cycle + 20_000)
    assert m.ram[0x402] == 1 and m.cart_state()["enabled"]


# Real ROMs: the KERNAL's autostart.

AUTOSTART = """
  SEI
  LDX #$FF
  TXS
  LDA #$43
  STA $0400
  LDA $A000
  STA $0401
  LDA $8000
  STA $0402
"""


@pytest.mark.roms
@native
@pytest.mark.parametrize("size", [0x2000, 0x4000])
def test_the_kernal_autostarts_a_cbm80_cartridge(real, size):
    image = cbm80(AUTOSTART + DONE, size)
    if size == 0x4000:
        image[0x2000:] = bank(0xA1)
    m = Machine(roms=real, backend="native")
    m.attach_cartridge(
        crt(vc.NORMAL, [(0, 0x8000, image)], game=0 if size > BANK else 1)
    )
    vector = m[0xFFFC] | m[0xFFFD] << 8
    m.reset(vector)
    m.run(m.cycle + 200_000)
    basic = Machine(roms=real, backend="native")[0xA000]
    assert bytes(m.ram[0x400:0x403]) == bytes(
        [0x43, 0xA1 if size > BANK else basic, 0x09]
    )


@pytest.mark.roms
@native
def test_without_a_cartridge_the_kernal_reaches_basic(real):
    m = Machine(roms=real, backend="native")
    m.attach_cartridge(crt(vc.NORMAL, [(0, 0x8000, cbm80(AUTOSTART + DONE))]))
    m.detach_cartridge()
    kernal.boot(m)
    assert m.cart_state() is None


# A tape and a cartridge both in.


@native
def test_a_tape_and_a_cartridge_clone_and_digest_together():
    import tapegen  # pylint: disable=import-outside-toplevel
    from test_tape import (
        DATA,
        TURBO_DONE,
        _finish,
    )  # pylint: disable=import-outside-toplevel

    m = Machine(backend="native")
    m.attach_cartridge(
        crt(vc.MAGIC_DESK, [(b, 0x8000, bank(0x20 | b)) for b in range(4)])
    )
    labels = tapegen.place_loader(m.ram)
    m.insert_tape(tapegen.turbo_tape(0x2000, DATA))
    m.tape_play()
    m.io_write(0xDE00, 2)
    m.run(m.reset(labels["start"]) + 1_500_000)
    m.io_write(0xDE00, 2)
    twin = m.clone()
    assert twin.digest() == m.digest() and twin.cart_state() == m.cart_state()
    state = m.canonical_state()
    cart, tape_at = state.rfind(b"CART"), state.rfind(b"TAPE")
    assert 0 < cart < tape_at and cart % 16 == 0 and tape_at % 16 == 0
    moved = m.clone()
    moved.io_write(0xDE00, 3)
    assert moved.digest() != m.digest()
    ejected = m.clone()
    ejected.eject_tape()
    assert ejected.canonical_state() == state[:tape_at]
    detached = m.clone()
    detached.detach_cartridge()
    assert detached.canonical_state() == state[:cart] + state[tape_at:]
    assert _finish(twin, labels) == _finish(m, labels) == TURBO_DONE
    assert twin.digest() == m.digest()
    assert bytes(m.ram[0x2000 : 0x2000 + len(DATA)]) == DATA
    assert m[0x8000] == 0x22 and m.cart_state()["bank"] == 2


@pytest.mark.parametrize(
    "exrom,game,rows",
    [
        (False, False, "rrrr rrrc rrkc rbkc rrrr rrri rrki rbki"),
        (True, False, "rrrr rrrc rrkc lbkc rrrr rrri rrki lbki"),
        (True, True, "rrrr rrrr rhkc lhkc rrrr rrri rhki lhki"),
        (False, True, "lohi lohi lohi lohi lohi lohi lohi lohi"),
    ],
)
def test_chip_at_pla(exrom, game, rows):
    """CPU reads in The C64 PLA Dissected, tables A.1 through A.9."""
    targets = {
        "r": ("ram", None),
        "b": ("basic", None),
        "k": ("kernal", None),
        "c": ("chargen", None),
        "i": ("io", None),
        "o": ("open", None),
        "l": ("roml", 9),
        "h": ("romh", 9),
    }
    selection = vc.Mapping(7, 9, exrom, game, False)
    for port, row in enumerate(rows.split()):
        for addr, key in zip((0x8000, 0xA000, 0xE000, 0xD000), row, strict=True):
            assert vc.chip_at(addr, port, selection) == targets[key]


def test_chip_at_ram_and_ultimax_edges():
    packed = (9 << 7) | 64 | 32 | 16
    for addr in (0x8000, 0x9FFF):
        assert vc.chip_at(addr, 0x30, mapping=packed) == ("cart_ram", 0)
    for addr in (0x1000, 0x7FFF, 0xA000, 0xCFFF):
        assert vc.chip_at(addr, 7, packed) == ("open", None)
    assert vc.chip_at(0xFFF, 7, packed) == ("ram", None)
    assert vc.chip_at(0xFFFF, 7, packed) == ("romh", 9)
    assert vc.chip_at(1, 7) == ("port", None)
    assert vc.chip_at(0xA000, 0x37, 7) == ("basic", None)


@native
def test_chips_at_is_chip_at_over_arrays():
    """Every mapping, with and without a bank, over every region of the address space:
    both sides of each page's start, and the port's two addresses."""
    pages = np.arange(256) << 8
    addrs = np.concatenate((pages, pages | 0xFF, [1, 2, 3]))
    values = np.concatenate((np.arange(128), np.arange(128) | 0x1FF << 7))
    got = vc.chips_at(addrs, values[:, None])
    assert got.shape == (256, len(addrs)) and got.dtype == np.uint8
    names = np.array(vm.ACCESS_CHIPS)[got]
    devices = dict(zip(range(0xD4, 0xE0), ["sid"] * 4 + ["colour"] * 4))
    devices |= {0xDC: "cia1", 0xDD: "cia2", 0xDE: "io1", 0xDF: "io2"}
    for value, row in zip(values.tolist(), names.tolist(), strict=True):
        for addr, name in zip(addrs.tolist(), row, strict=True):
            chip = vc.chip_at(addr, value & 7, value)[0]
            if chip == "io":
                chip = devices.get(addr >> 8, "vic")
            assert name == {"cart_ram": "roml"}.get(chip, chip), (hex(addr), value)
    assert vc.chips_at(0x10000, 7) == vm.ACCESS_CHIPS.index("port")


@native
@pytest.mark.parametrize("exrom,game", [(1, 1), (0, 1), (0, 0), (1, 0)])
def test_chips_at_is_the_recorders_chip(exrom, game):
    """Reads across the map, recorded under each CPU port value the program sets."""
    cart = vc.Cartridge(
        vc.NORMAL, exrom, game, "", (vc.Chip(vc.ROM, 0, 0x8000, bytes(0x4000)),)
    )
    m = Machine()
    m.attach_cartridge(cart)
    code = b"".join(
        bytes((0xA9, port, 0x85, 1))
        + b"".join(bytes((0xAD, 0x34, hi)) for hi in range(0, 0x100, 4))
        + bytes.fromhex("ad01dc ad01dd ad01de ad01df")
        for port in range(0x30, 0x38)
    )
    m.reset(0x0801)
    m.ram[0x801 : 0x801 + len(code)] = code
    m.access_arm()
    m.run(m.cycle + 8 * (2 + 3 + 68 * 4), boundary=True)
    rows, dropped = m.access_array()
    reads = rows[~rows["write"]]
    assert not dropped and len(np.unique(reads["mapping"])) == 8
    assert np.array_equal(vc.chips_at(reads["addr"], reads["mapping"]), reads["chip"])
