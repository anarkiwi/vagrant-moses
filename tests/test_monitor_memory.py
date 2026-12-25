"""Memory and register wire format against native machine state."""

from struct import error as StructError, iter_unpack, pack

import pytest

from vagrant_moses import machine as vm
from vagrant_moses._monitor_memory import dispatch

from test_drive import nop_rom

pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")


def test_banks():
    m = vm.Machine(backend="native")
    banks = dispatch(m, 0x82, b"")
    assert b"\x06\x01\x00\x03ram" in banks
    assert b"\x05\x03\x00\x02io" in banks
    rom_header = pack("<BHHBH", 0, 0xD800, 0xD800, 0, 2)
    rom = dispatch(m, 1, rom_header)
    for bank, value in enumerate((0x15, 0x26, 0x37), 1):
        header = pack("<BHHBH", 0, 0xD800, 0xD800, 0, bank)
        assert dispatch(m, 2, header + bytes([value])) == b""
    assert m.ram[0xD800] == 0x15
    assert m.colour[0] & 15 == 7
    assert dispatch(m, 1, rom_header) == rom
    m[0], m[1] = 0x2F, 0x37
    for effects in (0, 1):
        assert (
            dispatch(m, 1, pack("<BHHBH", effects, 0xD800, 0xD800, 0, 0))[2] & 15 == 7
        )
    all_ram = dispatch(m, 1, pack("<BHHBH", 0, 0, 65535, 0, 1))
    assert all_ram[:2] == b"\0\0" and len(all_ram) == 65538


def test_drive():
    m = vm.Machine(backend="native")
    m.attach_drive(8, "1541", None, rom=nop_rom())
    header = pack("<BHHBH", 0, 0x500, 0x502, 1, 0)
    dispatch(m, 2, header + b"\xa9\x17\x60")
    assert dispatch(m, 1, header) == b"\3\0\xa9\x17\x60"
    assert dispatch(m, 1, b"\1" + header[1:]) == dispatch(m, 1, header)
    assert b"\x05\x03\x10\x02PC" in dispatch(m, 0x83, b"\1")
    dispatch(m, 0x32, pack("<BHBBHBBH", 1, 2, 3, 3, 0x500, 3, 0, 0x17))
    assert m.drive_cpu(8)[:2] == (0x500, 0x17)


def test_registers():
    m = vm.Machine(backend="native")
    assert b"LIN" in dispatch(m, 0x83, b"\0")
    dispatch(m, 0x32, pack("<BHBBHBBH", 0, 2, 3, 1, 0x42, 3, 6, 0x2F))
    assert m.mpu.x == 0x42 and m[0] == 0x2F
    data = dispatch(m, 0x31, b"\0")
    regs = {i: v for _, i, v in iter_unpack("<BBH", data[2:])}
    assert regs[1] == 0x42 and regs[3] == m.mpu.pc


@pytest.mark.parametrize(
    "command, body, error",
    [
        (1, b"", StructError),
        (1, pack("<BHHBH", 0, 0, 0, 0, 4), ValueError),
        (2, bytes(8), StructError),
        (0x31, b"", StructError),
        (0x31, b"\1", KeyError),
        (0x32, b"\0", StructError),
        (0x32, bytes([0, 1, 0, 2, 1, 0, 0]), StructError),
        (0x32, bytes([0, 1, 0, 3, 255, 0, 0]), LookupError),
    ],
)
def test_errors(command, body, error):
    with pytest.raises(error):
        dispatch(vm.Machine(backend="native"), command, body)


def test_reset_pc():
    m = vm.Machine(backend="native")
    m.ram[0x2000:0x2005] = b"\xa9\x7a\x4c\x02\x20"
    m.ram[0x2000] = 0xEA
    m.reset(0x2000, 0)
    m.run(m.cycle, boundary=True)
    assert m.mpu.pc == 0x2000
    dispatch(m, 2, pack("<BHHBH", 0, 0x2000, 0x2000, 0, 0) + b"\xa9")
    dispatch(m, 0x32, pack("<BH", 0, 1) + pack("<BBH", 3, 3, 0x2000))
    m.run(10, boundary=True)
    assert m.mpu.a == 0x7A and m.mpu.pc == 0x2002


@pytest.mark.parametrize("effects", (0, 1))
def test_timer_interrupts(effects):
    m = vm.Machine(backend="native")
    m.attach_drive(8, "1541", None, rom=nop_rom())
    m.ram[0x1000:0x1003] = b"\x4c\x00\x10"
    m.reset(0x1000, 0)
    for space, addr, data in (
        (0, 0xDC04, b"\x05\0"),
        (0, 0xDC0E, b"\x19"),
        (1, 0x1804, b"\x05\0"),
    ):
        dispatch(
            m, 2, pack("<BHHBH", effects, addr, addr + len(data) - 1, space, 0) + data
        )
    m.run(100)

    def read(space, addr, side=0):
        return dispatch(m, 1, pack("<BHHBH", side, addr, addr, space, 0))[2]

    assert read(0, 0xDC0D) & 1
    assert read(0, 0xDC0D, 1) & 1
    assert read(0, 0xDC0D) & 1 == 0
    read(1, 0x1804)
    assert read(1, 0x180D) & 64
    read(1, 0x1804, 1)
    assert read(1, 0x180D) & 64 == 0


def test_edit_branch_flags():
    m = vm.Machine(backend="native")
    m.ram[0x1000:0x1007] = b"\xf0\x02\xa9\x55\x4c\x04\x10"
    m.reset(0x1000, 0)
    m.run(m.cycle, boundary=True)
    dispatch(m, 0x32, pack("<BHBBH", 0, 1, 3, 5, 0x22))
    m.run(10, boundary=True)
    assert m.mpu.a == 0 and m.mpu.pc == 0x1004


LOOP, COUNTER = 0x1000, 0x20


def _looping():
    """A native C64 stopped at the decode of ``INC COUNTER`` in ``INC COUNTER / JMP LOOP``."""
    m = vm.Machine(backend="native")
    m.ram[LOOP : LOOP + 5] = bytes((0xE6, COUNTER, 0x4C, LOOP & 0xFF, LOOP >> 8))
    m.ram[0x2000:0x2005] = bytes((0x86, COUNTER + 2, 0x4C, 0x02, 0x20))  # STX / JMP *
    m.ram[COUNTER : COUNTER + 3] = bytes(3)
    m.reset(LOOP)
    point = m.breakpoint(LOOP)
    m.run(m.cycle + 100)
    m.clear_breakpoint(point)
    assert m.mpu.pc == LOOP and m.ram[COUNTER] == 0
    return m


def test_monitor_set_regs_moves_the_c64_cpu():
    m = _looping()
    m.monitor_set_regs(0, (0x2000, 0x11, 0x22, 0x33, 0x44, 0xA5))
    mpu = m.mpu
    assert (mpu.pc, mpu.a, mpu.x, mpu.y, mpu.sp) == (0x2000, 0x11, 0x22, 0x33, 0x44)
    assert mpu.p & 0xCF == 0x85
    m.run(m.cycle + 20)
    assert (m.ram[COUNTER], m.ram[COUNTER + 2]) == (0, 0x22)


def test_monitor_write_edits_the_instruction_at_a_decode():
    m = _looping()
    m.monitor_write(LOOP + 1, 0, bytes([COUNTER + 1]))
    assert m.monitor_read(0, LOOP, 2, 0, False) == bytes((0xE6, COUNTER + 1))
    stop = m.breakpoint(LOOP + 2)
    m.run(m.cycle + 100)
    assert m.mpu.pc == LOOP + 2
    assert (m.ram[COUNTER], m.ram[COUNTER + 1]) == (0, 1)
    m.clear_breakpoint(stop)


def test_monitor_write_banks():
    m = vm.Machine(backend="native")
    m[0], m[1] = 0x2F, 0x37
    kernal, border = (m.monitor_read(0, a, 1, 0, False) for a in (0xE000, 0xD020))
    under = m.ram[0xE000]
    m.monitor_write(0xE000, 2, bytes([under ^ 0x5A]))
    assert m.ram[0xE000] == under
    m.monitor_write(0xFFFF, 1, b"\x12\x34")
    assert (m.ram[0xFFFF], m.ram[0]) == (0x12, 0x34)
    m.monitor_write(0xE000, 0, b"\xa5")
    assert m.monitor_read(0, 0xE000, 1, 1, False) == b"\xa5"
    assert m.monitor_read(0, 0xE000, 1, 2, False) == kernal
    m.monitor_write(0xD020, 1, b"\x77")
    assert m.monitor_read(0, 0xD020, 1, 3, False) == border
    m.monitor_write(0xD020, 3, bytes([border[0] ^ 5]))
    assert m.monitor_read(0, 0xD020, 1, 0, False)[0] & 15 == (border[0] ^ 5) & 15
    assert m.monitor_read(0, 0xD020, 1, 1, False) == b"\x77"
    assert len(m.monitor_read(0, 0xFFF0, 64, 1, False)) == 16


def test_monitor_edits_of_a_drive():
    m = vm.Machine(backend="native")
    m.attach_drive(8, "1541", None, rom=nop_rom())
    m.attach_drive(9, "1541", None, rom=nop_rom())
    c64, other = m.mpu.pc, m.drive_cpu(9)
    m.monitor_set_regs(8, (0x0500, 0x11, 0x22, 0x33, 0x44, 0xA5))
    pc, a, x, y, sp, p, _ = m.drive_cpu(8)
    assert (pc, a, x, y, sp, p & 0xCF) == (0x0500, 0x11, 0x22, 0x33, 0x44, 0x85)
    assert m.mpu.pc == c64 and m.drive_cpu(9) == other
    m.drive_write(8, 0x0500, b"\xa9\x17")
    assert m.monitor_read(1, 0x0500, 2, 0, False) == b"\xa9\x17"
    assert m.monitor_read(2, 0x0500, 2, 0, False) != b"\xa9\x17"
    with pytest.raises(ValueError):
        m.monitor_set_regs(10, (0, 0, 0, 0, 0, 0))
