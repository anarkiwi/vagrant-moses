"""Binary monitor memory banks and 6502 register packets."""

from struct import Struct, error, pack, unpack_from

import numpy as np
from vice_driver import screen
from vice_driver.protocol import OPCODE

_BANKS = ((0, b"default"), (0, b"cpu"), (1, b"ram"), (2, b"rom"), (3, b"io"))
_CPU = (b"A", b"X", b"Y", b"PC", b"SP", b"FL")
_MAIN = _CPU + (b"00", b"01", b"LIN", b"CYC")
_MEM = Struct("<BHHBH")
_REG = Struct("<BBH")


def _space(machine, space):
    if space and (space > 4 or space + 7 not in machine.drives):
        raise KeyError(space)


def _memory(machine, command, body):
    if len(body) < _MEM.size:
        raise error
    effects, start, end, space, bank = _MEM.unpack_from(body)
    _space(machine, space)
    if bank > (0 if space else 3):
        raise ValueError(bank)
    size = end - start + 1
    if size <= 0:
        raise ValueError
    if len(body) != _MEM.size + (size if command == OPCODE.MEM_SET else 0):
        raise error
    if command == OPCODE.MEM_GET:
        data = machine.monitor_read(space, start, size, bank, bool(effects))
        return pack("<H", size & 65535) + data
    if space:
        machine.drive_write(space + 7, start, body[_MEM.size :])
    else:
        machine.monitor_write(start, bank, body[_MEM.size :])
    return b""


def values(machine, space=0):
    """Register values in VICE register ID order."""
    if space:
        pc, a, x, y, sp, flags, _ = machine.drive_cpu(space + 7)
        return [a, x, y, pc, sp, flags]
    cpu = machine.mpu
    return [
        cpu.a,
        cpu.x,
        cpu.y,
        cpu.pc,
        cpu.sp,
        cpu.p,
        machine[0],
        machine[1],
        machine.vic.raster_y,
        machine.vic.line_cycle,
    ]


def _set(machine, space, body):
    if len(body) < 3 or len(body) != 3 + _REG.size * unpack_from("<H", body, 1)[0]:
        raise error
    regs = values(machine, space)
    ports = {}
    for length, index, value in _REG.iter_unpack(body[3:]):
        if length != 3:
            raise error
        if index >= min(8, len(regs)):
            raise LookupError(index)
        regs[index] = value if index == 3 else value & 255
        if index >= 6:
            ports[index - 6] = regs[index]
    for address, value in ports.items():
        machine.monitor_write(address, 0, bytes([value]))
    machine.monitor_set_regs(
        space + 7 if space else 0, (regs[3], *regs[:3], *regs[4:6])
    )


def dispatch(machine, command: int, body: bytes) -> bytes:
    """Process MEM_GET/SET, BANKS_AVAILABLE and register commands."""
    if command in (OPCODE.MEM_GET, OPCODE.MEM_SET):
        return _memory(machine, command, body)
    if command == OPCODE.BANKS_AVAILABLE:
        return pack("<H", len(_BANKS)) + b"".join(
            pack("<BHB", 3 + len(name), bank, len(name)) + name for bank, name in _BANKS
        )
    if not body or (command != OPCODE.REGISTERS_SET and len(body) != 1):
        raise error
    space = body[0]
    _space(machine, space)
    if command == OPCODE.REGISTERS_AVAILABLE:
        names = _CPU if space else _MAIN
        return pack("<H", len(names)) + b"".join(
            bytes((3 + len(name), index, 16 if index in (3, 8, 9) else 8, len(name)))
            + name
            for index, name in enumerate(names)
        )
    if command == OPCODE.REGISTERS_SET:
        _set(machine, space, body)
    regs = values(machine, space)
    return pack("<H", len(regs)) + b"".join(
        _REG.pack(3, index, value & 65535) for index, value in enumerate(regs)
    )


def screen_packet(machine):
    """Pack an asid-vice SCREEN_GET snapshot without advancing the machine."""
    regs = machine.vic.regs
    cia = machine.cia2.regs
    bank = ~cia[0] & cia[2] & 3
    base = bank << 14
    control, scroll, layout = regs[17], regs[22], regs[24]
    mode = ((control & 0x60) | (scroll & 0x10)) >> 4
    page = base | (layout & 0xF0) << 6
    chars = base | (layout & 14) << 10
    bitmap = base | (layout & 8) << 10 if mode & 2 else 0
    if chars & 0x7000 == 0x1000:
        kind = (chars >> 11) & 1
        glyphs = machine.monitor_read(
            0, 0xD000 + (chars & 0x800), screen.CHARSET_BYTES, 2, False
        )
    else:
        kind = screen.CHARSET_RAM
        glyphs = machine.ram[chars : chars + screen.CHARSET_BYTES]
    header = pack(
        "<13Bx3HI",
        mode,
        screen.ROWS,
        screen.COLS,
        kind,
        bank,
        *(v & 15 for v in regs[32:37]),
        control,
        scroll,
        layout,
        page,
        chars,
        bitmap,
        screen.PAYLOAD_BYTES,
    )
    colours = np.frombuffer(machine.colour, np.uint8, screen.COLOR_BYTES) & 15
    return b"".join(
        (header, machine.ram[page : page + screen.SCREEN_BYTES], colours, glyphs)
    )
