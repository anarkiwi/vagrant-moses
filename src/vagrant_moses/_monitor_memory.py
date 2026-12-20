"""Binary monitor memory banks and 6502 register packets."""

from struct import Struct, error, pack, unpack_from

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
    if len(body) != _MEM.size + (size if command == 2 else 0):
        raise error
    if command == 1:
        data = machine._monitor_read(space, start, size, bank, bool(effects))
        return pack("<H", size & 65535) + data
    if space:
        machine.drive_write(space + 7, start, body[_MEM.size :])
    else:
        machine._monitor_write(start, bank, body[_MEM.size :])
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
        machine._monitor_write(address, 0, bytes([value]))
    machine._monitor_set_regs(
        space + 7 if space else 0, (regs[3], *regs[:3], *regs[4:6])
    )


def dispatch(machine, command: int, body: bytes) -> bytes:
    """Process MEM_GET/SET, BANKS_AVAILABLE and register commands."""
    if command in (1, 2):
        return _memory(machine, command, body)
    if command == 0x82:
        return pack("<H", len(_BANKS)) + b"".join(
            pack("<BHB", 3 + len(name), bank, len(name)) + name for bank, name in _BANKS
        )
    if not body or (command != 0x32 and len(body) != 1):
        raise error
    space = body[0]
    _space(machine, space)
    if command == 0x83:
        names = _CPU if space else _MAIN
        return pack("<H", len(names)) + b"".join(
            bytes((3 + len(name), index, 16 if index in (3, 8, 9) else 8, len(name)))
            + name
            for index, name in enumerate(names)
        )
    if command == 0x32:
        _set(machine, space, body)
    regs = values(machine, space)
    return pack("<H", len(regs)) + b"".join(
        _REG.pack(3, index, value & 65535) for index, value in enumerate(regs)
    )
