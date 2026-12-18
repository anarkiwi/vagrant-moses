"""VICE snapshot (VSF) chip state: the CIAs, x64sc's VIC-II, the SIDs and the REU.

:func:`chips` parses the hardware modules of a VICE 3.10 x64sc snapshot, :func:`seed`
puts them into a :class:`~vagrant_moses.machine.Machine` and :func:`machine` resumes one
from a snapshot plus the RAM and CPU registers the caller read from it.
"""

from __future__ import annotations

import struct
from typing import Dict, NamedTuple, Optional, Tuple

MAGIC = b"VICE Snapshot File\x1a"
VERSION_MAGIC = b"VICE Version\x1a"
MACHINES = ("C64SC",)
_HEADER = 22


class Module(NamedTuple):
    """One snapshot module: its name, version and body (the bytes after its header)."""

    name: str
    major: int
    minor: int
    body: bytes


class Cia(NamedTuple):
    """A CIA module (``CIA1``/``CIA2``): registers, timers and the interrupt state.

    ``cra``/``crb`` read as the CPU would (bit 0 from the timer, which stops a one-shot);
    ``icr`` is the ICR data a read would return, ``irq`` the interrupt output and ``tod``
    tenths, seconds, minutes, hours."""

    pra: int
    prb: int
    ddra: int
    ddrb: int
    ta: int
    tb: int
    ta_latch: int
    tb_latch: int
    cra: int
    crb: int
    icr_mask: int
    icr: int
    irq: bool
    sdr: int
    tod: Tuple[int, int, int, int]
    tod_alarm: Tuple[int, int, int, int]


class Sprite(NamedTuple):
    """One sprite's DMA counters as x64sc holds them."""

    mc: int
    mcbase: int
    exp_flop: bool


class VicII(NamedTuple):
    """x64sc's VIC-II module: registers, the interrupt latch, the beam and colour RAM.

    ``regs`` are ``$D000-$D02E`` as the chip holds them (``$D019``, ``$D01E`` and
    ``$D01F`` are kept elsewhere: ``irq_status`` and the collision latches)."""

    model: int
    regs: bytes
    irq_status: int
    irq_mask: int
    raster_compare: int
    raster_line: int
    raster_cycle: int
    allow_bad_lines: bool
    sprite_dma: int
    sprites: Tuple[Sprite, ...]
    colour: bytes

    @property
    def ntsc(self) -> bool:
        """Whether the model is an NTSC 6567R8 or 8562."""
        return self.model in NTSC_MODELS


class Sid(NamedTuple):
    """A SID module's register file at ``base``."""

    base: int
    regs: bytes


class Reu(NamedTuple):
    """The REU module: size, registers ``$00-$0A`` (as peeked) and its RAM."""

    size_kb: int
    regs: bytes
    ram: bytes


class Chips(NamedTuple):
    """Every hardware module a snapshot holds; ``None`` where it has none."""

    cia1: Optional[Cia]
    cia2: Optional[Cia]
    vic: Optional[VicII]
    sids: Tuple[Sid, ...]
    reu: Optional[Reu]


PAL_MODELS, NTSC_MODELS = (0, 1, 2), (3, 4)
_CIA = struct.Struct("<4B2H4BB3B2HBB")
_CIAT_START = 0x01
_VIC_HEAD = struct.Struct("<B64sIIIBBIB")
_VIC_TAIL = struct.Struct("<40s40sBi520sIBBBBiiiiiiBBiiiQBiIBBBBBBBBB1024s")
_SPRITE = struct.Struct("<IBBBBi")


def modules(data: bytes) -> Dict[str, Module]:
    """The modules of snapshot ``data`` by name (refusing non-C64 snapshots)."""
    data = bytes(data)
    if not data.startswith(MAGIC) or len(data) < len(MAGIC) + 18:
        raise ValueError("not a VICE snapshot")
    at = len(MAGIC) + 2
    name = data[at : at + 16].split(b"\0")[0].decode("latin-1")
    if name not in MACHINES:
        raise ValueError(f"a {name!r} snapshot, not a C64's")
    at += 16
    if data[at : at + len(VERSION_MAGIC)] == VERSION_MAGIC:
        at += len(VERSION_MAGIC) + 8
    out = {}
    while at < len(data):
        if at + _HEADER > len(data):
            raise ValueError(f"truncated module header at {at}")
        name = data[at : at + 16].split(b"\0")[0].decode("latin-1")
        major, minor = data[at + 16], data[at + 17]
        size = int.from_bytes(data[at + 18 : at + 22], "little")
        if size < _HEADER or at + size > len(data):
            raise ValueError(f"module {name!r} at {at} runs past the snapshot")
        out[name] = Module(name, major, minor, data[at + _HEADER : at + size])
        at += size
    return out


def _need(module: Module, versions, size: int) -> bytes:
    if (module.major, module.minor) not in versions:
        raise ValueError(
            f"{module.name} module version {module.major}.{module.minor} is not parsed"
        )
    if len(module.body) < size:
        raise ValueError(f"{module.name} module is truncated")
    return module.body


def cia(module: Module) -> Cia:
    """A ``CIA1``/``CIA2`` module (version 2.2-2.5)."""
    body = _need(module, {(2, m) for m in range(2, 6)}, 48)
    pra, prb, ddra, ddrb, ta, tb, ten, sec, mins, hr, sdr, mask, cra, crb = (
        _CIA.unpack_from(body)[:14]
    )
    ta_latch, tb_latch, icr = _CIA.unpack_from(body)[14:17]
    ta_state, tb_state = struct.unpack_from("<HH", body, 41)
    cra = cra & 0xEE | ta_state & _CIAT_START
    crb = crb & 0xEE | tb_state & _CIAT_START
    return Cia(
        pra,
        prb,
        ddra,
        ddrb,
        ta,
        tb,
        ta_latch,
        tb_latch,
        cra,
        crb,
        mask & 0x7F,
        icr,
        bool(body[47]),
        sdr,
        (ten, sec, mins, hr),
        tuple(body[23:27]),
    )


def vic(module: Module) -> VicII:
    """x64sc's ``VIC-II`` module (version 1.3)."""
    size = _VIC_HEAD.size + _VIC_TAIL.size + 8 * _SPRITE.size
    body = _need(module, {(1, 3)}, size)
    model, regs, cycle, _, line, _, status, compare, _ = _VIC_HEAD.unpack_from(body)
    if model not in PAL_MODELS + NTSC_MODELS:
        raise ValueError(f"VIC-II model {model} is not a 6569, 8565, 6567R8 or 8562")
    tail = _VIC_TAIL.unpack_from(body, _VIC_HEAD.size)
    at = _VIC_HEAD.size + _VIC_TAIL.size
    sprites = tuple(
        Sprite(mc, base, bool(flop))
        for _, mc, base, _, flop, _ in (
            _SPRITE.unpack_from(body, at + i * _SPRITE.size) for i in range(8)
        )
    )
    return VicII(
        model,
        regs[:0x2F],
        status,
        regs[0x1A] & 0x0F,
        compare,
        line,
        cycle,
        bool(tail[6]),
        tail[25],
        sprites,
        tail[-1],
    )


def sid(module: Module) -> Sid:
    """A ``SID``-``SID8`` module (version 1.5): the first at ``$D400``."""
    if module.name == "SID":
        body = _need(module, {(1, 5)}, 36)
        return Sid(0xD400, body[4:36])
    body = _need(module, {(1, 5)}, 34)
    return Sid(int.from_bytes(body[:2], "little"), body[2:34])


def reu(module: Module) -> Reu:
    """The ``REU1764`` module (version 0.0)."""
    body = _need(module, {(0, 0)}, 20)
    size_kb = int.from_bytes(body[:4], "little")
    if len(body) < 20 + (size_kb << 10):
        raise ValueError("REU1764 module is truncated")
    return Reu(size_kb, body[4:15], body[20 : 20 + (size_kb << 10)])


def chips(data: bytes) -> Chips:
    """The chip state of snapshot ``data``."""
    found = modules(data)
    sids = tuple(
        sid(found[name])
        for name in ("SID", *(f"SID{i}" for i in range(2, 9)))
        if name in found
    )
    return Chips(
        cia(found["CIA1"]) if "CIA1" in found else None,
        cia(found["CIA2"]) if "CIA2" in found else None,
        vic(found["VIC-II"]) if "VIC-II" in found else None,
        sids,
        reu(found["REU1764"]) if "REU1764" in found else None,
    )


_VIC_SKIP = frozenset((0x11, 0x12, 0x19, 0x1A, 0x1E, 0x1F))
_SID_REGS = 0x19


def _seed_cia(machine, chip, base: int, state: Cia) -> None:
    for reg, value in (
        (0, state.pra),
        (1, state.prb),
        (2, state.ddra),
        (3, state.ddrb),
    ):
        machine.io_write(base + reg, value)
    for reg, value in enumerate(state.tod):
        machine.io_write(base + 8 + reg, value)
    machine.io_write(base + 12, state.sdr)
    chip.seed_timer(0, state.ta, state.ta_latch, state.cra)
    chip.seed_timer(1, state.tb, state.tb_latch, state.crb)
    chip.seed_icr(state.icr_mask)
    chip.seed_flags(state.icr & 0x1F | (0x80 if state.irq else 0))


def _seed_vic(machine, state: VicII) -> None:
    for reg, value in enumerate(state.regs):
        if reg not in _VIC_SKIP:
            machine.io_write(0xD000 + reg, value)
    machine.io_write(0xD011, state.regs[0x11])
    lines, cycles = (263, 65) if state.ntsc else (312, 63)
    line, cycle = state.raster_line, state.raster_cycle + 1
    if cycle == cycles:
        line, cycle = (line + 1) % lines, 0
    machine.vic.seed_beam(line, cycle)
    machine.vic.seed_bad_lines(state.allow_bad_lines)
    machine.vic.seed_raster_compare(state.raster_compare)
    machine.vic.seed_irq(state.irq_status)
    machine.io_write(0xD01A, state.irq_mask)
    machine.colour[:] = bytes(v & 0x0F for v in state.colour)


def seed(machine, state: Chips) -> None:
    """Put ``state`` into ``machine`` (either backend) as of its current cycle.

    Ports, TOD, the shift register, VIC registers, colour RAM and SID registers are
    written as the CPU would; timers, interrupt latches and lines, the beam, the raster
    compare and the REU go through the ``seed`` calls, so nothing is raised or
    acknowledged that the snapshot did not hold."""
    if state.vic is not None:
        _seed_vic(machine, state.vic)
    for chip, base, cia_state in (
        (machine.cia1, 0xDC00, state.cia1),
        (machine.cia2, 0xDD00, state.cia2),
    ):
        if cia_state is not None:
            _seed_cia(machine, chip, base, cia_state)
    for sid_state in state.sids:
        for reg in range(_SID_REGS):
            machine.io_write(sid_state.base + reg, sid_state.regs[reg])
    if state.reu is not None:
        if machine.reu is None or machine.reu.size_kb != state.reu.size_kb:
            raise ValueError(f"the snapshot holds a {state.reu.size_kb} KiB REU")
        machine.reu.ram[:] = state.reu.ram
        machine.reu.seed(state.reu.regs)


def machine(data: bytes, ram, regs, roms=None, sids=None, backend=None):
    """A machine resumed from snapshot ``data``: ``ram`` (64 KiB) and ``regs`` (``pc``
    and any of ``a x y sp p port_dir port_data``) as the caller read them from it.

    PAL or NTSC and the REU size follow the snapshot; ``roms`` and ``sids`` are as for
    :class:`~vagrant_moses.machine.Machine`. The next instruction is the one at ``pc``.
    """
    # pylint: disable=import-outside-toplevel,too-many-arguments,too-many-positional-arguments
    from .machine import Machine

    state = chips(data)
    if state.vic is None:
        raise ValueError("the snapshot has no x64sc VIC-II module")
    ram = bytes(ram)
    if len(ram) != 0x10000:
        raise ValueError("ram must be 64 KiB")
    out = Machine(
        ntsc=state.vic.ntsc,
        sids=sids,
        reu=state.reu.size_kb if state.reu else None,
        roms=roms,
        backend=backend,
    )
    out.ram[:] = ram
    out.reset(regs["pc"])
    out[0] = regs.get("port_dir", 0x2F)
    out[1] = regs.get("port_data", 0x37)
    seed(out, state)
    out.resume(
        regs["pc"],
        regs.get("a", 0),
        regs.get("x", 0),
        regs.get("y", 0),
        regs.get("sp", 0xFF),
        regs.get("p", 0x24),
    )
    return out
