"""VICE snapshot (VSF) chip state: the CIAs, x64sc's VIC-II, the SIDs and the REU.

:func:`chips` parses the hardware modules of a VICE 3.10 x64sc snapshot, :func:`seed`
puts them into a :class:`~vagrant_moses.machine.Machine` and :func:`machine` resumes one
from a snapshot plus the RAM and CPU registers the caller read from it.
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Tuple

from retrochipformat import layout
from retrochipformat import vsf as _vsf
from retrochipformat.vsf import Module

_RECORDS = layout("vsf").records
(MAGIC,) = _RECORDS["header"].fields["magic"].allowed
(VERSION_MAGIC,) = _RECORDS["release"].fields["release_magic"].allowed
MACHINES = ("C64SC",)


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


PAL_MODELS, NTSC_MODELS = (
    tuple(model for name, model in _vsf.MODELS.items() if name.startswith(standard))
    for standard in ("pal", "ntsc")
)
_CIAT_START = 0x01


def modules(data: bytes) -> Dict[str, Module]:
    """The modules of snapshot ``data`` by name (refusing non-C64 snapshots)."""
    data = bytes(data)
    if not data.startswith(MAGIC) or len(data) < _RECORDS["header"].size:
        raise ValueError("not a VICE snapshot")
    snapshot = _vsf.read(data)
    if snapshot.machine not in MACHINES:
        raise ValueError(f"a {snapshot.machine!r} snapshot, not a C64's")
    return snapshot.modules


def cia(module: Module) -> Cia:
    """A ``CIA1``/``CIA2`` module (version 2.2-2.5)."""
    row = _vsf.chip(module)
    for reg, state in (("cra", "ta_state"), ("crb", "tb_state")):
        row[reg] = row[reg] & 0xEE | row[state] & _CIAT_START
    row["icr_mask"] &= 0x7F
    row["irq"] = bool(row["irq"])
    return Cia(**{name: row[name] for name in Cia._fields})


def vic(module: Module) -> VicII:
    """x64sc's ``VIC-II`` module (version 1.3)."""
    row = _vsf.chip(module)
    if row["model"] not in PAL_MODELS + NTSC_MODELS:
        raise ValueError(
            f"VIC-II model {row['model']} is not a 6569, 8565, 6567R8 or 8562"
        )
    row["irq_mask"] = row["regs"][0x1A] & 0x0F
    row["regs"] = row["regs"][:0x2F]
    row["allow_bad_lines"] = bool(row["allow_bad_lines"])
    row["sprites"] = tuple(
        Sprite(s["mc"], s["mcbase"], bool(s["exp_flop"])) for s in row["sprites"]
    )
    return VicII(**{name: row[name] for name in VicII._fields})


def sid(module: Module) -> Sid:
    """A ``SID``-``SID8`` module (version 1.5): the first at ``$D400``."""
    row = _vsf.chip(module)
    return Sid(row.get("base", 0xD400), row["sid_regs"])


def reu(module: Module) -> Reu:
    """The ``REU1764`` module (version 0.0)."""
    row = _vsf.chip(module)
    size = row["size_kb"] << 10
    if len(row["ram"]) < size:
        raise ValueError("REU1764 module is truncated")
    return Reu(row["size_kb"], row["reu_regs"], row["ram"][:size])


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
    """Seed ``machine`` (either backend) with ``state`` at its current cycle.

    Ports, TOD, the shift register, VIC registers, colour RAM and SID registers are CPU
    writes; timers, interrupt latches and lines, the beam, the raster compare and the REU
    go through the ``seed`` calls, which raise and acknowledge only what ``state`` holds.
    """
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
    """A machine resumed from snapshot ``data``: ``ram`` (all of RAM) and ``regs`` (``pc``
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
