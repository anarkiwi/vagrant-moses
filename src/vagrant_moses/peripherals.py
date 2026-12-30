"""What a free run's machine holds from its start (docs/freerun.md, *Runs*): the input
events scheduled for it and the disk drives on its serial bus, which every clone keeps, the
trace of each drive's CPU and each drive's RAM and registers at a point of the run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from deity_informant_evidence.trace import Facts

from . import memmap as mm
from . import smc
from ._run_host import frame_cycles

__all__ = [
    "MODELS",
    "NO_DRIVES",
    "RAM",
    "DriveState",
    "RunState",
    "attach",
    "drive_facts",
    "drive_states",
    "lift",
    "media",
    "prepare",
    "schedule",
    "snapshot",
    "trace_drives",
    "u8",
]

#: The drive models vagrant-moses runs on the serial bus.
MODELS = ("1541", "1571", "1581")
#: Each model's RAM in bytes, from the drive's address 0 (vagrant-moses ``docs/drives.md``).
RAM = {"1541": 0x800, "1571": 0x800, "1581": 0x2000}
_REGS = ("pc", "a", "x", "y", "sp", "p", "port_dir", "port_data")
_NMI = smc.SOURCES.index("nmi") if "nmi" in smc.SOURCES else 0


def schedule(m, inputs):
    """``m`` with the input events ``inputs`` scheduled, their cycles counted from its cycle now
    except for freeze events, which count frames.
    (``ValueError``: an event before it, or one vagrant-moses does not take)."""
    events = []
    for at, kind, *args in inputs:
        if at < 0:
            raise ValueError(
                "an input's cycle counts from the run's start: it cannot be negative"
            )
        offset = int(at) * frame_cycles(m.ntsc) if kind == "freeze" else int(at)
        events.append((m.cycle + offset, kind, *args))
    m.schedule_inputs(events)
    return m


def attach(m, drives):
    """``m`` with each of ``drives``, ``(unit, model, disk)``, on its serial bus: ``model`` one
    of :data:`MODELS`, ``disk`` a ``vagrant_moses.drive.Disk`` (an ``MfmDisk`` for a 1581) or
    None (``ValueError``: not such an entry, or one vagrant-moses refuses)."""
    for d in drives:
        d = tuple(d)
        if len(d) != 3 or str(d[1]) not in MODELS:
            raise ValueError(
                f"a drive is (unit, model in {MODELS}, disk or None), not {d!r}"
            )
        m.attach_drive(int(d[0]), str(d[1]), d[2])
    return m


def prepare(m, inputs=(), drives=()):
    """``m`` with ``drives`` attached (:func:`attach`) and ``inputs`` scheduled
    (:func:`schedule`)."""
    return schedule(attach(m, drives), inputs)


def media(m, tape, tape_play, inputs):
    """Insert tape and schedule buttons and other inputs relative to the current cycle."""
    if tape is not None:
        m.insert_tape(tape)
    events = list(inputs)
    for event in tape_play:
        frame, pressed = event if isinstance(event, tuple) else (event, True)
        if frame < 0:
            raise ValueError("a tape button frame cannot be negative")
        events.append(
            (frame * frame_cycles(m.ntsc), "tape", "play" if pressed else "stop")
        )
    return prepare(m, events) if events else m


def _kind(kinds):
    """An entry's name from its ``smc.SOURCES`` kinds (4: BRK, through the IRQ vector)."""
    return "irq" if any(k != _NMI for k in kinds) else "nmi"


def lift(f, **more):
    """The :class:`~deity_informant_evidence.trace.Facts` of the ``smc.Facts`` ``f``: its starts, edges,
    writes, page1, heights, banks, fetches, accesses and entries, with the fields ``more``.
    """
    return Facts(
        starts=list(f.starts),
        edges=[tuple(e) for e in f.edges],
        writes={a: list(v) for a, v in f.writes},
        page1={p: [lo, hi] for p, lo, hi in f.page1},
        heights={a: list(v) for a, v in f.heights},
        banks={a: list(v) for a, v in f.banks},
        fetches={s: sorted(v) for s, v in f.fetches},
        accesses={(p, bool(st)): sorted(v) for (p, st), v in sorted(f.accesses)},
        entries={pc: _kind(k) for pc, k in sorted(f.entries)},
        **more,
    )


def trace_drives(m):
    """``{unit: smc.DriveTracer}``, one armed on each drive attached to ``m`` (the machine that
    runs: a clone's drives start untraced)."""
    return {u: smc.DriveTracer(m, u) for u in m.drives}


def drive_facts(tracers):
    """``{unit: Facts}`` of the :func:`trace_drives` ``tracers``, in each drive's own address
    space, without heights or banks (a drive has no call to measure from and no banks); each
    tracer is disarmed."""
    out = {}
    for unit, tr in sorted(tracers.items()):
        out[unit] = lift(tr.facts())
        out[unit].heights, out[unit].banks = {}, {}
        tr.disarm()
    return out


class DriveState(NamedTuple):
    """A drive at a point of a run: its RAM (:data:`RAM` bytes from address 0, a ``uint8``
    array) and its CPU's registers."""

    ram: np.ndarray
    pc: int
    a: int
    x: int
    y: int
    sp: int
    p: int


def drive_states(m, drives):
    """``{unit: DriveState}`` of each of ``drives`` (as :func:`attach` takes them) on ``m`` now,
    read through ``Machine.drive_read`` and ``Machine.drive_cpu``; none: :data:`NO_DRIVES`.
    """
    out = {}
    for d in drives:
        unit, model = int(d[0]), str(d[1])
        regs = (int(v) for v in m.drive_cpu(unit)[:6])
        out[unit] = DriveState(u8(m.drive_read(unit, 0, RAM[model])), *regs)
    return out or NO_DRIVES


class _Empty(Mapping):
    """An empty mapping that refuses changes, shared as the default :attr:`RunState.drives`."""

    def __getitem__(self, key):
        raise KeyError(key)

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __repr__(self):
        return "{}"


#: The drives of a run without any.
NO_DRIVES = _Empty()


class RunState(NamedTuple):
    """The machine at a point of a run, ``cycle`` cycles from its start, before the instruction
    at ``pc`` (with ``jammed``, the ``JAM`` the CPU stopped at): the CPU registers, the CPU
    port's direction and data (``$00``/``$01``), the full RAM, the colour RAM's nybbles,
    the VIC-II's and CIAs' registers as the machine holds them and the last value the run
    wrote to each SID register (none: 0), all ``uint8`` arrays; the raster ``line`` and
    ``line_cycle`` of the VIC-II's beam then (``vagrant_moses`` ``machine.beam``); and each
    attached drive's :class:`DriveState`, ``{unit: DriveState}`` (none: ``{}``)."""

    cycle: int
    pc: int
    a: int
    x: int
    y: int
    sp: int
    p: int
    port_dir: int
    port_data: int
    jammed: bool
    ram: np.ndarray
    colour: np.ndarray
    vic: np.ndarray
    sid: np.ndarray
    cia1: np.ndarray
    cia2: np.ndarray
    line: int = -1
    line_cycle: int = -1
    drives: Mapping = NO_DRIVES
    cart_state: dict | None = None
    tape_position: int | None = None

    def regs(self):
        """The registers as :func:`resume` takes them."""
        return {k: getattr(self, k) for k in _REGS}


def u8(buf):
    """A copy of the machine's ``buf`` (RAM, colour RAM or a chip's registers)."""
    return np.frombuffer(buf, np.uint8).copy()


def snapshot(m, t0=0, sid=None, drives=()):
    """The :class:`RunState` of the machine ``m`` now, its cycle counted from ``t0``, with the
    SID registers ``sid`` (default all 0) and the state of ``drives``, the drives attached to
    ``m`` as :func:`attach` takes them."""
    r = m.mpu
    _, line, line_cycle = m.beam(m.cycle)
    return RunState(
        cycle=m.cycle - t0,
        pc=r.pc,
        a=r.a,
        x=r.x,
        y=r.y,
        sp=r.sp,
        p=r.p,
        port_dir=m.port_dir,
        port_data=m.port_data,
        jammed=bool(m.jammed),
        ram=u8(m.ram),
        colour=u8(m.colour) & 0x0F,
        vic=u8(m.vic.regs),
        sid=(
            np.zeros(mm.SID_STRIDE, np.uint8)
            if sid is None
            else np.array(sid, np.uint8)
        ),
        cia1=u8(m.cia1.regs),
        cia2=u8(m.cia2.regs),
        line=int(line),
        line_cycle=int(line_cycle),
        drives=drive_states(m, drives),
        cart_state=m.cart_state(),
        tape_position=m.tape_position,
    )
