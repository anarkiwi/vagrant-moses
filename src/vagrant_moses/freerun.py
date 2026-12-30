"""Observed facts of a program running free on vagrant-moses' C64 with ROMs and interrupts,
from one native trace pass (docs/freerun.md, *Runs*); run states at cut points, stages,
value search over states and the last writers of a range."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, Optional

import numpy as np
from deity_informant_evidence.trace import Facts
from tqdm import tqdm

from . import kernal
from . import memmap as mm
from . import raster
from . import roms as vroms
from . import smc, vsf
from ._run_host import FrameHost
from ._run_host import Host as _Host
from ._run_host import _idle, _loop, frame_cycles
from ._run_watch import NOWHERE, Watched, listen, phases
from .copies import Recorder as _Copies
from .cuts import Cut, cut
from .machine import Machine
from .peripherals import (
    RunState,
    drive_facts,
    lift,
    media,
    prepare,
    snapshot,
    trace_drives,
    u8,
)
from .program import Program

__all__ = [
    "BOOT_CYCLES",
    "Call",
    "Cut",
    "FrameHost",
    "RunState",
    "Stage",
    "WhoWrites",
    "boot",
    "capture_frame",
    "cut",
    "frame_cycles",
    "mask",
    "observe",
    "play",
    "real_roms",
    "resume",
    "run",
    "snapshot",
    "stages",
    "start",
    "states",
    "where",
    "who_writes",
]

#: The cycles a cold start may take to reach ``vagrant_moses.kernal.READY``.
BOOT_CYCLES = 5_000_000
#: The I/O window the trace logs.
WINDOW = (mm.IO_BASE, mm.IO_LAST + 1)
_ROMS = ("basic", "chargen", "kernal")
_BASES = {
    mm.BASIC: mm.BASIC_BASE,
    mm.KERNAL: mm.KERNAL_BASE,
    mm.CHARGEN: mm.CHARGEN_BASE,
}


class Call(NamedTuple):
    """A call the host makes from the idle loop: ``pc`` with ``a``, ``$01`` set to ``port``
    (None: as it is) and the interrupt flag set (``sei``) or as it is."""

    pc: int
    a: int = 0
    port: Optional[int] = None
    sei: bool = False


def real_roms():
    """The real BASIC, CHARGEN and KERNAL by base (``vagrant_moses.roms.load_roms``).

    Raises:
      vagrant_moses.roms.RomFetchError: a ROM is unavailable.
    """
    return vroms.load_roms(_ROMS)


def _cartridge_reset(m, cartridge):
    m.attach_cartridge(cartridge)
    vector = mm.CPU_RESET_VECTOR
    entry = m[vector] | m[vector + 1] << 8
    m.reset(entry)
    m.mpu.pc = entry
    return m


def boot(roms, ntsc=False, cartridge=None):
    """A vagrant-moses ``Machine`` with ``roms``, reset through the KERNAL's reset vector and
    run by a driver program until it idles at ``vagrant_moses.kernal.READY``. With a cartridge,
    return at reset so the caller sees the complete autostart sequence.

    Raises:
      RuntimeError: the KERNAL does not reach ``READY`` within :data:`BOOT_CYCLES`.
    """
    return start(Machine(ntsc=ntsc, roms=roms), roms, cartridge=cartridge)


def start(m, roms, *, cartridge=None, tape=None, tape_play=(), inputs=()):
    """Boot a caller-built machine configured with ``roms`` and return it with media scheduled.

    With a cartridge the run begins at reset, otherwise at BASIC READY. Tape key
    times and freeze events count frames. Other input events count cycles.
    """
    if cartridge is not None:
        _cartridge_reset(m, cartridge)
    else:
        _ready(m, roms)
    return media(m, tape, tape_play, inputs)


def _ready(m, roms):
    m.reset(
        _byte(m, roms, mm.CPU_RESET_VECTOR, 7)
        | _byte(m, roms, mm.CPU_RESET_VECTOR + 1, 7) << 8
    )
    out = m.run_program(Program(BOOT_CYCLES).run_to([kernal.READY]))
    if out.status != "halt":
        raise RuntimeError("the KERNAL did not reach READY: %s" % (out,))


def _byte(m, roms, addr, bits):
    """The byte the CPU reads at ``addr`` under port bits ``bits``, ROM or RAM."""
    kind = int(mm.region(addr, bits))
    if kind in _BASES and _BASES[kind] in roms:
        return roms[_BASES[kind]][addr - _BASES[kind]]
    return m.ram[addr]


def observe(
    m,
    roms,
    cycles,
    calls=(),
    repeat=None,
    every=0,
    segments=(),
    regs=None,
    progress=False,
    end=None,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
    inputs=(),
):
    """:class:`~deity_informant_evidence.trace.Facts` of ``m`` (booted, with ``roms``) running ``cycles``
    cycles: leaving ``READY`` for ``regs`` (``pc`` and any of ``a x y sp p port_dir
    port_data``), or making ``calls`` (:class:`Call`) from an idle loop placed outside
    ``segments`` then ``repeat`` every ``every`` cycles; with neither, from where ``m`` is.
    A callable ``every(machine)`` supplies the next interval at each repeat entry.
    ``end``, the drives on ``m`` as :func:`run` takes them, gives ``(facts, end RunState)``.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if cartridge is not None:
        _cartridge_reset(m, cartridge)
    media(m, tape, tape_play, inputs)
    idle = _idle(m, segments) if calls or repeat else None
    if idle is not None:
        _loop(m, idle)
        regs = {"pc": idle}
    host = _Host(m, regs, idle, calls, repeat, every)
    return _observe(m, roms, cycles, host, progress, end)


def _loaders(roms):
    """KERNAL LOAD store PCs and their tape and serial receive buffers."""
    rom = bytes(roms.get(mm.KERNAL_BASE, b""))
    stores = ((0xFB41, 0xBD, 0xAC), (0xF51C, 0xA4, 0xAE))
    return {
        (pc, src)
        for pc, src, pointer in stores
        if rom.startswith(bytes((0x91, pointer)), pc - mm.KERNAL_BASE)
    }


def _trace(m, end, proto, desc=None, roms=None):
    """``(facts, more, host)``: the native trace's facts of ``m`` run by a fork of ``proto`` to
    cycle ``end`` and, given ``roms``, the fields observed beside it, else none. ``m`` is left
    disarmed where it ended."""
    sentinel = NOWHERE if proto.idle is None else proto.idle
    rec = smc.Recorder(m, bytes(m.ram), banked=True)
    tr = smc.Tracer(rec, smc.trace_table(), sentinel, WINDOW)
    rec.begin()
    one = proto.fork(m, rec, tr)
    if roms is not None:
        one.step = frame_cycles(m.ntsc)
        one.watch = watch = Watched(m, one.phased, sentinel, one.step)
        copied = _Copies(
            m,
            lambda cycles: phases(one.phased, cycles)[1],
            loaders=_loaders(roms),
            mapping=watch.mapping,
        )
        one.tick = _ticks(watch.take, copied.take)
        drives = trace_drives(m)
    one.arm()
    one.go(end, desc)
    more = {}
    if roms is not None:
        watch.close()
        more = {**copied.close(), "drives": drive_facts(drives)}
    rec.finish()
    facts = tr.facts()
    if roms is not None:
        more |= watch.facts([pc for pc, _ in facts.entries])
    rec.disarm()
    m.set_trap(None, set())
    return facts, more, one


def _ticks(*takes):
    """One tick making each of ``takes``."""

    def tick():
        for take in takes:
            take()

    return tick


def _observe(m, roms, cycles, proto, progress, end=None):
    """:func:`observe` of ``m`` run ``cycles`` cycles by a fork of the host ``proto``."""
    t0 = m.cycle
    f, more, one = _trace(m, t0 + cycles, proto, "trace" if progress else None, roms)
    out = lift(
        f,
        entry_sp={a: sorted(v) for a, v in one.entry_sp.items()},
        entry_port={a: sorted(map(list, v)) for a, v in one.entry_port.items()},
        **more,
    )
    return out if end is None else (out, snapshot(m, t0, one.watch.sid, end))


def _placed(image, segments, roms, ntsc, cartridge):
    m = boot(roms, ntsc, cartridge)
    mem = np.frombuffer(bytes(image), np.uint8)
    for lo, hi in segments:
        m.ram[lo:hi] = mem[lo:hi].tobytes()
    return m


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def run(
    image,
    entry,
    frames,
    segments,
    roms=None,
    ntsc=False,
    progress=False,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """Facts of ``frames`` frames of a booted C64 with ``image``'s ``segments`` (``[lo, hi)``)
    placed, entered at ``entry`` from BASIC's idle state as ``SYS`` enters it; ``inputs`` are
    vagrant-moses input events ``(cycle, kind, *args)``, ``cycle`` counted from the run's start,
    except ``(frame, "freeze")`` which counts frames.
    ``drives`` specifies ``(unit, model, disk)`` drives on the serial bus (``peripherals.attach``);
    ``end`` gives ``(facts, state)``, with the :class:`RunState` where the run ended."""
    roms = real_roms() if roms is None else roms
    m = _placed(image, segments, roms, ntsc, cartridge)
    kw = {
        "calls": [] if entry is None else [Call(entry)],
        "segments": segments,
        "progress": progress,
    }
    return _observed(
        m, roms, frames, inputs, drives, end, tape=tape, tape_play=tape_play, **kw
    )


def _observed(m, roms, frames, inputs, drives, end, **kw):
    """:func:`observe` (with ``kw``) for ``frames`` frames of ``m`` with ``inputs`` and
    ``drives`` (``peripherals.prepare``); ``end`` as :func:`run` takes it."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    drives = tuple(drives)
    prepare(m, inputs, drives)
    return observe(
        m, roms, frames * frame_cycles(m.ntsc), end=drives if end else None, **kw
    )


def _resumed(image, regs, roms, ntsc, chips, cartridge):
    """``(machine, regs)``: a booted C64 given ``image`` as its whole RAM, to leave ``READY``
    for ``regs``; or, with ``chips`` (an x64sc snapshot's bytes), a machine resumed at
    ``regs`` with the snapshot's chip state (``vagrant_moses.vsf.machine``) and no regs.
    """
    if chips is not None:
        ram = np.zeros(0x10000, np.uint8)
        mem = np.frombuffer(bytes(image)[:0x10000], np.uint8)
        ram[: mem.size] = mem
        m = vsf.machine(bytes(chips), ram.tobytes(), regs, roms)
        if cartridge is not None:
            m.attach_cartridge(cartridge)
        m.mpu.pc = regs["pc"]
        return m, None
    m = boot(roms, ntsc, cartridge)
    m.ram[0:0x10000] = bytes(image)[:0x10000]
    return m, dict(regs)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def resume(
    image,
    regs,
    frames,
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """Facts of ``frames`` frames of a booted C64 given ``image`` as its whole RAM and the CPU
    ``regs``: ``pc``, and any of ``a``, ``x``, ``y``, ``sp``, ``p``, ``port_dir``,
    ``port_data`` (else the booted machine's); ``chips``, an x64sc snapshot (VSF) the RAM
    came from, gives the chips' state and PAL or NTSC. ``inputs`` count from the resume.
    """
    roms = real_roms() if roms is None else roms
    m, registers = _resumed(image, regs, roms, ntsc, chips, cartridge)
    return _observed(
        m,
        roms,
        frames,
        inputs,
        drives,
        end,
        regs=registers,
        progress=progress,
        tape=tape,
        tape_play=tape_play,
    )


def mask(m):
    """Mask every interrupt source of ``m``'s VIC-II and CIAs and acknowledge what is pending,
    as sidplayfp's PSID driver does before init."""
    m.io_write(mm.VIC_IRQ_ENABLE, 0)
    m.io_write(mm.VIC_IRQ_STATUS, 0xFF)
    for icr in (mm.CIA1_ICR, mm.CIA2_ICR):
        m.io_write(icr, 0x7F)
        m.io_read(icr)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def play(
    image,
    segments,
    entries,
    songs,
    frames,
    roms=None,
    ntsc=False,
    quiet=True,
    progress=False,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
    cia_songs=(),
):
    """Facts of a tune on a booted C64 with ``image``'s ``segments`` placed, per song (from 1):
    init with A the song less one, then play for ``frames`` video frames. Play runs once
    per frame except for the 1-based songs in ``cia_songs``, where CIA1 timer A's latch
    at each play entry sets the interval to the next call (latch + 1 cycles). ``entries``
    is ``((init, port), (play, port))`` (play None: none) with each one's ``$01``; ``quiet``
    masks the interrupts first (:func:`mask`, a PSID), else not (an RSID). ``inputs`` per song.
    Frames may be an integer or a mapping keyed by every requested song (else KeyError).
    ``end`` gives ``(facts, {song: RunState where the song's run ended})``."""
    roms, drives = real_roms() if roms is None else roms, tuple(drives)
    (init, init_port), (play_pc, play_port) = entries or ((None, None), (None, None))
    inputs, tape_play = tuple(inputs), tuple(tape_play)
    frame, ended = frame_cycles(ntsc), drives if end else None
    cia_songs = frozenset(cia_songs)
    out, ends = Facts(), {}
    for song in songs:
        count = frames[song] if isinstance(frames, Mapping) else frames
        m = prepare(_placed(image, segments, roms, ntsc, cartridge), inputs, drives)
        if quiet and init is not None:
            mask(m)
        rep = Call(play_pc, 0, play_port, True) if play_pc else None
        first = [] if init is None else [Call(init, song - 1, init_port, True)]
        f = observe(
            m,
            roms,
            count * frame,
            first,
            rep,
            kernal.jiffy if song in cia_songs else frame,
            segments,
            None,
            progress,
            ended,
            tape=tape,
            tape_play=tape_play,
        )
        if end:
            f, ends[song] = f
        out = out.union(f)
    return (out, ends) if end else out


_PROBE = 128


class Stage(NamedTuple):
    """A stage of a run (:func:`stages`): from its cut, the first execution of ``pc`` at
    ``cycle``, to cycle ``end``; its :class:`~deity_informant_evidence.trace.Facts` and its
    :class:`RunState` at the cut."""

    pc: int
    cycle: int
    end: int
    facts: Facts
    state: RunState


class _Cutter(_Host):
    """The pass that finds a run's cuts: the first execution of each address in ``pcs``, of
    each candidate in ``cand`` while it holds a byte the run wrote (a stage) and the decode a
    :meth:`probe` waits for."""

    def __init__(self, m, registers, idle, calls, cand=(), pcs=(), wrote=None):
        super().__init__(m, registers, idle, calls, None, 0)
        self.t0 = m.cycle
        self.ref = u8(m.ram)
        self.wrote = np.zeros(0x10000, bool) if wrote is None else wrote
        self.cand, self.pcs = set(cand), set(pcs)
        self.cuts, self.reached = [], {}
        self.probing, self.decoded = False, None

    def _rearm(self, mc):
        if self.probing and not self.start:
            mc.set_trap(self.trap, mc.WATCH_ALL)
            return
        super()._rearm(mc)

    def trap(self, mc):
        if self.probing and not self.start:
            self.probing, self.decoded = False, mc.cycle - self.t0
            mc.stop = True
            self._rearm(mc)
        return super().trap(mc)

    def _site(self, mc, pc):
        if pc in self.pcs:
            self.pcs.discard(pc)
            self.reached[pc] = mc.cycle - self.t0
        if (
            pc in self.cand
            and mm.region(pc, mc.bits) == mm.RAM
            and mc.ram[pc] != self.ref[pc]
        ):
            self.cand.discard(pc)
            self.cuts.append((pc, mc.cycle - self.t0))
            self._seen(mc, pc)
        if pc in self.sites and pc not in self.cand and pc not in self.pcs:
            self.sites.discard(pc)
            self._rearm(mc)

    def _seen(self, mc, pc):
        """Take the run of bytes the run writes around ``pc`` as they are now as the new
        stage's own."""
        lo = np.flatnonzero(~self.wrote[:pc])
        hi = np.flatnonzero(~self.wrote[pc:])
        lo = int(lo[-1]) + 1 if lo.size else 0
        hi = pc + int(hi[0]) if hi.size else 0x10000
        self.ref[lo:hi] = u8(mc.ram)[lo:hi]

    def probe(self):
        """Run to the next decode: its cycle, or None when the CPU jams first."""
        self.probing, self.decoded = True, None
        self._rearm(self.m)
        while self.decoded is None and not self.m.jammed:
            self.m.run(self.m.cycle + _PROBE)
            self.m.stop = False
        self.probing = False
        self._rearm(self.m)
        return self.decoded


class _Plan(NamedTuple):
    """A run to repeat: the machine at its start, the host's arguments and the drives attached."""

    m: object
    regs: dict
    idle: Optional[int]
    calls: list
    drives: tuple = ()

    def host(self, m, cls=_Host, **kw):
        """A ``cls`` host of the run on ``m``, a clone of :attr:`m`."""
        return cls(m, self.regs, self.idle, self.calls, **kw)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _plan(
    image,
    entry,
    segments,
    roms,
    ntsc,
    chips,
    inputs,
    drives,
    cartridge,
    tape,
    tape_play,
):
    """The :class:`_Plan` of a run entered at ``entry`` as ``SYS`` enters it with ``image``'s
    ``segments`` placed, or (``entry`` a dict of registers) resumed with ``image`` as RAM and
    the snapshot ``chips``, as :func:`resume`; ``inputs`` and ``drives``, which every clone keeps.

    Raises:
      ValueError: ``chips`` with an ``entry`` that is not a dict of registers.
    """
    drives = tuple(drives)
    idle, calls, registers = None, [], None
    if isinstance(entry, dict):
        m, registers = _resumed(image, entry, roms, ntsc, chips, cartridge)
    else:
        if chips is not None:
            raise ValueError(
                "chips resume a snapshot: entry must be a dict of registers"
            )
        m = _placed(image, segments, roms, ntsc, cartridge)
        if entry is not None:
            idle = _idle(m, segments)
            _loop(m, idle)
            registers, calls = {"pc": idle}, [Call(entry)]
    prepare(m, inputs, drives)
    media(m, tape, tape_play, ())
    return _Plan(m, registers, idle, calls, drives)


def capture_frame(
    image,
    entry,
    frames,
    segments=(),
    roms=None,
    ntsc=False,
    progress=None,
    chips=None,
    inputs=(),
    drives=(),
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """Capture the last of ``frames`` complete VIC-II rasters from the launch used by
    :func:`stages`. The returned ``vagrant_moses.raster.Raster`` retains setup writes.
    Optional ``progress(completed, total)`` runs once per complete frame.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image,
        entry,
        segments,
        roms,
        ntsc,
        chips,
        inputs,
        drives,
        cartridge,
        tape,
        tape_play,
    )
    machine = plan.m
    host = plan.host(machine)
    host.arm()
    try:
        return raster.capture(machine, frames, roms[mm.CHARGEN_BASE], progress)
    finally:
        machine.set_trap(None, set())


def _candidates(plan, total, progress):
    """``(starts, written)``: the instruction starts a run stores a byte other than the one it
    started with to, and the addresses it stores to as a mask."""
    m = plan.m.clone()
    f, _, _ = _trace(m, m.cycle + total, plan.host(m), "trace" if progress else None)
    ref = u8(plan.m.ram)
    wrote = np.zeros(0x10000, bool)
    wrote[[a for a, _ in f.writes]] = True
    changed = {a for a, v in f.writes if any(x != ref[a] for x in v)}
    return changed.intersection(f.starts), wrote


def _cuts(plan, total, cand, pcs, cycles, progress, wrote=None):
    """``(stage cuts, {pc: cycle}, {cycle: decode cycle}, end)``: the stage cuts ``(pc,
    cycle)``, the first execution of each pc in ``pcs``, the first decode from each of
    ``cycles`` and the end of the run, the first decode from ``total`` or the jam."""
    m = plan.m.clone()
    host = plan.host(m, _Cutter, cand=cand, pcs=pcs, wrote=wrote)
    host.arm(set(cand) | set(pcs))
    decodes = {}
    pbar = (
        tqdm(total=total, desc="cuts", unit="cyc", unit_scale=True)
        if progress
        else None
    )
    last = None
    for c in sorted({c for c in cycles if c < total}) + [total]:
        if last is not None and last >= c:
            decodes[c] = last
            continue
        host.go(host.t0 + c, pbar=pbar)
        if m.jammed:
            break
        decodes[c] = last = host.probe()
    if pbar is not None:
        pbar.close()
    m.set_trap(None, set())
    end = decodes.pop(total, None)
    end = m.cycle - host.t0 if end is None else end
    return [c for c in host.cuts if c[1] < end], host.reached, decodes, end


def _replay(plan, marks, forks, progress, bus=None, history=None, accesses=None):
    """``{cycle: (state, fork)}``: the run repeated to each cycle of ``marks`` (ascending),
    its :func:`snapshot` there and, at those in ``forks``, ``(machine, host)`` to continue.
    """
    m = plan.m.clone()
    host = plan.host(m)
    host.arm()
    t0, sid = m.cycle, np.zeros(mm.SID_STRIDE, np.uint8)
    if accesses is not None:
        m.access_arm(frame_cycles(m.ntsc) + 2)
    if history is not None or accesses is not None:
        m.history_arm(frame_cycles(m.ntsc) + 2)
    rec, tr = listen(m, host, bus, history, accesses)
    out = {}
    pbar = tqdm(
        total=max(marks, default=0),
        desc="replay",
        unit="cyc",
        unit_scale=True,
        disable=not progress,
    )
    for c in marks:
        host.go(t0 + c, pbar=pbar)
        if host.tick is not None:
            host.tick()
        for addr, value, write in tr.snap()[0]:
            if write:
                sid[(addr - mm.SID_BASE) % mm.SID_STRIDE] = value
        fork = None
        if c in forks:
            rec.disarm()
            k = m.clone()
            fork = (k, host.fork(k))
            rec, tr = listen(m, host, bus, history, accesses)
        out[c] = (snapshot(m, t0, sid, plan.drives), fork)
    pbar.close()
    rec.disarm()
    return out


def _total(frames, m):
    return frames * frame_cycles(m.ntsc)


def _at(plan, total, cuts, progress):
    """The cycle of each of ``cuts`` (:class:`Cut` or :func:`cut` text) in the run of
    ``plan`` of ``total`` cycles, None for one it never reaches."""
    cuts = [c if isinstance(c, Cut) else cut(c) for c in cuts]
    staged = any(c.kind in ("stage", "unpacked") for c in cuts)
    cand, wrote = _candidates(plan, total, progress) if staged else (set(), None)
    pcs = {c.value for c in cuts if c.kind == "pc"}
    cycles = {c.value for c in cuts if c.kind == "cycle"}
    found, reached, decodes, end = _cuts(
        plan, total, cand, pcs, cycles, progress, wrote
    )
    stage = [0] + [c for _, c in found]
    want = []
    for c in cuts:
        if c.kind == "end":
            want.append(end)
        elif c.kind == "pc":
            want.append(reached.get(c.value))
        elif c.kind == "cycle":
            want.append(decodes.get(c.value))
        elif c.kind == "stage":
            want.append(stage[c.value] if c.value < len(stage) else None)
        else:
            want.append(stage[-1] if len(stage) > 1 else None)
    return want


def states(
    image,
    entry,
    frames,
    segments=(),
    at=(Cut("end"),),
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """The :class:`RunState` at each :class:`Cut` (or :func:`cut` text) of ``at``, None for one
    the run never reaches, in a run of ``frames`` frames of a booted C64: entered at ``entry``
    as ``SYS`` enters it with ``image``'s ``segments`` (``[lo, hi)``) placed, as :func:`run`;
    or, ``entry`` a dict of registers, given ``image`` as RAM (and ``chips``) as :func:`resume`.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image,
        entry,
        segments,
        roms,
        ntsc,
        chips,
        inputs,
        drives,
        cartridge,
        tape,
        tape_play,
    )
    want = _at(plan, _total(frames, plan.m), at, progress)
    got = _replay(plan, sorted({w for w in want if w is not None}), (), progress)
    return [None if w is None else got[w][0] for w in want]


def stages(
    image,
    entry,
    frames,
    segments=(),
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
    bus=None,
    history=None,
    accesses=None,
):
    """The :class:`Stage` list of a run (as :func:`states` runs it): a stage starts at the run's
    start, then at each first execution of a byte the run wrote there since its start, or since
    the stage cut of the run of written bytes it lies in; an address cuts once. ``end=True``:
    ``(stages, state)`` with the :class:`RunState` ``states(..., at=["end"])`` gives.

    Optional ``bus(machine, writes)`` observes the unbroken stage replay. It receives
    the initial machine and an empty array, then batches of smc.bus_watch transfers
    with absolute cycle timestamps at most one frame apart through the final cut.
    Optional ``history(machine, instructions, writes)`` receives the same batches plus
    native C64 instruction starts in cycle order, as a structured array.
    Optional ``accesses(machine, instructions, transfers, writes)`` adds native
    data transfers with cycle, instruction start, mapping, physical target,
    direction, dummy flag and value. Join by instruction start across batches.
    Callbacks can be combined.
    Treat the machine and write batches as read-only."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image,
        entry,
        segments,
        roms,
        ntsc,
        chips,
        inputs,
        drives,
        cartridge,
        tape,
        tape_play,
    )
    total = _total(frames, plan.m)
    cand, wrote = _candidates(plan, total, progress)
    found, _, _, last = _cuts(plan, total, cand, (), (), progress, wrote)
    first = plan.regs["pc"] if plan.regs else plan.m.mpu.pc
    pcs = [plan.calls[0].pc if plan.calls else first] + [p for p, _ in found]
    at = [0] + [c for _, c in found]
    got = _replay(
        plan,
        sorted(
            {*at, last}
            if end or any(x is not None for x in (bus, history, accesses))
            else at
        ),
        set(at),
        progress,
        bus,
        history,
        accesses,
    )
    out = []
    for k, (pc, c) in enumerate(zip(pcs, at)):
        stop = at[k + 1] if k + 1 < len(at) else last
        state, (m, proto) = got[c]
        facts = _observe(m, roms, stop - c, proto, progress)
        out.append(Stage(pc, c, stop, facts, state))
    return (out, got[last][0]) if end else out


def where(states_, value):
    """Where ``value`` (a byte, or a byte string) lives in the RAM of each of ``states_``
    (:class:`RunState` or :class:`Stage`; None stays None): its ascending start addresses.
    """
    needle = np.frombuffer(
        bytes([value]) if isinstance(value, int) else bytes(value), np.uint8
    )
    if not needle.size:
        raise ValueError("an empty value is everywhere")
    out = []
    for s in states_:
        if s is None:
            out.append(None)
            continue
        ram = (s.state if isinstance(s, Stage) else s).ram
        hits = np.lib.stride_tricks.sliding_window_view(ram, needle.size) == needle
        out.append(np.flatnonzero(hits.all(1)).tolist())
    return out


class WhoWrites(NamedTuple):
    """The writes to a range up to a cut (:func:`who_writes`): ``last`` ``{address: {kind, pc,
    op, cycle}}`` for each byte whose value a write changed, ``log`` the writes oldest first as
    dicts of ``cycle addr pc value old op kind``, ``dropped`` the writes ``log`` lost.
    """

    last: dict
    log: list
    dropped: int


def _writer(row, t0):
    kind = smc.WRITERS[int(row["kind"])]
    op = int(row["op"]) if kind in ("cpu", "cpu_port") else None
    return {
        "kind": kind,
        "pc": int(row["pc"]),
        "op": op,
        "cycle": int(row["cycle"]) - t0,
    }


def who_writes(
    image,
    entry,
    frames,
    lo,
    hi=None,
    segments=(),
    at=Cut("end"),
    limit=smc.WATCH_LIMIT,
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """:class:`WhoWrites` of ``lo..hi`` (inclusive; ``hi`` None: ``lo`` alone) in a run as
    :func:`states` runs it, up to the :class:`Cut` ``at`` (None if the run never reaches it):
    each byte's last writer (``vagrant_moses.smc.Recorder.writers``) and the latest ``limit``
    writes (``Recorder.watch``). Cycles count from the run's start; host writes are not kept.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    hi = lo if hi is None else hi
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image,
        entry,
        segments,
        roms,
        ntsc,
        chips,
        inputs,
        drives,
        cartridge,
        tape,
        tape_play,
    )
    until = _at(plan, _total(frames, plan.m), [at], progress)[0]
    if until is None:
        return None
    m = plan.m.clone()
    rec = smc.Recorder(m, bytes(m.ram), banked=True)
    w = rec.watch(lo, hi, limit)
    rec.begin()
    host = plan.host(m, rec=rec)
    host.arm()
    t0 = m.cycle
    host.go(t0 + until, "writes" if progress else None)
    rec.finish()
    rows = rec.writers(lo, hi)
    logged = rec.writes(w)
    rec.disarm()
    m.set_trap(None, set())
    keep = (rows["kind"] != 0) & (rows["kind"] != smc.WRITERS.index("host"))
    last = {lo + int(k): _writer(rows[k], t0) for k in np.flatnonzero(keep)}
    log = [
        dict(
            _writer(r, t0),
            addr=int(r["addr"]),
            value=int(r["value"]),
            old=int(r["old"]),
        )
        for r in logged.log
    ]
    return WhoWrites(last, log, int(logged.dropped))
