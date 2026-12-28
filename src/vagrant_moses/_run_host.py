"""Cycle scheduling and call handling for free runs and their replays."""

from collections import defaultdict

import numpy as np
from tqdm import tqdm

from . import kernal
from . import memmap as mm
from . import smc
from ._run_watch import listen

_I = 0x04


def frame_cycles(ntsc=False):
    """CPU cycles in one video frame."""
    v = mm.video(ntsc)
    return v.lines * v.cycles_per_line


class Host:
    """One pass: enters ``calls`` from the idle loop at ``idle``, then ``every`` cycles calls
    ``repeat``; with a ``tracer``, traces calls, and idle time unless there is a ``repeat``.
    ``tick``, when set, is called every ``step`` cycles of :meth:`go`; ``hosted`` holds the
    host's own writes ``(cycle, address, value)``."""

    # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments

    def __init__(
        self, m, start, idle, calls, repeat=None, every=0, rec=None, tracer=None
    ):
        self.cont = start is None
        self.m, self.start, self.idle, self.calls = (
            m,
            dict(start or {}),
            idle,
            list(calls),
        )
        self.repeat, self.every, self.due = repeat, every, None
        self.played, self.playing, self.goal = 0, False, None
        self.rec, self.tr = rec, tracer
        self.entry_sp = defaultdict(set)
        self.entry_port = defaultdict(set)
        self.sites, self.idling = set(), idle is not None
        self.phased, self.hosted, self.tick, self.step = [], [], None, 0
        self.watch = None

    def arm(self, sites=()):
        """Trap at ``sites`` and the idle loop."""
        self.sites = set(sites)
        if self.cont:
            self._phase(self.m, smc.Tracer.CALL, self.m.mpu.sp)
        self._rearm(self.m)

    def fork(self, m, rec=None, tracer=None):
        """A host of the same calls on ``m``, which is where this one's machine is now: one
        that has left ``READY`` continues the run as it is."""
        h = type(self).__new__(type(self))
        Host.__init__(
            h,
            m,
            self.start or None,
            self.idle,
            self.calls,
            self.repeat,
            self.every,
            rec,
            tracer,
        )
        h.due, h.idling = self.due, self.idling
        h.played, h.playing = self.played, self.playing
        return h

    def _phase(self, mc, phase, sp=0):
        """Enter the trace's ``phase``, noting the cycle it opens or closes on."""
        if self.tr is not None:
            self.tr.phase(phase, sp)
            self.phased.append((mc.cycle, phase != smc.Tracer.NONE))

    def _rearm(self, mc):
        if self.start:
            sites = (
                frozenset({kernal.READY}) if mc.cart_state() is None else mc.WATCH_ALL
            )
            mc.set_trap(self.trap, sites)
            return
        idle = {self.idle} if self.idling else set()
        mc.set_trap(self.trap, frozenset(self.sites | idle))

    def _begin(self, mc):
        """Leave ``READY`` for the start registers."""
        r = mc.mpu
        for addr, k in ((0, "port_dir"), (1, "port_data")):
            if k in self.start:
                self._write(addr, self.start.pop(k))
        pc = self.start.pop("pc")
        for k, v in self.start.items():
            setattr(r, k, v)
        r.pc = pc
        self.start = {}
        if self.idle is None:
            self._phase(mc, smc.Tracer.CALL, r.sp)
        self._rearm(mc)

    def _write(self, addr, value):
        self.hosted.append((self.m.cycle, addr, value))
        if self.rec is not None:
            self.rec.host_write(addr, value)
        else:
            self.m[addr] = value

    def _enter(self, mc, call):
        r = mc.mpu
        ret = (self.idle - 1) & 0xFFFF
        self._write(0x100 | r.sp, ret >> 8)
        self._write(0x100 | ((r.sp - 1) & 0xFF), ret & 0xFF)
        r.sp = (r.sp - 2) & 0xFF
        if call.port is not None:
            self._write(1, call.port)
        r.a = call.a & 0xFF
        if call.sei:
            r.p = r.p | _I
        r.pc = call.pc
        self.entry_sp[call.pc].add(r.sp)
        self.entry_port[call.pc].add((mc.port_dir, mc.port_data))
        self._phase(mc, smc.Tracer.CALL, r.sp)

    def trap(self, mc):
        if self.start:
            self._begin(mc)
            return True
        pc = mc.mpu.pc
        if pc != self.idle:
            self._site(mc, pc)
            return False
        if self.repeat is not None:
            self._phase(mc, smc.Tracer.NONE)
        if self.playing:
            self.played += 1
            self.playing = False
            if self.played == self.goal:
                mc.stop = True
                return False
        if self.calls:
            self._enter(mc, self.calls.pop(0))
            return True
        if self.repeat is None:
            self._phase(mc, smc.Tracer.CALL, mc.mpu.sp)
            mc.mpu.p = mc.mpu.p & ~_I
            self.idling = False
            self._rearm(mc)
            return False
        if self.due is None:
            self.due = mc.cycle
        if mc.cycle < self.due:
            self.idling = False
            self._rearm(mc)
            mc.stop = True
            return False
        self.due += self.every(mc) if callable(self.every) else self.every
        self.playing = True
        self._enter(mc, self.repeat)
        return True

    def _site(self, mc, pc):
        """A trapped ``pc`` other than the idle loop's; a subclass's hook."""

    def go(self, end, desc=None, pbar=None, *, plays=None):
        """Run to ``end`` or until ``played`` reaches ``plays`` completed repeat calls.
        ``desc`` shows a bar, or ``pbar`` advances a caller's cycle bar."""
        self.goal = plays
        own = pbar is None and desc is not None
        counted = own and plays is not None
        if own:
            total = plays - self.played if counted else end - self.m.cycle
            pbar = tqdm(
                total=total,
                desc=desc,
                unit="call" if counted else "cyc",
                unit_scale=True,
            )
        ticked = self.m.cycle
        while self.m.cycle < end and not self.m.jammed:
            if plays is not None and self.played >= plays:
                break
            before, done = self.m.cycle, self.played
            due = self.due if self.due is not None and self.due > before else end
            limit = min(due, end, ticked + self.step) if self.step else min(due, end)
            self.m.run(limit)
            self.m.stop = False
            if self.due is not None and self.m.cycle >= self.due:
                self.idling = True
                self._rearm(self.m)
            tick = self.tick if self.m.cycle >= ticked + self.step else None
            if tick is not None:
                tick()
                ticked = self.m.cycle
            if pbar is not None:
                pbar.update(self.played - done if counted else self.m.cycle - before)
        if own:
            pbar.close()


def _idle(m, segments):
    """Where the three-byte idle loop goes: the highest run of ``$00``/``$FF`` bytes (the
    power-on fill) below the I/O page, above the stack and outside ``segments``."""
    mem = np.frombuffer(bytes(m.ram), np.uint8)[: mm.IO_BASE]
    free = (mem == 0) | (mem == 0xFF)
    for lo, hi in segments:
        free[lo : min(hi, mm.IO_BASE)] = False
    ok = np.lib.stride_tricks.sliding_window_view(free, 3).all(1)
    ok[:0x200] = False
    at = np.flatnonzero(ok)
    if not at.size:
        raise RuntimeError("no free RAM for the idle loop")
    return int(at[-1])


def _loop(m, idle):
    """Place the idle loop, a ``JMP`` to itself, at ``idle``."""
    m.ram[idle : idle + 3] = bytes([0x4C, idle & 0xFF, idle >> 8])


class FrameHost(Host):
    """Schedule calls or free execution on a caller-owned, started machine.

    `mark(number, cycle)` receives one-based repeat entries, visits to `site`,
    or completed video periods. `init` is the initial call cycle or the
    cycle at construction for free execution.
    """

    def __init__(
        self,
        machine,
        *,
        first=None,
        segments=(),
        repeat=None,
        every=None,
        site=None,
        mark=None,
        idle=None,
        recorder=None,
        tracer=None,
    ):
        if repeat is not None and (first is None or site is not None):
            raise ValueError("repeat requires first and excludes site")
        if first is not None:
            idle = _idle(machine, segments)
            _loop(machine, idle)
        period = frame_cycles(machine.ntsc)
        super().__init__(
            machine,
            {"pc": idle} if first else None,
            idle,
            [first] if first else [],
            repeat,
            every or period,
            recorder,
            tracer,
        )
        self.site, self.mark, self.number = site, mark, 0
        self.init = machine.cycle
        if repeat is None and site is None:
            self.step, self.tick = period, self._mark

    def _mark(self):
        self.number += 1
        if self.mark is not None:
            self.mark(self.number, self.m.cycle)

    def _site(self, mc, pc):
        self._mark()

    def _enter(self, mc, call):
        if self.playing:
            self._mark()
        else:
            self.init = mc.cycle
            mc.clear_last_load()
        super()._enter(mc, call)

    def enter(self, call):
        """Inject one call from a custom trap, returning through the configured idle PC."""
        if self.idle is None:
            raise ValueError("enter needs an idle return address")
        super()._enter(self.m, call)
        self.phased.clear()
        self.hosted.clear()

    def run_frames(self, frames, *, budget=None, desc=None, accesses=None):
        """Run for video periods or completed repeats, with an optional cycle budget."""
        if frames < 1:
            raise ValueError("frames must be positive")
        limit = frames * frame_cycles(self.m.ntsc) if budget is None else budget
        goal = self.played + frames if self.repeat is not None else None
        saved = self.tick, self.step
        recorder = None
        if accesses is not None:
            if self.rec is not None or self.m.access_armed or self.m.history_armed:
                raise ValueError("accesses needs an unarmed machine")
            size = frame_cycles(self.m.ntsc) + 2
            self.m.access_arm(size)
            self.m.history_arm(size)
            recorder, _ = listen(self.m, self, None, None, accesses)
        try:
            self.arm(() if self.site is None else (self.site,))
            if recorder is not None:
                drain = self.tick
                drain()
                if saved[0] is not None:

                    def tick():
                        drain()
                        saved[0]()

                    self.tick = tick
            self.go(self.m.cycle + limit, desc, plays=goal)
            if recorder is not None:
                drain()
        finally:
            self.m.set_trap(None, set())
            if recorder is not None:
                recorder.disarm()
                self.m.access_disarm()
                self.m.history_disarm()
                self.tick, self.step = saved
        if goal is not None and self.played < goal:
            raise ValueError(f"completed {self.played} of {goal} play calls")
