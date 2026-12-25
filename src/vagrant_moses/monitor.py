#!/usr/bin/env python3
"""A vagrant-moses C64 behind the BinMon surface the live driver uses.

Waits are cycle budgets (``timeout`` seconds of PAL time, by the clock's rate) that raise
like an expired VICE wait. Checkpoints follow VICE's ``DO_INTERRUPT``: a step that ends at
a boundary stops before that boundary's checkpoint test, which runs on the next resume. A
monitor's ``clock`` runs the machine to pass time (:class:`MachineClock`).
"""

import contextlib
import copy
import dataclasses
import math

from . import _monitor_memory
from ._monitor_io import MonitorIO
from .drive import motor_on
from .runlog import RunLog
from vagrant_moses import memmap as vmm
from vice_driver.binmon import CHECK_EXEC, BinMon, BinmonError, Checkpoint, HISTORY_MAX
from vice_driver.keys import lookup

PAL_FRAME_CYCLES = vmm.PAL.cycles_per_frame
_LONGEST = 8  # cycles of the longest 6510 instruction


def cycles(seconds):
    """A wait's cycle budget: ``seconds`` of PAL time."""
    return max(1, int(seconds * vmm.PAL.clock_hz))


@dataclasses.dataclass(frozen=True)
class MachineClock:
    """A ``vice_driver.clock.Clock`` that passes time by running ``monitor``'s machine,
    ``rate`` emulated seconds to each of its own, at the machine's PAL or NTSC clock."""

    monitor: "EmuMon"
    rate: float = 1

    def _hz(self):
        return vmm.video(self.monitor.m.ntsc).clock_hz * self.rate

    def monotonic(self):
        """Seconds since the machine's power-on."""
        return self.monitor.m.cycle / self._hz()

    def sleep(self, seconds, /):
        """:meth:`EmuMon.run_cycles` for ``seconds``, at least one instruction."""
        self.monitor.run_cycles(max(1, math.ceil(seconds * self._hz())))


class EmuMon(MonitorIO):
    """BinMon over a vagrant-moses ``Machine``, whose trap it owns.

    ``clock`` is a :class:`MachineClock` until another is assigned. ``on_run``, when set,
    is called with the machine after each run the monitor makes, and runs are then short
    enough for the C64's history and access rings to hold all that one records.

    Every stop leaves the CPU about to execute the instruction at ``pc``. The machine's
    unread ``events`` log is emptied on every machine taken, so forks do not copy it."""

    def __init__(self, machine, marker=None, *, history=HISTORY_MAX):
        super().__init__(machine)
        self._history = history
        self.marker = marker
        if machine.reset_pending:
            machine.run(machine.cycle + 1, boundary=True)
        self.auto_resume = False
        self._cps = {}
        self._at = {}  # pc -> enabled checkpoints there
        self._run_cp = {}  # run_until_pc's stop checkpoint per target
        self._steps = 0
        self._owed = False  # a step stopped here before this boundary's test
        self._parked = True  # stopped at a decode, by a step or a checkpoint
        self._hits = set()
        self.clock = MachineClock(self)
        self.on_run = None
        self._own(machine)

    def clone(self, machine=None):
        """An independent monitor on ``machine`` (default ``self.m.clone()``) carrying
        every checkpoint and count, the checkpoint caches kept on it, the owed boundary
        test and a held tap, so both run identically from here. It records in rings as
        large as this one's, and ``on_run`` is shared, or cloned if it has a ``clone``
        method, as a :class:`~vagrant_moses.runlog.RunLog` has. A :class:`MachineClock`
        becomes the twin's own at the same rate; any other assigned clock is shared."""
        twin = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, dict):  # checkpoint caches callers keep here too
                setattr(twin, name, dict(value))
        twin._cps = {n: dataclasses.replace(cp) for n, cp in self._cps.items()}
        twin._hits = set(self._hits)
        if isinstance(self.clock, MachineClock):
            twin.clock = dataclasses.replace(self.clock, monitor=twin)
        if hasattr(self.on_run, "clone"):
            twin.on_run = self.on_run.clone()
        twin._own(self.m.clone() if machine is None else machine)
        twin._watch()
        return twin

    def adopt(self, machine):
        """Run on ``machine`` from here (a clone of this one's), under this trap and
        recording as before."""
        self._own(machine)
        self._watch()

    def _own(self, machine):
        """Take ``machine``, arming the C64 rings the last one had and it has not."""
        history, access = self.m.history_limit, self.m.access_limit
        self.m = machine
        self._record()
        if history and not machine.history_armed:
            machine.history_arm(history)
        if access and not machine.access_armed:
            machine.access_arm(access)
        machine.clear_events()
        machine.set_trap(self._trap, set())

    def execution_state(self):
        """Hashable monitor state for a machine snapshot with fixed checkpoints."""
        return self._owed, self._parked, self._tap

    def native_ready(self):
        """Whether a driver program can run natively here: no held tap, no ``on_run``,
        and the only enabled checkpoints count the frame marker without stopping."""
        return (
            self._tap is None
            and self.on_run is None
            and all(
                cp.start == cp.end == self.marker and not cp.stop_when_hit
                for cp in self._cps.values()
                if cp.enabled
            )
        )

    def owes_marker(self):
        """Whether a step stopped on the frame marker before its test, which the next
        resume counts (a native run's marker count has it already decoded)."""
        return self._owed and self.m.mpu.pc == self.marker

    def ran(self, frames, owed):
        """Account a native driver program: ``frames`` marker arrivals counted, and
        (unless ``owed`` is None, no run op) parked owing the test when a step ended it.
        """
        for cp in self._cps.values():
            if cp.enabled:
                cp.hit_count += frames
        if owed is not None:
            self._owed, self._parked = owed, True

    def connect(self, *_a, **_kw):
        """No socket to open."""

    def exit(self):
        """VICE free-runs here; the emulator runs only inside waits."""

    def halted(self):
        """BinMon.halted: hold ``auto_resume`` off for the block."""

        @contextlib.contextmanager
        def hold():
            saved, self.auto_resume = self.auto_resume, False
            try:
                yield
            finally:
                self.auto_resume = saved

        return hold()

    # ---- the boundary hook -------------------------------------------------
    def _trap(self, m):
        if self._steps:
            self._steps -= 1
            if not self._steps:
                self._owed = True
                self._watch()
                m.stop = True
                return False
        self._test(m.mpu.pc)
        return False

    def _test(self, pc):
        for cp in self._at.get(pc, ()):
            cp.hit_count += 1
            if cp.stop_when_hit:
                self._hits.add(cp.checknum)
                self.m.stop = True

    def _watch(self):
        self._at = {}
        for cp in self._cps.values():
            for pc in range(cp.start, cp.end + 1) if cp.enabled else ():
                self._at.setdefault(pc, []).append(cp)
        self.m.watch = self.m.WATCH_ALL if self._steps else frozenset(self._at)

    def _now(self):
        """VICE's clock at this stop: the boundary before the decode cycle."""
        return self.m.cycle - self._parked

    def _span(self):
        """The most cycles a run may take before ``on_run`` drains the rings: an
        instruction takes two or more, and makes fewer accesses than it takes cycles,
        those of one cut at either end included."""
        if self.on_run is None:
            return math.inf
        history, access = 2 * self.m.history_limit, self.m.access_limit
        spans = (history, access and max(1, access - 2 * _LONGEST))
        return min(filter(None, spans), default=math.inf)

    def _run(self, budget, boundary=False):
        """Run for ``budget`` cycles, with ``boundary`` on to the next decode, or until a
        step ends or a stop checkpoint hits; whether one did."""
        self._hits = set()
        if self._owed:
            self._owed = False
            self._test(self.m.mpu.pc)
            if self._hits:
                return True
        self._parked = False
        end = self.m.cycle + budget
        while True:
            to = min(end, self.m.cycle + self._span())
            # A held tap is released on its own cycle, wherever the CPU stands.
            whole = boundary and (self._tap is None or self._tap[0] > to)
            self._run_to(to, boundary=whole)
            stopped = bool(self._hits or self._owed)
            self._parked = stopped or whole
            if self.on_run is not None:
                self.on_run(self.m)
            if stopped:
                return True
            if self.m.jammed:
                raise BinmonError(f"CPU JAM at ${self.m.mpu.pc:04X}")
            if self.m.cycle >= end and whole == boundary:
                return False

    def _resume(self, budget):
        """Run until a step ends or a stop checkpoint hits; returns the hits. A spent
        budget raises, leaving the machine where it stood."""
        if not self._run(budget):
            raise BinmonError(f"wait timed out after {budget} cycles")
        return self._hits

    # ---- execution -----------------------------------------------------------
    def run_cycles(self, count):
        """Run for ``count`` cycles and on to the next instruction boundary, whose
        checkpoint test is then done. A stop checkpoint ends the run where it hits and
        raises, as it does a wait for something else; the next run goes on from there.
        """
        if self._run(count, boundary=True):
            raise BinmonError(
                f"stopped at ${self.m.mpu.pc:04X} by checkpoints {sorted(self._hits)}"
            )

    def wait_until(self, ready, timeout, what):
        """Run until ``ready()``, tested now and after each frame; :class:`TimeoutError`
        naming ``what`` once ``timeout`` emulated seconds have passed without it."""
        end = self.m.cycle + timeout * vmm.video(self.m.ntsc).clock_hz
        while not ready():
            if self.m.cycle >= end:
                raise TimeoutError(f"{what}: not after {timeout} emulated seconds")
            self.run_cycles(self._frame_cycles)

    def wait_drive_idle(self, unit=8, timeout=60):
        """:meth:`wait_until` drive ``unit``'s motor is off, as its DOS leaves it some
        time after its last access."""
        self.wait_until(
            lambda: not motor_on(self.m, unit), timeout, f"drive {unit} motor off"
        )

    @contextlib.contextmanager
    def held(self, *keys):
        """Hold ``keys`` for the body: ``vice_driver.keys`` names or ``(row, col)``."""
        keys = [lookup(key) if isinstance(key, str) else key for key in keys]
        self.keymatrix_set((row, col, 1) for row, col in keys)
        try:
            yield
        finally:
            self.keymatrix_set((row, col, 0) for row, col in keys)

    def record(self, writers=False):
        """The :class:`~vagrant_moses.runlog.RunLog` of what runs from here, set as
        ``on_run``; ``writers`` arms the access capture it takes."""
        self.on_run = RunLog(writers)
        self.m.history_array()
        if writers:
            self.m.access_arm(2 * (self.m.history_limit + _LONGEST))
        return self.on_run

    def advance_instructions(self, count=1, step_over_subroutines=False):
        if step_over_subroutines:
            raise NotImplementedError("step over subroutines")
        self._steps = count
        self._watch()
        self._resume(PAL_FRAME_CYCLES * count)

    def run_until_pc(self, target, timeout, condition=None):
        if condition is not None:
            raise NotImplementedError("conditional run_until_pc")
        if self.m.mpu.pc == target:
            return
        cp = self._run_cp.get(target)
        if cp is None:
            cp = self.checkpoint_set(target, stop_when_hit=True, enabled=False)
            self._run_cp[target] = cp
        self.checkpoint_toggle(cp.checknum, True)
        try:
            self.wait_for_checkpoint(cp.checknum, timeout)
        finally:
            self.checkpoint_toggle(cp.checknum, False)

    def wait_for_checkpoint(self, checknum, timeout):
        self.wait_for_checkpoints((checknum,), timeout)

    def wait_for_checkpoints(self, checknums, timeout):
        """Resume until any of ``checknums`` hits; the ones that did."""
        rate = self.clock.rate if isinstance(self.clock, MachineClock) else 1
        hits = self._resume(cycles(timeout * rate)) & set(checknums)
        if not hits:
            raise BinmonError(
                f"checkpoints {sorted(checknums)} not hit: stopped elsewhere"
            )
        return hits

    # ---- checkpoints ---------------------------------------------------------
    def checkpoint_set(
        self,
        start,
        end=None,
        op=CHECK_EXEC,
        stop_when_hit=False,
        enabled=True,
        temporary=False,
        memspace=0,
        silent=False,
    ):
        del silent
        if op != CHECK_EXEC or temporary or memspace:
            raise NotImplementedError("only plain exec checkpoints")
        num = len(self._cps) + 1
        end = start if end is None else end
        self._cps[num] = Checkpoint(
            num, False, start, end, stop_when_hit, enabled, op, False, 0, 0, False, 0
        )
        self._watch()
        return self.checkpoint_get(num)

    def checkpoint_get(self, checknum):
        return dataclasses.replace(self._cps[checknum])

    def checkpoint_toggle(self, checknum, enabled):
        self._cps[checknum].enabled = bool(enabled)
        self._watch()

    # ---- memory and registers --------------------------------------------------
    @staticmethod
    def _bank(bank):
        for index, name in _monitor_memory._BANKS:
            if bank in (index, name.decode()):
                return index
        raise BinmonError(f"unknown bank {bank!r}")

    def mem_get(self, start, end, side_effects=False, memspace=0, bank=0):
        if not 0 <= start <= end <= 0xFFFF:
            raise BinmonError("invalid address range")
        return self.m._monitor_read(
            memspace, start, end - start + 1, self._bank(bank), side_effects
        )

    def mem_set(self, start, data, side_effects=False, memspace=0, bank=0):
        del side_effects
        if memspace:
            self.m.drive_write(memspace + 7, start, bytes(data))
        else:
            self.m._monitor_write(start, self._bank(bank), bytes(data))

    def registers_get(self, memspace=0):
        return dict(
            zip(
                (0, 1, 2, 3, 4, 5, 6, 7, 53, 54),
                _monitor_memory.values(self.m, memspace),
            )
        )

    def screen_get(self):
        return _monitor_memory.screen_packet(self.m)

    def _record(self):
        if not 0 <= self._history <= HISTORY_MAX:
            raise BinmonError("history must be in 0..65535")
        if self._history:
            for unit in (0, *self.m.drives):
                self.m._monitor_record(unit, self._history)

    def attach_drive(self, path, unit=8, drive=0):
        new = unit not in self.m.drives
        super().attach_drive(path, unit, drive)
        if new and unit in self.m.drives:
            self.m._monitor_record(unit, self._history)

    def cpuhistory_raw(self, count=256, memspace=0):
        if not 1 <= count <= HISTORY_MAX:
            raise BinmonError(f"cpuhistory count out of range: {count}")
        return self.m._monitor_history(memspace + 7 if memspace else 0, count)

    cpuhistory_get = BinMon.cpuhistory_get
