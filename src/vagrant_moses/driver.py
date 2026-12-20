#!/usr/bin/env python3
"""Driver programs: keyboard-driver waits, reads and presses as one register program.

The ops are vagrant-moses driver-program ops plus a timed wait; :func:`interpret` runs them
call by call over any BinMon, :func:`execute` natively on an ``EmuMon``'s machine and
:func:`forks` on ``run_forks`` forks of one, replaying on the monitor any timed-out wait.
"""

import contextlib

from vagrant_moses.program import Program, R, Reg, run_forks
from vice_driver.binmon import CHECK_EXEC, BinmonError

from .monitor import EmuMon, cycles, PAL_FRAME_CYCLES

HALT_OK, HALT_RAISE, HALT_FALLBACK = 0, 1, 0xFFFF
SCRATCH = R[11]  # immediate staging for :meth:`Prog.rec`; R0-R10 are allocatable
GUARD = R[14]  # :meth:`Prog.guard`'s checks
_T0, _T1, _LAST = R[12], R[13], R[15]  # lowering only: wait start/elapsed, last run op
_LAST_STEP, _LAST_RUN = 1, 2
_RAISE = "__raise__"
_FALLBACK = "__fallback__"
_OPS = frozenset(
    "key clear ld ldio mov add sub and_ or_ xor shl shr add8 sub8 frames beq bne blt bge"
    " bmi8 bpl8 jmp djnz out halt".split()
)
_ALU = {
    "mov": lambda x, y: y,
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "and_": lambda x, y: x & y,
    "or_": lambda x, y: x | y,
    "xor": lambda x, y: x ^ y,
    "shl": lambda x, y: x << (y & 31),
    "shr": lambda x, y: x >> (y & 31),
    "add8": lambda x, y: (x + y) & 0xFF,
    "sub8": lambda x, y: (x - y) & 0xFF,
}
_BRANCH = {
    "beq": lambda x, y: x == y,
    "bne": lambda x, y: x != y,
    "blt": lambda x, y: x < y,
    "bge": lambda x, y: x >= y,
}
BACKSTOP = 30.0  # host seconds a VICE may go without reaching any stop: a dead VICE


class Outcome(tuple):
    """``(status, code, frames, outputs)``: the ``HALT`` code and the frame-marker
    arrivals the program ran over."""

    __slots__ = ()

    def __new__(cls, status, code, frames, outputs):
        return super().__new__(cls, (status, code, frames, tuple(outputs)))

    status = property(lambda self: self[0])
    code = property(lambda self: self[1])
    frames = property(lambda self: self[2])
    outputs = property(lambda self: self[3])


class Prog:
    """A driver program under construction, ``budget`` cycles at most natively: the
    vagrant-moses builder ops by name
    (``p.ld(R[0], addr)``, ``p.beq(R[0], 5, "done")``) plus timed :meth:`run`,
    :meth:`step`, fresh labels and scratch registers."""

    def __init__(self, budget, marker):
        self.marker = marker
        self.budget = budget  # cycles: a native run's hang guard
        self.ops = []
        self.pcs = set()
        self._labels = 0
        self._free = list(range(SCRATCH.n))[::-1]
        self._guard = None
        self._lowered = {}
        self._resolved = None

    def __getattr__(self, name):
        if name not in _OPS:
            raise AttributeError(name)
        return lambda *args: self._emit(name, *args)

    def _emit(self, *op):
        self.ops.append(op)
        self._lowered, self._resolved = {}, None
        return self

    def new(self, n=1):
        """``n`` fresh label names (one name when ``n`` is 1)."""
        names = [f"L{self._labels + i}" for i in range(n)]
        self._labels += n
        return names[0] if n == 1 else names

    def label(self, name):
        """The next op is the branch target ``name``."""
        return self._emit("label", name)

    @contextlib.contextmanager
    def regs(self, n):
        """``n`` scratch registers for the block."""
        got = [self._free.pop() for _ in range(n)]
        try:
            yield [R[i] for i in got]
        finally:
            self._free.extend(reversed(got))

    @contextlib.contextmanager
    def guard(self, pcs, check):
        """Every wait in the block also stops before any of ``pcs``, and ``check(self)``
        emits the ops run after each wait (in :data:`GUARD`)."""
        self._guard = (tuple(pcs), check)
        try:
            yield
        finally:
            self._guard = None

    def run(self, pc, seconds, stops=()):
        """``run_until_pc(pc, timeout=seconds)``, ending early before any of ``stops``:
        nothing when the CPU is about to execute ``pc`` already; a timeout halts with
        ``HALT_RAISE``."""
        self.pcs.add(pc)
        guards, check = self._guard or ((), None)
        self._emit("run", pc, seconds, tuple(stops) + guards)
        if check is not None:
            self._guard = None
            check(self)
            self._guard = (guards, check)
        return self

    def step(self):
        """``advance_instructions(1)``."""
        return self._emit("step")

    def rec(self, *vals):
        """Append ``vals`` (registers other than ``SCRATCH``, or immediates) to the
        outputs."""
        if SCRATCH in vals:
            raise ValueError("rec stages immediates in SCRATCH")
        for v in vals:
            if not isinstance(v, Reg):
                self.mov(SCRATCH, v)
                v = SCRATCH
            self.out(v)
        return self

    @property
    def code(self):
        """The ops, then the raise every unhandled timeout lands on."""
        return self.ops + [
            ("halt", HALT_OK),
            ("label", _RAISE),
            ("clear",),
            ("halt", HALT_RAISE),
        ]

    def resolved(self):
        """``(ops, label -> op index)``."""
        if self._resolved is None:
            ops = self.code
            at = {op[1]: i for i, op in enumerate(ops) if op[0] == "label"}
            self._resolved = ops, at
        return self._resolved

    def native(self, start_pc):
        """The vagrant-moses ``Program`` started about to execute ``start_pc``: a wait
        for it before any run op is skipped as ``run_until_pc`` skips it (after one, the
        machine's parked state is that test), and a wait past its timeout halts."""
        key = start_pc if start_pc in self.pcs else None
        hit = self._lowered.get(key)
        if hit is not None:
            return hit
        out = Program(self.budget, marker=self.marker)
        for n, op in enumerate(self.code):
            name, args = op[0], op[1:]
            if name == "label":
                out.label(args[0])
            elif name == "run":
                skip = f"__skip{n}"
                if args[0] == key:
                    out.beq(_LAST, 0, skip)
                out.cyc(_T0).run_to((args[0],) + args[2]).cyc(_T1).sub(_T1, _T0)
                out.bge(_T1, cycles(args[1]) + 1, _FALLBACK).beq(_T1, 0, skip)
                out.mov(_LAST, _LAST_RUN)
                out.label(skip)
            elif name == "step":
                out.step().mov(_LAST, _LAST_STEP)
            elif name == "halt":
                out.out(_LAST).halt(*args)
            else:
                getattr(out, name)(*args)
        out.label(_FALLBACK).halt(HALT_FALLBACK)
        self._lowered[key] = out
        return out


@contextlib.contextmanager
def _enabled(bm, checkpoints):
    enabled = []
    try:
        for cp in checkpoints:
            bm.checkpoint_toggle(cp, True)
            enabled.append(cp)
        yield
    finally:
        for cp in enabled:
            bm.checkpoint_toggle(cp, False)


class FrameClock:
    """Count arrivals at a program's once-per-frame instruction address."""

    def __init__(self, marker):
        self.FRAME_PC = marker

    def _checkpoint(self, bm, stop):
        cache = bm.__dict__.setdefault("_frame_checkpoints", {})
        key = self.FRAME_PC, stop
        if key not in cache:
            with bm.halted():
                cache[key] = bm.checkpoint_set(
                    self.FRAME_PC, stop_when_hit=stop, silent=not stop, enabled=not stop
                ).checknum
        return cache[key]

    def frame_checkpoint(self, bm):
        """Persistent silent hit counter."""
        return self._checkpoint(bm, False)

    def stop_checkpoint(self, bm):
        """Reusable stopping checkpoint, disabled between waits."""
        return self._checkpoint(bm, True)

    def frames(self, bm):
        with bm.halted():
            return bm.checkpoint_get(self.frame_checkpoint(bm)).hit_count

    def run_frames(self, bm, n, timeout=6.0):
        """Step off the marker and wait for each subsequent arrival."""
        n = int(n)
        if n <= 0:
            return 0
        with bm.halted():
            initial = self.frames(bm)
            cp = self.stop_checkpoint(bm)
            with _enabled(bm, [cp]):
                for _ in range(n):
                    bm.advance_instructions(1)
                    bm.wait_for_checkpoint(cp, timeout=timeout)
            elapsed = self.frames(bm) - initial
        if elapsed < n:
            raise RuntimeError(
                f"measured {elapsed} of {n} frames at ${self.FRAME_PC:04x}"
            )
        return elapsed


class Driver:
    """Execute timed register programs against a monitor and application frame clock."""

    def __init__(self, clock):
        self.clock = clock
        self.watch = {}
        self.stats = {"native": 0, "fallback": 0, "interpreted": 0}

    def wait(self, bm, pc, seconds, stops=()):
        """One wait (``run_until_pc``) of at most ``seconds`` of EMULATED time, ending early
        before any of ``stops``: on VICE counted in frames at the frame stop checkpoint, so
        both backends bound it alike; the frame marker itself through that checkpoint.
        """
        if not isinstance(bm, EmuMon):
            self.wait_frames(bm, pc, -(-cycles(seconds) // PAL_FRAME_CYCLES), stops)
            return
        if not stops and pc != self.clock.FRAME_PC:
            bm.run_until_pc(pc, timeout=seconds)
            return
        if bm.registers_get()[3] == pc:
            return
        ends = {
            (
                self.clock.stop_checkpoint(bm)
                if at == self.clock.FRAME_PC
                else self.stop_checkpoint(bm, at)
            )
            for at in (pc, *stops)
        }
        with _enabled(bm, ends):
            bm.wait_for_checkpoints(ends, seconds)

    def wait_frames(self, bm, pc, limit, stops=()):
        """Resume VICE until it is about to execute ``pc`` or any of ``stops``, raising after
        ``limit`` frames; each frame stop between counts one, a ``watch`` hit calls its
        callback, and either is stepped off. A VICE that stops answering raises after
        :data:`BACKSTOP` host seconds."""
        if bm.registers_get()[3] == pc:
            return
        marker = self.clock.stop_checkpoint(bm)
        ends = {marker if pc == self.clock.FRAME_PC else self.stop_checkpoint(bm, pc)}
        ends |= {self.stop_checkpoint(bm, at) for at in stops}
        watch = {
            self.stop_checkpoint(bm, at, op): call
            for (op, at), call in self.watch.items()
        }
        every = ends | {marker} | set(watch)
        with _enabled(bm, every):
            frames = 0
            while frames < limit:
                hits = bm.wait_for_checkpoints(every, BACKSTOP)
                if hits & ends:
                    return
                for cp in hits & watch.keys():
                    watch[cp](bm)
                frames += marker in hits
                bm.advance_instructions(1)
            raise BinmonError(f"${pc:04x} not reached in {limit} frames")

    def stop_checkpoint(self, bm, addr, op=CHECK_EXEC):
        """checknum of a persistent, disabled stop-on-hit checkpoint on ``bm``: on executing
        ``addr``, or with ``op`` ``CHECK_STORE`` on a write to it."""
        cps = bm.__dict__.setdefault("_prog_stops", {})
        if (addr, op) not in cps:
            cp = bm.checkpoint_set(addr, op=op, stop_when_hit=True, enabled=False)
            cps[addr, op] = cp.checknum
        return cps[addr, op]

    def interpret(self, bm, prog):
        """``prog`` executed call by call over the BinMon ``bm``; a wait that times out
        halts with ``HALT_RAISE``."""
        self.stats["interpreted"] += 1
        ops, at = prog.resolved()
        st = {"reg": [0] * len(R), "out": [], "i": 0}
        with bm.halted():
            st["f0"] = self.clock.frames(bm)
            while st["i"] < len(ops):
                i = st["i"]
                st["i"] += 1
                code = self._call(bm, ops[i], st, at)
                if code is not None:
                    return Outcome(
                        "halt", code, self.clock.frames(bm) - st["f0"], st["out"]
                    )
            return Outcome("halt", HALT_OK, self.clock.frames(bm) - st["f0"], st["out"])

    def _call(self, bm, op, st, at):
        """One op of :func:`interpret` on ``st`` (registers, outputs, next op); the halt
        code when it halts."""
        # pylint: disable=too-many-branches
        name, args, reg = op[0], op[1:], st["reg"]

        def val(s):
            return reg[s.n] if isinstance(s, Reg) else s

        if name == "run":
            try:
                self.wait(bm, args[0], args[1], args[2])
            except Exception:  # pylint: disable=broad-except
                st["i"] = at[_RAISE]
        elif name == "step":
            bm.advance_instructions(1)
        elif name == "key":
            down = args[2] if len(args) > 2 else True
            bm.keymatrix_set([(args[0], args[1], int(bool(down)))])
        elif name == "clear":
            bm.keymatrix_release_all()
        elif name in ("ld", "ldio"):
            idx = args[2] if len(args) > 2 else None
            a = (args[1] + (reg[idx.n] if idx is not None else 0)) & 0xFFFF
            kw = {"bank": "io"} if name == "ldio" else {}
            reg[args[0].n] = bm.mem_get(a, a, **kw)[0]
        elif name == "frames":
            reg[args[0].n] = self.clock.frames(bm) - st["f0"]
        elif name in _ALU:
            reg[args[0].n] = _ALU[name](reg[args[0].n], val(args[1])) & 0xFFFFFFFF
        elif name in _BRANCH:
            if _BRANCH[name](reg[args[0].n], val(args[1])):
                st["i"] = at[args[2]]
        elif name in ("bmi8", "bpl8"):
            if bool(reg[args[0].n] & 0x80) == (name == "bmi8"):
                st["i"] = at[args[1]]
        elif name == "jmp":
            st["i"] = at[args[0]]
        elif name == "djnz":
            reg[args[0].n] = (reg[args[0].n] - 1) & 0xFFFFFFFF
            if reg[args[0].n]:
                st["i"] = at[args[1]]
        elif name == "out":
            st["out"].append(reg[args[0].n])
        elif name == "halt":
            return val(args[0])
        return None

    def _settle(self, bm, prog, outcome, backup, owed):
        """``outcome`` of ``prog`` run natively on ``bm``'s machine, accounted on ``bm``
        (``owed``: the marker test a step left there, which the first run op counts); a
        timed-out wait replays the program interpreted from ``backup()``, the machine it
        started on."""
        if outcome.status == "halt" and outcome.code != HALT_FALLBACK:
            self.stats["native"] += 1
            last = outcome.outputs[-1]
            frames = outcome.frames + bool(last and owed)
            bm.ran(frames, None if last == 0 else last == _LAST_STEP)
            return Outcome("halt", outcome.code, frames, outcome.outputs[:-1])
        self.stats["fallback"] += 1
        bm.adopt(backup())
        return self.interpret(bm, prog)

    def execute(self, bm, prog):
        """The :class:`Outcome` of ``prog`` on ``bm``: natively on an ``EmuMon`` whose
        checkpoints allow it, else interpreted (``HALT_RAISE``: a timeout nothing caught).
        """
        if not isinstance(bm, EmuMon):
            return self.interpret(bm, prog)
        self.clock.frame_checkpoint(bm)
        if not bm.native_ready():
            return self.interpret(bm, prog)
        backup, owed = bm.m.clone(), bm.owes_marker()
        outcome = bm.m.run_program(prog.native(bm.m.mpu.pc))
        return self._settle(bm, prog, outcome, lambda: backup, owed)

    def forks(self, bm, progs, threads=None):
        """``(outcomes, monitors)``: each of ``progs`` on its own fork of the ``EmuMon``
        ``bm`` by one ``vagrant_moses.run_forks`` batch (threads, GIL released), every
        fork an ``EmuMon`` left where its program ended; ``bm`` is untouched."""
        self.clock.frame_checkpoint(bm)
        if not bm.native_ready():
            twins = [bm.clone() for _ in progs]
            return [self.interpret(t, p) for t, p in zip(twins, progs)], twins
        pc = bm.m.mpu.pc
        outs, machines = run_forks(
            bm.m, [p.native(pc) for p in progs], threads=threads, keep=True
        )
        twins, owed = [bm.clone(machine) for machine in machines], bm.owes_marker()
        return [
            self._settle(t, p, o, bm.m.clone, owed)
            for t, p, o in zip(twins, progs, outs)
        ], twins
