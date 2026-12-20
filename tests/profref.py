"""A call-stack profile from a Python decode hook and the interrupt entry events: the
reference the native profiler (``docs/native.md``, Call-stack profile) is checked against,
the way jennings-handler's ``profile`` attributes cycles. Stalls are not seen here."""

from __future__ import annotations

import numpy as np

from vagrant_moses import memmap as mm
from vagrant_moses.profile import EDGE, ROUTINE, Profile

JSR = 0x20
_KIND = {"brk_entry": "brk", "nmi_entry": "nmi"}


def record(m, end, progress=None, step=100_000, actions=()):
    """Run ``m``, parked at an instruction boundary, to the first boundary at or after
    ``end`` with a decode hook: each decode as ``(fetch, pc, sp, opcode, pushed)`` (the
    parked instruction first; ``pushed`` the word above the byte at ``sp + 1``) and the
    interrupt entry events ``(cycle, name)``, in runs of ``step`` cycles; ``progress(cycles)``
    is told each run's. ``actions`` lists ``(cycle, act)``: ``act(m)`` is called at the
    first boundary at or after ``cycle``."""
    r = m.mpu
    ram = m.ram
    rows = [(m.cycle - 1, r.pc, r.sp, m[r.pc], 0)]

    def hook(mc):
        cpu = mc.mpu
        sp = cpu.sp
        pushed = ram[0x100 | (sp + 2) & 0xFF] | ram[0x100 | (sp + 3) & 0xFF] << 8
        rows.append((mc.t, cpu.pc, sp, mc[cpu.pc], pushed))

    m.clear_events()
    m.set_decode_hook(hook)
    try:
        due = sorted(actions, key=lambda a: a[0])
        while m.cycle < end and not m.jammed:
            while due and due[0][0] <= m.cycle:
                due.pop(0)[1](m)
            before = m.cycle
            limit = min([end, before + step] + [c for c, _ in due[:1]])
            m.run(limit, boundary=True)
            if progress is not None:
                progress(m.cycle - before)
    finally:
        m.set_decode_hook(None)
    entries = [(c, n) for c, n in m.events if n.endswith("_entry")]
    return rows, entries


def _vias(fetch, entries):
    """The interrupt kind entering each decode, or ``None``."""
    out = [None] * len(fetch)
    at = np.asarray([c for c, _ in entries], np.int64)
    rows = np.searchsorted(np.asarray(fetch, np.int64), at, side="left")
    for i, (_, name) in zip(rows.tolist(), entries):
        if 0 < i < len(fetch):
            out[i] = _KIND.get(name, "irq")
    return out


def frames(rows, entries):
    """Walk the shadow stack over ``rows``: each row's routine stack (indices, the root
    first), the routines ``[(entry, kind)]``, their calls and the edges' counts."""
    keys, calls, edges = [(-1, "root")], [0], {}
    index = {keys[0]: 0}
    stack = [(0, 0x1FF)]
    out = []

    def close_to(sp, strict):
        while len(stack) > 1 and (
            sp > stack[-1][1] or (not strict and sp == stack[-1][1])
        ):
            stack.pop()

    def open_(key, sp):
        close_to(sp, False)
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
            calls.append(0)
        r = index[key]
        calls[r] += 1
        edge = (stack[-1][0], r)
        edges[edge] = edges.get(edge, 0) + 1
        stack.append((r, sp))

    vias = _vias([row[0] for row in rows], entries)
    for i, (_, pc, sp, _, pushed) in enumerate(rows):
        if i:
            kind = vias[i]
            before = (sp + 3) & 0xFF if kind else sp
            close_to(before, True)
            if rows[i - 1][3] == JSR:
                open_((pushed if kind else pc, "jsr"), before)
            if kind:
                open_((pc, kind), sp)
        out.append([r for r, _ in stack])
    return out, keys, calls, edges


def profile(m, rows, entries) -> Profile:
    """The :class:`~vagrant_moses.profile.Profile` of ``rows`` and ``entries`` from
    :func:`record` on ``m``, ``stall_cycles`` zero."""
    stacks, keys, calls, edges = frames(rows, entries)
    fetch = np.asarray([row[0] for row in rows], np.int64)
    spent = np.diff(fetch)
    owner = np.asarray([s[-1] for s in stacks[:-1]], np.int64)
    n = len(keys)
    own = np.bincount(owner, weights=spent, minlength=n).astype(np.uint64)
    total = np.zeros(n, np.uint64)
    for s, c in zip(stacks[:-1], spent.tolist()):
        for r in set(s):
            total[r] += c
    lines = mm.video(m.ntsc).geometry[0]
    cycles = np.arange(fetch[0], fetch[-1], dtype=np.int64)
    line = np.asarray(m.beam(cycles)[1], np.int64)
    who = np.repeat(owner, spent)
    raster = np.bincount(line, minlength=lines).astype(np.uint64)
    by_line = np.bincount(who * lines + line, minlength=n * lines).astype(np.uint64)
    routines = np.zeros(n, ROUTINE)
    routines["entry"] = [k[0] for k in keys]
    routines["kind"] = [k[1] for k in keys]
    routines["calls"] = calls
    routines["self_cycles"] = own
    routines["total_cycles"] = total
    edge = np.array([(a, b, c) for (a, b), c in sorted(edges.items())], EDGE)
    return Profile(
        int(fetch[-1] - fetch[0]),
        routines,
        edge,
        raster,
        by_line.reshape(n, lines),
        np.asarray(stacks[-1], np.int32),
    )


def run(m, end, progress=None, actions=()) -> Profile:
    """:func:`record` then :func:`profile`."""
    rows, entries = record(m, end, progress, actions=actions)
    return profile(m, rows, entries)
