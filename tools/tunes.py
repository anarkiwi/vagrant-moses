"""SID tunes as the lift tools run them: pysidtracker reads the file, the lift host boots it.

Shared by ``bdiff``, ``mtrace``, ``traceequiv``, ``framediff``, ``wpbank`` and ``smcequiv``:
the tune over the power-on RAM, its header row, an interrupt-driven song's boot, the scan of
its main context, and a process pool over tunes with progress.
"""

from __future__ import annotations

import contextlib
import json
import random
from collections import Counter
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures import as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
from deity_informant.smc.classify import expected_reads, expected_writes
from deity_informant.smc.oracle import writer_of
from jennings.opcodes import MEM_MODES, OPCODES
from pebble import ProcessPool
from pysidtracker.errors import SidError
from pysidtracker.header import parse_sid_header
from pysidtracker.image import SidImage
from pysidtracker.oracle import PAL_FLAG
from pysidtracker.poweron import ram_pattern
from tqdm import tqdm

from vagrant_moses import memmap as mm
from vagrant_moses.lift import host
from vagrant_moses.lift.machine import view
from vagrant_moses.lift.oracle import _ENTRY, MachineOracle, _frames, _Mem
from vagrant_moses.smc import Scan

HVSC = "/scratch/datasets/hvsc/C64Music"
CLOCKS = ("unknown", "PAL", "NTSC", "PAL/NTSC")


def sidfile(data):
    """``(kind, image, init, play, songs)`` for a PSID/RSID file, or ``None``: the tune over the
    power-on RAM, ``$02A6`` the video flag of its clock (NTSC only for an NTSC-only header).
    """
    try:
        tune = SidImage.from_sid(data)
    except SidError:
        return None
    h = tune.header
    if not tune.load:
        return None
    img = ram_pattern()
    img[PAL_FLAG] = int(not h.is_ntsc)
    img[tune.load : tune.end] = tune.image
    return (
        h.magic.decode(),
        img,
        h.init_address or tune.load,
        h.play_address,
        max(h.songs, 1),
    )


def song_row(data, song):
    """The header row of song ``song`` (1-based) of the file ``data``: ``kind``, ``flags``,
    ``clock``, ``init``, ``play``, ``song`` and its ``speed`` bit; None when not a tune.
    """
    try:
        h = parse_sid_header(data)
    except SidError:
        return None
    kind = h.magic.decode()
    tune = sidfile(data)
    return {
        "kind": kind,
        "flags": h.flags,
        "clock": CLOCKS[(h.flags >> 2) & 3],
        "init": tune[2] if tune else h.init_address,
        "play": h.play_address,
        "song": song,
        "speed": (h.speed >> min(song - 1, 31)) & 1 if kind == "PSID" else 0,
    }


def tunes(root, sample=0, seed=0):
    """The ``.sid`` files under ``root``, sorted, or a ``seed``-ed random ``sample`` of them."""
    paths = sorted(Path(root).rglob("*.sid"))
    return (
        random.Random(seed).sample(paths, min(sample, len(paths))) if sample else paths
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def pool_rows(fn, jobs, workers, timeout, desc, failed, out=None):
    """The rows ``fn(job)`` of ``jobs`` in a pool of ``workers`` processes, each job at most
    ``timeout`` seconds, in completion order with progress, each also written to the JSON
    lines file ``out`` when given; a job that times out or raises gives ``failed(job, why)``.
    """
    rows = []
    with contextlib.ExitStack() as stack, ProcessPool(max_workers=workers) as pool:
        f = stack.enter_context(open(out, "w", encoding="utf-8")) if out else None
        futs = {pool.schedule(fn, (j,), timeout=timeout): j for j in jobs}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=desc, unit="tune"):
            try:
                row = fut.result()
            except FutureTimeout:
                row = failed(futs[fut], "timeout")
            except Exception as exc:  # pylint: disable=broad-exception-caught
                row = failed(futs[fut], repr(exc)[:200])
            rows.append(row)
            if f:
                f.write(json.dumps(row) + "\n")
    return rows


@lru_cache(maxsize=1)
def bank():
    """The ROM-less C64 bank map (:func:`vagrant_moses.lift.host.bank_map`)."""
    return host.bank_map()


_real_roms = lru_cache(maxsize=1)(host.real_roms)


def irq_boot(row, data):
    """The :class:`~vagrant_moses.lift.host.Boot` of an interrupt-driven song of the file
    ``data`` (an RSID, on the real ROMs, or a PSID without a play address)."""
    kind = "BASIC" if row["kind"] == "RSID" and row["flags"] & 2 else row["kind"]
    roms = _real_roms() if row["kind"] == "RSID" else None
    tune = SidImage.from_sid(data)
    return host.boot(sidfile(data)[1], tune.load, tune.end, row["init"], row["song"],
                     row["clock"] == "NTSC", kind, bool(row["speed"]), roms)  # fmt: skip


@lru_cache(maxsize=None)
def scan_table():
    """:class:`vagrant_moses.smc.Scan`'s opcode table: the address form, a read and a CPU
    store of it, as :meth:`IrqScan._decode` derives them."""
    t = np.zeros(256, "<u2")
    for op in range(256):
        (mn, mode), w = OPCODES[op], writer_of(op)
        store = w is not None and w[0] == "cpu"
        read = mode in MEM_MODES and mn not in ("JSR", "JMP") and not store
        t[op] = host.FORMS.get(mode, 0) | read << 4 | store << 5
    return t.tobytes()


def _vector(bits, kernal_vector, hw_vector):
    return {
        "path": "kernal" if mm.banking(bits)[1] else "hardware",
        "port_bits": int(bits),
        "kernal_vector": kernal_vector,
        "hw_vector": hw_vector,
    }


class IrqScan(MachineOracle):
    """An interrupt-driven run recording, after init, the IRQ path and interrupts taken, and
    whether the main context ever stores outside page 1 or touches I/O. ``backend``
    ``native`` scans in the native recorder; ``python`` drops its decode hook once the main
    context has, interrupts then being counted from the machine's events."""

    def __init__(self, image, ntsc=False, backend=None, roms=None):
        backend = backend or ("native" if host.TRACE_NATIVE else "python")
        super().__init__(image, ntsc=ntsc, roms=roms, backend=backend)
        self.irqs, self.vector, self.ctx, self.result = 0, None, [], None
        self.counting = False
        self.main = Counter()
        self.cpf, self.t0 = mm.video(ntsc).cycles_per_frame, None
        self.sc = Scan(self.rec, scan_table(), self.sentinel) if self.native else None

    def _frames_phase(self, index_frames):
        if self.native:
            self.m.clear_events()  # pylint: disable=no-member
            self.sc.start(self.cpf)
            self.counting = True
        super()._frames_phase(index_frames)

    def _window(self):
        if self.native:
            if self.counting:
                self.irqs += self._entries(self.m.events)
            self.m.clear_events()  # pylint: disable=no-member

    def _native_run(self):
        self.irqs += self._entries(self.m.events)
        vector, self.main["insns"], busy = self.sc.result()
        if vector is not None:
            self.vector = _vector(*vector)
        if busy is not None:
            self.main["first_busy_frame"] = busy
        return super()._native_run()

    @staticmethod
    def _entries(events):
        return sum(_ENTRY.get(n) in ("irq", "nmi") for _, n in events)

    def _decode(self, mc):
        r, ram, events = mc.mpu, self.ram, mc.events
        if events:
            mc.clear_events()
        ctx = self.ctx
        while ctx and r.sp > ctx[-1][1]:
            ctx.pop()
        for kind, fsp in _frames([n for _, n in events], r.sp):
            ctx.append(
                (kind if kind in ("irq", "nmi") else ctx[-1][0] if ctx else "main", fsp)
            )
        if not (self.irq_driven and self.call_cycles == 0):
            if self.call_cycles and mc.cycle - self.call_start > self.call_cycles:
                self.timeout = mc.stop = True
            return
        if self.vector is None:
            self.t0 = mc.cycle
            self.vector = _vector(
                mc.bits,
                int(ram[0x314]) | int(ram[0x315]) << 8,
                int(ram[0xFFFE]) | int(ram[0xFFFF]) << 8,
            )
        self.irqs += self._entries(events)
        if (ctx and ctx[-1][0] != "main") or r.pc == self.sentinel:
            return
        pc, bits = r.pc, mc.bits
        fetched = [self._read(bits, (pc + k) & 0xFFFF)[0] for k in range(3)]
        mem = _Mem(pc, fetched, ram)
        w = writer_of(fetched[0])
        store = w is not None and w[0] == "cpu"
        writes = expected_writes(mem, pc, r.x, r.y, r.sp, r.a) if store else set()
        self.main["insns"] += 1
        busy = any(not 0x100 <= a < 0x200 for a in writes) or any(
            view(bits, a) == "io"
            for a in writes | expected_reads(mem, pc, r.x, r.y, r.sp, store, r.a)
        )
        if busy:
            self.main["first_busy_frame"] = (mc.cycle - self.t0) // self.cpf
            mc.set_decode_hook(None)  # pylint: disable=no-member

    def scan(self, boot, nframes, mc, cells=False):
        """Run ``boot`` then ``nframes`` interrupt-driven frames: the vector, the interrupts
        taken and whether the main context idles. With ``cells`` the run's SMC labelling,
        its cells indexed by frame, is kept as :attr:`result`."""
        self.result = self.run(
            [], frames=nframes, call_cycles=mc, index_frames=cells, **boot.run_kw()
        )
        self.irqs += self._entries(self.m.events)
        return {
            **(self.vector or {}),
            "irqs": self.irqs,
            "init_returned": not self.timeout and not self.m.jammed,
            "jammed": bool(self.m.jammed),
            "main_insns": self.main["insns"],
            "idle": "first_busy_frame" not in self.main,
            "first_busy_frame": self.main.get("first_busy_frame"),
        }
