"""Run drive code on nybulah's simulated 1541/1571 and on the native drive, side by side.

nybulah comes from ``--nybulah`` (py65 and numba on the path), on py65 with ``DEC abs`` as 6
cycles and V from a byte ready inside an instruction set after it, as the native CPU does.
Reports where instructions, I/O accesses, bus lines and RAM part; ``--bench`` times both.
Usage: ``nybulah_drive.py --nybulah PATH [--only NAME...] [--bench NAME...]``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import gcr  # noqa: E402 pylint: disable=wrong-import-position
import mfm  # noqa: E402 pylint: disable=wrong-import-position
from asm import assemble  # noqa: E402 pylint: disable=wrong-import-position
from vagrant_moses.drive import (  # noqa: E402 pylint: disable=wrong-import-position
    RETURN_TRAP,
    MARK,
    WEAK,
    Disk,
    Drive,
    MfmDisk,
)
from vagrant_moses.iec import LINES  # noqa: E402 pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "nybulah-drive"
#: nybulah's IEC bits (opencbm) by line name.
NYB_BITS = {"data": 0x01, "clk": 0x02, "atn": 0x04, "srq": 0x10}
DEC_ABS = 0xCE
V_FLAG = 0x40
#: P as compared: V left out, as the native CPU sets V from an SO edge after the interrupt
#: poll point inside the next instruction's step (BVC/BVS paths and PHP still show it).
P_MASK = 0x8F
CALL_P = 0x34
HALFTRACK = 36
DOS_TRACK = 0x22
#: nybulah drive/track.s: its zero page parameters, code, buffer pages and pass kinds.
TRACK_ZP, TRACK_CODE, TRACK_SIZE, NPAGES = 0x60, 0x0300, 0x200, 31
BUFPG = {"1541": 0x80, "1571": 0x60}
BITS, TB, TS = 0, 1, 2
#: nybulah's Drive1581.DOS_CIA in its write order, and its WD1772 settings for ours.
DOS_CIA = ((0, 0xFE), (1, 0xD5), (2, 0x65), (3, 0x3A), (4, 6), (5, 0), (13, 0x9A))
DOS_CIA += ((14, 1), (6, 0x20), (7, 0x4E), (15, 0x11))
NYB_WD = {"busy_min": 0, "ra_tail": 0}
MFM_CYLINDERS = 12
INST = ("cycle", "pc", "a", "x", "y", "sp", "p")
ACCESS = ("cycle", "addr", "value", "write")


@dataclass
class Call:
    """One call: its writes first, then ``entry`` run until it returns or ``budget``."""

    entry: int
    writes: List[Tuple[int, bytes]] = field(default_factory=list)
    budget: int = 2_000_000


@dataclass
class Program:  # pylint: disable=too-many-instance-attributes
    """Drive code, its disk and the host's line changes, run identically on both drives."""

    name: str
    model: str
    loads: List[Tuple[int, bytes]]
    calls: List[Call]
    tracks: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    setup: List[Tuple[int, int]] = field(default_factory=list)
    host: List[Tuple[int, Dict[str, bool]]] = field(default_factory=list)
    ram: List[Tuple[int, int]] = field(default_factory=lambda: [(0x0400, 0x0400)])
    mfm: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)


def _src(text: str, org: int = 0x0300) -> List[Tuple[int, bytes]]:
    return [(org, assemble(text, org)[0])]


def _disk(sides: int = 1) -> Dict[Tuple[int, int], np.ndarray]:
    """A formatted disk with seeded noise on every other halftrack, on ``sides`` sides."""
    tracks = gcr.disk_1541({"FILE": b"\x01\x08" + bytes(range(256)) * 3}, "NYB", "NB")
    for ht in range(85):
        if (0, ht) not in tracks:
            n = gcr.track_cells(max(ht // 2, 1))
            tracks[(0, ht)] = np.random.default_rng(ht).integers(
                0, 2, n, dtype=np.uint8
            )
    for side in range(1, sides):
        for (_, ht), cells in list(tracks.items()):
            tracks[(side, ht)] = np.roll(cells, 1000 * ht + 77)
    return tracks


def _mfm(cylinders: int = MFM_CYLINDERS) -> Dict[Tuple[int, int], np.ndarray]:
    """``cylinders`` formatted 1581 cylinders of seeded sectors; the rest never written."""
    out = {}
    for cyl in range(cylinders):
        for side in (0, 1):
            rng = np.random.default_rng(cyl * 2 + side)
            payload = rng.integers(0, 0xF5, (mfm.SECTORS, mfm.SECTOR_BYTES), np.uint8)
            track = mfm.write_track(mfm.format_stream(cyl, side, payload))
            out[(cyl, 1 - side)] = np.stack([track.data, track.flags])
    return out


VIA_TIMERS = """
  SEI
  LDA #$00
  STA $180B
  LDA #$20
  STA $1804
  LDA #$00
  STA $1805
  LDX #0
one: LDA $180D
  STA $0400,X
  LDA $1804
  STA $0440,X
  INX
  CPX #$40
  BNE one
  LDA #$40
  STA $180B
  LDA #$18
  STA $1806
  LDA #$00
  STA $1805
  LDX #0
free: LDA $180D
  STA $0480,X
  LDA $1804
  STA $04C0,X
  INX
  CPX #$40
  BNE free
  LDA #$30
  STA $1808
  LDA #$00
  STA $1809
  LDX #0
t2: LDA $180D
  STA $0500,X
  LDA $1808
  STA $0540,X
  LDA $1809
  STA $0580,X
  INX
  CPX #$40
  BNE t2
  RTS
"""

IEC_ECHO = """
  SEI
  LDY #0
loop: LDA $1800
  STA $0400,Y
  AND #$04
  BEQ release
  LDA #$02
  BNE out
release: LDA #$08
out: STA $1800
  INY
  BNE loop
  LDA #$00
  STA $1800
  RTS
"""


def _gcr_read(pb: int) -> str:
    return f"""
  SEI
  LDA #${pb:02X}
  STA $1C00
  LDX #$40
  LDY #0
spin: DEY
  BNE spin
  DEX
  BNE spin
  LDY #0
next: LDA $1C00
  BMI next
wait: LDA $1C00
  BPL wait
  CLV
  LDX #8
byte: BVC byte
  CLV
  LDA $1C01
  STA $0400,Y
  INY
  BEQ done
  DEX
  BNE byte
  BEQ next
done: RTS
"""


STEP_WRITE = """
  SEI
  LDA #$6E
  STA $1C00
  LDA #$6F
  STA $1C00
  LDA #$6C
  STA $1C00
  LDA #$6D
  STA $1C00
  LDX #0
spin: DEX
  BNE spin
  LDA #$CE
  STA $1C0C
  LDA #$FF
  STA $1C03
  STA $1C01
  LDX #5
s: BVC s
  CLV
  DEX
  BNE s
  LDY #0
d: LDA data,Y
w: BVC w
  CLV
  STA $1C01
  INY
  CPY #8
  BNE d
t: BVC t
  CLV
t2: BVC t2
  LDA #$EE
  STA $1C0C
  LDA #$00
  STA $1C03
  LDY #0
sync: LDA $1C00
  BMI sync
  CLV
r: BVC r
  CLV
  LDA $1C01
  STA $0400,Y
  INY
  CPY #12
  BNE r
  RTS
data: .byte 52,54,b5,29,4b,7a,5e,55
"""

CIA_WD = """
  SEI
  LDA #$02
  STA $1801
  LDA #$03
  STA $4004
  LDA #$00
  STA $4005
  LDA #$51
  STA $400E
  LDA #$A5
  STA $400C
w1: LDA $400D
  AND #$08
  BEQ w1
  LDA #$3C
  STA $400C
w2: LDA $400D
  STA $0400
  AND #$08
  BEQ w2
  LDA #$00
  STA $400E
  STA $1801
  LDA #$4C
  STA $1C00
  LDA #$D0
  STA $2000
  LDY #0
idx: LDA $2000
  STA $0500,Y
  LDX #20
pause: DEX
  BNE pause
  INY
  BNE idx
  LDA #$12
  STA $2001
  STA $2003
  LDA #$18
  STA $2000
  LDY #0
busy: LDA $2000
  STA $0600,Y
  INY
  BNE busy
  LDA #$04
  STA $1801
  LDY #0
side: LDA $1C00
  BMI side
  CLV
rd: BVC rd
  CLV
  LDA $1C01
  STA $0700,Y
  INY
  CPY #32
  BNE rd
  RTS
"""


CIA81 = """
  SEI
  LDA #$7F
  STA $400D
  LDA #$20
  STA $4004
  LDA #$00
  STA $4005
  LDA #$11
  STA $400E
  LDX #0
one: LDA $400D
  STA $0400,X
  LDA $4004
  STA $0440,X
  INX
  CPX #$40
  BNE one
  LDA #$11
  STA $400E
  LDA #$40
  STA $4006
  LDA #$00
  STA $4007
  LDA #$51
  STA $400F
  LDX #0
two: LDA $400D
  STA $0480,X
  LDA $4006
  STA $04C0,X
  LDA $4004
  STA $0500,X
  INX
  CPX #$40
  BNE two
  RTS
"""

IEC81 = """
  SEI
  LDY #0
loop: LDA $4001
  STA $0400,Y
  AND #$04
  BEQ release
  LDA #$02
  BNE out
release: LDA #$08
out: STA $4001
  INY
  BNE loop
  LDA #$00
  STA $4001
  RTS
"""

FAST81 = """
  SEI
  LDA #$3A
  STA $4003
  LDA #$20
  STA $4001
  LDA #$04
  STA $4004
  LDA #$00
  STA $4005
  LDA #$51
  STA $400E
  LDX #0
send: LDA data,X
  STA $400C
w: LDA $400D
  STA $0400,X
  AND #$08
  BEQ w
  INX
  CPX #4
  BNE send
  LDA #$00
  STA $400E
  STA $4001
  RTS
data: .byte a5,3c,00,ff
"""

WD81 = """
  SEI
  LDA #$FA
  STA $4000
  LDA #$08
  JSR cmd
  STA $1F00
  LDA #$03
  STA $6003
  LDA #$18
  JSR cmd
  STA $1F01
  LDA #$08
  LDX #$C8
  JSR rd
  STA $1F02
  LDA #$02
  STA $6002
  LDA #$08
  LDX #$88
  JSR rd
  STA $1F03
  LDA #$05
  STA $6002
  LDA #$C0
  STA $F1
  LDY #0
  STY $F0
  LDA #$AA
  JSR wr
  STA $1F04
  LDA #$05
  STA $6002
  LDA #$0A
  LDX #$88
  JSR rd
  STA $1F05
  LDA #$FB
  STA $4000
  LDA #$0C
  LDX #$C8
  JSR rd
  STA $1F06
  LDA #$48
  JSR cmd
  STA $1F07
  LDA #$68
  JSR cmd
  STA $1F08
  LDA #$01
  STA $6002
  LDA #$88
  STA $6000
  LDX #0
fi: DEX
  BNE fi
  LDA #$D0
  JSR cmd
  STA $1F09
  LDA #$60
  STA $6003
  LDA #$18
  JSR cmd
  STA $1F0A
  LDA #$0D
  LDX #$C8
  JSR rd
  STA $1F0B
  LDA #$0E
  LDX #$E8
  JSR rd
  STA $1F0C
  LDA #$03
  STA $6003
  LDA #$18
  JSR cmd
  LDA #$0E
  LDX #$E8
  JSR rd
  STA $1F0D
  RTS
cmd: STA $6000
  JSR settle
p: LDA $6000
  LSR
  BCS p
  LDA $6000
  RTS
settle: LDY #20
s: DEY
  BNE s
  RTS
rd: STA $F1
  LDY #0
  STY $F0
  STX $6000
  JSR settle
  LDY #0
r: LDA $6000
  LSR
  BCC done
  LSR
  BCC r
  LDA $6003
  STA ($F0),Y
  INY
  BNE r
  INC $F1
  LDA $F1
  CMP #$1C
  BCC r
  LDA #$0E
  STA $F1
  BNE r
done: LDA $6000
  RTS
wr: STA $6000
  JSR settle
  LDY #0
x: LDA $6000
  LSR
  BCC done
  LSR
  BCC x
  LDA ($F0),Y
  STA $6003
  INY
  BNE x
  INC $F1
  BNE x
"""


def _track_calls(zone: int, passes) -> List[Call]:
    """track.s prep, then each ``(kind, mode)`` read pass, as nybulah's nibbler calls it."""

    def params(**kw):
        names = ("pbset", "side", "steps", "stepms", "settle", "mode", "npages")
        names += ("kind", "alen")
        values = {"stepms": 5, "settle": 20} | kw
        block = bytes(values.get(n, 0) & 0xFF for n in names)
        return [(TRACK_ZP, block + bytes(8))]

    pbset = 0x0C | zone << 5
    calls = [Call(TRACK_CODE, params(pbset=pbset), 3_000_000)]
    for kind, mode in passes:
        writes = params(pbset=pbset, mode=mode, npages=NPAGES, kind=kind)
        calls.append(Call(TRACK_CODE + 3, writes, 3_000_000))
    return calls


def _track_program(model: str, drivecode: Callable[[str], bytes], passes) -> Program:
    code = drivecode(f"track_{model}")
    tail = (BUFPG[model] + NPAGES) * 256
    setup = [(0x180B, 0x00), (0x1808, 0xFF), (0x1809, 0xFF), (0x1C0C, 0xEC)]
    return Program(
        f"track_{model}",
        model,
        [(TRACK_CODE, code[:TRACK_SIZE]), (tail, code[TRACK_SIZE:])],
        _track_calls(gcr.speed_zone(HALFTRACK // 2), passes),
        _disk(2 if model == "1571" else 1),
        setup,
        ram=[(TRACK_ZP, 34), (BUFPG[model] * 256, NPAGES * 256)],
    )


def programs(drivecode: Callable[[str], bytes]) -> List[Program]:
    """VIA1 timers, the IEC handshake, GCR reads, a step and write, the 1571's 6526 and
    WD1770, and nybulah's track capture code (from ``drivecode``)."""
    names = ("clk", "atn")
    host = [
        (300 + 37 * k, {n: bool(k >> i & 1) for i, n in enumerate(names)})
        for k in range(40)
    ]
    host.append((2000, {"clk": False, "atn": False}))
    zone_pb = 0x0E | gcr.speed_zone(HALFTRACK // 2) << 5
    out = []
    for model in ("1541", "1571"):
        out += [
            Program(f"via_timers_{model}", model, _src(VIA_TIMERS), [Call(0x0300)]),
            Program(
                f"iec_echo_{model}", model, _src(IEC_ECHO), [Call(0x0300)], host=host
            ),
            Program(
                f"gcr_read_{model}",
                model,
                _src(_gcr_read(zone_pb)),
                [Call(0x0300, budget=3_000_000)],
                _disk(),
            ),
            Program(
                f"step_write_{model}", model, _src(STEP_WRITE), [Call(0x0300)], _disk()
            ),
        ]
    out.append(Program("cia_wd_1571", "1571", _src(CIA_WD), [Call(0x0300)], _disk(2)))
    out.append(_track_program("1541", drivecode, [(BITS, 0), (BITS, 1), (TS, 1)]))
    out.append(_track_program("1571", drivecode, [(BITS, 1), (TB, 1), (BITS, 2)]))
    ram81 = [(0x0400, 0x1C00 - 0x0400), (0x1F00, 0x10)]
    out += [
        Program("cia_1581", "1581", _src(CIA81), [Call(0x0300)], ram=ram81),
        Program("iec_echo_1581", "1581", _src(IEC81), [Call(0x0300)], host=host),
        Program("fast_out_1581", "1581", _src(FAST81), [Call(0x0300)], ram=ram81),
        Program(
            "wd_1581",
            "1581",
            _src(WD81),
            [Call(0x0300, budget=12_000_000)],
            ram=ram81,
            mfm=_mfm(),
        ),
    ]
    return out


class NybRun:  # pylint: disable=too-many-instance-attributes
    """A program on nybulah's drive: traced py65, untraced py65, or ``simfast``."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        ny,
        prog: Program,
        engine: str = "py65",
        trace: bool = True,
        via_bus: bool = False,
    ):
        os.environ["NYBULAH_SIM"] = "py65" if engine == "py65" else ""
        self.ny, self.prog, self.engine, self.trace = ny, prog, engine, trace
        if prog.model == "1581":
            tracks = {
                k: (v[0], v[1] & MARK > 0, v[1] & WEAK > 0) for k, v in prog.mfm.items()
            }
            media = ny.simwd.MfmMedia(tracks)
        else:
            media = ny.simdisk.Media({k: v.copy() for k, v in prog.tracks.items()})
        d = ny.simdisk.disk_drive(prog.model, media)
        self.d, self.mech = d, getattr(d, "mech", None)
        d.mpu.cycletime = list(d.mpu.cycletime)
        d.mpu.cycletime[DEC_ABS] = 6
        self.inst, self.access, self.lines = [], [], []
        self.pending_v = False
        kinds = [ny.sim.VIA1, ny.sim.VIA2, ny.sim.FDC, ny.sim.CIA]
        self.io = np.isin(
            np.asarray(d._kind), kinds
        )  # pylint: disable=protected-access
        for addr, data in prog.loads:
            d.load(addr, data)
        for addr, value in prog.setup:
            d.write(addr, value)
        self.via1 = (
            np.asarray(d._kind) == ny.sim.VIA1
        )  # pylint: disable=protected-access
        if trace and self.mech is not None:
            self.mech._event = self._event  # pylint: disable=protected-access
        if trace:
            read, write = d.read, d.write
            if via_bus:
                read, write = self._shifted(read, 3), self._shifted(write, 4)
            d.read = lambda a: self._access(a, read(a), 0)
            d.write = lambda a, v: self._access(a, v, 1, write)

    def _shifted(self, fn, by: int):
        """``fn`` seeing VIA1 at the cycle of the access (``by`` after the instruction's
        start), as a 6522 on the bus does."""

        def at(addr, *value):
            shift = by if self.via1[addr] else 0
            self.d.cycles += shift
            try:
                return fn(addr, *value)
            finally:
                self.d.cycles -= shift

        return at

    def rom(self) -> bytes:
        """The drive's ROM image (its seeded random fill)."""
        _, _, rom_at, _ = self.ny.sim.memory_map(self.prog.model, self.d.EXPANSION)
        return bytes(self.d.store[rom_at:])

    def _event(self, _j):
        self.mech._ca1 = True  # pylint: disable=protected-access
        if self.mech.pcr & 0x0E == 0x0E:
            if self.d._pc >= 0:  # pylint: disable=protected-access
                self.pending_v = True
            else:
                self.d.mpu.p |= V_FLAG

    def _access(self, addr, value, write, fn=None):
        if fn is not None:
            fn(addr, value)
        if self.io[addr]:
            self.access.append((self.d.cycles, addr, value & 0xFF, write))
        return value

    def bus(self) -> int:
        """The bus lines low, one bit per :data:`LINES` number."""
        v = self.d.bus.lines()
        return sum(1 << LINES[n] for n, b in NYB_BITS.items() if v & b)

    def run(self, call: Call, host: List[Tuple[int, int]]) -> None:
        """Make ``call``'s writes and run it to its return, applying ``host`` line masks."""
        d, mpu = self.d, self.d.mpu
        for addr, data in call.writes:
            d.load(addr, data)
        mpu.a = mpu.x = mpu.y = 0
        mpu.p = CALL_P
        d.call(call.entry)
        end = d.cycles + call.budget
        if self.engine == "simfast":
            self.ny.simfast.run_drive(d, end)
            return
        while not d.halted and d.cycles < end:
            while host and host[0][0] <= d.cycles:
                d.bus.host_lines = host.pop(0)[1]
            if self.trace:
                self.inst.append((d.cycles, mpu.pc, mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p))
                self.lines.append(self.bus())
            if self.pending_v:
                mpu.p |= V_FLAG
                self.pending_v = False
            d.step()

    def ram(self, addr: int, n: int) -> bytes:
        """``n`` bytes from ``addr``."""
        return self.d.dump(addr, n)


class OurRun:
    """The program on the native drive, holding nybulah's ROM and its power-on chips."""

    def __init__(self, prog: Program, rom: bytes, expansion, trace: bool = True):
        if prog.model == "1581":
            disk = MfmDisk({k: tuple(v) for k, v in prog.mfm.items()})
            d = Drive("1581", 8, disk, rom=rom, wd=NYB_WD)
            for reg, value in DOS_CIA:
                d.poke(0x4000 + reg, value)
        else:
            d = self._gcr(prog, rom, expansion)
        for addr, data in prog.loads:
            d.write(addr, data)
        for addr, value in prog.setup:
            d.poke(addr, value)
        d.set_trace(trace)
        self.d, self.trace = d, trace
        self.records = {"inst": [], "access": [], "lines": [], "mech": []}

    @staticmethod
    def _gcr(prog: Program, rom: bytes, expansion) -> Drive:
        """A 1541 or 1571 in nybulah's power-on state, the head on :data:`HALFTRACK`."""
        d = Drive(prog.model, 8, Disk(prog.tracks), rom=rom, expansion=expansion)
        d.poke(0x1802, 0x1A)
        d.poke(0x1800, 0x00)
        d.poke(0x1803, 0xFF if prog.model == "1541" else 0xFE)
        d.poke(0x1C0C, 0xEE)
        d.poke(0x1C02, 0x6F)
        d.poke(0x1C00, (HALFTRACK + 2) & 3)
        d.halftrack = HALFTRACK
        d.poke(DOS_TRACK, HALFTRACK // 2)
        return d

    def run(self, call: Call, host: List[Tuple[int, Dict[str, bool]]]) -> None:
        """As :meth:`NybRun.run`, with ``host`` as line names."""
        d = self.d
        for addr, data in call.writes:
            d.write(addr, data)
        d.a = d.x = d.y = 0
        d.p = CALL_P
        d.call(call.entry)
        end = d.cycles + call.budget
        step = 1 if self.trace else 1_000
        while not d.halted and d.cycles < end:
            if host and host[0][0] <= d.cycles:
                names = host.pop(0)[1]
                d.set_lines(**{n: names.get(n, False) for n in ("atn", "clk", "data")})
                continue
            stop = min(end, host[0][0] if host else end, d.cycles + step)
            d.run(max(stop - d.cycles, 1))
        if self.trace:
            for k, v in d.take_trace().items():
                self.records[k].append(v)

    def joined(self) -> Dict[str, np.ndarray]:
        """The trace, each kind concatenated."""
        return {k: np.concatenate(v) for k, v in self.records.items()}

    def ram(self, addr: int, n: int) -> bytes:
        """``n`` bytes from ``addr``."""
        return self.d.read(addr, n)


def _first(a: np.ndarray, b: np.ndarray) -> int:
    """The first row where ``a`` and ``b`` differ (the shorter's length if one runs out), or
    -1."""
    n = min(len(a), len(b))
    bad = np.flatnonzero((a[:n] != b[:n]).reshape(n, -1).any(1)) if n else []
    return int(bad[0]) if len(bad) else (n if len(a) != len(b) else -1)


def _offsets(mine: np.ndarray, theirs: np.ndarray, k: int) -> Dict[int, int]:
    n = min(len(mine), len(theirs)) if k < 0 else k
    values, counts = np.unique(mine[:n, 0] - theirs[:n, 0], return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def _part(k: int, names, theirs: np.ndarray, mine: np.ndarray) -> dict:
    def row(a):
        return dict(zip(names, map(int, a[k]))) if k < len(a) else None

    return {"index": k, "nybulah": row(theirs), "ours": row(mine)}


def compare(nyb: NybRun, ours: OurRun, context: int = 0) -> dict:
    """Where the runs part: the first differing instruction, I/O access, bus state at an
    instruction's start and RAM bytes, with the cycle offsets (ours less nybulah's) of the
    accesses before."""
    rec = ours.joined()
    inst = rec["inst"][rec["inst"]["pc"] != RETURN_TRAP]
    mine = np.stack([inst[k].astype(np.int64) for k in INST], 1)
    theirs = np.array(nyb.inst, np.int64).reshape(-1, len(INST))
    mine[:, 6] &= P_MASK
    theirs[:, 6] &= P_MASK
    report = {"instructions": [len(theirs), len(mine)]}
    k = _first(mine, theirs)
    if k >= 0:
        report["inst_first"] = _part(k, INST, theirs, mine)
        lo = max(k - context, 0)
        report["inst_context"] = [
            [list(map(int, t)), list(map(int, m))]
            for t, m in zip(theirs[lo : k + 1], mine[lo:])
        ]
    acc = rec["access"]
    acc = acc[(acc["dummy"] == 0) & nyb.io[acc["addr"]]]
    mine = np.stack([acc[k].astype(np.int64) for k in ACCESS], 1)
    theirs = np.array(nyb.access, np.int64).reshape(-1, len(ACCESS))
    k = _first(mine[:, 1:], theirs[:, 1:])
    report["accesses"] = [len(theirs), len(mine)]
    report["access_offsets"] = _offsets(mine, theirs, k)
    if k >= 0:
        report["access_first"] = _part(k, ACCESS, theirs, mine)
    lines = rec["lines"]
    at = np.searchsorted(lines["cycle"], inst["cycle"], side="right") - 1
    low = np.r_[lines["low"], 0].astype(np.int64)
    mine = np.where(at >= 0, low[np.maximum(at, 0)], 0)
    theirs = np.array(nyb.lines, np.int64)
    k = _first(mine, theirs)
    report["bus_changes"] = [
        int((np.diff(theirs) != 0).sum()),
        int((np.diff(mine) != 0).sum()),
    ]
    if k >= 0:
        report["bus_first"] = {
            "index": k,
            "cycle": int(inst["cycle"][k]) if k < len(inst) else None,
            "nybulah": int(theirs[k]) if k < len(theirs) else None,
            "ours": int(mine[k]) if k < len(mine) else None,
        }
    differs = []
    for addr, size in nyb.prog.ram:
        a = np.frombuffer(nyb.ram(addr, size), np.uint8)
        b = np.frombuffer(ours.ram(addr, size), np.uint8)
        differs += (addr + np.flatnonzero(a != b)).tolist()
    report["ram_differs"] = [len(differs), differs[:16]]
    return report


def run_program(ny, prog: Program, context: int = 0, via_bus: bool = False) -> dict:
    """Both drives through ``prog``; :func:`compare`'s report."""
    nyb = NybRun(ny, prog, via_bus=via_bus)
    ours = OurRun(prog, nyb.rom(), nyb.d.EXPANSION)
    nyb_host = [
        (c, sum(NYB_BITS[n] for n, low in v.items() if low)) for c, v in prog.host
    ]
    our_host = list(prog.host)
    for call in prog.calls:
        nyb.run(call, nyb_host)
        ours.run(call, our_host)
    return compare(nyb, ours, context)


def bench(ny, prog: Program) -> dict:
    """Drive cycles per second of ``prog``, untraced, on nybulah's py65 and compiled
    engines and the native drive."""
    out = {}
    for engine in ("py65", "simfast", "native"):
        nyb = NybRun(ny, prog, "simfast" if engine == "native" else engine, trace=False)
        if engine == "simfast":
            ny.simfast.warm()
        run = (
            OurRun(prog, nyb.rom(), nyb.d.EXPANSION, trace=False)
            if engine == "native"
            else nyb
        )
        start, t0 = run.d.cycles, time.perf_counter()
        for call in prog.calls:
            run.run(call, [])
        dt = time.perf_counter() - t0
        cycles = run.d.cycles - start
        out[engine] = {
            "cycles": cycles,
            "seconds": round(dt, 4),
            "hz": round(cycles / dt),
        }
    return out


def import_nybulah(path: str):
    """nybulah's simulator modules from the checkout at ``path``."""
    sys.path.insert(0, str(Path(path).resolve()))
    os.environ["NYBULAH_SIM"] = "py65"
    names = ("sim", "simdisk", "simwd", "simfast", "monitor")
    return argparse.Namespace(
        **{n: importlib.import_module(f"nybulah.{n}") for n in names}
    )


def parse_args(argv=None):
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("--nybulah", required=True, help="nybulah checkout")
    p.add_argument("--only", nargs="*", help="program names to compare (default: all)")
    p.add_argument("--bench", nargs="*", default=[], help="program names to time")
    p.add_argument(
        "--via-bus-timing",
        action="store_true",
        help="nybulah's VIA1 read on the access's cycle, its timers loaded the cycle after",
    )
    p.add_argument(
        "--context", type=int, default=0, help="instructions shown before a part"
    )
    p.add_argument("--out", type=Path, default=OUT, help="report directory")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Compare (and time) the programs; 1 when any parts."""
    args = parse_args(argv)
    ny = import_nybulah(args.nybulah)
    progs = programs(ny.monitor.drivecode)
    chosen = [p for p in progs if args.only is None or p.name in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    reports, parted = {}, 0
    for prog in tqdm(chosen, desc="compare", unit="program"):
        rep = reports[prog.name] = run_program(
            ny, prog, args.context, args.via_bus_timing
        )
        parted += any(k.endswith("_first") for k in rep) or bool(rep["ram_differs"][0])
        tqdm.write(f"{prog.name}: {json.dumps(rep)}")
    for name in tqdm(args.bench, desc="bench", unit="program"):
        rep = reports[f"bench_{name}"] = bench(
            ny, next(p for p in progs if p.name == name)
        )
        tqdm.write(f"bench {name}: {json.dumps(rep)}")
    (args.out / "report.json").write_text(json.dumps(reports, indent=1))
    return 1 if parted else 0


if __name__ == "__main__":
    sys.exit(main())
