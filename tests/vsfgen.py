"""Seeded raster-split and timer programs for checking VICE snapshots against the model.

With interrupts off, a loop polls ``$D019`` and at each split logs the beam, the timers and
CIA 1's ICR, then moves the compare on. VICE dumps at ``snap``; both stop at ``done``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Tuple

import numpy as np

from vagrant_moses import vsf
from vagrant_moses.memmap import video

from asm import assemble

CODE = 0x0810
RCOUNT, NCOUNT, SPLIT, DELAYED, MAINCNT = 0x0200, 0x0201, 0x0202, 0x0203, 0x0204
FINAL, PROBE, REU_FINAL, IRQLOG, NMILOG = 0x0210, 0x0230, 0x0240, 0x0250, 0x0260
LOG, LOG_END, PTR = 0x4000, 0x6000, 0xFB
FINAL_REGS = (
    0xDC04,
    0xDC05,
    0xDC06,
    0xDC07,
    0xDD04,
    0xDD05,
    0xDD06,
    0xDD07,
    0xD012,
    0xD011,
    0xD019,
    0xDC0D,
    0xDD0D,
    0xDC0E,
    0xDC0F,
    0xDD0E,
    0xDD0F,
)
PROBE_REGS = (0xDC04, 0xD012, 0xDD04, 0xD011, 0xDC06, 0xD012, 0xDD06)
SPLIT_REGS = (0xD019, 0xD012, 0xDC04, 0xDC06, 0xDD04, 0xDD06)
TRIGGERS = ("start", "main", "raster")
TB_MODES = (0x11, 0x19, 0x51, 0x10)
SKIPPED = 0xEE


@dataclass
class Program:
    """A generated program and what VICE needs to run it."""

    name: str
    seed: str
    ntsc: bool
    trigger: str
    prg: bytes
    labels: Dict[str, int]
    reu_kb: Optional[int] = None

    @property
    def snap(self) -> int:
        """Where VICE dumps the snapshot."""
        return self.labels["snap"]

    @property
    def done(self) -> int:
        """Where both stop."""
        return self.labels["done"]

    @property
    def key(self) -> str:
        """A digest of everything the VICE run depends on."""
        tag = f"{self.ntsc}:{self.reu_kb}".encode()
        return hashlib.sha256(self.prg + tag).hexdigest()[:24]


def _sta(value: int, addr: int) -> List[str]:
    return [f"LDA #${value & 0xFF:02X}", f"STA ${addr:04X}"]


def _reads(regs, base: int) -> List[str]:
    out = []
    for i, reg in enumerate(regs):
        out += [f"LDA ${reg:04X}", f"STA ${base + i:04X}"]
    return out


def _splits(rnd: random.Random, rasters: int) -> List[int]:
    """2-4 split lines at least 10 apart, also across the frame wrap."""
    while True:
        lines = sorted(rnd.sample(range(rasters), rnd.randint(2, 4)))
        gaps = [b - a for a, b in zip(lines, lines[1:])]
        gaps.append(lines[0] + rasters - lines[-1])
        if min(gaps) >= 10:
            return lines


def _setup(rnd: random.Random) -> List[str]:
    lines = [
        "SEI",
        "CLD",
        "LDX #$FF",
        "TXS",
        *_sta(0x2F, 0x00),
        *_sta(0x35, 0x01),
        "LDA #$7F",
        "STA $DC0D",
        "STA $DD0D",
        "LDA $DC0D",
        "LDA $DD0D",
        "LDA #$00",
        "STA $DC0E",
        "STA $DC0F",
        "STA $DD0E",
        "STA $DD0F",
        "STA $D01A",
        "STA $D015",
        "LDX #$7F",
        "z0: STA $0200,X",
        "DEX",
        "BPL z0",
        *_sta(LOG & 0xFF, PTR),
        *_sta(LOG >> 8, PTR + 1),
        "LDA #<irq",
        "STA $FFFE",
        "LDA #>irq",
        "STA $FFFF",
        "LDA #<nmi",
        "STA $FFFA",
        "LDA #>nmi",
        "STA $FFFB",
    ]
    for reg, value in (
        (0xD020, rnd.randrange(16)),
        (0xD021, rnd.randrange(16)),
        (0xD016, rnd.choice((0x08, 0xC8, 0x18))),
        (0xD018, rnd.choice((0x14, 0x15, 0x1C))),
        (0xD01B, rnd.randrange(256)),
        (0xD01C, rnd.randrange(256)),
        (0xD01D, rnd.randrange(256)),
        (0xD025, rnd.randrange(16)),
        (0xD026, rnd.randrange(16)),
    ):
        lines += _sta(value, reg)
    for reg in range(0x19):
        lines += _sta(rnd.randrange(256), 0xD400 + reg)
    return lines + [
        "LDX #$00",
        "c0: TXA",
        f"EOR #${rnd.randrange(256):02X}",
        "STA $D800,X",
        "STA $D900,X",
        "STA $DA00,X",
        "STA $DB00,X",
        "INX",
        "BNE c0",
    ]


def _timers(rnd: random.Random) -> Tuple[List[str], List[int]]:
    """CIA 1 timer A on IRQ and CIA 2 timer A on NMI; each timer B in a random mode.

    Also the timer high bytes that are nonzero whenever no underflow is near."""
    lines, quiet = [], []
    for base in (0xDC00, 0xDD00):
        latch_a = rnd.randint(0x0A00, 0x5000)
        tb = rnd.choice(TB_MODES)
        latch_b = rnd.randint(0x0100, 0xFFFF) if tb != 0x51 else rnd.randint(2, 40)
        quiet += [base + 5] + ([base + 7] if tb in (0x11, 0x19) else [])
        lines += _sta(latch_a, base + 4) + _sta(latch_a >> 8, base + 5)
        lines += _sta(latch_b, base + 6) + _sta(latch_b >> 8, base + 7)
        lines += _sta(0x81, base + 0x0D)
        lines += _sta(tb, base + 0x0F) + _sta(0x11, base + 0x0E)
    return lines, quiet


def _wait_quiet(label: str, quiet: List[int]) -> List[str]:
    """Loop at ``label`` until no timer is about to underflow."""
    lines = [f"{label}: NOP"]
    for reg in quiet:
        lines += [f"LDA ${reg:04X}", f"BEQ {label}"]
    return lines


def _service(trigger: str, snap_at: int, done_at: int, quiet: List[int]) -> List[str]:
    """At a split: log, read CIA 1's ICR clear of any underflow, ack and move on."""
    lines = ["raster: LDY #$00"]
    for reg in SPLIT_REGS:
        lines += [f"LDA ${reg:04X}", f"STA (${PTR:02X}),Y", "INY"]
    lines += [
        f"LDX #${SKIPPED:02X}",
        *[op for reg in quiet if reg < 0xDD00 for op in (f"LDA ${reg:04X}", "BEQ r0")],
        "LDX $DC0D",
        "r0: TXA",
        f"STA (${PTR:02X}),Y",
        "INY",
        f"LDA ${MAINCNT:04X}",
        f"STA (${PTR:02X}),Y",
        "CLC",
        f"LDA ${PTR:02X}",
        "ADC #$08",
        f"STA ${PTR:02X}",
        "BCC r1",
        f"INC ${PTR + 1:02X}",
        f"r1: LDA ${PTR + 1:02X}",
        f"CMP #${LOG_END >> 8:02X}",
        "BCC r2",
        *_sta((LOG_END >> 8) - 1, PTR + 1),
        f"r2: INC ${RCOUNT:04X}",
        f"LDA ${RCOUNT:04X}",
        f"CMP #${snap_at:02X}",
        "BNE r3",
    ]
    if trigger == "raster":
        lines += ["JSR snap", "JSR window"]
    elif trigger == "main":
        lines += [f"INC ${DELAYED:04X}"]
    lines += [
        "r3: LDA #$0F",
        "STA $D019",
        f"LDX ${SPLIT:04X}",
        "INX",
        "CPX #nsplits",
        "BCC r4",
        "LDX #$00",
        f"r4: STX ${SPLIT:04X}",
        "LDA lines_hi,X",
        "STA $D011",
        "LDA lines_lo,X",
        "STA $D012",
        f"LDA ${RCOUNT:04X}",
        f"CMP #${done_at:02X}",
        "RTS",
    ]
    return lines


def _tail(rnd: random.Random, reu_kb: Optional[int], quiet: List[int]) -> List[str]:
    """The main loop, the final reads clear of underflows, ``done`` and the handlers."""
    lines = [
        f"main: INC ${MAINCNT:04X}",
        "LDA $D019",
        "BPL m1",
        "JSR raster",
        "BCS final",
        f"m1: LDA ${DELAYED:04X}",
        "BEQ main",
        *_sta(0, DELAYED),
        f"LDX #${rnd.randint(1, 200):02X}",
        "m2: DEX",
        "BNE m2",
        *(["NOP"] * rnd.randint(0, 3)),
        "JSR snap",
        "JSR window",
        "JMP main",
        *_wait_quiet("final", quiet),
    ]
    if reu_kb:
        lines += _sta(0x91, 0xDF01)
    lines += _reads(FINAL_REGS, FINAL)
    if reu_kb:
        lines += _reads(range(0xDF00, 0xDF0B), REU_FINAL)
    return lines + [
        "done: JMP done",
        "snap: RTS",
        "window: CLI",
        "LDX #$40",
        "wb: DEX",
        "BNE wb",
        "SEI",
        "RTS",
        "irq: PHA",
        "TXA",
        "PHA",
        "TSX",
        "LDA $0103,X",
        f"STA ${IRQLOG:04X}",
        "ORA #$04",
        "STA $0103,X",
        "LDA $0104,X",
        f"STA ${IRQLOG + 1:04X}",
        *_reads((0xD019, 0xDC04, 0xDD04, 0xD012), IRQLOG + 2),
        f"INC ${IRQLOG + 6:04X}",
        "PLA",
        "TAX",
        "PLA",
        "RTI",
        "nmi: PHA",
        *_reads((0xDD04, 0xD012, 0xDC04), NMILOG + 1),
        f"INC ${NCOUNT:04X}",
        *_sta(0x01, 0xDD0D),
        "PLA",
        "RTI",
    ]


def _byte_table(name: str, values) -> str:
    return f"{name}: .byte " + ",".join(f"${v & 0xFF:02X}" for v in values)


def build(name: str, seed: str, ntsc: bool, reu_kb: Optional[int] = None) -> Program:
    """The program for ``seed``; ``reu_kb`` adds an REU transfer set up before the snap.

    Interrupts land only where a snapshot hides nothing the model needs: the one CIA 2
    NMI before the snap, and IRQs in ``window``'s branch loop."""
    rnd = random.Random(seed)
    trigger = rnd.choice(TRIGGERS)
    splits = _splits(rnd, video(ntsc).geometry[0])
    d011 = (0x18 if rnd.random() < 0.6 else 0x08) | rnd.randint(0, 7)
    snap_at = rnd.randint(9, 30)
    done_at = snap_at + rnd.randint(3, 8)
    lines = _setup(rnd)
    if reu_kb:
        for reg, value in (
            (2, 0x00),
            (3, 0x30),
            (4, 0x00),
            (5, 0x10),
            (6, 0),
            (7, 0x40),
        ):
            lines += _sta(value, 0xDF00 + reg)
        lines += _sta(0x00, 0xDF08) + _sta(0x00, 0xDF0A) + _sta(0x00, 0xDF09)
    lines += _sta(d011 | (splits[0] >> 1 & 0x80), 0xD011)
    lines += _sta(splits[0], 0xD012)
    lines += _sta(0x01, 0xD01A) + _sta(0x0F, 0xD019)
    timers, quiet = _timers(rnd)
    lines += timers
    lines += [f"w0: LDA ${NCOUNT:04X}", "BEQ w0"]
    if trigger == "start":
        lines += ["JSR snap"] + _reads(PROBE_REGS, PROBE) + ["JSR window"]
    lines += ["JMP main"] + _tail(rnd, reu_kb, quiet)
    lines += _service(trigger, snap_at, done_at, quiet)
    order = splits[1:] + splits[:1]
    lines.append(_byte_table("lines_lo", order))
    lines.append(_byte_table("lines_hi", [d011 | (v >> 1 & 0x80) for v in order]))
    src = "\n".join(lines).replace("#nsplits", f"#${len(splits):02X}")
    code, labels = assemble(src, CODE)
    if CODE + len(code) > LOG:
        raise ValueError(f"{name}: code overruns the log at ${LOG:04X}")
    prg = CODE.to_bytes(2, "little") + bytes(code)
    return Program(name, seed, ntsc, trigger, prg, labels, reu_kb)


def program_at(index: int, seed: int) -> Program:
    """One independently seeded member of the snapshot corpus."""
    return build(
        f"vsf{index:04d}",
        f"{seed}:{index}",
        bool(index & 1),
        128 if index % 3 == 2 else None,
    )


def corpus(count: int = 24, seed: int = 6526) -> List[Program]:
    """``count`` programs alternating PAL and NTSC, every third with an REU."""
    return [program_at(i, seed) for i in range(count)]


@dataclass
class Observation:
    """What a run leaves at ``done``: RAM (port bytes zeroed) and colour RAM nibbles."""

    ram: np.ndarray
    colour: np.ndarray

    def digest(self) -> Dict[str, str]:
        """SHA-256 prefixes of each part."""
        return {
            part.name: hashlib.sha256(getattr(self, part.name).tobytes()).hexdigest()[
                :24
            ]
            for part in fields(self)
        }

    @classmethod
    def of(cls, ram, colour, *more) -> "Observation":
        """Normalise raw dumps: zero ``$00``/``$01`` and the colour high nibbles; ``more``
        parts are kept as they are."""
        ram = np.frombuffer(bytes(ram), np.uint8).copy()
        ram[:2] = 0
        colour = np.frombuffer(bytes(colour), np.uint8) & 0x0F
        return cls(
            ram, colour, *(np.frombuffer(bytes(m), np.uint8).copy() for m in more)
        )


def cpu_state(data: bytes) -> Tuple[bytes, Dict[str, int]]:
    """``(ram, regs)`` from a VICE 3.10 snapshot's C64MEM and MAINCPU modules."""
    found = vsf.modules(data)
    mem, cpu = found["C64MEM"].body, found["MAINCPU"].body
    regs = dict(zip(("a", "x", "y", "sp"), cpu[8:12]))
    regs.update(pc=int.from_bytes(cpu[12:14], "little"), p=cpu[14])
    regs.update(port_data=mem[0], port_dir=mem[1])
    return bytes(mem[4 : 4 + 0x10000]), regs


def run(data: bytes, done: int, backend: Optional[str] = None, limit: int = 2_000_000):
    """Resume the snapshot ``data`` on the model and run to ``done``."""
    ram, regs = cpu_state(data)
    machine = vsf.machine(data, ram, regs, backend=backend)
    start = machine.cycle
    while machine.mpu.pc != done and machine.cycle < start + limit:
        machine.run(machine.cycle + 2000)
    if machine.mpu.pc != done:
        raise RuntimeError(f"the model did not reach done (pc ${machine.mpu.pc:04X})")
    return Observation.of(machine.ram[:], machine.colour[:])
