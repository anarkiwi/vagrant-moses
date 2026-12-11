"""A two-pass label assembler over jennings' one-statement ``Assembler``, for tests.

Lines are ``[label:] [STATEMENT | .byte n]``; lowercase names are labels, usable
as operands and as ``#<name``/``#>name``. Mnemonics and registers are uppercase.
"""

from __future__ import annotations

import re

from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU

_ASM = Assembler(MPU())
_NAME = re.compile(r"([<>]?)\b([a-z_][a-z0-9_]*)\b")


def _pass(lines, org, labels):
    pc, out, found = org, bytearray(), {}
    for line in lines:
        label, _, stmt = line.rpartition(":") if ":" in line else ("", "", line)
        if label:
            found[label.strip()] = pc
        stmt = stmt.strip()
        if not stmt:
            continue
        if stmt.startswith(".byte"):
            code = [int(v.strip().lstrip("$"), 16) for v in stmt[5:].split(",")]
        else:

            def value(m, here=pc):
                addr = labels.get(m.group(2), here)
                if m.group(1):
                    return "$%02X" % (addr & 0xFF if m.group(1) == "<" else addr >> 8)
                return "$%04X" % addr

            code = _ASM.assemble(_NAME.sub(value, stmt), pc)
        out += bytes(code)
        pc += len(code)
    return out, found


def assemble(src: str, org: int):
    """``(code, labels)`` of ``src`` assembled at ``org``."""
    lines = [line.split(";")[0] for line in src.splitlines()]
    _, labels = _pass(lines, org, {})
    return _pass(lines, org, labels)


def place(ram, src: str, org: int):
    """Assemble ``src`` at ``org`` into ``ram`` (a machine's or a bytearray); its labels."""
    code, labels = assemble(src, org)
    ram[org : org + len(code)] = code
    return labels


def timer_irq(latch: int) -> str:
    """Start CIA 1 timer A continuous from ``latch`` with its interrupt enabled."""
    return (
        f"  LDA #${latch & 0xFF:02X}\n  STA $DC04\n  LDA #${latch >> 8:02X}\n  STA $DC05\n"
        "  LDA #$81\n  STA $DC0D\n  LDA #$11\n  STA $DC0E\n"
    )


#: A KERNAL-vectored handler's exit: restore Y, X and A, then return.
IRQ_RETURN = "  PLA\n  TAY\n  PLA\n  TAX\n  PLA\n  RTI\n"


def basic(*lines, base=0x0801):
    """Tokenised BASIC lines ``(number, tokens)`` linked from ``base``."""
    out, addr = bytearray(), base
    for number, tokens in lines:
        addr += 4 + len(tokens) + 1
        out += addr.to_bytes(2, "little") + number.to_bytes(2, "little")
        out += tokens + b"\x00"
    return bytes(out) + b"\x00\x00"
