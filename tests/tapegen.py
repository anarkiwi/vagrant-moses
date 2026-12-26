"""A turbo tape format of these tests and its loader: one pulse per bit, short 0, long 1.

A block is :data:`PILOT` bytes ``$02``, the sync byte ``$09``, the load address and the end
address (one past the last byte), then the data; bytes go highest bit first. The loader
times each FLAG edge with CIA 1 Timer A in one-shot mode: still counting is a short pulse.
"""

from __future__ import annotations

import numpy as np

from asm import place

SHORT, LONG = 256, 512
THRESHOLD = 384
PILOT = 48
SYNC = 0x09

LOADER = f"""
start:  SEI
        LDA #$7F
        STA $DC0D
        LDA $DC0D
        LDA #${THRESHOLD & 0xFF:02X}
        STA $DC04
        LDA #${THRESHOLD >> 8:02X}
        STA $DC05
        LDA $01
        AND #$DF
        STA $01
sync:   JSR getbit
        ROL $FB
        LDA $FB
        CMP #$02
        BNE sync
pilot:  JSR getbyte
        CMP #$02
        BEQ pilot
        CMP #${SYNC:02X}
        BNE sync
        JSR getbyte
        STA $FC
        JSR getbyte
        STA $FD
        JSR getbyte
        STA $FE
        JSR getbyte
        STA $FF
        LDY #$00
data:   JSR getbyte
        STA ($FC),Y
        INC $FC
        BNE same
        INC $FD
same:   LDA $FC
        CMP $FE
        BNE data
        LDA $FD
        CMP $FF
        BNE data
        LDA $01
        ORA #$20
        STA $01
done:   JMP done
getbyte: LDX #$08
gb:     JSR getbit
        ROL $FB
        DEX
        BNE gb
        LDA $FB
        RTS
getbit: LDA $DC0D
        AND #$10
        BEQ getbit
        LDA $DC0E
        EOR #$01
        LSR
        LDA #$19
        STA $DC0E
        RTS
"""


def turbo_tape(start: int, data: bytes, pilot: int = PILOT) -> np.ndarray:
    """``data`` for ``start`` as a block of this format, then a byte of short pulses."""
    end = start + len(data)
    block = bytes([2] * pilot + [SYNC]) + start.to_bytes(2, "little")
    block += end.to_bytes(2, "little") + bytes(data) + bytes(1)
    bits = np.unpackbits(np.frombuffer(block, np.uint8))
    return np.where(bits == 1, LONG, SHORT).astype(np.int64)


def place_loader(ram, org: int = 0xC000) -> dict:
    """The loader assembled at ``org`` into ``ram``; its labels."""
    return place(ram, LOADER, org)


PRG = b"\x01\x08" + bytes(i * 37 + 11 & 255 for i in range(200))
# Pulse widths, decision threshold and framing of four fast loaders.
FAST = {
    "Turbo Tape 250": (
        *(0x1A * 8, 0x28 * 8, 0x107),
        b"\x02" * 8 + bytes(range(9, 0, -1)) + b"\x01\x01\x08\xc9\x08\x00" + b"X" * 16,
        b"\x02" * 8 + bytes(range(9, 0, -1)) + b"\x00",
    ),
    "Freeload": (0x24 * 8, 0x42 * 8, 0x168, b"@" * 64 + b"Z\x01\x08\xc9\x08", b""),
    "Flashload": (
        *(0x1F * 8, 0x31 * 8, 0x118),
        b"\xff" * 255 + b"\xfe\x33\x01\x08\xc8\x08",
        b"",
    ),
    "Hi-Tec or Virgin": (
        *(0x25 * 8, 0x45 * 8, 0x17E),
        b"\xaa" * 256 + b"\xa0\x00\x00\x01\x08\xc9\x08\x00\x00",
        b"",
    ),
}


def fast_tape(family):
    """:data:`PRG` as ``family`` writes it, the short pulse and the threshold's margin."""
    short, long, threshold, header, sync = FAST[family]
    check = np.bitwise_xor.reduce(np.frombuffer(PRG[2:], np.uint8))
    data = header + sync + PRG[2:] + bytes([check])
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    margin = min(threshold - short, long - threshold)
    return np.where(bits, long, short), short, margin
