"""Self-built packed programs for run states, stages and copy provenance: a run-length
decruncher into an XOR decrypt into an IRQ-driven payload, an in-place decrunch over its own
stub and packed data that ends in a ``JAM``, and a decrypt keyed by a byte it pushed."""

from __future__ import annotations

from typing import NamedTuple

import progs as W

__all__ = ["Packed", "chain", "in_place", "rle", "stack_key", "CHAIN_KEY", "STACK_KEY"]

CHAIN_KEY = 0x5A
STACK_KEY = 0x3C

DECRUNCH = """
.org $0810
start:
  LDA #lo(packed)
  STA $FB
  LDA #hi(packed)
  STA $FC
  LDA #$00
  STA $FD
  LDA #$C0
  STA $FE
next:
  LDY #0
  LDA ($FB),Y
  BEQ done
  TAX
  INY
  LDA ($FB),Y
  LDY #0
put:
  STA ($FD),Y
  INC $FD
  BNE same
  INC $FE
same:
  DEX
  BNE put
  CLC
  LDA $FB
  ADC #2
  STA $FB
  BCC next
  INC $FC
  JMP next
done:
  JMP $C000
packed:
"""

PAYLOAD = """
.org $C000
xor:
  LDX #0
dec:
  LDA $C100,X
  EOR #$5A
  STA $C100,X
  INX
  BNE dec
  JMP $C100
.org $C100
main:
  LDX #0
copy:
  LDA handler,X
  STA $C800,X
  INX
  CPX #hend-handler
  BNE copy
  SEI
  LDA #$00
  STA $0314
  LDA #$C8
  STA $0315
  LDA #$0F
  STA $D418
  LDA #$06
  STA $D020
  LDA #$03
  STA $D800
  CLI
spin:
  JMP spin
handler:
  INC $C900
  JMP $EA31
hend:
"""

STUB = """
.org $0810
start:
  LDX #0
move:
  LDA dsrc,X
  STA $0340,X
  INX
  CPX #64
  BNE move
  JMP $0340
dsrc:
"""

INPLACE = """
.org $0340
dec:
  LDA #lo(packed)
  STA $FB
  LDA #hi(packed)
  STA $FC
  LDA #$10
  STA $FD
  LDA #$08
  STA $FE
next:
  LDY #0
  LDA ($FB),Y
  BEQ done
  TAX
  INY
  LDA ($FB),Y
  LDY #0
put:
  STA ($FD),Y
  INC $FD
  BNE same
  INC $FE
same:
  DEX
  BNE put
  CLC
  LDA $FB
  ADC #2
  STA $FB
  BCC next
  INC $FC
  JMP next
done:
  JMP $0810
"""

UNPACKED = """
.org $0810
go:
  LDA #$42
  STA $0400
  LDA #$05
  STA $D021
halt:
  .byte $02
table:
"""

STACK = """
.org $C000
init:
  LDA #$3C
  PHA
  LDA #$A5
  PHA
  TSX
  LDY #0
loop:
  LDA enc,Y
  EOR $0102,X
  STA $C100,Y
  INY
  CPY #16
  BNE loop
  PLA
  PLA
  JMP $C100
enc:
"""

CLEAR = """
.org $C100
clear:
  LDA #$07
  STA $D020
  LDX #$00
fill:
  STA $C400,X
  INX
  BNE fill
spin:
  JMP spin
"""


class Packed(NamedTuple):
    """A program: its image, entry, placed segments, labels and the bytes it unpacks to at
    ``at`` (``plain``)."""

    image: bytearray
    entry: int
    segments: list
    labels: dict
    at: int
    plain: bytes


def rle(data):
    """``(count, byte)`` pairs, runs of up to 255, ending in a zero count."""
    out, i = bytearray(), 0
    while i < len(data):
        j = i
        while j < len(data) and data[j] == data[i] and j - i < 255:
            j += 1
        out += bytes([j - i, data[i]])
        i = j
    return bytes(out + b"\0")


def chain():
    """The decruncher at ``$0810`` unpacking ``$C000-$C1FF``: an XOR decrypt of ``$C100``
    with :data:`CHAIN_KEY` into a payload that copies its IRQ handler to ``$C800``."""
    pay, plab = W.assemble(PAYLOAD, 0xC000)
    body = bytearray(pay[0xC000:0xC200])
    body[0x100:] = bytes(b ^ CHAIN_KEY for b in body[0x100:])
    img, lab = W.assemble(DECRUNCH, 0x0810)
    packed = rle(bytes(body))
    img[lab["packed"] : lab["packed"] + len(packed)] = packed
    lab = lab | {k: v for k, v in plab.items() if k not in lab}
    plain = bytes(pay[0xC000:0xC200])
    return Packed(
        img, 0x0810, [(0x0810, lab["packed"] + len(packed))], lab, 0xC000, plain
    )


def in_place():
    """A stub at ``$0810`` moving a decruncher to ``$0340``, which unpacks a program over
    ``$0810`` onwards, the stub and the packed data among them, that stores and jams."""
    stub, slab = W.assemble(STUB, 0x0810)
    plain_img, ulab = W.assemble(UNPACKED, 0x0810)
    plain = bytes(plain_img[0x0810 : ulab["table"]]) + bytes(range(1, 121))
    packed = rle(plain)
    at = slab["dsrc"] + 64
    dec, _ = W.assemble(
        INPLACE.replace("lo(packed)", "$%02X" % (at & 0xFF)).replace(
            "hi(packed)", "$%02X" % (at >> 8)
        ),
        0x0340,
    )
    stub[slab["dsrc"] : at] = dec[0x0340 : 0x0340 + 64]
    stub[at : at + len(packed)] = packed
    lab = slab | {"packed": at, "halt": ulab["halt"]}
    return Packed(stub, 0x0810, [(0x0810, at + len(packed))], lab, 0x0810, plain)


def stack_key():
    """A decrypt at ``$C000`` of 16 bytes into ``$C100`` with the key it pushed first,
    :data:`STACK_KEY`, read back off the stack, then a jump to them."""
    img, lab = W.assemble(STACK, 0xC000)
    pay, plab = W.assemble(CLEAR, 0xC100)
    plain = bytes(pay[0xC100:0xC110])
    img[lab["enc"] : lab["enc"] + 16] = bytes(b ^ STACK_KEY for b in plain)
    lab = lab | {"spin": plab["spin"]}
    return Packed(img, 0xC000, [(0xC000, lab["enc"] + 16)], lab, 0xC100, plain)
