"""Drive programs and adapter tables for host program tests: an XB-shaped pair sender, a
6526 shift-register sender and receiver, and the adapter loop tables that speak to them.
"""

from __future__ import annotations

from asm import assemble
from test_drive import drive
from vagrant_moses import hostprog as hp
from vagrant_moses.drive import LINES

ATN, CLK, DATA, SRQ = (1 << LINES[n] for n in ("atn", "clk", "data", "srq"))
BUF = 0x0600
PAIRS = ((1, 3), (5, 7), (0, 2), (4, 6))
PAIR_CYCLES, XB_PERIOD, XB_FIRST = 16, 65, 10
SR_SAMPLES = {
    8: (21, 53, 85, 117, 149, 181, 213, 245),
    16: (37, 101, 165, 229, 293, 357, 421, 485),
}
SR_NEXT = {8: (273, 69), 16: (541, 137)}
F = {"1541": 16, "1571": 16, "1581": 8}

XB = (
    """
  LDA #$1A
  STA $1802
  LDX #0
  STX $1800
go:
  LDA $1800
  LSR
  BCC go
  LDA #$08
  STA $1800
byte:
"""
    + """  LDA ${buf:04X},X
  INX
  STA $1800
  NOP
  NOP
  NOP
""" * 3
    + """  LDA ${buf:04X},X
  INX
  STA $1800
  NOP
  CPX #{end}
  BNE byte
  LDA #0
  STA $1800
  RTS
"""
)

SR_ENTER = {
    "1581": """
  LDA #$2A
  STA $4003
  LDA #$00
  STA $4001
""",
    "1571": """
  LDA #$1A
  STA $1802
  LDA #$00
  STA $1800
  LDA $1803
  ORA #$22
  STA $1803
  LDA $1801
  AND #$DD
  STA $1801
""",
}
SR_GO = {
    "1581": """
go:
  LDA $4001
  AND #$04
  BEQ go
  LDA #$20
  STA $4001
""",
    "1571": """
go:
  LDA $1800
  AND #$04
  BEQ go
  LDA $1801
  ORA #$02
  STA $1801
""",
}
SR_LEAVE = {
    "1581": """
  LDA #$00
  STA $4001
  RTS
""",
    "1571": """
  LDA $1801
  AND #$FD
  STA $1801
  RTS
""",
}

SR_SEND = (
    """
  LDA #$01
  STA $4004
  LDA #$00
  STA $4005
  LDA #$11
  STA $400E
{enter}{go}
  LDA #$41
  STA $400E
  LDA #$01
  STA $400E
  LDA #$41
  STA $400E
  LDY #0
send:
  LDA ${buf:04X},Y
  STA $400C
  BIT $400D
  BIT $00
"""
    + "  NOP\n" * 9
    + """  INY
  CPY #{n}
  BNE send
  LDA #$08
flag:
  BIT $400D
  BEQ flag
  LDA #$01
  STA $400E
{leave}"""
)

SR_RECV = """
  LDA #$01
  STA $400E
{enter}
  BIT $400D
  LDY #0
recv:
  LDA #$08
wait:
  BIT $400D
  BEQ wait
  LDA $400C
  STA ${buf:04X},Y
  INY
  CPY #{n}
  BNE recv
  RTS
"""


def _start(d, src):
    code, labels = assemble(src, 0x0300)
    assert len(code) < 0x300
    d.write(0x0300, code)
    d.call(0x0300)
    return labels


def xb_sender(payload, model="1541", **kw):
    """A drive that, once the host holds DATA, asserts CLK and puts each byte's bit pairs
    (:data:`PAIRS`) on DATA and CLK, one pair every 16 cycles, a byte every 65."""
    d = drive(model, **kw)
    vals = bytes(
        (b >> p0 & 1) << 1 | (b >> p1 & 1) << 3 for b in payload for p0, p1 in PAIRS
    )
    d.write(BUF, vals)
    _start(d, XB.format(buf=BUF, end=len(vals) & 0xFF))
    d.run(60)
    return d


def xb_read_tables(sync=1):
    """The adapter's XB read: a header (go, SYNC, found) and one byte's samples."""
    head = [
        (hp.OUT, DATA, 0),
        hp.wait(CLK, 0, 0, 6),
        hp.wait(CLK, CLK, 0, 6, cont=True),
        (hp.AT, 2),
        (hp.OUT, 0, DATA),
    ]
    body = []
    for k, (p0, p1) in enumerate(PAIRS):
        at = (XB_FIRST + PAIR_CYCLES * k + PAIR_CYCLES // 2) * 16 - 3 - sync
        body += [(hp.AT, at), (hp.GET, DATA, p0), (hp.GET, CLK, p1)]
    return head, body + [(hp.MARK, XB_PERIOD * 16, 0)]


def sr_sender(payload, model="1581", **kw):
    """A drive that, once the host holds CLK, shifts ``payload`` out of its 6526."""
    d = drive(model, **kw)
    d.write(BUF, payload)
    src = SR_SEND.format(
        buf=BUF,
        n=len(payload) & 0xFF,
        enter=SR_ENTER[model],
        go=SR_GO[model],
        leave=SR_LEAVE[model],
    )
    _start(d, src)
    d.run(60)
    return d


def sr_receiver(n, model="1581", **kw):
    """A drive whose 6526 shifts ``n`` bytes in from SRQ and DATA into :data:`BUF`."""
    d = drive(model, **kw)
    _start(d, SR_RECV.format(buf=BUF, n=n & 0xFF, enter=SR_ENTER[model]))
    d.run(100)
    return d


def sr_read_tables(f=8):
    """The adapter's SRQ read at ``f`` clocks a drive cycle: header, byte, last byte."""
    head = [
        (hp.OUT, CLK, 0),
        hp.wait(SRQ, 0, 0, 6),
        hp.wait(SRQ, SRQ, 0, 6, cont=True),
        (hp.AT, 2),
        (hp.OUT, 0, CLK),
    ]
    last = []
    for j, at in enumerate(SR_SAMPLES[f]):
        last += [(hp.AT, at), (hp.GET, DATA, 7 - j)]
    first, polls = SR_NEXT[f]
    body = last + [
        hp.wait(SRQ, 0, first, 5, polls),
        hp.wait(SRQ, SRQ, 0, 5, polls, cont=True),
    ]
    return head, body, last


def sr_write_table(bit=64, low=24, first=32):
    """The adapter's SRQ write of one byte, most significant bit first, a bit every
    ``bit`` clocks: SRQ held ``low`` clocks with DATA released for a 1."""
    ops = []
    for k in range(8):
        ops += [
            (hp.AT, first + k * bit),
            (hp.PUT, DATA, 7 - k | 1 << 8),
            (hp.OUT, SRQ, 0),
            (hp.AT, first + k * bit + low),
            (hp.OUT, 0, SRQ),
        ]
    return ops + [(hp.MARK, 8 * bit + 2 * first, 0)]


def sr_read(d, n, **kw):
    """Run the SRQ read tables for ``n`` bytes on ``d``: the bytes and the last result."""
    head, body, last = sr_read_tables(16_000_000 // d.hz)
    r = d.run_host(head, 1, **kw)
    assert r.why == "done", r.why
    if n > 1:
        r = d.run_host(body, n - 1, after=r, **kw)
        data = r.data
        if r.why != "done":
            return data, r
    else:
        data = b""
    r = d.run_host(last, 1, after=r, **kw)
    return data + r.data, r
