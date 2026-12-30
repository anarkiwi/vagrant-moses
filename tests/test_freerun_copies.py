"""vagrant_moses.freerun's copy provenance: a block copy to screen RAM, one to the RAM under I/O and
one through ``TAX``/``TXA`` are runs of ``Facts.copies``; a block decrypted in place with the
stack pointer as key, and one transformed with ``EOR``, are not."""

import pytest
from deity_informant_evidence.trace import Facts
from progs import assemble

from vagrant_moses import copies, freerun
from vagrant_moses import roms as vroms
from vagrant_moses.machine import Copy

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

TRICKS = """
.org $C000
start:
  SEI
  LDX #8
plain:
  LDA blk1,X
  STA $0400,X
  DEX
  BPL plain
  LDA #$34
  STA $01
  LDX #5
under:
  LDA blk2,X
  STA $D000,X
  DEX
  BPL under
  LDA #$37
  STA $01
  LDY #3
moved:
  LDA blk3,Y
  TAX
  TXA
  STA $0500,Y
  DEY
  BPL moved
  LDY #3
xored:
  LDA blk4,Y
  EOR #$5A
  STA $0600,Y
  DEY
  BPL xored
  JSR decr
done:
  JMP done
decr:
  TSX
  STX $FB
  LDY #3
key:
  LDA enc,Y
  EOR $FB
  STA enc,Y
  DEY
  BPL key
  RTS
blk1:
  .byte 1,2,3,4,5,6,7,8,9
blk2:
  .byte 10,11,12,13,14,15
blk3:
  .byte 16,17,18,19
blk4:
  .byte 20,21,22,23
enc:
  .byte 24,25,26,27
end:
"""


@pytest.fixture(name="tricks", scope="module")
def fixture_tricks():
    img, labels = assemble(TRICKS, 0xC000)
    return freerun.run(img, 0xC000, 2, [(0xC000, labels["end"])]), labels


def _to(f, lo, hi):
    """The runs of ``f`` whose destination is in ``lo..hi``."""
    return [r for r in f.copies if lo <= r[0] <= hi]


def test_block_copies_are_runs(tricks):
    f, labels = tricks
    assert _to(f, 0x0400, 0x04FF) == [[0x0400, labels["blk1"], 9, False]]
    assert _to(f, 0x0500, 0x05FF) == [[0x0500, labels["blk3"], 4, False]]
    assert f.copies_dropped == 0


def test_a_copy_to_ram_under_io_is_flagged(tricks):
    f, labels = tricks
    assert _to(f, 0xD000, 0xDFFF) == [[0xD000, labels["blk2"], 6, True]]
    assert f.for_bank(4).copies == [[0xD000, labels["blk2"], 6, True]]


def test_transformed_bytes_are_not_copies(tricks):
    f, labels = tricks
    assert not _to(f, 0x0600, 0x06FF)
    assert not _to(f, labels["enc"], labels["enc"] + 3)
    srcs = {s + i for _, s, n, _ in f.copies for i in range(n)}
    assert not srcs & set(range(labels["blk4"], labels["end"]))


def test_copies_round_trip(tricks):
    f, _ = tricks
    back = Facts.loads(f.dumps())
    assert back.copies == f.copies and back == f
    assert (
        "copies" not in Facts().to_dict() and "copies_dropped" not in Facts().to_dict()
    )
    old = f.to_dict()
    del old["copies"]
    back = Facts.from_dict(old)
    assert not back.copies and back.copies_dropped == 0
    assert Facts.from_dict({"copies_dropped": 3}).to_dict()["copies_dropped"] == 3


def _copy(cycle, dst, src, chip="ram", src_chip="ram"):
    return Copy(
        cycle, 0, dst, src, chip, src_chip, chip == "ram" and 0xD000 <= dst <= 0xDFFF
    )


class _Machine:
    """A stand-in for the native machine's copy recorder, its log given."""

    def __init__(self, log, dropped=0):
        self.log, self.dropped, self.armed = list(log), dropped, None

    def copies_arm(self, limit):
        self.armed = limit

    def copies(self, take=False):
        out = self.log
        if take:
            self.log = []
        return out

    def copies_dropped(self):
        return self.dropped

    def copies_disarm(self):
        self.armed = None


def test_recorder_keeps_memory_copies_at_live_cycles_and_counts_drops():
    m = _Machine(
        [
            _copy(10, 0x400, 0x1000),
            _copy(11, 0x401, 0x1001),
            _copy(12, 0xD020, 0x1002, chip="vic"),
            _copy(13, 0x402, 0xDC01, src_chip="cia1"),
            _copy(14, 0x403, 0xE000, src_chip="kernal"),
            _copy(99, 0x404, 0x1004),
        ],
        dropped=5,
    )
    rec = copies.Recorder(m, live=lambda c: c < 50, limit=7)
    assert m.armed == 7
    rec.take()
    m.log = [_copy(15, 0x400, 0x1000)]
    got = rec.close()
    assert got["copies"] == [[0x400, 0x1000, 2, False], [0x403, 0xE000, 1, False]]
    assert got["copies_dropped"] == 5 and not got["cart_copies"]
    assert m.armed is None


@pytest.mark.parametrize("pc, source", [(0xFB41, 0xBD), (0xF51C, 0xA4)])
def test_copy_under_kernal_loader(pc, source):
    """The same store from RAM beneath the KERNAL is a program copy."""
    image, labels = assemble(f"""
.org $C000
  SEI
  LDA #$34
  STA $01
  LDA ${source:02X}
  JMP ${pc:04X}
end:
.org ${pc:04X}
  STA $0400
done:
  JMP done
""")
    facts = freerun.run(
        image, 0xC000, 1, [(0xC000, labels["end"]), (pc, labels["done"] + 3)]
    )
    assert [0x0400, source, 1, False] in facts.copies
