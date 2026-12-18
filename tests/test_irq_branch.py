"""An IRQ swept one cycle at a time across a branch, counted as x64sc and hardware count it.

The counts are blargg's ``cpu_interrupts_v2`` ``5-branch_delays_irq`` and an x64sc sweep: a
taken branch that stays in its page polls only before its second cycle.
"""

from __future__ import annotations

import pytest

from vagrant_moses.machine import Machine

from asm import place

pytest.importorskip("jennings")

PAD = "\n".join(["        NOP"] * 8)
SETUP = """
        SEI
        LDA #$35
        STA $01
        LDA #<irq
        STA $FFFE
        LDA #>irq
        STA $FFFF
        LDA #$7F
        STA $DC0D
        LDA $DC0D
        LDA #{lo}
        STA $DC04
        LDA #$00
        STA $DC05
        LDA #$81
        STA $DC0D
        CLI
        LDA #$19
        STA $DC0E
"""
TAIL = "\n".join(["        NOP"] * 12) + """
spin:   JMP spin
irq:    TSX
        LDA $0102,X
        STA $2000
        LDA $0103,X
        STA $2001
hold:   JMP hold
"""
BODIES = {
    "taken": "        LDA #1\nop:     BNE next\nnext:   NOP",
    "not_taken": "        LDA #1\nop:     BEQ next\nnext:   NOP",
    "bit": "        LDA #1\nop:     BIT $02\nnext:   NOP",
}


def _sweep(backend: str, body: str, org: int = 0x1000):
    """Each timer latch's pushed PC, and the program's labels."""
    pcs, labels = [], {}
    for latch in range(8, 34):
        m = Machine(backend=backend)
        labels = place(
            m.ram,
            SETUP.format(lo=f"${latch:02X}") + PAD + "\n" + body + "\n" + TAIL,
            org,
        )
        m.run(m.reset(org) + 4000)
        pcs.append(m.ram[0x2000] | m.ram[0x2001] << 8)
    return pcs, labels


@pytest.mark.parametrize("backend", ["python", "native"])
@pytest.mark.parametrize(
    "kind, after_op, after_next", [("taken", 2, 3), ("not_taken", 2, 2), ("bit", 3, 2)]
)
def test_an_irq_swept_across_an_instruction_follows_it_for_as_many_cycles_as_on_x64sc(
    backend, kind, after_op, after_next
):
    pcs, labels = _sweep(backend, BODIES[kind])
    assert pcs.count(labels["next"]) == after_op
    assert pcs.count(labels["next"] + 1) == after_next


FAR = 0x10F9


@pytest.mark.parametrize("backend", ["python", "native"])
def test_a_branch_crossing_its_page_takes_the_irq_after_it_on_four_cycles(backend):
    """``BNE`` at ``$10FB`` lands 20 bytes on, in the next page."""
    pcs = []
    for latch in range(8, 34):
        m = Machine(backend=backend)
        src = (
            SETUP.format(lo=f"${latch:02X}")
            + PAD
            + f"\n        JMP ${FAR:04X}\n"
            + TAIL
        )
        labels = place(m.ram, src, 0x1000)
        nops = "\n".join(["        NOP"] * 20)
        far = place(
            m.ram,
            f"LDA #1\nBNE next\n{nops}\nnext: NOP\n{nops}\nJMP ${labels['spin']:04X}",
            FAR,
        )
        m.run(m.reset(0x1000) + 4000)
        pcs.append(m.ram[0x2000] | m.ram[0x2001] << 8)
    assert far["next"] >> 8 != FAR >> 8
    assert pcs.count(far["next"]) == 4
