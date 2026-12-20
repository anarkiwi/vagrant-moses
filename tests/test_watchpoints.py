"""Data watchpoints and pc breakpoints on the native machine: each hit's bus cycle, pc and
bytes against the 6510's documented cycle order, counted from the accessing instruction's
decode; each breakpoint's stop against the decodes the hook sees."""

from __future__ import annotations

import pytest

from vagrant_moses import machine as vm
from vagrant_moses.machine import Breakpoint, Machine, Stop, Watchpoint

from asm import place, timer_irq

pytest.importorskip("jennings")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")

ORG = 0x1000


def _machine(src, **kwargs):
    """A ROM-less native machine running ``src`` at ``ORG``, a decode hook logging
    ``pc -> [cycle of each opcode fetch]``."""
    m = Machine(backend="native", **kwargs)
    labels = place(m.ram, src, ORG)
    start = m.reset(ORG)
    decodes = {}
    m.set_decode_hook(lambda mm: decodes.setdefault(mm.mpu.pc, []).append(mm.t))
    return m, start, labels, decodes


def _stops(m, limit):
    """Every watch stop of runs to ``limit``, in order."""
    out = []
    while True:
        m.run(limit)
        if m.last_stop is None:
            return out
        out.append(m.last_stop)


def _expect(decodes, rows, chip="ram"):
    """``Stop`` rows from ``(pc, offset, addr, value, old, target, dummy)``: the hit on bus
    cycle ``offset`` of the instruction decoded at ``pc`` (its first decode), of ``target``
    alone, reaching ``chip``."""
    return [
        Stop(
            "watch",
            pc,
            addr,
            value,
            old,
            target,
            decodes[pc][0] + k,
            dummy,
            (target,),
            old is not None,
            chip,
        )
        for pc, k, addr, value, old, target, dummy in rows
    ]


def test_data_accesses_hit_on_their_bus_cycles_and_fetches_never():
    src = (
        "  LDA $C000\n"  # read on cycle 3
        "  STA $C001\n"  # write on 3
        "  INC $C002\n"  # read on 3, write on 5
        "  LDY #$00\n"
        "  LDA ($FB),Y\n"  # pointer on 2 and 3, data on 4
        "  PHA\n"  # push on 2
        "  PLA\n"  # pull on 3
        "  JSR sub\n"  # pushes on 3 and 4
        "l: JMP l\n"
        "sub: RTS\n"  # pulls on 3 and 4
    )
    m, start, labels, decodes = _machine(src)
    m.ram[0xC000:0xC003] = bytes([0x11, 0x22, 0x33])
    m.ram[0xFB:0xFD] = bytes([0x00, 0xC0])
    sp = 0x100 | m.mpu.sp
    m.ram[sp - 1 : sp + 1] = bytes([0xBB, 0xAA])
    ids = [
        m.watchpoint(0xC000, 0xC0FF, "rw"),
        m.watchpoint(0xFB, 0xFC, "r"),
        m.watchpoint(sp - 1, sp, "rw"),
        m.watchpoint(ORG, ORG + 0x40, "r"),
        m.watchpoint(0xC100, 0xFFFF, "rw"),
    ]
    got = _stops(m, start + 200)
    pc = [ORG + n for n in (0, 3, 6, 9, 11, 13, 14, 15)]
    ret = pc[7] + 2
    data, pointer, stack = ids[:3]
    assert got == _expect(
        decodes,
        [
            (pc[0], 3, 0xC000, 0x11, None, data, False),
            (pc[1], 3, 0xC001, 0x11, 0x22, data, False),
            (pc[2], 3, 0xC002, 0x33, None, data, False),
            (pc[2], 5, 0xC002, 0x34, 0x33, data, False),
            (pc[4], 2, 0xFB, 0x00, None, pointer, False),
            (pc[4], 3, 0xFC, 0xC0, None, pointer, False),
            (pc[4], 4, 0xC000, 0x11, None, data, False),
            (pc[5], 2, sp, 0x11, 0xAA, stack, False),
            (pc[6], 3, sp, 0x11, None, stack, False),
            (pc[7], 3, sp, ret >> 8, 0x11, stack, False),
            (pc[7], 4, sp - 1, ret & 0xFF, 0xBB, stack, False),
            (labels["sub"], 3, sp - 1, ret & 0xFF, None, stack, False),
            (labels["sub"], 4, sp, ret >> 8, None, stack, False),
        ],
    )
    assert m.ram[0xC002] == 0x34 and m.watchpoints()[3].kind == "r"


def test_a_stop_parks_at_the_next_decode_and_the_run_goes_on_from_there():
    m, start, _, decodes = _machine("  LDA $C000\n  STA $C001\n  NOP\nl: JMP l\n")
    m.watchpoint(0xC000, 0xC001)
    m.run(start + 1000)
    hit = m.last_stop
    assert hit.pc == ORG and m.stop and m.mpu.pc == ORG + 3
    assert m.cycle == decodes[ORG + 3][0] + 1 < start + 20
    m.run(start + 1000, boundary=True)
    assert m.last_stop.pc == ORG + 3 and m.mpu.pc == ORG + 6
    m.run(start + 1000)
    assert m.last_stop is None and not m.stop and m.cycle == start + 1000
    assert decodes[ORG + 3] == [hit.cycle + 1] and len(decodes[ORG + 6]) == 1


def test_an_io_read_modify_write_hits_twice_a_ram_one_once():
    src = "  INC $D020\n  INC $C000\nl: JMP l\n"
    m, start, _, decodes = _machine(src)
    m[1] = 0x37
    m.ram[0xC000] = 0x41
    border = m.watchpoint(0xD020, 0xD020, "w")
    ram = m.watchpoint(0xC000, 0xC000, "w")
    old = m[0xD020]
    got = _stops(m, start + 100)
    assert got[:2] == _expect(
        decodes,
        [
            (ORG, 4, 0xD020, old, old, border, True),
            (ORG, 5, 0xD020, (old + 1) & 0xFF, old, border, False),
        ],
        chip="vic",
    )
    assert got[2:] == _expect(decodes, [(ORG + 3, 5, 0xC000, 0x42, 0x41, ram, False)])


def test_the_io_write_lands_on_the_cycle_its_hit_reports():
    m, start, _, _ = _machine("  LDA #$05\n  STA $D800\nl: JMP l\n")
    m[1] = 0x37
    m.colour[0] = 0
    m.watchpoint(0xD800, 0xD800, "w")
    hit = _stops(m, start + 50)[0]
    fresh, fresh_start, _, _ = _machine("  LDA #$05\n  STA $D800\nl: JMP l\n")
    fresh[1] = 0x37
    fresh.colour[0] = 0
    assert fresh_start == start
    while fresh.colour[0] == 0:
        fresh.run(fresh.cycle + 1)
    assert hit.cycle == fresh.cycle - 1 and hit.value == 5


def test_dummy_reads_count_and_are_flagged():
    src = (
        "  LDX #$20\n"
        "  LDA $C0F0,X\n"  # page cross: dummy $C010 on 3, data $C110 on 4
        "  LDA $C000,X\n"  # no cross: data $C020 on 3, no dummy
        "  STA $C000,X\n"  # always: dummy $C020 on 3, write on 4
        "  LDY #$20\n"
        "  LDA ($FB),Y\n"  # $C0F0 + $20: dummy $C010 on 4, data $C110 on 5
        "l: JMP l\n"
    )
    m, start, _, decodes = _machine(src)
    m.ram[0xFB:0xFD] = bytes([0xF0, 0xC0])
    m.ram[0xC000:0xC200] = bytes(range(256)) * 2
    w = m.watchpoint(0xC000, 0xC1FF)
    a = ORG + 2
    got = _stops(m, start + 100)
    assert got == _expect(
        decodes,
        [
            (a, 3, 0xC010, 0x10, None, w, True),
            (a, 4, 0xC110, 0x10, None, w, False),
            (a + 3, 3, 0xC020, 0x20, None, w, False),
            (a + 6, 3, 0xC020, 0x20, None, w, True),
            (a + 6, 4, 0xC020, 0x20, 0x20, w, False),
            (a + 11, 4, 0xC010, 0x10, None, w, True),
            (a + 11, 5, 0xC110, 0x10, None, w, False),
        ],
    )


def test_interrupt_pushes_and_vector_reads_hit_before_the_handler():
    src = (
        "  SEI\n  LDA #$35\n  STA $01\n"
        "  LDA #<irq\n  STA $FFFE\n  LDA #>irq\n  STA $FFFF\n"
        + timer_irq(0x0400)
        + "  CLI\nl: JMP l\nirq: LDA $DC0D\n  RTI\n"
    )
    m, start, labels, decodes = _machine(src)
    sp = 0x100 | m.mpu.sp
    stack = m.watchpoint(sp - 2, sp, "w")
    vector = m.watchpoint(0xFFFE, 0xFFFF, "r")
    got = []
    for _ in range(5):
        m.run(start + 3000)
        got.append(m.last_stop)
    handler = decodes[labels["irq"]][0]
    ret = got[0].value << 8 | got[1].value
    assert ret == labels["l"]
    assert [(h.addr, h.cycle, h.target, h.pc) for h in got] == [
        (sp, handler - 5, stack, ret),
        (sp - 1, handler - 4, stack, ret),
        (sp - 2, handler - 3, stack, ret),
        (0xFFFE, handler - 2, vector, ret),
        (0xFFFF, handler - 1, vector, ret),
    ]
    assert got[2].value & 0x30 == 0x20
    assert (got[3].value | got[4].value << 8) == labels["irq"]
    assert m.mpu.pc == labels["irq"] and m.cycle == handler + 1


def test_brk_and_jmp_indirect_hit_on_their_bus_cycles():
    src = (
        "  SEI\n  LDA #$35\n  STA $01\n"
        "  LDA #<brk\n  STA $FFFE\n  LDA #>brk\n  STA $FFFF\n"
        "go: BRK\n  NOP\nbrk: JMP ($C000)\nl: JMP l\n"
    )
    m, start, labels, decodes = _machine(src)
    m.ram[0xC000:0xC002] = bytes([labels["l"] & 0xFF, labels["l"] >> 8])
    sp = 0x100 | m.mpu.sp
    m.ram[sp - 2 : sp + 1] = bytes([0x01, 0x02, 0x03])
    stack = m.watchpoint(sp - 2, sp, "w")
    vector = m.watchpoint(0xFFFE, 0xFFFF, "r")
    pointer = m.watchpoint(0xC000, 0xC001, "r")
    got = _stops(m, start + 200)
    ret, brk = labels["go"] + 2, labels["brk"]
    p = got[2].value
    assert got == _expect(
        decodes,
        [
            (labels["go"], 2, sp, ret >> 8, 0x03, stack, False),
            (labels["go"], 3, sp - 1, ret & 0xFF, 0x02, stack, False),
            (labels["go"], 4, sp - 2, p, 0x01, stack, False),
            (labels["go"], 5, 0xFFFE, brk & 0xFF, None, vector, False),
            (labels["go"], 6, 0xFFFF, brk >> 8, None, vector, False),
            (brk, 3, 0xC000, labels["l"] & 0xFF, None, pointer, False),
            (brk, 4, 0xC001, labels["l"] >> 8, None, pointer, False),
        ],
    )
    assert p & 0x34 == 0x34 and decodes[brk] == [decodes[labels["go"]][0] + 7]


def test_value_mask_and_changed_conditions():
    src = (
        "  LDA #$12\n  STA $C000\n"
        "  STA $C000\n"
        "  LDA #$92\n  STA $C000\n"
        "  LDA #$13\n  STA $C000\n"
        "l: JMP l\n"
    )
    m, start, _, _ = _machine(src)
    m.ram[0xC000] = 0
    exact = m.watchpoint(0xC000, 0xC000, "w", value=0x92)
    low = m.watchpoint(0xC000, 0xC000, "w", value=0x02, mask=0x0F)
    changed = m.watchpoint(0xC000, 0xC000, "w", changed=True)
    got = [(h.pc - ORG, h.value, h.old, h.target) for h in _stops(m, start + 100)]
    assert got == [
        (2, 0x12, 0x00, low),
        (5, 0x12, 0x12, low),
        (10, 0x92, 0x12, exact),
        (15, 0x13, 0x92, changed),
    ]
    m.clear_watchpoint(exact)
    m.clear_watchpoint(low)
    assert [w.id for w in m.watchpoints()] == [changed]
    only, start, _, _ = _machine(src)
    only.ram[0xC000] = 0
    only.watchpoint(0xC000, 0xC000, "w", changed=True)
    got = [(h.pc - ORG, h.value, h.old) for h in _stops(only, start + 100)]
    assert got == [(2, 0x12, 0x00), (10, 0x92, 0x12), (15, 0x13, 0x92)]


def test_a_read_condition_and_kinds():
    m, start, _, _ = _machine("  LDA $C000\n  LDA $C001\n  STA $C001\nl: JMP l\n")
    m.ram[0xC000:0xC002] = bytes([0x80, 0x01])
    neg = m.watchpoint(0xC000, 0xC001, "r", value=0x80, mask=0x80)
    one = m.watchpoint(0xC000, 0xC001, "r", changed=True, value=0x01)
    got = [(h.addr, h.target, h.old) for h in _stops(m, start + 100)]
    assert got == [(0xC000, neg, None), (0xC001, one, None)]


def test_clearing_drops_waiting_hits_and_programs_set_watchpoints_aside():
    m, start, _, _ = _machine("  LDA $C000\n  LDA $C001\nl: JMP l\n")
    w = m.watchpoint(0xC000, 0xC001, "r")
    m.run(start + 4)
    assert m.last_stop is None
    m.clear_watchpoint(w)
    assert m.watchpoints() == []
    m.run(start + 100)
    assert m.last_stop is None and m.cycle == start + 100
    with pytest.raises(ValueError):
        m.clear_watchpoint(w)
    m.watchpoint(0xC000, 0xC001, "r")
    clone = m.clone()
    assert clone.watchpoints() == [] and len(m.watchpoints()) == 1


def test_arguments_are_checked_and_listed():
    m = Machine(backend="native")
    assert m.watchpoints() == [] and m.last_stop is None
    first = m.watchpoint(0x0400, 0x07E7, "w", value=0x20, mask=0x7F, changed=True)
    second = m.watchpoint(0xD012, 0xD012)
    assert m.watchpoints() == [
        Watchpoint(first, 0x0400, 0x07E7, "w", 0x20, 0x7F, True),
        Watchpoint(second, 0xD012, 0xD012, "rw", None, 0xFF, False),
    ]
    for args, kwargs in (
        ((2, 1), {}),
        ((0, 0x10000), {}),
        ((-1, 2), {}),
        ((0, 1, "x"), {}),
        ((0, 1), {"value": 256}),
        ((0, 1), {"mask": -1}),
    ):
        with pytest.raises(ValueError):
            m.watchpoint(*args, **kwargs)
    python = Machine(backend="python")
    assert python.watchpoints() == [] and python.last_stop is None
    for call in (lambda: python.watchpoint(0, 1), lambda: python.clear_watchpoint(0)):
        with pytest.raises(NotImplementedError):
            call()


def test_an_access_meeting_several_watchpoints_stops_once_for_all_of_them():
    src = "  STA $C000\n  LDA $C010\n  LDA $C020\nl: JMP l\n"
    m, start, _, _ = _machine(src)
    m.ram[0xC000:0xC030] = bytes(range(0x30))
    page = m.watchpoint(0xC000, 0xC0FF)
    store = m.watchpoint(0xC000, 0xC000, "w")
    m.watchpoint(0xC000, 0xC0FF, "r", value=0x99)
    one = m.watchpoint(0xC010, 0xC010, "r")
    got = [(h.addr, h.target, h.targets) for h in _stops(m, start + 100)]
    assert got == [
        (0xC000, page, (page, store)),
        (0xC010, page, (page, one)),
        (0xC020, page, (page,)),
    ]


def test_clearing_a_watchpoint_keeps_a_waiting_hit_another_one_met():
    m, start, _, _ = _machine("  INC $C010\nl: JMP l\n")
    first = m.watchpoint(0xC000, 0xC0FF)
    second = m.watchpoint(0xC010, 0xC010)
    m.run(start + 100)
    assert m.last_stop.targets == (first, second) and not m.last_stop.write
    assert m.pending_hits() == 1
    m.clear_watchpoint(first)
    assert m.pending_hits() == 1
    m.run(start + 100)
    assert (m.last_stop.targets, m.last_stop.target, m.last_stop.write) == (
        (second,),
        second,
        True,
    )
    assert m.pending_hits() == 0


def test_write_and_the_chip_banking_resolves():
    src = (
        "  LDA $C000\n  STA $C001\n"
        "  LDA $A000\n  STA $A000\n  LDA $E000\n"
        "  STA $D418\n  LDA $D020\n  STA $DE00\n  LDA $DF00\n  LDA $DC01\n  STA $DD00\n"
        "  LDA $D800\n"
        "  LDA #$33\n  STA $01\n  LDA $D000\n  STA $D000\n  LDA $01\n"
        "l: JMP l\n"
    )
    m, start, _, _ = _machine(src)
    m[1] = 0x37
    m.watchpoint(0x0000, 0x0001)
    m.watchpoint(0xA000, 0xFFFF)
    m.watchpoint(0xC000, 0xC001)
    got = [(h.addr, h.write, h.chip) for h in _stops(m, start + 200)]
    assert got == [
        (0xC000, False, "ram"),
        (0xC001, True, "ram"),
        (0xA000, False, "basic"),
        (0xA000, True, "ram"),
        (0xE000, False, "kernal"),
        (0xD418, True, "sid"),
        (0xD020, False, "vic"),
        (0xDE00, True, "io1"),
        (0xDF00, False, "io2"),
        (0xDC01, False, "cia1"),
        (0xDD00, True, "cia2"),
        (0xD800, False, "colour"),
        (0x0001, True, "port"),
        (0xD000, False, "chargen"),
        (0xD000, True, "ram"),
        (0x0001, False, "port"),
    ]


def test_dummy_defaults_to_true_and_dummy_false_filters_dummy_accesses():
    src = (
        "  LDX #$20\n" "  LDA $C0F0,X\n" "  STA $C000,X\n" "  INC $D020\n" "l: JMP l\n"
    )
    m, start, _, _ = _machine(src)
    m[1] = 0x37
    m.ram[0xC000:0xC200] = bytes(range(256)) * 2
    every = m.watchpoint(0xC010, 0xC010, "r")
    real = m.watchpoint(0xC000, 0xC1FF, dummy=False)
    border = m.watchpoint(0xD020, 0xD020, "w", dummy=False)
    got = [(h.addr, h.dummy, h.write, h.targets) for h in _stops(m, start + 100)]
    assert got == [
        (0xC010, True, False, (every,)),
        (0xC110, False, False, (real,)),
        (0xC020, False, True, (real,)),
        (0xD020, False, True, (border,)),
    ]
    assert [w.dummy for w in m.watchpoints()] == [True, False, False]


def test_pending_hits_wait_for_a_run_that_can_deliver_them_and_drop_hits_discards():
    m, start, _, _ = _machine("  INC $C000\n  NOP\nl: JMP l\n")
    assert m.pending_hits() == 0
    m.watchpoint(0xC000, 0xC000)
    m.run(start + 1000)
    assert m.last_stop.addr == 0xC000 and m.pending_hits() == 1
    cycle = m.cycle
    m.run(cycle)
    assert m.last_stop is None and m.pending_hits() == 1 and m.cycle == cycle
    m.drop_hits()
    assert m.pending_hits() == 0
    m.run(start + 1000)
    assert m.last_stop is None and m.cycle == start + 1000
    python = Machine(backend="python")
    python.drop_hits()
    assert python.pending_hits() == 0


LOOP = "  LDA #$00\nl: INC $C000\nj: JMP l\n"


def test_a_breakpoint_stops_before_its_instruction_once_per_decode():
    m, start, labels, decodes = _machine(LOOP)
    m.ram[0xC000] = 0
    b = m.breakpoint(labels["l"])
    got = []
    for _ in range(3):
        m.run(start + 1000, boundary=True)
        got.append((m.last_stop, m.mpu.pc, m.cycle, m.ram[0xC000]))
    assert got == [
        (
            Stop("break", labels["l"], None, None, None, None, c, False),
            labels["l"],
            c + 1,
            n,
        )
        for n, c in enumerate(decodes[labels["l"]])
    ]
    assert decodes[labels["l"]][1] - decodes[labels["l"]][0] == 9
    assert m.breakpoints() == [Breakpoint(b, labels["l"])] and m.watchpoints() == []
    m.clear_breakpoint(b)
    m.run(start + 1000)
    assert m.last_stop is None and m.cycle == start + 1000


def test_a_run_never_stops_at_the_decode_it_starts_at_even_after_the_host_moves_pc():
    m, start, labels, decodes = _machine(LOOP)
    m.ram[0xC000] = 0
    m.breakpoint(labels["l"])
    m.breakpoint(labels["j"])
    m.run(start + 1000)
    assert m.last_stop.pc == labels["l"]
    cycle = m.cycle
    m.mpu.pc = labels["j"]
    m.run(start + 1000)
    assert m.last_stop.pc == labels["l"] and m.ram[0xC000] == 0
    assert decodes[labels["j"]] == [cycle]
    assert m.last_stop.cycle == cycle - 1 + 3


def test_a_breakpoint_stops_behind_the_hits_waiting_at_its_decode():
    m, start, labels, decodes = _machine("  INC $D020\nb: NOP\nl: JMP l\n")
    m[1] = 0x37
    m.watchpoint(0xD020, 0xD020)
    m.breakpoint(labels["b"])
    m.run(start + 1000)
    cycle = m.cycle
    got = [(m.last_stop.reason, m.last_stop.write, m.pending_hits())]
    for _ in range(2):
        m.run(start + 1000)
        got.append((m.last_stop.reason, m.last_stop.write, m.pending_hits()))
    assert got == [("watch", False, 2), ("watch", True, 1), ("watch", True, 0)]
    m.run(cycle)
    assert m.last_stop is None and m.cycle == cycle
    m.run(start + 1000)
    stop = m.last_stop
    assert (stop.reason, stop.pc, stop.cycle, stop.target) == (
        "break",
        labels["b"],
        cycle - 1,
        None,
    )
    assert m.cycle == cycle and m.mpu.pc == labels["b"] and m.pending_hits() == 0
    assert decodes[labels["b"]] == [cycle - 1]
    m.run(start + 1000)
    assert m.last_stop is None and m.cycle == start + 1000
    assert decodes[labels["b"]] == [cycle - 1]


def _owing():
    """A machine stopped at a watch hit at a breakpoint's decode, the break owed."""
    m, start, labels, _ = _machine("  STA $C000\nb: NOP\nl: JMP l\n")
    m.watchpoint(0xC000, 0xC000, "w")
    bp = m.breakpoint(labels["b"])
    m.run(start + 1000)
    assert m.last_stop.reason == "watch" and m.mpu.pc == labels["b"]
    return m, start, labels, bp


def test_an_owed_breakpoint_lapses_when_the_host_moves_pc():
    m, start, labels, _ = _owing()
    m.mpu.pc = labels["l"]
    m.run(start + 1000)
    assert m.last_stop is None and m.cycle == start + 1000
    m, start, labels, _ = _owing()
    m.mpu.pc = labels["l"]
    m.mpu.pc = labels["b"]
    m.run(start + 1000)
    assert m.last_stop.reason == "break" and m.last_stop.pc == labels["b"]


def test_an_owed_breakpoint_lapses_when_cleared_or_dropped():
    m, start, labels, bp = _owing()
    m.breakpoint(labels["b"])
    m.clear_breakpoint(bp)
    m.run(start + 1000)
    assert m.last_stop.reason == "break"
    m, start, labels, bp = _owing()
    m.clear_breakpoint(bp)
    m.breakpoint(labels["b"])
    m.run(start + 1000)
    assert m.last_stop is None and m.cycle == start + 1000
    m, start, _, _ = _owing()
    m.drop_hits()
    m.run(start + 1000)
    assert m.last_stop is None and m.cycle == start + 1000
    m, start, _, _ = _owing()
    copy = m.clone()
    copy.run(start + 1000)
    assert copy.last_stop is None and copy.cycle == start + 1000


def test_pending_break_names_the_breakpoint_owed_until_it_lapses_or_is_delivered():
    m, start, labels, _ = _machine("  INC $D020\nb: NOP\nl: JMP l\n")
    assert m.pending_break() is None
    m[1] = 0x37
    m.watchpoint(0xD020, 0xD020)
    bp = m.breakpoint(labels["b"])
    m.breakpoint(labels["b"])
    m.run(start + 1000)
    got = [(m.last_stop.reason, m.pending_hits(), m.pending_break())]
    for _ in range(3):
        m.run(start + 1000)
        got.append((m.last_stop.reason, m.pending_hits(), m.pending_break()))
    assert got == [
        ("watch", 2, bp),
        ("watch", 1, bp),
        ("watch", 0, bp),
        ("break", 0, None),
    ]
    m, start, labels, bp = _owing()
    assert m.pending_break() == bp
    cycle = m.cycle
    m.run(cycle)
    assert m.pending_break() == bp and m.cycle == cycle
    m.mpu.pc = labels["l"]
    assert m.pending_break() is None
    m.mpu.pc = labels["b"]
    assert m.pending_break() == bp
    m.clear_breakpoint(bp)
    assert m.pending_break() is None
    m.breakpoint(labels["b"])
    assert m.pending_break() is None
    m, _, _, _ = _owing()
    m.drop_hits()
    assert m.pending_break() is None
    m, start, _, _ = _owing()
    m.run(start + 1000)
    assert m.last_stop.reason == "break" and m.pending_break() is None
    assert Machine(backend="python").pending_break() is None


def test_a_breakpoint_lets_the_trap_run_once_and_takes_the_pc_it_leaves():
    m, start, labels, _ = _machine(LOOP)
    m.ram[0xC000] = 0
    calls = []

    def trap(mm):
        calls.append(mm.mpu.pc)
        if mm.mpu.pc == labels["j"]:
            mm.mpu.pc = labels["l"]
            return True
        return False

    m.set_trap(trap, {labels["l"], labels["j"]})
    m.breakpoint(labels["l"])
    m.run(start + 1000)
    assert m.last_stop.pc == labels["l"] and calls == [labels["l"]]
    m.run(start + 1000)
    assert m.last_stop.pc == labels["l"] and m.ram[0xC000] == 1
    assert calls == [labels["l"], labels["j"], labels["l"]]
    other, start, labels, _ = _machine(LOOP)
    other.set_trap(trap, {labels["j"]})
    other.breakpoint(labels["j"])
    other.run(start + 100)
    assert other.last_stop is None and other.ram[0xC000] > 1


def test_a_hook_stop_at_a_breakpoint_reports_the_breakpoint():
    m, start, labels, _ = _machine(LOOP)

    def hook(mm):
        mm.stop = mm.mpu.pc == labels["l"]

    m.set_decode_hook(hook)
    m.run(start + 1000)
    assert m.last_stop is None and m.mpu.pc == labels["l"]
    m.breakpoint(labels["l"])
    m.run(start + 1000)
    assert m.last_stop.reason == "break" and m.mpu.pc == labels["l"]
    assert m.last_stop.cycle == m.cycle - 1


def test_stops_leave_the_run_as_it_would_be_without_them():
    src = "  LDX #$00\nl: INC $C000,X\n  LDA $C000\n  PHA\n  PLA\n  INX\n  JMP l\n"
    m, start, labels, _ = _machine(src)
    plain, _, _, _ = _machine(src)
    m.watchpoint(0xC000, 0xC0FF)
    m.watchpoint(0x0100, 0x01FF, "w", dummy=False)
    m.breakpoint(labels["l"])
    end = start + 3000
    stops = 0
    while m.cycle < end:
        m.run(end)
        stops += m.last_stop is not None
    plain.run(end)
    assert stops > 500
    assert bytes(m.ram) == bytes(plain.ram) and m.cycle == plain.cycle
    assert (m.mpu.pc, m.mpu.a, m.mpu.x, m.mpu.sp) == (
        plain.mpu.pc,
        plain.mpu.a,
        plain.mpu.x,
        plain.mpu.sp,
    )


def test_breakpoint_arguments_are_checked_and_clones_carry_none():
    m = Machine(backend="native")
    assert m.breakpoints() == []
    for addr in (-1, 0x10000):
        with pytest.raises(ValueError):
            m.breakpoint(addr)
    b = m.breakpoint(0xFFFF)
    assert m.breakpoint(0xFFFF) == b + 1 and m.clone().breakpoints() == []
    m.clear_breakpoint(b)
    with pytest.raises(ValueError):
        m.clear_breakpoint(b)
    assert m.breakpoints() == [Breakpoint(b + 1, 0xFFFF)]
    python = Machine(backend="python")
    assert python.breakpoints() == []
    for call in (lambda: python.breakpoint(0), lambda: python.clear_breakpoint(0)):
        with pytest.raises(NotImplementedError):
            call()


def test_a_segment_profiler_and_watchpoints_run_together():
    m, start, _, decodes = _machine("  LDA $C000\n  STA $C001\nl: JMP l\n")
    m.profile_segments()
    m.watchpoint(0xC001, 0xC001, "w")
    got = _stops(m, start + 200)
    assert [(h.pc, h.cycle) for h in got] == [(ORG + 3, decodes[ORG + 3][0] + 3)]


@pytest.fixture(name="c64")
def fixture_c64(real):
    """A booted C64 with a 1541 on its serial bus."""
    # pylint: disable=import-outside-toplevel
    from vagrant_moses import kernal, roms

    try:
        dos = roms.drive_rom("1541")
    except roms.RomFetchError as e:
        pytest.skip(f"drive ROMs unavailable ({e})")
    m = kernal.boot(Machine(roms=real, backend="native"))
    m.attach_drive(8, "1541", None, rom=dos)
    return m


@pytest.mark.roms
@pytest.mark.parametrize("boundary", [False, True])
def test_a_watch_stop_ends_a_run_with_a_drive_attached(c64, boundary):
    """The jiffy clock's low byte, incremented by the KERNAL's IRQ (``INC $A2``, a 5-cycle
    zero-page RMW writing on its cycle 4), stops each run at the next decode."""
    w = c64.watchpoint(0xA2, 0xA2, "w")
    limit = c64.cycle + 100_000
    seen = []
    for _ in range(2):
        c64.run(limit, boundary=boundary)
        hit = c64.last_stop
        assert hit is not None and hit.target == w and c64.cycle < limit
        assert (c64[hit.pc], c64[hit.pc + 1]) == (0xE6, 0xA2)
        assert c64.mpu.pc == hit.pc + 2 and hit.cycle == c64.cycle - 2
        assert hit.value == (hit.old + 1) & 0xFF == c64.ram[0xA2]
        seen.append(hit.cycle)
    assert 15_000 < seen[1] - seen[0] < 25_000
    why, cycle, _ = c64.run_until_lines("srq", limit)
    assert why == "stopped" and cycle == c64.cycle - 1 == c64.last_stop.cycle + 1
    c64.clear_watchpoint(w)
    c64.run(limit)
    assert c64.last_stop is None and c64.cycle >= limit


@pytest.mark.roms
@pytest.mark.parametrize("boundary", [False, True])
def test_a_break_stop_ends_a_run_with_a_drive_attached(c64, boundary):
    """A breakpoint at the KERNAL's IRQ entry stops each run at the handler's first decode."""
    b = c64.breakpoint(0xFF48)
    limit = c64.cycle + 100_000
    seen = []
    for _ in range(2):
        c64.run(limit, boundary=boundary)
        stop = c64.last_stop
        assert stop.reason == "break" and stop.pc == c64.mpu.pc == 0xFF48
        assert stop.cycle == c64.cycle - 1 < limit
        seen.append(stop.cycle)
    assert 15_000 < seen[1] - seen[0] < 25_000
    c64.clear_breakpoint(b)
    c64.run(limit)
    assert c64.last_stop is None and c64.cycle >= limit


@pytest.mark.parametrize("hits", [True, False])
def test_drop_hits_and_break_independently(hits):
    m, start, labels, _ = _machine("  INC $D020\nb: NOP\nl: JMP l\n")
    m[1] = 0x37
    m.watchpoint(0xD020, 0xD020)
    bp = m.breakpoint(labels["b"])
    limit = start + 1000
    m.run(limit)
    assert m.pending_hits() == 2 and m.pending_break() == bp
    m.drop_hits(hits=hits, brk=not hits)
    fork = m.clone()
    assert m.pending_break() == (bp if hits else None)
    expected = ["break"] if hits else ["watch", "watch"]
    for reason in expected:
        m.run(limit)
        assert m.last_stop.reason == reason
    m.run(limit)
    fork.run(limit)
    assert m.last_stop is None and m.digest() == fork.digest()
