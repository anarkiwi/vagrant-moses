"""Data watchpoints on the native machine: each hit's bus cycle, pc and bytes against the
6510's documented cycle order, counted from the accessing instruction's decode."""

from __future__ import annotations

import pytest

from vagrant_moses import machine as vm
from vagrant_moses.machine import Machine, Stop, Watchpoint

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


def _expect(decodes, rows):
    """``Stop`` rows from ``(pc, offset, addr, value, old, target, dummy)``: the hit on bus
    cycle ``offset`` of the instruction decoded at ``pc`` (its first decode)."""
    return [
        Stop("watch", pc, addr, value, old, target, decodes[pc][0] + k, dummy)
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
    assert got == _expect(
        decodes,
        [
            (ORG, 4, 0xD020, old, old, border, True),
            (ORG, 5, 0xD020, (old + 1) & 0xFF, old, border, False),
            (ORG + 3, 5, 0xC000, 0x42, 0x41, ram, False),
        ],
    )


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
