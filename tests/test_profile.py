"""The native call-stack profile: cycles per routine over a shadow call stack, self and
inclusive, calls, edges, stalls and raster lines, exact against hand counts and against a
Python decode-hook reference (``profref``)."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import machine as vm
from vagrant_moses import memmap as mm
from vagrant_moses.machine import Machine

import profref
from asm import assemble, place, timer_irq
from test_drive import nop_rom

pytest.importorskip("jennings")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="vagrant_moses._core not built")

ORG = 0x1000

#: Nested calls, recursion, an RTS used as a jump and a stack reset by TXS.
CALLS = """
  SEI
  LDX #$FF
  TXS
  JSR outer
  LDX #$03
  JSR rec
  JSR jumper
  JSR resetter
done: JMP done
outer: JSR inner
  NOP
  RTS
inner: NOP
  RTS
rec: DEX
  BEQ rec_out
  JSR rec
rec_out: RTS
jumper: LDA #$HI
  PHA
  LDA #$LO
  PHA
  RTS
tgt: NOP
  RTS
resetter: JSR deep
deep: LDX #$FF
  TXS
  JMP done
"""

#: CIA 1 IRQs and CIA 2 NMIs over a main loop, the display and sprites on for stalls.
INTERRUPTS = f"""
  SEI
  LDA #$35
  STA $01
  LDA #$1B
  STA $D011
  LDA #$FF
  STA $D015
{timer_irq(1234)}  LDA #$F7
  STA $DD04
  LDA #$08
  STA $DD05
  LDA #$81
  STA $DD0D
  LDA #$11
  STA $DD0E
  CLI
main: JSR work
  JMP main
work: LDY #$30
wl: DEY
  BNE wl
  JSR leaf
  RTS
leaf: NOP
  RTS
irq: PHA
  LDA $DC0D
  JSR leaf
  PLA
  RTI
nmi: PHA
  LDA $DD0D
  PLA
  RTI
brk: RTI
"""

#: A busy routine, the display on (``$1B``) or off (``$0B``).
BUSY = """
  SEI
  LDA #$%02X
  STA $D011
loop: JSR busy
  JMP loop
busy: LDX #$00
bl: DEX
  BNE bl
  RTS
"""


def _calls():
    """A ROM-less machine just reset into ``CALLS`` and its labels."""
    _, labels = assemble(CALLS.replace("$HI", "$00").replace("$LO", "$00"), ORG)
    ret = labels["tgt"] - 1
    src = CALLS.replace("$HI", "$%02X" % (ret >> 8)).replace(
        "$LO", "$%02X" % (ret & 0xFF)
    )
    m = Machine(backend="native")
    labels = place(m.ram, src, ORG)
    m.reset(ORG)
    return m, labels


def _stop_at(m, pc):
    """Run to the decode of ``pc``."""
    b = m.breakpoint(pc)
    m.run(m.cycle + 100000)
    assert m.last_stop.reason == "break" and m.mpu.pc == pc
    m.clear_breakpoint(b)


def _interrupts():
    """A ROM-less machine parked at a boundary in ``INTERRUPTS``, KERNAL banked out, its
    vectors set; and its labels."""
    m = Machine(backend="native")
    labels = place(m.ram, INTERRUPTS, ORG)
    for vec, label in ((0xFFFA, "nmi"), (0xFFFE, "irq")):
        m.ram[vec : vec + 2] = labels[label].to_bytes(2, "little")
    m.reset(ORG)
    m.run(m.cycle + 1, boundary=True)
    return m, labels


def _same(got, want, stalls=True):
    assert got.cycles == want.cycles
    fields = [f for f in want.routines.dtype.names if stalls or f != "stall_cycles"]
    for f in fields:
        assert np.array_equal(got.routines[f], want.routines[f]), f
    assert np.array_equal(got.edges, want.edges)
    assert np.array_equal(got.raster, want.raster)
    assert np.array_equal(got.routine_raster, want.routine_raster)
    assert np.array_equal(got.stack, want.stack)


def test_nested_recursive_jumping_and_reset_calls_count_exactly():
    m, labels = _calls()
    assert not m.profile_armed and m.profile() is None
    m.profile_arm()
    assert m.profile_armed
    _stop_at(m, labels["done"])
    p = m.profile()
    want = {
        (-1, "root"): (0, 35, 134),
        (labels["outer"], "jsr"): (1, 14, 22),
        (labels["inner"], "jsr"): (1, 8, 8),
        (labels["rec"], "jsr"): (3, 43, 43),
        (labels["jumper"], "jsr"): (1, 24, 24),
        (labels["resetter"], "jsr"): (1, 6, 10),
        (labels["deep"], "jsr"): (1, 4, 4),
    }
    got = {
        (int(r["entry"]), str(r["kind"])): (
            int(r["calls"]),
            int(r["self_cycles"]),
            int(r["total_cycles"]),
        )
        for r in p.routines
    }
    assert got == want
    assert list(got) == list(want)
    assert p.cycles == 134 and not p.routines["stall_cycles"].any()
    edges = {(int(a), int(b)): int(n) for a, b, n in p.edges}
    assert edges == {
        (0, 1): 1,
        (1, 2): 1,
        (0, 3): 1,
        (3, 3): 2,
        (0, 4): 1,
        (0, 5): 1,
        (5, 6): 1,
    }
    assert p.stack.tolist() == [0]
    assert int(p.raster.sum()) == 134
    assert p.routine_raster.sum(axis=1).tolist() == p.routines["self_cycles"].tolist()
    assert p.row(labels["rec"])["calls"] == 3 and p.index(-1, "root") == 0
    with pytest.raises(KeyError):
        p.index(labels["tgt"])


def test_raster_lines_follow_the_beam():
    m, labels = _calls()
    m.profile_arm()
    start = m.cycle
    _stop_at(m, labels["done"])
    lines = m.beam(np.arange(start, start + 134))[1]
    want = np.bincount(lines, minlength=mm.PAL.geometry[0])
    assert m.profile().raster.tolist() == want.tolist()


def _busy(display, loops):
    m = Machine(backend="native")
    labels = place(m.ram, BUSY % display, ORG)
    m.reset(ORG)
    _stop_at(m, labels["loop"])
    m.profile_arm()
    for _ in range(loops):
        m.run(m.cycle + 1, boundary=True)
        _stop_at(m, labels["loop"])
    return m.profile(), labels


@pytest.mark.parametrize("display", [0x0B, 0x1B])
def test_badline_stalls_go_to_the_routine_stalled(display):
    loops = 40
    p, labels = _busy(display, loops)
    root, busy = p.row(-1, "root"), p.row(labels["busy"])
    assert busy["calls"] == loops
    nominal = 2 + 255 * 5 + 4 + 6
    assert busy["self_cycles"] - busy["stall_cycles"] == nominal * loops
    assert root["self_cycles"] - root["stall_cycles"] == 9 * loops
    stalls = int(p.routines["stall_cycles"].sum())
    assert (stalls > 0) == (display == 0x1B)
    if stalls:
        assert busy["stall_cycles"] > 40 * loops


def test_interrupts_and_stalls_match_the_decode_hook_reference():
    m, labels = _interrupts()
    ref = m.clone()
    m.profile_arm()
    end = m.cycle + 200_000
    m.run(end, boundary=True)
    got = m.profile()
    want = profref.run(ref, end)
    assert ref.cycle == m.cycle
    _same(got, want, stalls=False)
    nmi, irq = got.row(labels["nmi"], "nmi"), got.row(labels["irq"], "irq")
    assert nmi["calls"] > 50 and irq["calls"] > 100
    after = int(nmi["self_cycles"] - nmi["stall_cycles"]) - 17 * int(nmi["calls"])
    assert after >= 0 and after % 7 == 0
    assert nmi["total_cycles"] == nmi["self_cycles"]
    assert irq["total_cycles"] > irq["self_cycles"]
    assert got.routines["stall_cycles"].sum() > 0
    assert int(got.routines["self_cycles"].sum()) == got.cycles == int(got.raster.sum())
    assert got.routines["total_cycles"][0] == got.cycles


def test_a_brk_handler_is_its_own_routine():
    m = Machine(backend="native")
    labels = place(
        m.ram,
        "  SEI\n  LDA #$35\n  STA $01\n  BRK\n  NOP\ndone: JMP done\nh: NOP\n  RTI\n",
        ORG,
    )
    m.ram[0xFFFE:0x10000] = labels["h"].to_bytes(2, "little")
    m.reset(ORG)
    m.run(m.cycle + 1, boundary=True)
    ref = m.clone()
    m.profile_arm()
    _stop_at(m, labels["done"])
    p = m.profile()
    h = p.row(labels["h"], "brk")
    assert (h["calls"], h["self_cycles"]) == (1, 8)
    assert p.row(-1, "root")["self_cycles"] == 2 + 2 + 3 + 7
    _same(p, profref.run(ref, m.cycle))


def test_take_restarts_the_counts_and_the_takes_add_up():
    m, _ = _interrupts()
    whole = m.clone()
    for mm_ in (m, whole):
        mm_.profile_arm()
    mid, end = m.cycle + 60_000, m.cycle + 150_000
    m.run(mid, boundary=True)
    first = m.profile(take=True)
    assert (
        m.profile().cycles == 0 and m.profile().stack.tolist() == first.stack.tolist()
    )
    m.run(end, boundary=True)
    second = m.profile()
    whole.run(end, boundary=True)
    want = whole.profile()
    n = len(first.routines)
    for f in ("calls", "self_cycles", "total_cycles", "stall_cycles"):
        got = second.routines[f].copy()
        got[:n] += first.routines[f]
        assert got.tolist() == want.routines[f].tolist(), f
    assert first.cycles + second.cycles == want.cycles
    assert (first.raster + second.raster).tolist() == want.raster.tolist()


def test_clones_drives_and_other_recorders_leave_it_unchanged():
    m, labels = _interrupts()
    plain = m.clone()
    plain.profile_arm()
    busy = m.clone()
    busy.attach_drive(8, "1541", None, rom=nop_rom())
    busy.copies_arm()
    busy.profile_segments()
    busy.watchpoint(0xC000, 0xC0FF, "w")
    busy.watchpoint(0xDD0D, 0xDD0D, "r")
    busy.profile_arm()
    mid, end = m.cycle + 40_000, m.cycle + 100_000
    plain.run(mid, boundary=True)
    copy = plain.clone()
    assert copy.profile_armed
    _same(copy.profile(), plain.profile())
    for machine in (plain, copy, busy):
        stops = 0
        while machine.cycle < end:
            machine.run(end, boundary=True)
            stops += machine.last_stop is not None
        assert (stops > 0) == (machine is busy)
    _same(copy.profile(), plain.profile())
    _same(busy.profile(), plain.profile())
    assert plain.profile().row(labels["nmi"], "nmi")["calls"] > 10
    plain.profile_disarm()
    assert not plain.profile_armed and plain.profile() is None
    assert not plain.clone().profile_armed


def test_arming_inside_an_instruction_or_after_a_reset():
    m, labels = _calls()
    m.run(m.cycle + 4)
    m.profile_arm()
    start = m.cycle
    _stop_at(m, labels["done"])
    p = m.profile()
    assert p.cycles == m.cycle - 1 - start == 134 - 4
    assert p.row(-1, "root")["self_cycles"] == 35 - 4
    m, labels = _calls()
    m.profile_arm()
    m.ram[0x1F1:0x1F3] = (labels["done"] - 1).to_bytes(2, "little")
    m.resume(labels["inner"], sp=0xF0)
    _stop_at(m, labels["done"])
    p = m.profile()
    assert p.routines["entry"].tolist() == [-1] and p.cycles == 8


def test_a_moved_pc_opens_no_frame():
    m, labels = _calls()
    _stop_at(m, labels["outer"] - 3)
    m.profile_arm()
    m.mpu.pc = labels["tgt"]
    m.run(m.cycle + 20, boundary=True)
    p = m.profile()
    assert p.routines["entry"].tolist() == [-1]


def test_the_python_machine_has_no_profiler():
    m = Machine(backend="python")
    with pytest.raises(NotImplementedError):
        m.profile_arm()
    m.profile_disarm()
    assert not m.profile_armed and m.profile() is None and m.profile(take=True) is None


@pytest.mark.roms
def test_a_booted_c64_under_kernal_irqs_matches_the_reference(real):
    # pylint: disable=import-outside-toplevel
    from vagrant_moses import kernal

    m = kernal.boot(Machine(roms=real, backend="native"))
    m.run(m.cycle + 1, boundary=True)
    ref, start = m.clone(), m.cycle
    m.profile_arm()
    end = m.cycle + 10 * mm.PAL.cycles_per_frame
    m.run(end, boundary=True)
    got = m.profile()
    want = profref.run(ref, end)
    _same(got, want, stalls=False)
    entries = sum(1 for _, n in ref.events if n == "cia_irq_entry")
    assert got.row(0xFF48, "irq")["calls"] == entries >= 9
    assert int(got.routines["self_cycles"].sum()) == got.cycles == m.cycle - start


#: FLAG IRQs time each tape pulse while a main loop calls a routine; the display is on.
TAPE_IRQ = """
  SEI
  LDA #$15
  STA $01
  LDA #$1B
  STA $D011
  LDA #$80
  STA $DC04
  LDA #$01
  STA $DC05
  LDA #$7F
  STA $DC0D
  LDA #$90
  STA $DC0D
  LDA $DC0D
  LDA #$19
  STA $DC0E
  CLI
main: JSR work
  JMP main
work: LDY #$10
wl: DEY
  BNE wl
  RTS
irq: PHA
  LDA $DC0D
  LDA $DC0E
  EOR #$01
  LSR
  ROL $FB
  LDA #$19
  STA $DC0E
  INC $FA
  BNE irq_out
  INC $F9
irq_out: PLA
  RTI
"""


def test_tape_flag_irqs_and_a_cartridge_freeze_match_the_reference():
    """A turbo tape's FLAG IRQs to their handler and a freezer's NMI to its handler in the
    cartridge, against the decode-hook reference."""
    # pylint: disable=import-outside-toplevel
    import tapegen
    from test_cartridge import _freezer

    m = Machine(backend="native")
    m.attach_cartridge(_freezer())
    labels = place(m.ram, TAPE_IRQ, ORG)
    m.ram[0xFFFE:0x10000] = labels["irq"].to_bytes(2, "little")
    m.ram[0xF9:0xFB] = bytes(2)
    m.ram[0x402] = 0
    m.insert_tape(tapegen.turbo_tape(0x2000, bytes(range(64))))
    m.tape_play()
    m.reset(ORG)
    m.run(m.cycle + 1, boundary=True)
    ref = m.clone()
    m.profile_arm()
    freeze, end = m.cycle + 150_000, m.cycle + 400_000
    m.run(freeze, boundary=True)
    m.cartridge_freeze()
    m.run(end, boundary=True)
    got = m.profile()
    want = profref.run(ref, end, actions=[(freeze, lambda r: r.cartridge_freeze())])
    assert ref.cycle == m.cycle and ref.digest() == m.digest()
    _same(got, want, stalls=False)
    irq = got.row(labels["irq"], "irq")
    flags = sum(1 for _, n in ref.events if n == "cia_irq_entry")
    assert irq["calls"] == flags == m.ram[0xFA] | m.ram[0xF9] << 8 > 500
    frozen = got.row(0xE100, "nmi")
    assert frozen["calls"] == 1 and m.ram[0x402] == 1
    assert frozen["total_cycles"] == frozen["self_cycles"] > 0
    assert got.routines["stall_cycles"].sum() > 0
    assert int(got.routines["self_cycles"].sum()) == got.cycles == int(got.raster.sum())
