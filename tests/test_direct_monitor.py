"""EmuMon keeps VICE's monitor semantics on a vagrant-moses machine: stops land before
the target executes, steps owe their boundary's checkpoint test to the next resume,
budgets expire like VICE waits, and the banks read as VICE's do. A bare machine runs a
few hand-assembled instructions, so no game image is needed."""

import pytest
from vagrant_moses.machine import Machine
from vice_driver import (
    Expect,
    StateTimeout,
    verify,
    wait_for_byte_change,
    wait_for_store,
)
from vice_driver.binmon import (
    CHECK_LOAD,
    CHECK_STORE,
    RELEASE_TIMEOUT,
    TAP_MODE_FIXED,
    BinmonError,
    BinmonTimeout,
)
from vice_driver.monitor import Monitor, MonitorMixin

from vagrant_moses import monitor as emu
from vagrant_moses.monitor import PAL_FRAME_CYCLES

LOOP, INC, JMP = 0x1000, 0x1000, 0x1002  # INC $20 / JMP $1000
COUNTER = 0x20


@pytest.fixture(name="bm")
def _bm():
    m = Machine()
    m.ram[LOOP : LOOP + 5] = bytes((0xE6, COUNTER, 0x4C, LOOP & 0xFF, LOOP >> 8))
    m.reset(LOOP)
    bm = emu.EmuMon(m)
    bm.run_until_pc(LOOP, timeout=0.01)
    return bm


def test_run_until_pc_stops_before_the_target_executes(bm):
    assert bm.m.ram[COUNTER] == 0 and bm.m.mpu.pc == INC
    bm.run_until_pc(JMP, timeout=0.01)
    assert (bm.m.mpu.pc, bm.m.ram[COUNTER]) == (JMP, 1)
    cycle = bm.m.cycle
    bm.run_until_pc(JMP, timeout=0.01)
    assert bm.m.cycle == cycle  # already there: nothing runs
    bm.run_until_pc(INC, timeout=0.01)
    assert (bm.m.mpu.pc, bm.m.ram[COUNTER]) == (INC, 1)


def test_advance_executes_exactly_n_instructions(bm):
    bm.advance_instructions(3)
    assert (bm.m.mpu.pc, bm.m.ram[COUNTER]) == (JMP, 2)
    with pytest.raises(NotImplementedError):
        bm.advance_instructions(1, step_over_subroutines=True)


def test_silent_checkpoint_counts_every_execution(bm):
    cp = bm.checkpoint_set(INC, stop_when_hit=False, silent=True).checknum
    for _ in range(5):
        bm.run_until_pc(JMP, timeout=0.01)
        bm.run_until_pc(INC, timeout=0.01)
    assert bm.checkpoint_get(cp).hit_count == 5 and bm.m.ram[COUNTER] == 5
    bm.checkpoint_toggle(cp, False)
    bm.run_until_pc(JMP, timeout=0.01)
    assert bm.checkpoint_get(cp).hit_count == 5


def test_a_step_owes_its_boundary_test_to_the_next_resume(bm):
    """VICE tests the step count before the checkpoints, so a step that ends on a
    checkpointed pc counts the hit only when the CPU resumes; a stop checkpoint there
    then stops at once, nothing executed."""
    count = bm.checkpoint_set(JMP, silent=True).checknum
    bm.advance_instructions(1)
    assert bm.m.mpu.pc == JMP and bm.checkpoint_get(count).hit_count == 0
    stop = bm.checkpoint_set(JMP, stop_when_hit=True).checknum
    cycle = bm.m.cycle
    bm.wait_for_checkpoint(stop, timeout=0.01)
    assert bm.m.cycle == cycle and bm.checkpoint_get(count).hit_count == 1
    bm.advance_instructions(1)
    bm.wait_for_checkpoint(stop, timeout=0.01)
    assert bm.checkpoint_get(count).hit_count == 2 and bm.m.ram[COUNTER] == 2


def test_a_wait_stopped_by_another_checkpoint_raises(bm):
    other = bm.checkpoint_set(JMP, stop_when_hit=True).checknum
    with pytest.raises(BinmonError):
        bm.run_until_pc(0x2000, timeout=0.01)
    assert bm.m.mpu.pc == JMP
    bm.checkpoint_toggle(other, False)
    assert bm.m.watch == frozenset()


def test_an_unreached_pc_spends_the_budget_and_raises(bm):
    cycle = bm.m.cycle
    with pytest.raises(BinmonError, match="timed out"):
        bm.run_until_pc(0x2000, timeout=0.001)
    assert bm.m.cycle - cycle == emu.cycles(0.001)


def test_a_jam_raises(bm):
    bm.m.ram[JMP] = 0x02
    with pytest.raises(BinmonError, match="JAM"):
        bm.run_until_pc(0x2000, timeout=0.01)


def test_refused_monitor_calls_raise_as_a_binmons(bm):
    for call in (
        lambda: bm.mem_get(1, 0),
        lambda: bm.mem_get(0, 1, bank="cart"),
        lambda: bm.checkpoint_get(99),
        lambda: bm.checkpoint_toggle(99, True),
        lambda: bm.checkpoint_delete(99),
        lambda: bm.checkpoint_set(LOOP, memspace=1),
        lambda: bm.checkpoint_set(JMP, LOOP),
        lambda: bm.stop_checkpoint(LOOP, condition="A =="),
        lambda: bm.registers_set({9: 0}),
        lambda: bm.registers_set({0: 0}, memspace=1),
    ):
        with pytest.raises(BinmonError):
            call()
    assert not bm.checkpoint_list() and not bm.m.breakpoints()
    with pytest.raises(ValueError):
        bm.wait_for_checkpoints(())


def test_an_emumon_is_a_monitor(bm):
    assert isinstance(bm, Monitor) and bm.auto_resume is False
    assert bm.clock.monotonic() == bm.m.cycle / emu.vmm.PAL.clock_hz


def test_a_stop_checkpoint_is_kept_disabled_and_armed_for_a_block(bm):
    cp = bm.stop_checkpoint(JMP)
    assert bm.stop_checkpoint(JMP) == cp and not bm.checkpoint_get(cp.checknum).enabled
    assert bm.stop_checkpoint(JMP, op=CHECK_STORE).checknum != cp.checknum
    assert not bm.m.breakpoints() and not bm.m.watchpoints()
    with bm.enabled(cp):
        assert bm.wait_for_checkpoints((cp.checknum,)) == {cp.checknum}
    assert bm.m.mpu.pc == JMP and not bm.m.breakpoints()
    assert [point.checknum for point in bm.checkpoint_list()] == [1, 2]
    bm.checkpoint_delete(cp.checknum)
    assert bm.stop_checkpoint(JMP).checknum == 3


def test_run_until_tells_whether_it_arrived(bm):
    assert bm.run_until(JMP, timeout=0.01) and bm.m.mpu.pc == JMP
    cycle = bm.m.cycle
    assert bm.run_until(JMP, timeout=0.01) and bm.m.cycle == cycle + 8
    assert not bm.run_until(0x2000, timeout=0.001)
    other = bm.checkpoint_set(INC, stop_when_hit=True).checknum
    assert not bm.run_until(JMP, timeout=0.01) and bm.m.mpu.pc == INC
    bm.checkpoint_delete(other)
    bm.m.ram[JMP] = 0x02
    assert not bm.run_until(0x2000, timeout=0.01)


@pytest.mark.parametrize("form", ["@cpu:(${:04x}) == $03", "@(${:04x}) == 3"])
def test_a_condition_holds_the_stop_until_it_is_true(bm, form):
    bm.run_until_pc(JMP, condition=form.format(COUNTER))
    assert (bm.m.mpu.pc, bm.m.ram[COUNTER]) == (JMP, 3)
    assert not bm.checkpoint_list()
    with pytest.raises(BinmonTimeout):
        bm.run_until_pc(JMP, 0.001, condition="A == $ff")
    assert not bm.checkpoint_list()


def test_a_temporary_checkpoint_hits_once(bm):
    once = bm.checkpoint_set(JMP, stop_when_hit=True, temporary=True)
    assert bm.wait_for_checkpoints((once.checknum,)) == {once.checknum}
    assert not bm.checkpoint_list() and not bm.m.breakpoints()


def test_waits_for_a_byte_stop_at_its_stores(bm):
    assert wait_for_store(bm, COUNTER, 0) == 0 and bm.m.mpu.pc == INC
    assert wait_for_store(bm, COUNTER, 3, timeout=0.01) == 3
    assert bm.m.mpu.pc == JMP and not bm.checkpoint_list()
    assert wait_for_byte_change(bm, COUNTER, 3, timeout=0.01) == 4
    assert wait_for_store(bm, COUNTER, lambda value: value & 8, timeout=0.01) == 8
    assert verify(bm, Expect(COUNTER, 9, timeout=0.01)) == (True, 9)
    with pytest.raises(StateTimeout) as info:
        wait_for_store(bm, COUNTER + 1, 1, timeout=0.001)
    assert info.value.last == 0 and bm.m.ram[COUNTER] > 9
    assert not any(point.enabled for point in bm.checkpoint_list())


def test_load_and_store_checkpoints_count_their_accesses(bm):
    load = bm.checkpoint_set(COUNTER, op=CHECK_LOAD).checknum
    store = bm.checkpoint_set(COUNTER, op=CHECK_STORE).checknum
    both = bm.checkpoint_set(COUNTER, op=CHECK_LOAD | CHECK_STORE).checknum
    bm.run_cycles(8 * 5)
    counts = [bm.checkpoint_get(n).hit_count for n in (load, store, both)]
    assert counts[0] == bm.m.ram[COUNTER] and counts[1] >= counts[0]
    assert counts[2] == counts[0] + counts[1]


def test_a_step_ended_by_a_stop_checkpoint_raises_and_is_dropped(bm):
    stop = bm.checkpoint_set(COUNTER, op=CHECK_STORE, stop_when_hit=True).checknum
    with pytest.raises(BinmonError, match=rf"stopped by checkpoints \[{stop}\]"):
        bm.advance_instructions(3)
    assert (bm.m.mpu.pc, bm.m.ram[COUNTER]) == (JMP, 1)
    bm.checkpoint_delete(stop)
    assert bm.m.watch == frozenset()
    bm.run_until_pc(INC, 0.01)
    assert bm.m.ram[COUNTER] == 1


def test_a_step_s_store_counts_at_once_and_its_boundary_once(bm):
    store = bm.checkpoint_set(COUNTER, op=CHECK_STORE).checknum
    arrive = bm.checkpoint_set(JMP).checknum
    bm.advance_instructions(1)
    assert bm.checkpoint_get(store).hit_count >= 1
    assert bm.checkpoint_get(arrive).hit_count == 0
    bm.run_until_pc(INC, 0.01)
    assert bm.checkpoint_get(arrive).hit_count == 1


def test_registers_are_set_by_id(bm):
    bm.registers_set({0: 0x155, 3: JMP})
    regs = bm.registers_get()
    assert (regs[0], regs[3], bm.m.mpu.pc) == (0x55, JMP, JMP)
    bm.advance_instructions(1)
    assert (bm.m.mpu.pc, bm.m.ram[COUNTER]) == (INC, 0)


def test_cycle_is_the_last_instruction_s_start(bm):
    bm.run_until_pc(JMP, 0.01)
    start = bm.cycle()
    assert start == bm.cpuhistory_get(1)[-1].cycle and 0 < bm.m.cycle - start < 8
    bm.advance_instructions(2)
    assert bm.cycle() == start + 8
    assert emu.EmuMon(Machine(), history=0).cycle() == 0


def test_banks_read_as_vices(bm):
    m = bm.m
    m.ram[0xE000] = 0x5A
    kernal = bm.mem_get(0xE000, 0xE000)[0]
    assert kernal != 0x5A and bm.mem_get(0xE000, 0xE000, bank="ram") == b"\x5a"
    bm.mem_set(0xD020, b"\x07")
    assert m.vic.regs[0x20] == 0x07 and bm.mem_get(0xD020, 0xD020)[0] & 0x0F == 7
    ctrl, line = bm.mem_get(0xD011, 0xD012, bank="io")
    assert ((ctrl & 0x80) << 1 | line) == m.vic.raster_y
    assert bm.mem_get(0xD011, 0xD012) == bytes((ctrl, line))
    image = bm.mem_get(0x0000, 0xFFFF)
    assert len(image) == 0x10000 and image[LOOP : LOOP + 2] == bytes((0xE6, COUNTER))
    bm.mem_set(0xE000, b"\x11")
    assert m.ram[0xE000] == 0x11  # a write under a ROM lands in RAM


def test_registers_report_the_stopped_instruction(bm):
    regs = bm.registers_get()
    assert regs[3] == INC and regs[53] == bm.m.vic.raster_y


def test_registers_are_read_and_set_by_name(bm):
    assert bm.register_names() == bm.registers_available()
    assert bm.registers_available()["CYC"] == 54
    bm.set_registers(a=0x12, pc=JMP)
    regs = bm.registers()
    assert (regs["A"], regs["PC"], bm.m.mpu.pc) == (0x12, JMP, JMP)
    assert regs.keys() == bm.registers_available().keys()
    with pytest.raises(BinmonError):
        bm.registers_available(memspace=1)


def test_the_mixin_s_methods_are_inherited_not_borrowed(bm):
    for name in (
        "stop_checkpoint",
        "enabled",
        "run_until_pc",
        "cpuhistory_get",
        "cycle",
    ):
        assert getattr(emu.EmuMon, name) is getattr(MonitorMixin, name)
    assert emu.EmuMon.held is MonitorMixin.pressed
    cycle = bm.m.cycle
    bm.wait_for_disk(8)
    assert bm.m.cycle == cycle


def test_a_tap_is_run_to_its_release_by_advance(bm):
    with pytest.raises(StateTimeout):
        bm.tap([(7, 4)], mode=TAP_MODE_FIXED, frames=1, timeout=1)
    assert bm.m.keymatrix == bytes(8)
    frame = lambda: bm.run_cycles(PAL_FRAME_CYCLES, timeout=1)
    result = bm.tap([(7, 4)], mode=TAP_MODE_FIXED, frames=1, advance=frame)
    assert result.release_reason == RELEASE_TIMEOUT and bm.m.keymatrix == bytes(8)
    bm.advance_instructions(1, timeout=0)
    assert bm.m.mpu.pc in (INC, JMP)


def test_keymatrix_set_and_release(bm):
    bm.keymatrix_set([(1, 2, 1), (7, 4, 1), (-3, 0, 1)])
    assert bm.m.keymatrix[1] == 0x04 and bm.m.keymatrix[7] == 0x10
    bm.keymatrix_set([(1, 2, 0)])
    assert bm.m.keymatrix[1] == 0
    bm.keymatrix_release_all()
    assert bm.m.keymatrix == bytes(8)


def test_a_fixed_tap_releases_after_its_frames(bm):
    bm.keymatrix_tap([(7, 4)], mode=TAP_MODE_FIXED, frames=2)
    release = bm._tap[0]
    assert release == bm.m.cycle - 1 + 2 * PAL_FRAME_CYCLES
    bm.keymatrix_tap([(1, 2)], mode=TAP_MODE_FIXED, frames=2)
    assert bm.m.keymatrix[7] == 0 and bm.m.keymatrix[1] == 0x04
    with pytest.raises(BinmonError):
        bm.run_until_pc(0x2000, timeout=release / 2 / emu.vmm.PAL.clock_hz)
    assert bm.m.keymatrix == bytes(8) and bm._tap is None


def test_lifecycle_calls_are_noops(bm):
    bm.connect()
    bm.exit()
    bm.close()
    bm.auto_resume = True
    with bm.halted():
        assert bm.auto_resume is False
    assert bm.auto_resume is True


def test_a_clone_runs_identically_and_independently(bm):
    """A clone carries the checkpoints and their counts, then diverges only by what
    is done to it: the original does not see the clone's run."""
    cp = bm.checkpoint_set(INC, silent=True).checknum
    bm.run_until_pc(JMP, timeout=0.01)
    twin = bm.clone()
    for mon in (bm, twin):
        for _ in range(3):
            mon.run_until_pc(INC, timeout=0.01)
            mon.run_until_pc(JMP, timeout=0.01)
    assert twin.m.cycle == bm.m.cycle and twin.m.ram[COUNTER] == bm.m.ram[COUNTER]
    assert twin.checkpoint_get(cp).hit_count == bm.checkpoint_get(cp).hit_count == 3
    twin.run_until_pc(INC, timeout=0.01)
    twin.checkpoint_toggle(cp, False)
    assert twin.m.cycle > bm.m.cycle and bm.checkpoint_get(cp).enabled
    assert bm.checkpoint_get(cp).hit_count == 3


def test_a_clone_and_an_adopted_machine_carry_every_kind_of_checkpoint(bm):
    store = bm.checkpoint_set(COUNTER, op=CHECK_STORE).checknum
    held = bm.stop_checkpoint(JMP, condition=f"@cpu:(${COUNTER:04x}) == $02")
    twin = bm.clone()
    for mon in (bm, twin):
        with mon.enabled(held):
            mon.wait_for_checkpoints((held.checknum,), 0.01)
        assert mon.checkpoint_get(store).hit_count >= 2 and mon.m.ram[COUNTER] == 2
    assert twin.m.cycle == bm.m.cycle
    left = bm.m
    assert left.watchpoints()
    bm.adopt(left.clone())
    assert not left.watchpoints() and len(bm.m.watchpoints()) == 1
    bm.run_cycles(8)
    assert bm.checkpoint_get(store).hit_count > twin.checkpoint_get(store).hit_count


RASTER_IRQ = bytes(  # $1200: raster IRQ on, CLI, spin; $1300: ack, RTI
    (0xA9, 0x01, 0x8D, 0x1A, 0xD0, 0x58, 0x4C, 0x06, 0x12)
)
ACK = bytes((0xA9, 0xFF, 0x8D, 0x19, 0xD0, 0x40))


def _irq_machine():
    m = Machine()
    m.ram[0x1200 : 0x1200 + len(RASTER_IRQ)] = RASTER_IRQ
    m.ram[0x1300 : 0x1300 + len(ACK)] = ACK
    m.ram[0xFFFE], m.ram[0xFFFF] = 0x00, 0x13
    m.reset(0x1200)
    m.run(m.cycle + 4 * PAL_FRAME_CYCLES)
    return m


def test_every_machine_taken_starts_with_an_empty_event_log():
    m = _irq_machine()
    logged = len(m.events)
    assert logged
    bm = emu.EmuMon(m.clone())
    assert not bm.m.events and len(m.events) == logged
    bm.m.run(bm.m.cycle + 4 * PAL_FRAME_CYCLES)
    assert bm.m.events
    twin = bm.clone()
    assert not twin.m.events and bm.m.events
    bm.adopt(m)
    assert not m.events
