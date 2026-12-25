"""An EmuMon's clock runs its machine, and every run it makes can be drained without loss."""

import numpy as np
import pytest
from vice_driver.binmon import TAP_MODE_FIXED, BinmonError
from vice_driver.clock import clock_of

from vagrant_moses import machine, memmap, monitor
from vagrant_moses.driver import Driver, FrameClock, Prog

native = pytest.mark.skipif(not machine.NATIVE, reason="needs the native core")

ORG, COUNTER = 0x1000, 0x20
# Instructions of the most accesses per cycle, then the shortest.
CODE = bytes.fromhex("e620 f330 9140 48 68 ea ea 4c0010")
JMP = ORG + len(CODE) - 3


def _monitor(ntsc=False, code=CODE):
    m = machine.Machine(ntsc=ntsc)
    m.ram[0x30:0x32] = m.ram[0x40:0x42] = b"\x00\x20"
    m.ram[ORG : ORG + len(code)] = code
    m.reset(ORG)
    return monitor.EmuMon(m)


@pytest.mark.parametrize("ntsc,video", [(False, memmap.PAL), (True, memmap.NTSC)])
@pytest.mark.parametrize("rate", [1, 5])
def test_time_is_the_machine_s(ntsc, video, rate):
    bm = _monitor(ntsc)
    bm.clock = monitor.MachineClock(bm, rate)
    clock = clock_of(bm)
    assert clock.monotonic() == bm.m.cycle / video.clock_hz / rate
    for seconds in (0.02, 0.0013, 0):
        cycle, now = bm.m.cycle, clock.monotonic()
        clock.sleep(seconds)
        assert clock.monotonic() >= now + seconds
        assert 0 < bm.m.cycle - cycle - seconds * rate * video.clock_hz < 10
        assert bm.m.mpu.pc in range(ORG, ORG + len(CODE))
        pc = bm.registers_get()[3]
        bm.advance_instructions(1)
        assert bm.registers_get()[3] != pc


def test_a_sleep_does_the_test_a_step_owes_and_its_last_boundary_s():
    bm = _monitor()
    count = bm.checkpoint_set(ORG, stop_when_hit=False).checknum
    bm.run_until_pc(JMP, 0.01)
    bm.advance_instructions(1)
    hits, before = bm.checkpoint_get(count).hit_count, bm.m.ram[COUNTER]
    while bm.m.mpu.pc != ORG or bm.m.ram[COUNTER] == before:
        bm.clock.sleep(0)
    assert bm.checkpoint_get(count).hit_count == hits + 2
    bm.advance_instructions(1)
    assert bm.checkpoint_get(count).hit_count == hits + 2


def test_a_stop_checkpoint_ends_a_sleep_and_the_next_goes_on():
    bm = _monitor()
    stop = bm.checkpoint_set(JMP, stop_when_hit=True).checknum
    drained = []
    bm.on_run = lambda m: drained.append(m.cycle)
    for _ in range(2):
        with pytest.raises(
            BinmonError, match=rf"\${JMP:04X} by checkpoints \[{stop}\]"
        ):
            bm.clock.sleep(1)
        assert bm.m.mpu.pc == JMP and drained[-1] == bm.m.cycle
    assert bm.m.ram[COUNTER] == 2 and bm.checkpoint_get(stop).hit_count == 2
    bm.run_until_pc(JMP - 1, 0.01)
    bm.advance_instructions(1)
    cycle = bm.m.cycle
    with pytest.raises(BinmonError, match="stopped"):
        bm.clock.sleep(1)
    assert bm.m.cycle == cycle  # the owed test hits before anything runs
    bm.checkpoint_toggle(stop, False)
    bm.clock.sleep(0.01)


def test_a_jam_raises_after_the_last_run_is_drained():
    bm = _monitor(code=b"\xea\x02")
    drained = []
    bm.on_run = lambda m: drained.append(m.jammed)
    for _ in range(2):
        with pytest.raises(BinmonError, match="JAM"):
            bm.clock.sleep(1)
    assert drained == [True, True]


@native
@pytest.mark.parametrize("after", [-1, 0, 1, 40_000])
def test_a_tap_is_released_on_the_cycle_a_wait_would(after):
    def release(run):
        """The cycle ``$DC01`` first reads all keys up."""
        bm = _monitor(code=bytes.fromhex("ad01dc4c0010"))
        bm.mem_set(0xDC02, b"\xff\x00")
        bm.mem_set(0xDC00, b"\x00")
        bm.m.access_arm(limit=100_000)
        bm.keymatrix_tap([(1, 2)], mode=TAP_MODE_FIXED, frames=1)
        assert bm.m.keymatrix[1] == 4
        run(bm, bm._tap[0] - bm.m.cycle + after)
        if after >= 0:
            assert bm.keymatrix_get().release_reason and not any(bm.m.keymatrix)
        bm.clock.sleep(0.01)
        rows, dropped = bm.m.access_array()
        assert not dropped
        return rows["cycle"][rows["value"] == 0xFF][0]

    def wait(bm, cycles):
        with pytest.raises(BinmonError, match="timed out"):
            bm._resume(cycles)

    assert release(lambda bm, n: bm.run_cycles(n)) == release(wait)


def _record(bm):
    rows, lost = {"history": [], "access": []}, []

    def drain(m):
        rows["history"].append(m.history_array())
        access, dropped = m.access_array()
        rows["access"].append(access)
        lost.append(dropped)

    bm.on_run = drain
    return rows, lost


@native
@pytest.mark.parametrize("history,access", [(3, 0), (0, 17), (64, 4096), (4096, 64)])
def test_no_ring_overflows(history, access):
    """Small rings drained run by run hold what rings larger than the whole run do. A
    wait's runs end mid-instruction, which can log its accesses out of cycle order."""
    ends, logs = set(), {}
    for depth, limit in ((0xFFFF, 1_000_000), (history, access)):
        bm = _monitor()
        bm._history = depth
        bm._record()
        if limit:
            bm.m.access_arm(limit=limit)
        rows, lost = _record(bm)
        bm.clock.sleep(0.004)
        with pytest.raises(BinmonError, match="timed out"):
            bm.run_until_pc(0x3000, 0.003)
        bm.clock.sleep(0.004)
        assert not any(lost)
        ends.add((bm.m.cycle, bm.m.digest()))
        for name, parts in rows.items():
            log = np.sort(np.concatenate(parts), order="cycle")
            logs.setdefault(name, []).append(log)
    assert len(ends) == 1
    assert all(len(whole) > 2000 for whole, _ in logs.values())
    for name, armed in (("history", history), ("access", access)):
        assert not armed or np.array_equal(*logs[name])


def test_a_clone_s_clock_runs_the_clone():
    bm = _monitor()
    bm.clock = monitor.MachineClock(bm, 5)
    seen = []
    bm.on_run = seen.append
    twin = bm.clone()
    assert twin.clock == monitor.MachineClock(twin, 5)
    cycle = bm.m.cycle
    twin.clock.sleep(0.001)
    assert bm.m.cycle == cycle and seen == [twin.m]
    bm.clock.sleep(0.001)
    assert bm.m.cycle == twin.m.cycle and seen == [twin.m, bm.m]
    bm.adopt(twin.m.clone())
    bm.clock.sleep(0.001)
    assert bm.m.cycle > twin.m.cycle


def test_an_assigned_clock_is_kept():
    bm = _monitor()
    bm.clock = clock = object()
    assert clock_of(bm) is clock and clock_of(bm.clone()) is clock


@native
def test_driver_programs_are_drained_too():
    """A native run would pass the callback by."""
    bm, driver = _monitor(), Driver(FrameClock(ORG))
    bm.marker = ORG
    prog = Prog(100_000, ORG).run(JMP, 0.01).step()
    driver.execute(bm, prog)
    rows, _ = _record(bm)
    driver.execute(bm, prog)
    assert driver.stats == {"native": 1, "fallback": 0, "interpreted": 1}
    assert sum(map(len, rows["history"])) > 4


@pytest.mark.parametrize("rate", [1, 5])
def test_a_wait_s_timeout_is_in_the_clock_s_seconds(rate):
    bm = _monitor()
    bm.clock = monitor.MachineClock(bm, rate)
    start = bm.m.cycle
    with pytest.raises(BinmonError, match="timed out"):
        bm.run_until_pc(0xC000, 0.01)
    assert 0 <= bm.m.cycle - start - monitor.cycles(0.01 * rate) < 10
