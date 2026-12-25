import hashlib
import pytest
from vice_driver.binmon import BinmonError
from vagrant_moses import Machine, driver as prog
from vagrant_moses.monitor import EmuMon

clock = prog.FrameClock(0x9630)
runner = prog.Driver(clock)
R = prog.R
BUDGET = 100000
LOOP = bytes([0x78, 0xEE, 0x00, 0xC0, 0x4C, 0x30, 0x96])  # SEI; INC $C000; JMP $9630


def _toy(loop=LOOP):
    """A monitor on a bare machine running ``loop`` through the frame marker $9630."""
    m = Machine(backend="native")
    m.ram[clock.FRAME_PC - 1 : clock.FRAME_PC - 1 + len(loop)] = loop
    m.reset(clock.FRAME_PC - 1)
    bm = EmuMon(m, clock.FRAME_PC)
    clock.frames(bm)
    return bm


def _machine(bm):
    m = bm.m
    regs = (m.mpu.a, m.mpu.x, m.mpu.y, m.mpu.pc, m.mpu.sp, m.mpu.p)
    return hashlib.blake2b(bytes(m.ram)).digest(), m.cycle, regs, bytes(m.keymatrix)


def _state(bm):
    """Everything a later step depends on: machine, monitor and frame count."""
    return _machine(bm), bm._owed, bm._parked, clock.frames(bm)


def _both(bm, p):
    """``(native, interpreted)`` outcomes and end states of ``p`` from ``bm``."""
    a, b = bm.clone(), bm.clone()
    return (runner.execute(a, p), _state(a)), (runner.interpret(b, p), _state(b))


def test_ops_agree_between_native_and_interpreter():
    p = prog.Prog(BUDGET, clock.FRAME_PC)
    loop, hit, end = p.new(3)
    with p.regs(3) as (a, b, n):
        p.mov(a, 0xF0).add8(a, 0x20).sub(a, 1).shl(a, 4).shr(a, 2).or_(a, 0x100)
        p.xor(a, 3).and_(a, 0xFFF).out(a).mov(n, 5).label(loop).step().djnz(n, loop)
        p.run(0x9633, 1.0).ld(b, 0xC000).out(b).ldio(b, 0xD012).out(b)
        p.ld(b, 0xC000, a).out(b).frames(b).out(b)
        p.key(1, 2).key(1, 2, False).key(3, 4)
        p.mov(b, 0x81).bmi8(b, hit).halt(9).label(hit).bpl8(b, end).sub8(b, 0x82)
        p.blt(b, 1, end).bge(b, 0x100, end).bne(b, 0xFF, end).beq(b, 0xFF, end)
        p.label(end).rec(7, b).clear()
    (no, ns), (io, is_) = _both(_toy(), p)
    assert no == io and ns == is_
    assert no.code == prog.HALT_OK and no.outputs[0] == ((0xF0 >> 2) | 0x100) ^ 3
    assert no.outputs[-2:] == (7, 0xFF)


def test_a_wait_past_its_timeout_replays_on_the_monitor():
    """The native run overshoots the timeout; the replay times out where the monitor
    does, clears the keys and halts with ``HALT_RAISE``."""
    p = prog.Prog(BUDGET, clock.FRAME_PC)
    p.key(0, 1).run(0x1234, 0.001).halt(5)
    before = dict(runner.stats)
    (no, ns), (io, is_) = _both(_toy(), p)
    assert runner.stats["fallback"] == before["fallback"] + 1
    assert no == io and ns == is_ and no.code == prog.HALT_RAISE and no.frames > 0


def test_a_wait_already_at_its_pc_is_skipped_until_the_machine_runs():
    bm = _toy()
    bm.advance_instructions(1)
    assert bm.m.mpu.pc == clock.FRAME_PC
    p = (
        prog.Prog(BUDGET, clock.FRAME_PC)
        .run(clock.FRAME_PC, 1.0)
        .run(clock.FRAME_PC, 1.0)
    )
    (no, ns), (io, is_) = _both(bm, p)
    assert no == io and ns == is_ and no.frames == 0
    p = (
        prog.Prog(BUDGET, clock.FRAME_PC)
        .step()
        .run(clock.FRAME_PC, 1.0)
        .step()
        .run(clock.FRAME_PC, 1.0)
    )
    (no, ns), (io, is_) = _both(bm, p)
    assert no == io and ns == is_ and no.frames == 3  # the owed test, then two frames


def test_rec_refuses_its_own_staging_register():
    with pytest.raises(ValueError):
        prog.Prog(BUDGET, clock.FRAME_PC).rec(1, prog.SCRATCH)
    with pytest.raises(AttributeError):
        prog.Prog(BUDGET, clock.FRAME_PC).nope()


def test_forks_equal_sequential_runs():
    bm = _toy()
    progs = [prog.Prog(BUDGET, clock.FRAME_PC).step().run(clock.FRAME_PC, 1.0)] * 3 + [
        prog.Prog(BUDGET, clock.FRAME_PC).run(0x1234, 0.001)
    ]
    outs, twins = runner.forks(bm, progs)
    for p, o, twin in zip(progs, outs, twins):
        solo = bm.clone()
        assert runner.execute(solo, p) == o and _state(solo) == _state(twin)
    assert _machine(bm) == _machine(_toy())


def test_a_guarded_wait_stops_before_a_guard_pc_on_both_backends():
    """A wait for a pc that never comes ends at the guard pc instead of timing out."""
    p = prog.Prog(BUDGET, clock.FRAME_PC)
    hit = p.new()

    def check(q):
        q.ld(prog.GUARD, 0xC000).out(prog.GUARD).jmp(hit)

    with p.guard((0x9633,), check):
        p.run(0x1234, 1.0)
    p.halt(5).label(hit).halt(6)
    before = dict(runner.stats)
    (no, ns), (io, is_) = _both(_toy(), p)
    assert no == io and ns == is_ and no.code == 6
    assert runner.stats["fallback"] == before["fallback"]
    stopped = _toy()
    before = stopped.m.ram[0xC000]
    assert runner.execute(stopped, p).outputs == ((before + 1) & 0xFF,)
    assert stopped.m.mpu.pc == 0x9633


def test_an_emumon_wait_on_checkpoints_that_never_hit_raises():
    bm = _toy()
    here = bm.checkpoint_set(clock.FRAME_PC, stop_when_hit=True).checknum
    there = bm.checkpoint_set(0x1234, stop_when_hit=True).checknum
    assert bm.wait_for_checkpoints((there, here), 1.0) == {here}
    bm.advance_instructions(1)
    with pytest.raises(BinmonError, match="stopped elsewhere"):
        bm.wait_for_checkpoints((there,), 1.0)


def test_a_clones_stop_checkpoints_are_its_own():
    bm = _toy()
    shared = bm.stop_checkpoint(0x9633)
    twin = bm.clone()
    assert twin.stop_checkpoint(0x9633) == shared
    mine = twin.stop_checkpoint(0x1234).checknum
    assert bm.stop_checkpoint(0x1234).checknum == mine
    assert bm.checkpoint_get(mine).start == twin.checkpoint_get(mine).start == 0x1234
    twin.checkpoint_toggle(mine, True)
    assert len(twin.m.breakpoints()) == len(bm.m.breakpoints()) + 1


def test_a_frame_counted_wait_ends_at_its_pc_or_a_stop_else_raises_after_its_frames():
    bm = _toy()
    f0 = clock.frames(bm)
    runner.wait_frames(bm, 0x9633, 4)
    assert bm.m.mpu.pc == 0x9633 and clock.frames(bm) - f0 <= 1
    runner.wait_frames(bm, 0x1234, 4, stops=(0x9633,))
    assert bm.m.mpu.pc == 0x9633
    f0 = clock.frames(bm)
    with pytest.raises(BinmonError, match="not reached in 4 frames"):
        runner.wait_frames(bm, 0x1234, 4)
    assert clock.frames(bm) - f0 == 4
    runner.wait_frames(bm, clock.FRAME_PC, 4)
    assert bm.m.mpu.pc == clock.FRAME_PC


def test_every_wait_in_a_guard_keeps_its_guard_pcs_beside_its_own_stops():
    """A guard check after the first wait must not drop the guard from later ones."""
    p = prog.Prog(BUDGET, clock.FRAME_PC)
    hit, done = p.new(2)

    def check(q):
        q.ld(prog.GUARD, 0xC000).bne(prog.GUARD, 0, hit)

    with p.guard((0x9633,), check):
        p.run(0x9630, 1.0, stops=(0x4321,))
        p.mov(R[0], 1).run(0x1234, 1.0, stops=(0x4321,))
    p.jmp(done).label(hit).halt(6).label(done).halt(5)
    assert all(op[3] == (0x4321, 0x9633) for op in p.code if op[0] == "run")
    (no, ns), (io, is_) = _both(_toy(), p)
    assert no == io and ns == is_ and no.code == 6


WATCH_LOOP = bytes.fromhex(
    "78ee00c0ee01c04c3096"
)  # SEI; INC $C000; INC $C001; JMP $9630


def test_a_frame_wait_calls_each_watched_pc_without_counting_it_a_frame(monkeypatch):
    bm = _toy(WATCH_LOOP)
    seen = []
    watch = {(prog.CHECK_EXEC, 0x9633): lambda b: seen.append(b.m.mpu.pc)}
    monkeypatch.setattr(runner, "watch", watch)
    f0 = clock.frames(bm)
    with pytest.raises(BinmonError, match="not reached in 3 frames"):
        runner.wait_frames(bm, 0x1234, 3)
    assert clock.frames(bm) - f0 == 3 and set(seen) == {0x9633} and len(seen) in (2, 3)


def test_frame_wait_restores_marker_and_tracks_tap_on_clones():
    bm = _toy()
    bm.run_until_pc(clock.FRAME_PC, 1)
    assert clock.run_frames(bm, 0) == 0
    assert clock.run_frames(bm, 3) == 3
    assert not bm.checkpoint_get(bm.stop_checkpoint(clock.FRAME_PC).checknum).enabled
    bm.keymatrix_tap([(1, 2)], frames=1)
    assert bm.clone().execution_state() in {bm.execution_state()}
