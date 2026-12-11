"""The C64 I/O device (jennings.device.v1) against the cycle-exact machine, access for access."""

from __future__ import annotations

import pytest

from vagrant_moses import machine as vm
from vagrant_moses import memmap as mm
from vagrant_moses.devices import Device
from vagrant_moses.machine import Machine
from vagrant_moses.sid import PyNativeSid

from asm import assemble, place

pytest.importorskip("jennings")
pytest.importorskip("pylibresidfp")
pytestmark = pytest.mark.skipif(not vm.NATIVE, reason="needs the native core")

ORG = 0x1000
FRAME = mm.PAL.cycles_per_frame

PROGRAM = """
  SEI
  LDA #$1B
  STA $D011
  LDA #$30
  STA $D012
  LDA #$01
  STA $D01A
  LDA #$81
  STA $DC0D
  LDA #$37
  STA $DC04
  LDA #$01
  STA $DC05
  LDA #$11
  STA $DC0E
  LDA #$FF
  STA $DD04
  STA $DD05
  LDA #$19
  STA $DD0E
  LDA #$20
  STA $D40F
  LDA #$21
  STA $D412
  LDA #$03
  STA $D43F
  LDA #$81
  STA $D432
  LDA #$05
  STA $D820
  STA $DE40
  LDX #$00
loop: LDA $D012
  STA $2000,X
  LDA $D011
  STA $2100,X
  LDA $DC04
  STA $2200,X
  LDA $DC0D
  STA $2300,X
  LDA $DD05
  STA $2400,X
  LDA $D41B
  STA $2500,X
  LDA $D43B
  STA $2600,X
  LDA $D019
  STA $D019
  LDA $D820
  STA $2700,X
  INC $D020
  LDA $D403
  STA $2800,X
  INX
  BNE loop
  LDA #$0B
  STA $D011
  LDA #$00
  STA $DC0E
  STA $DD0E
spin: JMP spin
"""


def _sids(cls):
    return {0xD400: cls("6581"), 0xD420: cls("8580")}


def _machine(backend, cls, on_io=None):
    m = Machine(sids=_sids(cls), backend=backend, on_io=on_io)
    place(m.ram, PROGRAM, ORG)
    start = m.reset(ORG)
    return m, start


def _trace(cycles):
    """The Python machine's I/O accesses as ``(cycle, addr, value, write)``."""
    log = []
    box = {}

    def on_io(addr, value, write):
        log.append((box["m"].sched.now >> 1, addr, value, write))

    m, start = _machine("python", PyNativeSid, on_io)
    box["m"] = m
    m.run(start + cycles)
    return log, start


@pytest.fixture(scope="module")
def trace():
    return _trace(3 * FRAME)


@pytest.fixture(scope="module")
def device():
    m, _ = _machine("native", vm.NativeSid)
    return Device(m.device())


def _replay(inst, log, canon_every=None):
    reads = []
    for k, (cycle, addr, value, write) in enumerate(log):
        if canon_every and k % canon_every == 0:
            for part in range(len(inst.device.parts)):
                inst.canon(part, cycle)
        if write:
            inst.write(addr, value, cycle)
        else:
            reads.append(inst.read(addr, cycle))
    return reads


def test_reads_equal_the_machine(trace, device):
    log, _ = trace
    want = [v for _, _, v, w in log if not w]
    assert len(want) > 2000
    assert _replay(device.instance(), log) == want
    raster = {v for _, a, v, w in log if a == 0xD012 and not w}
    assert len(raster) > 100


def test_canon_is_transparent(trace, device):
    log, _ = trace
    want = [v for _, _, v, w in log if not w]
    assert _replay(device.instance(), log, canon_every=7) == want


def test_reads_happen_when_rdy_is_high(trace, device):
    log, _ = trace
    inst = device.instance()
    stalls = 0
    for cycle, addr, value, write in log:
        if write:
            inst.write(addr, value, cycle)
            continue
        assert inst.ready(cycle) == cycle
        assert inst.read(addr, cycle) == value
    probe = device.instance()
    for cycle, addr, value, write in log[: len(log) // 3]:
        (probe.write(addr, value, cycle) if write else probe.read(addr, cycle))
    t0 = log[len(log) // 3][0]
    first = probe.clone().busy(t0)
    assert first != 2**64 - 1
    for t in range(t0, first + 1):
        stalls += probe.ready(t) > t
        if probe.ready(t) > t:
            assert t == first
            break
    assert stalls == 1


def test_busy_is_never_late():
    m, start = _machine("native", vm.NativeSid)
    inst = Device(m.device()).instance()
    inst.write(0xD011, 0x1B, start + 100)
    for t in range(start + 200, start + 200 + 3 * FRAME, 997):
        busy = inst.clone().busy(t)
        walker = inst.clone()
        low = next(c for c in range(t, t + 2 * FRAME) if walker.ready(c) > c)
        assert busy == low


def test_parts_layout(device):
    kinds = device.parts
    vic, cia1, cia2, colour, opn, sid0, sid1 = kinds
    assert vic.steals and not cia1.steals
    assert vic.ranges == [(0xD000, 0xD400)] and (0xD013, 0xD015) in vic.inputs
    assert (0xD011, 0xD012) in vic.controls and (0xD3D1, 0xD3D2) in vic.controls
    assert (0xDC00, 0xDC02) in cia1.inputs and (0xDC08, 0xDC0C) in cia1.inputs
    assert (0xDD08, 0xDD0C) in cia2.inputs and (0xDD00, 0xDD02) not in cia2.inputs
    assert colour.ranges == [(0xD800, 0xDC00)] and colour.canon_len == 0x200
    assert opn.ranges == opn.inputs == [(0xDE00, 0xE000)] and opn.canon_len == 0
    assert sid0.ranges == [(0xD400, 0xD420), (0xD440, 0xD800)]
    assert sid1.ranges == [(0xD420, 0xD440)] and sid1.inputs == [(0xD439, 0xD43B)]
    assert all(p.banks == 0xE0 and p.deps == 0 for p in kinds)
    assert device.part_at(0xD41B) == 5 and device.part_at(0x1000) == -1
    assert all(p.canon_len > 0 for p in (vic, cia1, cia2, sid0, sid1))


def test_jennings_parts_declare_what_the_capsule_does(device):
    got = device.jennings_parts()
    assert len(got) == len(device.parts) == 7
    for jp, p in zip(got, device.parts):
        assert (jp.ranges, jp.inputs, jp.controls) == (p.ranges, p.inputs, p.controls)
        assert (jp.canon_len, jp.deps, jp.steals) == (p.canon_len, p.deps, p.steals)
        assert (jp.banks, jp.schedules) == (p.banks, p.schedules)
    assert got[0].steals and got[0].banks == 0xE0


def test_steal_bound_from_the_state():
    m, _ = _machine("native", vm.NativeSid)
    quiet = Device(m.device())
    assert quiet.steal_bound(10**6) == 0
    assert quiet.instance().busy(10**6) == 2**64 - 1
    m2, start = _machine("native", vm.NativeSid)
    m2.run(start + 400)
    busy = Device(m2.device())
    bound = busy.steal_bound(1000)
    assert 40 * 1000 <= bound <= 62 * 1000
    entry = Device(m2.device(entry=[(0, 0xD011, 0x1B)]))
    assert entry.steal_bound(10) == 620


def test_save_and_load(trace, device):
    log, _ = trace
    half = len(log) // 2
    a = device.instance()
    _replay(a, log[:half])
    state = a.save()
    assert len(state) == device.save_len
    rest = [v for _, _, v, w in log[half:] if not w]
    b = device.instance()
    b.load(state)
    assert _replay(b, log[half:]) == rest
    assert _replay(a, log[half:]) == rest


def test_canon_repeats_a_frame_later():
    m, start = _machine("native", vm.NativeSid)
    inst = Device(m.device()).instance()
    inst.write(0xD011, 0x1B, start + 100)
    inst.write(0xDC04, (FRAME - 1) & 0xFF, start + 101)
    inst.write(0xDC05, (FRAME - 1) >> 8, start + 102)
    inst.write(0xDC0E, 0x11, start + 103)
    inst.read(0xDC04, start + 104)
    t = start + 10 * FRAME
    for part in (0, 1, 2, 3):
        assert inst.clone().canon(part, t) == inst.clone().canon(part, t + FRAME)
    assert inst.clone().canon(1, t) != inst.clone().canon(1, t + 1)
    assert inst.clone().canon(0, t) != inst.clone().canon(0, t + 1)


def test_entry_ops_run_at_entry():
    m, start = _machine("native", vm.NativeSid)
    m.run(start + 400)
    dev = Device(m.device(entry=[(0, 0xDC0D, None), (2, 0xD019, 0xFF)]))
    a, b = dev.instance(), dev.instance()
    t = start + 30000
    a.read(0xDC0D, t - 100)
    b.read(0xDC0D, t - 100)
    a.enter(t)
    b.read(0xDC0D, t)
    b.write(0xD019, 0xFF, t + 2)
    assert a.canon(1, t + 5) == b.canon(1, t + 5)
    assert a.canon(0, t + 5) == b.canon(0, t + 5)


def test_python_machine_has_no_device():
    m, _ = _machine("python", PyNativeSid)
    with pytest.raises(NotImplementedError):
        m.device()


def test_host_sids_are_refused():
    m = Machine(sids={0xD400: vm.NativeSid("6581", print)})
    with pytest.raises(ValueError):
        m.device()


def _walk(inst, kinds, ops, t):
    """The host code after a return, walked cycle by cycle in Python."""
    fns = {"dec": lambda v: v - 1, "inc": lambda v: v + 1, "asl": lambda v: v << 1}
    fns["lsr"] = lambda v: v >> 1
    at, writes, log = t, [], []
    for i, kind in enumerate(kinds):
        if kind == "R":
            at = inst.ready(at)
        op = next((o for o in ops if o[0] == i), None)
        if op:
            v = inst.read(op[1], at)
            log.append(at)
            writes = [(op[1], fns[op[2]](v) & 0xFF), (op[1], v)]
        elif kind == "W" and writes:
            inst.write(*writes.pop(), at)
        at += 1
    return log


@pytest.mark.parametrize("delay", [0, 1, 7, 13, 40])
def test_leave_code_waits_for_rdy(delay):
    m, start = _machine("native", vm.NativeSid)
    m.run(start + 400)
    ops = [
        (1, 0xD019, "dec"),
        (4, 0xD020, "inc"),
        (8, 0xD021, "asl"),
        (11, 0xD022, "lsr"),
    ]
    kinds = "R" + "RWW" + "RWW" + "R" + "RWW" + "RWW" + "RR"
    dev = Device(m.device(leave=(kinds, ops)))
    a, b = dev.instance(), dev.instance()
    probe = dev.instance()
    t = start + 30000
    low = probe.busy(t) - delay
    a.read(0xD019, low - 20)
    b.read(0xD019, low - 20)
    a.write(0xD021, 0x03, low - 10)
    b.write(0xD021, 0x03, low - 10)
    a.leave(low, bytearray(0x10000))
    log = _walk(b, kinds, ops, low)
    assert a.canon(0, low + 200) == b.canon(0, low + 200)
    assert a.read(0xD021, low + 200) == 0xF6 and a.read(0xD022, low + 200) == 0xF8
    assert (log[-1] > low + 11) == (delay <= 7)


def test_leave_code_is_checked():
    m, _ = _machine("native", vm.NativeSid)
    with pytest.raises(ValueError):
        m.device(leave=("RX", []))
    with pytest.raises(ValueError):
        m.device(leave=("RR", [(2, 0xD019, None)]))
    with pytest.raises(ValueError):
        m.device(entry=[(0, 0xD019, "rol")])


DRIVER = """
  SEI
  LDA #$35
  STA $01
  LDA #<irq
  STA $FFFE
  LDA #>irq
  STA $FFFF
  LDA #$1B
  STA $D011
  LDA #$7F
  STA $DC0D
  LDA #$81
  STA $DC0D
  LDA #$D7
  STA $DC04
  LDA #$11
  STA $DC05
  LDA #$11
  STA $DC0E
  LDA $DC0D
  CLI
idle: INC $FB
  JMP idle
irq2: NOP
  NOP
irq: PHA
  TXA
  PHA
  TYA
  PHA
  LDY $DC0D
  TSX
  LDA $0104,X
  JSR play
ret: PLA
  TAY
  PLA
  TAX
  PLA
  RTI
play: LDX $FC
wait: DEX
  BNE wait
  LDA $FC
  CLC
  ADC #$0B
  AND #$3F
  ORA #$01
  STA $FC
  STA $D020
  RTS
"""


def _driven(calls, source=DRIVER):
    """The native machine running ``source``: play's entries and returns, its I/O log and
    the machine at its first entry."""
    code, labels = assemble(source, ORG)
    m = Machine(sids=_sids(vm.NativeSid), backend="native")
    m.ram[ORG : ORG + len(code)] = code
    m.ram[0xFC] = 1
    start = m.reset(ORG)
    play, ret = labels["play"], labels["ret"]
    run = {"entries": [], "returns": [], "regs": []}

    def trap(machine):
        mpu = machine.mpu
        run["entries" if mpu.pc == play else "returns"].append(machine.t)
        if mpu.pc == play:
            run["regs"].append((mpu.a, mpu.x, mpu.y, mpu.p))
        machine.stop = len(run["returns"]) >= calls
        return False

    m.set_trap(trap, {play, ret})
    while len(run["returns"]) < calls:
        m.run(m.t + FRAME)
    first = Machine(sids=_sids(vm.NativeSid), backend="native")
    first.ram[ORG : ORG + len(code)] = code
    first.ram[0xFC] = 1
    first.reset(ORG)
    first.run(run["entries"][0])
    regs = (first.mpu.a, first.mpu.x, first.mpu.y, first.mpu.sp, first.mpu.p)
    return run, first, (ret, play, regs), start


def test_driven_device_schedules_every_call_as_the_machine():
    run, first, driver, _ = _driven(40)
    entries, returns = run["entries"], run["returns"]
    assert len(set(b - a for a, b in zip(entries, entries[1:]))) > 1
    assert len(set(run["regs"])) > 1
    dev = Device(first.device(driver=driver))
    assert dev.schedules and dev.writes_memory
    assert [p.schedules for p in dev.parts][:3] == [True, True, True]
    inst, mem = dev.instance(), bytearray(first.ram)
    for k in range(len(returns) - 1):
        inst.enter(entries[k])
        assert inst.entry_regs(entries[k]) == run["regs"][k]
        inst.write(0xD020, 0, entries[k] + 20)
        twin, twin_mem = inst.clone(), bytearray(mem)
        inst.leave(returns[k], mem)
        assert inst.next_entry(returns[k]) == entries[k + 1]
        twin.leave(returns[k], twin_mem)
        assert twin.next_entry(returns[k]) == entries[k + 1]
        assert twin.canon(1, entries[k + 1]) == inst.canon(1, entries[k + 1])
        assert twin_mem == mem


def test_driven_device_runs_on_the_proofs_memory():
    run, first, driver, _ = _driven(4)
    entries, returns = run["entries"], run["returns"]
    _, labels = assemble(DRIVER, ORG)
    dev = Device(first.device(driver=driver))
    plain, slow = dev.instance(), dev.instance()
    mem = bytearray(first.ram)
    sp = driver[2][3]
    mem[0x100 + sp + 1 : 0x100 + sp + 3] = b"\0\0"
    slow_mem = bytearray(mem)
    slow_mem[0xFFFE], slow_mem[0xFFFF] = labels["irq2"] & 0xFF, labels["irq2"] >> 8
    for inst, m in ((plain, mem), (slow, slow_mem)):
        inst.enter(entries[0])
        inst.leave(returns[0], m)
    assert plain.next_entry(returns[0]) == entries[1]
    assert slow.next_entry(returns[0]) == entries[1] + 4
    assert mem[0x100 + sp + 1 : 0x100 + sp + 3] == bytes(
        [(labels["ret"] - 1) & 0xFF, (labels["ret"] - 1) >> 8]
    )


def test_driven_device_refuses_host_accesses_and_gives_up():
    run, first, (ret, play, regs), _ = _driven(2)
    with pytest.raises(ValueError):
        first.device(entry=[(0, 0xD019, None)], driver=(ret, play, regs))
    dev = Device(first.device(driver=(ret, 0x0002, regs)))
    assert dev.instance().next_entry(run["returns"][0]) == 2**64 - 1
    plain = Device(first.device())
    assert not plain.schedules and not plain.writes_memory


def _seen(inst, t):
    """The device's timing flags (the VIC part's first bytes): timed, CIAs seen, CIAs armed,
    SID chips seen, SID buses seen, steady control registers."""
    return list(inst.canon(0, t)[:8])


LIMIT = 2_000_000


def test_untimed_canon_leaves_out_the_beam_and_timers():
    m, start = _machine("native", vm.NativeSid)
    m.run(start + 400)
    inst = Device(m.device(max_cycles=LIMIT)).instance()
    t = start + 10 * FRAME
    assert _seen(inst, t) == [0, 0, 0, 1, 0, 0, 0, 0x0B]
    for part in (0, 1, 2, 5):
        assert inst.clone().canon(part, t) == inst.clone().canon(part, t + 1)
    assert inst.read(0xD020, t) >= 0xF0
    inst.read(0xDC04, t + 1, 1)
    inst.read(0xDC0E, t + 3)
    inst.read(0xDD01, t + 3)
    assert _seen(inst, t + 4) == [0, 0, 0, 1, 0, 0, 0, 0x0B]
    inst.read(0xDC04, t + 5)
    assert _seen(inst, t + 6) == [1, 1, 0, 1, 0, 0, 0, 0x0B]
    assert inst.clone().canon(0, t + 10) != inst.clone().canon(0, t + 11)
    assert inst.clone().canon(1, t + 10) != inst.clone().canon(1, t + 11)
    inst.write(0xDD0E, 0x11, t + 7)
    assert _seen(inst, t + 8)[7] == 0x0B
    inst.write(0xDD0E, 0x11, t + 8)
    assert _seen(inst, t + 9)[7] == 0x0F
    inst.read(0xDD0E, t + 9)
    assert _seen(inst, t + 10)[1:3] == [1, 0]
    assert inst.clone().canon(2, t + 10) == inst.clone().canon(2, t + 11)
    assert inst.clone().canon(5, t + 10) == inst.clone().canon(5, t + 900)
    inst.write(0xDD0D, 0x81, t + 12)
    assert inst.clone().canon(2, t + 20) != inst.clone().canon(2, t + 21)
    inst.write(0xDD0E, 0x13, t + 13)
    inst.read(0xDD01, t + 14)
    assert _seen(inst, t + 15)[:5] == [1, 1, 1, 1, 1]
    inst.write(0xD404, 0x41, t + 21)
    inst.read(0xD404, t + 22)
    assert _seen(inst, t + 23) == [1, 1, 1, 1, 1, 0, 1, 0x0F]
    assert inst.clone().canon(5, t + 30) != inst.clone().canon(5, t + 900)
    assert inst.clone().canon(5, 10**7) == inst.clone().canon(5, 10**7 + 1)
    inst.read(0xD41B, t + 24)
    assert _seen(inst, t + 25) == [1, 1, 1, 1, 1, 1, 1, 0x0F]
    assert inst.clone().canon(5, 10**7) != inst.clone().canon(5, 10**7 + 1)
    twin = Device(m.device(max_cycles=LIMIT)).instance()
    twin.load(inst.save())
    assert twin.canon(0, t + 40) == inst.canon(0, t + 40)
    assert twin.canon(6, t + 40) == inst.clone().canon(6, t + 40)


QUIET_DRIVER = DRIVER.replace("idle: INC $FB\n  JMP idle", "idle: JMP idle").replace(
    "  LDY $DC0D\n", "ack: LDY $DC0D\n"
)


@pytest.mark.parametrize(
    "source, quiet, limit, timed",
    [
        (QUIET_DRIVER, True, LIMIT, 0),
        (QUIET_DRIVER, False, LIMIT, 1),
        (DRIVER, True, LIMIT, 1),
        (QUIET_DRIVER, True, 1000, 1),
    ],
)
def test_driver_timing_is_seen(source, quiet, limit, timed):
    run, first, driver, _ = _driven(3, source)
    _, labels = assemble(source, ORG)
    pcs = [labels["ack"]] if quiet and "ack" in labels else []
    if quiet and not pcs:
        pcs = [labels["irq"] + 4]
    inst = Device(first.device(driver=driver, quiet=pcs, max_cycles=limit)).instance()
    mem = bytearray(first.ram)
    for k in range(2):
        inst.enter(run["entries"][k])
        inst.leave(run["returns"][k], mem)
        assert inst.next_entry(run["returns"][k]) == run["entries"][k + 1]
    assert _seen(inst, run["entries"][2])[0] == timed


def test_a_long_call_sees_the_timing():
    m, start = _machine("native", vm.NativeSid)
    m.run(start + 400)
    t = start + 10 * FRAME
    assert _seen(Device(m.device()).instance(), t)[0] == 1
    inst = Device(m.device(max_cycles=LIMIT)).instance()
    edge = -(-LIMIT // 63)
    inst.enter(t)
    inst.leave(t + edge - 1, bytearray(0x10000))
    assert _seen(inst, t + edge + 10)[0] == 0
    inst.enter(t + 2 * edge)
    twin = inst.clone()
    twin.load(inst.save())
    twin.leave(t + 3 * edge, bytearray(0x10000))
    assert _seen(twin, t + 3 * edge + 10)[0] == 1
