"""What a RunLog keeps of a run, and the monitor calls that make, fork and time one."""

import numpy as np
import pytest

from asm import assemble
from test_drive import nop_rom
from vagrant_moses import machine, memmap, roms
from vagrant_moses.drive import motor_on
from vagrant_moses.monitor import EmuMon
from vagrant_moses.runlog import RunLog

pytestmark = pytest.mark.skipif(not machine.NATIVE, reason="needs the native core")

ORG, OUT, SWITCH = 0x1000, 0x3000, 0x3001
# Bumps the low byte of its own JSR's operand on each pass, onto one RTS after another.
SOURCE = """
loop: JSR subs
bump: INC $1001
 LDA $1001
 AND #$03
 STA $1001
 LDA $3001
 BEQ loop
other: STA $3000
 STA $D020
 JMP other
"""
SUBS = 0x1100
CODE, LABELS = assemble(SOURCE.replace("subs", f"${SUBS:04X}"), ORG)
STARTS = [ORG, 0x1003, 0x1006, 0x1009, 0x100B, 0x100E, 0x1011]


def _machine(code=CODE, **kwargs):
    m = machine.Machine(backend="native", **kwargs)
    m.ram[ORG : ORG + len(code)] = code
    m.ram[SUBS : SUBS + 4] = b"\x60" * 4
    m.ram[OUT : OUT + 2] = bytes(2)
    m.reset(ORG)
    return m


def _image():
    return bytes(_machine().ram)


@pytest.fixture(name="bm")
def _bm():
    bm = EmuMon(_machine())
    bm.record(writers=True)
    return bm


def test_executed_instructions_and_what_patched_them(bm):
    log = bm.on_run
    bm.run_cycles(1000)
    assert log.take().tolist() == STARTS + list(range(SUBS, SUBS + 4))
    assert not log.executed.any()
    rows = log.instructions
    assert rows["pc"].tolist() == [ORG] * 4 + STARTS[1:] + list(range(SUBS, SUBS + 4))
    assert rows["bytes"][rows["pc"] == SUBS].tolist() == [[0x60, 0, 0]]
    patched = log.patched(_image())
    assert patched["pc"].tolist() == [ORG] * 3
    assert patched["bytes"].tolist() == [[0x20, k, SUBS >> 8] for k in (1, 2, 3)]


def test_a_range_is_taken_and_all_marks_cleared(bm):
    log = bm.on_run
    bm.run_cycles(1000)
    assert log.take(STARTS[1], SUBS + 2).tolist() == [*STARTS[1:], SUBS, SUBS + 1]
    assert not log.executed.any()


def test_the_targets_patched_transfers_took(bm):
    image, targets = _image(), {SUBS + k for k in (1, 2, 3)}
    bm.run_cycles(1000)
    log = bm.on_run
    assert log.dispatched(image) == {ORG: targets}
    assert log.dispatched(image, ORG, ORG + 1) == {ORG: targets}
    assert not log.dispatched(image, ORG + 1) and not log.dispatched(image, 0, ORG)


def test_only_a_patched_absolute_transfer_is_a_dispatch():
    source = "JMP next\nnext: JMP ($1010)\nlast: LDA #$01\nJMP last"
    code, labels = assemble(source, ORG)
    m = _machine(code)
    m.ram[0x1010:0x1012] = labels["last"].to_bytes(2, "little")
    image = bytearray(m.ram)
    for operand in (ORG + 1, labels["next"] + 1, labels["last"] + 1):
        image[operand] ^= 0xFF
    bm = EmuMon(m)
    log = bm.record()
    bm.run_cycles(100)
    assert log.patched(image)["pc"].tolist() == [ORG, labels["next"], labels["last"]]
    assert log.dispatched(image) == {ORG: {labels["next"]}}


def test_instructions_add_up_over_runs_of_any_length(bm):
    """One long run and the same run an instruction at a time give the same log."""
    twin = bm.clone()
    bm.run_cycles(1000)
    while twin.m.cycle < bm.m.cycle:
        twin.advance_instructions()
    assert twin.m.cycle == bm.m.cycle
    assert len(bm.on_run.instructions) == 14
    assert np.array_equal(twin.on_run.instructions, bm.on_run.instructions)


def test_a_byte_past_an_instruction_is_not_part_of_it(bm):
    """The byte after an ``RTS`` changes nothing in ``instructions`` or ``patched``."""
    bm.run_cycles(1000)
    before = bm.on_run.instructions
    bm.m.ram[SUBS + 4] = 0xEE
    bm.run_cycles(1000)
    assert np.array_equal(bm.on_run.instructions, before)


def test_writer_is_the_last_store_to_ram(bm):
    log = bm.on_run
    bm.run_until_pc(0x100E, 1)
    assert log.writer[ORG + 1] == 0x100B and log.writer[OUT] == -1
    bm.m.ram[SWITCH] = 1
    bm.run_cycles(1000)
    assert log.writer[OUT] == LABELS["other"] and log.writer[0xD020] == -1
    assert log.executed[LABELS["other"]]
    assert set(log.writer[0x01FE:0x0200]) == {ORG}


def test_only_code_in_ram_counts():
    """The KERNAL ROM's code is not marked, nor taken for the RAM's under it."""
    m = _machine(b"\x20\x81\xff\x4c\x00\x10", roms=roms.rom_less())
    m.ram[0xFF81] = 0xEA
    bm = EmuMon(m)
    bm.record().take()
    bm.run_cycles(1000)
    assert bm.on_run.take().tolist() == [ORG, ORG + 3]
    assert bm.on_run.writer is None


def test_a_log_begins_when_it_is_made():
    bm = EmuMon(_machine())
    bm.run_cycles(1000)
    bm.m.ram[SWITCH] = 1
    bm.run_until_pc(LABELS["other"], 1)
    log = bm.record()
    bm.run_cycles(1000)
    assert log.take().tolist() == [LABELS["other"] + 3 * k for k in range(3)]


def test_a_fork_keeps_recording_and_apart(bm):
    log = bm.on_run
    bm.run_cycles(1000)
    ran = log.executed.copy()
    twin = bm.clone()
    assert twin.on_run is not log
    assert twin.on_run.executed.tolist() == ran.tolist()
    twin.m.ram[SWITCH] = 1
    twin.run_cycles(1000)
    assert twin.on_run.writer[OUT] == LABELS["other"] and log.writer[OUT] == -1
    assert np.array_equal(log.executed, ran)
    assert len(twin.on_run.instructions) == len(log.instructions) + 3
    bm.m.ram[SWITCH] = 1
    bm.run_cycles(1000)
    assert np.array_equal(log.writer, twin.on_run.writer)
    assert np.array_equal(log.instructions, twin.on_run.instructions)


@pytest.mark.parametrize("take", [EmuMon.clone, EmuMon.adopt])
def test_another_machine_is_recorded_in_the_same_rings(take):
    bm = EmuMon(_machine(), history=0)
    bm.m.history_arm(321)
    bm.m.access_arm(1234)
    bm = take(bm, bm.m.clone()) or bm
    assert (bm.m.history_limit, bm.m.access_limit) == (321, 1234)
    plain = EmuMon(_machine()).clone()
    assert not plain.m.access_armed


def test_a_machine_that_records_too_little_is_refused():
    m = _machine()
    with pytest.raises(RuntimeError, match="history is not armed"):
        RunLog()(m)
    m.history_arm()
    with pytest.raises(RuntimeError, match="capture is not armed"):
        RunLog(writers=True)(m)
    m.access_arm(8)
    m.run(m.cycle + 1000)
    with pytest.raises(RuntimeError, match=r"\d+ accesses were not recorded"):
        RunLog(writers=True)(m)


@pytest.mark.parametrize("ntsc", [False, True])
def test_wait_until_tests_each_frame_and_gives_up_on_emulated_time(ntsc):
    bm, video = EmuMon(_machine(ntsc=ntsc)), memmap.video(ntsc)
    began, seen = bm.m.cycle, []

    def ready():
        seen.append(bm.m.cycle)
        return len(seen) == 4

    bm.wait_until(ready, 1, "never")
    assert seen[0] == began
    assert all(0 <= n - video.cycles_per_frame < 8 for n in np.diff(seen))
    began = bm.m.cycle
    with pytest.raises(TimeoutError, match="the switch: not after 0.5 emulated"):
        bm.wait_until(lambda: bm.m.ram[OUT], 0.5, "the switch")
    late = bm.m.cycle - began - 0.5 * video.clock_hz
    assert 0 <= late < video.cycles_per_frame + 8


def test_held_keys_are_down_for_the_body_only():
    bm = EmuMon(_machine())
    with pytest.raises(ZeroDivisionError), bm.held("a", "LSHIFT", (7, 4)):
        assert bm.m.keymatrix == bytes((0, 1 << 2 | 1 << 7, 0, 0, 0, 0, 0, 1 << 4))
        raise ZeroDivisionError
    assert not any(bm.m.keymatrix)


def _motor_rom(model):
    """A DOS that runs the motor for some 330000 cycles once ``$10`` is set."""
    port, ddr, on, off = {
        "1541": (0x1C00, 0x1C02, 4, 0),
        "1571": (0x1C00, 0x1C02, 4, 0),
        "1581": (0x4000, 0x4002, 0, 4),
    }[model]
    source = f"""
 LDA #$04
 STA ${ddr:04X}
 LDA #${off:02X}
 STA ${port:04X}
wait: LDA $10
 BEQ wait
 LDA #${on:02X}
 STA ${port:04X}
outer: INX
 BNE outer
 INY
 BNE outer
 LDA #${off:02X}
 STA ${port:04X}
stop: JMP stop
"""
    return nop_rom(model, bytes(assemble(source, 0xC000)[0]))


@pytest.mark.parametrize("model", ["1541", "1571", "1581"])
def test_a_drive_is_idle_once_its_motor_stops(model):
    m = _machine()
    m.attach_drive(9, model, None, rom=_motor_rom(model))
    bm = EmuMon(m)
    bm.run_cycles(1000)
    bm.m.drive_write(9, 0x10, b"\x01")
    bm.run_cycles(50_000)
    assert motor_on(bm.m, 9)
    with pytest.raises(TimeoutError, match="drive 9 motor off"):
        bm.wait_drive_idle(9, timeout=0.01)
    bm.wait_drive_idle(9, timeout=2)
    assert not motor_on(bm.m, 9)
    cycle = bm.m.cycle
    bm.wait_drive_idle(9)
    assert bm.m.cycle == cycle
