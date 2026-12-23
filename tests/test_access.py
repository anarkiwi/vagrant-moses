"""CPU access timestamps, physical targets and their corresponding fetches."""

import numpy as np
import pytest

from vagrant_moses import cartridge, machine, smc
from cartgen import bank, crt
from harte import OPS
from test_profile import _interrupts
from test_watchpoints import _machine

pytestmark = pytest.mark.skipif(not machine.NATIVE, reason="native machine required")


def test_empty():
    m = machine.Machine(backend="python")
    with pytest.raises(NotImplementedError):
        m.access_arm()
    m.access_disarm()
    assert not m.access_armed
    empty, lost = m.access_array()
    assert not empty.size and lost == 0


def test_access_ring():
    m, start, _, _ = _machine("  INC $C000\n  INC $C001\nl: JMP l\n")
    assert not m.access_armed and not m.access_array()[0].size
    with pytest.raises(ValueError):
        m.access_arm(0)
    m.access_arm(3)
    assert m.access_armed and not m.clone().access_armed
    m.run(start + 30)
    rows, dropped = m.access_array(take=False)
    assert dropped == 1 and rows["addr"].tolist() == [0xC000, 0xC001, 0xC001]
    assert rows["write"].tolist() == [True, False, True]
    taken, dropped = m.access_array()
    assert dropped == 1 and np.array_equal(taken, rows)
    empty, dropped = m.access_array()
    assert not empty.size and not dropped
    m.access_disarm()
    assert not m.access_armed


def test_pointer_stack_and_alias():
    m, start, _, _ = _machine(
        "  LDY #$01\n  LDA ($FB),Y\n  PHA\n  PLA\n  LDA ($FD),Y\nl: JMP l\n"
    )
    m.ram[0xFB:0xFF] = bytes.fromhex("ff c0 fc 00")
    m.ram[0xC100] = 43
    m.history_arm()
    m.access_arm()
    m.run(start + 100)
    data, lost = m.access_array()
    assert not lost and m.last_stop is None
    assert data["addr"].tolist() == [
        0xFB,
        0xFC,
        0xC000,
        0xC100,
        0x1FF,
        0x1FF,
        0xFD,
        0xFE,
        0xFD,
    ]
    assert data["value"][3:6].tolist() == [43] * 3
    assert np.flatnonzero(data["dummy"]).tolist() == [2]
    assert (data["cycle"] - data["start"]).tolist() == [2, 3, 4, 5, 2, 3, 2, 3, 4]
    history = m.history_array()
    fetch = history[np.searchsorted(history["cycle"], data["start"])]
    assert np.array_equal(fetch["cycle"], data["start"])
    assert np.array_equal(fetch["pc"], data["pc"])
    assert np.array_equal(fetch["bytes"][:, 0], data["op"])


def test_port_and_rmw():
    m, start, _, _ = _machine(
        "  INC $D020\n  LDA #$34\n  STA $01\n  STA $D020\nl: JMP l\n"
    )
    m[1] = 0x37
    m.access_arm()
    m.watchpoint(0xD020, 0xD020, "w", dummy=False)
    m.run(start + 100)
    assert m.last_stop.chip == "vic"
    m.run(start + 100)
    assert m.last_stop.chip == "ram"
    data, lost = m.access_array()
    assert not lost and machine.ACCESS_CHIPS[:8] == smc.TARGETS
    assert [machine.ACCESS_CHIPS[n] for n in data["chip"]] == ["vic"] * 3 + [
        "port",
        "ram",
    ]
    assert data["mapping"].tolist() == [7, 7, 7, 7, 4]
    assert data["write"].tolist() == [False, True, True, True, True]
    assert np.flatnonzero(data["dummy"]).tolist() == [1]
    assert (data["cycle"] - data["start"]).tolist() == [3, 4, 5, 2, 3]


def test_interrupt_sequences():
    m, _ = _interrupts()
    ref = m.clone()
    m.access_arm(50000)
    ref.run(ref.cycle + 50000)
    m.run(m.cycle + 50000)
    assert m.digest() == ref.digest()
    data, lost = m.access_array()
    assert not lost
    interrupts = data[data["op"] == 256]
    assert {0xFFFA, 0xFFFB, 0xFFFE, 0xFFFF} <= set(interrupts["addr"])
    assert (interrupts["cycle"] - interrupts["start"])[:5].tolist() == [2, 3, 4, 5, 6]


def test_data_transfers_match_watch_stops_for_every_opcode():
    for op in OPS:
        m = machine.Machine(backend="native")
        m.ram[0x1000:0x1003] = bytes([op, 0x40, 0xC0])
        m.ram[0x40:0x42] = bytes([0x34, 0x12])
        m.reset(0x1000, cycle=0)
        ref = m.clone()
        ref.watchpoint(0, 65535)
        m.access_arm()
        m.run(2, boundary=True)
        ref.run(2, boundary=True)
        expected = []
        for ix in range(ref.pending_hits() + int(ref.last_stop is not None)):
            if ix:
                ref.run(ref.cycle + 1)
            hit = ref.last_stop
            expected.append((hit.cycle, hit.addr, hit.value, hit.write, hit.dummy))
        data, lost = m.access_array()
        assert not lost
        assert data[["cycle", "addr", "value", "write", "dummy"]].tolist() == sorted(
            expected
        ), hex(op)


def test_arm_while_an_instruction_is_in_progress():
    m, start, _, _ = _machine("  LDA $0400\n  STA $0401\nl: JMP l\n")
    m.run(start + 2)
    m.access_arm()
    m.run(start + 20)
    data, lost = m.access_array()
    assert not lost and data["addr"].tolist() == [0x401]
    assert data["start"].tolist() == [start + 4]


def test_bank_selection_and_ram_under_cartridge():
    m, _, _, _ = _machine(
        "  LDA $8000\n  STA $DE00\n  LDA $8000\n  STA $8000\nl: JMP l\n"
    )
    m.attach_cartridge(
        crt(cartridge.MAGIC_DESK, [(0, 0x8000, bank(1)), (1, 0x8000, bank(42))])
    )
    m.reset(0x1000)
    m.access_arm()
    m.run(m.cycle + 100)
    data, lost = m.access_array()
    assert not lost and data["value"].tolist() == [1, 1, 42, 42]
    assert (data["mapping"] >> 7).tolist() == [0, 0, 1, 1]
    assert [machine.ACCESS_CHIPS[n] for n in data["chip"]] == [
        "roml",
        "io1",
        "roml",
        "ram",
    ]


def test_host_edit_between_decode_and_execution():
    m, start, _, _ = _machine("  LDA #$40\nl: JMP l\n")
    m.access_arm()
    m.run(start + 1)
    m.ram[0x1000] = 0xA5
    m.run(start + 20)
    rows, lost = m.access_array()
    assert not rows.size and lost == 1
