"""Real KERNAL autostart and keyboard-driven LOAD/RUN with original media."""

import pytest
from progs import assemble

from vagrant_moses import cartridge, freerun, inputs, kernal
from vagrant_moses import roms as vroms
from vagrant_moses import tape
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


def _autostart():
    image, _ = assemble("""
.org $8000
  .byte $09,$80,$09,$80,$C3,$C2,$CD,$38,$30
  LDA #$41
  STA $0400
  LDA $0400
  STA $0401
idle:
  JMP idle
""")
    chip = cartridge.Chip(cartridge.ROM, 0, 0x8000, bytes(image[0x8000:0xA000]))
    return cartridge.Cartridge(cartridge.NORMAL, 0, 1, "SCREEN", (chip,))


def test_autostart_from_reset_in_observe_and_play(roms):
    cart = _autostart()
    machine = Machine(roms=roms)
    observed, state = freerun.observe(
        machine, roms, freerun.frame_cycles(), cartridge=cart, end=()
    )
    played, ends = freerun.play(
        b"", (), None, [1], 1, roms, cartridge=cartridge.write_crt(cart), end=True
    )
    for facts, end in ((observed, state), (played, ends[1])):
        assert 0x8009 in facts.starts
        assert facts.accesses[0x800B, True] == [0x0400]
        (bank,) = facts.banks[0x8011]
        assert facts.for_bank(bank).copy_pcs[0x8011, bank] == [[0x401, 0x400, 1, False]]
        assert facts.writes[0x0400] == [0x41] and end.ram[0x0400] == 0x41
        assert end.cart_state["mode"] == "8k" and end.cart_state["bank"] == 0
        assert end.tape_position is None


def _border_prg():
    """BASIC 10 SYS2061 followed by the machine code at $080D."""
    image, labels = assemble("""
.org $0801
  .byte $0B,$08,10,0,$9E,$32,$30,$36,$31,0,0,0
  LDA #$05
border:
  STA $D020
  LDX #15
move:
  LDA $0900,X
  STA $C000,X
  DEX
  BPL move
  RTS
.org $0900
  .byte 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
end:
""")
    return b"\x01\x08" + bytes(image[0x801 : labels["end"]]), labels["border"]


def _commands(roms, pulses):
    """Schedule RUN at the return to READY observed on an independent datasette."""
    machine = kernal.boot(Machine(roms=roms))
    frame = freerun.frame_cycles()
    hold = 2 * kernal.jiffy(machine)
    start = machine.cycle
    machine.insert_tape(pulses)
    machine.run(start + frame)
    machine.tape_play()
    load = inputs.key_events(b"LOAD\r", 2 * frame, hold, hold)
    machine.schedule_inputs([(start + cycle, *event) for cycle, *event in load])
    out = machine.run_program(Program(80_000_000).run_to(0xFFD5).run_to(kernal.READY))
    assert out.status == "halt"
    run = inputs.key_events(b"RUN\r", machine.cycle - start + frame, hold, hold)
    machine.schedule_inputs([(start + cycle, *event) for cycle, *event in run])
    out = machine.run_program(
        Program(kernal.BOOT_BUDGET).run_to(0x080D).run_to(kernal.READY)
    )
    assert out.status == "halt"
    return load + run, (machine.cycle - start) // frame + 1, machine.tape_position


def test_tape_load_and_run(roms):
    prg, store = _border_prg()
    pulses = tape.kernal_tape(prg, b"BORDER", leader=4000, data_leader=1500)
    keys, frames, position = _commands(roms, pulses)
    facts, end = freerun.run(
        b"",
        None,
        frames,
        (),
        roms,
        inputs=keys,
        tape=tape.write_tap(pulses),
        tape_play=(1,),
        end=True,
    )
    assert 0x080D in facts.starts and facts.accesses[store, True] == [0xD020]
    assert 5 in facts.writes[0xD020] and end.vic[0x20] & 0x0F == 5
    assert [0xC000, 0x0900, 16, False] in facts.copies
    assert facts.copy_pcs[0x0817, 7] == [[0xC000, 0x0900, 16, False]]
    assert all(
        pc == 0x0817 or 0xA000 <= pc < 0xC000 or pc >= 0xE000
        for pc, _ in facts.copy_pcs
    )
    assert all(src != 0xBD for _, src, _, _ in facts.copies)
    assert end.tape_position == position > 0
    assert end.cart_state is None


def test_tape_buttons_and_pulse_position_survive_state_replay(roms):
    """The program runs the motor continuously. Only the PLAY intervals move the tape."""
    image, labels = assemble("""
.org $C000
  SEI
  LDA #$17
  STA $01
idle:
  JMP idle
end:
""")
    frame = freerun.frame_cycles()
    states = freerun.states(
        image,
        0xC000,
        4,
        [(0xC000, labels["end"])],
        [f"cycle={k * frame}" for k in (1, 2, 3)] + ["end"],
        roms,
        tape=[frame // 2, frame, frame],
        tape_play=(1, (2, False), 3),
    )
    assert [state.tape_position for state in states] == [0, 1, 1, 2]


def test_negative_button_frame_is_invalid(roms):
    with pytest.raises(ValueError, match="negative"):
        freerun.run(b"", None, 1, (), roms, tape=[100], tape_play=(-1,))


@pytest.mark.parametrize("cart", [False, True])
def test_start_digest(roms, cart):
    options = (
        {"cartridge": _autostart()}
        if cart
        else {
            "tape": tape.write_tap(
                tape.kernal_tape(
                    _border_prg()[0], b"BORDER", leader=4000, data_leader=1500
                )
            ),
            "tape_play": (1, (3, False)),
            "inputs": [(50, "joy", 1, inputs.JOY_FIRE)],
        }
    )
    caller = Machine(roms=roms)
    assert freerun.start(caller, roms, **options) is caller
    cycles = 4 * freerun.frame_cycles()
    caller.run(caller.cycle + cycles)
    reference = Machine(roms=roms) if cart else freerun.boot(roms)
    freerun.observe(reference, roms, cycles, **options)
    assert caller.digest() == reference.digest()


def test_freeze(roms):
    image, _ = assemble("""
.org $8000
  .byte $09,$80,$09,$80,$C3,$C2,$CD,$38,$30
idle:
  JMP idle
.org $8100
  LDA #$07
  STA $D020
  JMP $E105
.org $9FFA
  .byte 0,$E1,0,$E1,0,$E1
""")
    chip = cartridge.Chip(cartridge.ROM, 0, 0x8000, bytes(image[0x8000:]))
    cart = cartridge.Cartridge(cartridge.ACTION_REPLAY, 0, 1, "FREEZE", (chip,))

    def run(frames):
        return freerun.run(
            b"", None, frames, (), roms, cartridge=cart, inputs=[(5, "freeze")]
        )

    assert 0xE100 not in run(4).starts
    facts = run(6)
    assert 0xE100 in facts.starts
    handler = facts.banks[0xE100][0]
    assert facts.for_bank(handler).entry_beams[0xE100] == facts.entry_beams[0xE100]
    assert 0xE100 not in facts.for_bank(facts.banks[0x8009][0]).entry_beams
    assert type(facts).loads(facts.dumps()).union(facts) == facts
    assert {bank & 0x58 for bank in facts.banks[0xE100]} == {0x50}
    assert facts.accesses[0xE102, True] == [0xD020]
    assert 7 in facts.writes[0xD020]
