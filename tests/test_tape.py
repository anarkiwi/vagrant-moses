"""Tapes without ROMs: TAP images, the KERNAL's encoding, and the datasette on the machine."""

from __future__ import annotations

import numpy as np
import pytest

from vagrant_moses import media, tape
from vagrant_moses.machine import NATIVE, Machine

from asm import place
import tapegen

native = pytest.mark.skipif(not NATIVE, reason="the datasette is native only")

S, M, L = tape.SHORT, tape.MEDIUM, tape.LONG
DATA = np.random.default_rng(1530).integers(0, 256, 600, np.uint8).tobytes()


def test_a_v1_image_is_bytes_and_long_counts():
    image = tape.write_tap([16, 9, 0x010000, 2040, 2048])
    assert image == (
        tape.SIGNATURE
        + bytes([1, 0, 0, 0, 14, 0, 0, 0])
        + bytes([2, 0, 9, 0, 0, 0, 0, 0, 1, 255, 0, 0, 8, 0])
    )
    got = tape.parse_tap(image)
    assert (got.version, got.platform, got.video, got.half) == (1, 0, 0, False)
    assert got.durations.tolist() == [16, 9, 0x010000, 2040, 2048]
    assert tape.read_tap(image).tolist() == [16, 9, 0x010000, 2040, 2048]


def test_v0_rounds_to_units_and_overflows():
    image = tape.write_tap([13, 8, 2040, 3000], version=0)
    assert image[20:] == bytes([2, 1, 255, 0])
    assert tape.read_tap(image).tolist() == [16, 8, 2040, tape.V0_OVERFLOW]


def test_v2_half_waves_pair_into_full_waves():
    image = tape.write_tap([100, 120, 200, 216, 40], version=2)
    got = tape.parse_tap(image)
    assert got.half and got.durations.tolist() == [100, 120, 200, 216, 40]
    assert tape.full_waves(got).tolist() == [220, 416, 40]
    assert tape.read_tap(image).tolist() == [220, 416, 40]


def test_other_clocks_are_rescaled_to_the_c64s():
    pal = tape.CLOCKS[tape.C64][0]
    c16 = tape.write_tap([tape.CLOCKS[tape.C16][0]], platform=tape.C16)
    assert tape.read_tap(c16).tolist() == [pal]
    ntsc = tape.write_tap([pal], video=1)
    assert tape.read_tap(ntsc, ntsc=False).tolist() == [
        round(pal * pal / tape.CLOCKS[tape.C64][1])
    ]
    assert tape.read_tap(ntsc).tolist() == [pal]


def test_either_signature_is_read_and_the_c16s_marks_its_own():
    c16 = tape.write_tap([100, 120], version=2, platform=tape.C16)
    c64 = tape.write_tap([100, 120], version=2)
    assert (c16[:3], c64[:3]) == (b"C16", b"C64")
    old = tape.SIGNATURE + c16[12:]
    assert tape.parse_tap(old).durations.tolist() == [100, 120]
    assert tape.parse_tap(old).platform == tape.C16
    assert [*media.iter_leaves("x", c16)] == [("x", c16, "tap")]


def test_the_header_length_is_trusted_up_to_the_end():
    image = bytearray(tape.write_tap([8, 16, 24]))
    image[16] = 2
    assert tape.read_tap(bytes(image)).tolist() == [8, 16]
    image[16] = 200
    assert tape.read_tap(bytes(image)).tolist() == [8, 16, 24]


@pytest.mark.parametrize(
    "image, message",
    [
        (b"C64-TAPE-RAX" + bytes(8), "not a TAP"),
        (b"C64-TAPE", "not a TAP"),
        (tape.SIGNATURE + bytes([3, 0, 0, 0, 0, 0, 0, 0]), "version 3"),
        (tape.SIGNATURE + bytes([1, 7, 0, 0, 0, 0, 0, 0]), "platform 7"),
        (tape.SIGNATURE + bytes([1, 0, 2, 0, 0, 0, 0, 0]), "video 2"),
        (tape.SIGNATURE + bytes([1, 0, 0, 0, 3, 0, 0, 0, 0, 1, 2]), "ends inside"),
    ],
)
def test_bad_images_are_refused(image, message):
    with pytest.raises(ValueError, match=message):
        tape.parse_tap(image)


def test_unwritable_durations_are_refused():
    with pytest.raises(ValueError, match="durations"):
        tape.write_tap([0])
    with pytest.raises(ValueError, match="durations"):
        tape.write_tap([1 << 24])
    with pytest.raises(ValueError, match="version 4"):
        tape.write_tap([8], version=4)
    assert tape.write_tap([])[16:] == bytes(4)


def test_pulses_are_taken_as_given_or_read_from_an_image():
    assert tape.as_pulses([5, 7]).dtype == np.uint32
    assert tape.as_pulses(bytearray(tape.write_tap([24]))).tolist() == [24]
    assert tape.as_pulses([]).size == 0
    with pytest.raises(ValueError, match="pulses"):
        tape.as_pulses([5, 0])
    with pytest.raises(ValueError, match="pulses"):
        tape.as_pulses([1 << 32])


def test_written_edges_become_pulses_between_rises():
    edges = [(10, True), (20, False), (31, True), (45, False), (60, True), (77, False)]
    assert tape.written_pulses(edges).tolist() == [21, 29]
    assert tape.written_pulses([]).size == 0


def test_a_kernal_byte_is_a_marker_its_bits_and_odd_parity():
    zero, one = [S, M], [M, S]
    assert tape.kernal_byte(0).tolist() == [L, M] + zero * 8 + one
    assert tape.kernal_byte(0x81).tolist() == [L, M] + one + zero * 6 + one + one
    assert tape.kernal_byte(0x01).tolist() == [L, M] + one + zero * 7 + zero


def test_a_kernal_block_counts_down_and_ends_with_its_checksum():
    payload = bytes([1, 2, 4])
    first, repeat = tape.kernal_block(payload, False), tape.kernal_block(payload, True)
    assert first.size == repeat.size == (9 + 3 + 1) * 20 + 2
    assert first[:20].tolist() == tape.kernal_byte(0x89).tolist()
    assert repeat[160:180].tolist() == tape.kernal_byte(0x01).tolist()
    assert first[-22:-2].tolist() == tape.kernal_byte(7).tolist()
    assert first[-2:].tolist() == [L, S]
    assert (
        tape.kernal_block(b"", False)[-22:-2].tolist() == tape.kernal_byte(0).tolist()
    )


def test_a_kernal_tape_lays_out_header_and_data():
    head = tape.kernal_header(0xC000, 0xC003, b"HI", tape.ABSOLUTE)
    assert head[:5] == bytes([3, 0x00, 0xC0, 0x03, 0xC0])
    assert head[5:21] == b"HI" + b" " * 14 and len(head) == 192
    pulses = tape.kernal_tape(b"\x00\xc0abc", b"HI", tape.ABSOLUTE, leader=5)
    header = tape.kernal_block(head, False)
    assert (pulses[:5] == S).all() and pulses[5] == L
    assert (pulses[5 : 5 + header.size] == header).all()
    data_at = 5 + 2 * header.size + tape.GAP + tape.TRAILER + tape.DATA_LEADER
    assert (pulses[data_at:] == np.concatenate([
        tape.kernal_block(b"abc", False), np.full(tape.GAP, S),
        tape.kernal_block(b"abc", True), np.full(tape.TRAILER, S),
    ])).all()  # fmt: skip
    with pytest.raises(ValueError, match="PRG"):
        tape.kernal_tape(b"\x00\xc0")
    with pytest.raises(ValueError, match="16 bytes"):
        tape.kernal_header(0, 1, b"X" * 17)


def test_the_python_machine_has_no_datasette():
    m = Machine(backend="python")
    for call in (
        lambda: m.insert_tape([8]),
        m.tape_play,
        m.tape_record,
        m.tape_stop,
        m.tape_rewind,
        m.tape_forward,
        lambda: m.tape_seek(0),
    ):
        with pytest.raises(NotImplementedError):
            call()
    assert not m.eject_tape() and m.tape_written() == []
    assert (m.tape_button, m.tape_position, m.tape_length) == (None, None, None)
    m.reset(0xC000)
    assert not m.tape_motor
    m[1] = 0x17
    assert m.tape_motor


@native
def test_the_keys_pull_the_sense_line_and_the_port_runs_the_motor():
    m = Machine(backend="native")
    m.reset(0xC000)
    with pytest.raises(RuntimeError, match="no tape"):
        m.tape_play()
    assert m[1] & 0x10 and not m.tape_motor and m.tape_button is None
    m.insert_tape(tape.write_tap([800, 1600]))
    assert (m.tape_button, m.tape_position, m.tape_length) == ("stop", 0, 2)
    m.tape_play()
    assert not m[1] & 0x10 and m.tape_button == "play"
    m[0] = 0x3F
    assert m[1] & 0x10
    m[0] = 0x2F
    m[1] = 0x17
    assert m.tape_motor
    m.tape_record()
    assert m.tape_button == "record" and not m[1] & 0x10
    m.tape_stop()
    assert m[1] & 0x10
    assert m.eject_tape() and not m.eject_tape() and m.tape_length is None


POLL = """
start: SEI
       LDA #$7F
       STA $DC0D
       LDA $DC0D
       LDA $01
       AND #$DF
       STA $01
wait:  LDA $DC0D
       AND #$10
       BEQ wait
hit:   JMP wait
"""


def _poll(pulses, cycles):
    m = Machine(backend="native")
    labels = place(m.ram, POLL, 0xC000)
    m.insert_tape(pulses)
    m.tape_play()
    seen = []
    m.set_trap(lambda mc: seen.append(mc.cycle) or False, {labels["hit"]})
    m.run(m.reset(labels["start"]) + cycles)
    return m, np.array(seen)


@native
def test_each_edge_falls_on_flag_at_its_cycle():
    # A hit costs two cycles more than the poll's nine: pulses of 9k + 2 keep its phase.
    pulses = 9 * np.random.default_rng(64).integers(20, 90, 40) + 2
    m, seen = _poll(pulses, int(pulses.sum()) + 200)
    assert len(seen) == 40 and m.tape_position == 40
    assert (np.diff(seen) == pulses[1:]).all()


@native
def test_the_tape_stands_while_the_motor_is_off_or_stop_is_held():
    pulses = np.full(10, 9 * 40 + 2)
    m = Machine(backend="native")
    labels = place(m.ram, POLL, 0xC000)
    m.insert_tape(pulses)
    start = m.reset(labels["start"])
    m.run(start + 3000)
    assert m.tape_position == 0 and m.tape_motor
    m.tape_play()
    m.run(m.cycle + 3 * 362 + 100)
    assert m.tape_position == 3
    m.tape_stop()
    m.run(m.cycle + 5000)
    assert m.tape_position == 3
    m.tape_play()
    m[1] = 0x37
    m.run(m.cycle + 5000)
    assert m.tape_position == 3 and not m.tape_motor
    m[1] = 0x17
    m.run(m.cycle + 20_000)
    assert m.tape_position == 10


@native
def test_wind_keys_hold_sense_and_preserve_the_inserted_tape():
    m, seen = _poll(tape.write_tap([400, 800, 1600]), 600)
    assert len(seen) == m.tape_position == 1
    m[1] = 0x37
    m.tape_rewind()
    assert (m.tape_button, m.tape_position, m.tape_length) == ("rewind", 0, 3)
    assert not m.tape_motor and not m[1] & 0x10
    m[1] = 0x17
    m.run(m.cycle + 3000)
    assert m.tape_motor and m.tape_position == 0
    m.tape_forward()
    assert (m.tape_button, m.tape_position) == ("forward", 3)
    assert not m[1] & 0x10
    m.tape_seek(1)
    assert m.tape_button == "forward"
    m.tape_play()
    m.run(m.cycle + 600)
    assert m.tape_position == 1
    m.run(m.cycle + 400)
    assert m.tape_position == 2
    m.tape_stop()
    assert m[1] & 0x10


@native
def test_seek_preserves_recording_and_resets_the_partial_pulse():
    m = Machine(backend="native")
    m.ram[0xC000:0xC003] = b"\x4c\x00\xc0"
    m.reset(0xC000)
    m.insert_tape([200, 800])
    m[1] = 0x17
    m.tape_record()
    m[1] = 0x1F
    log = m.tape_written()
    assert log
    m.run(m.cycle + 600)
    m.tape_seek(1)
    assert m.tape_button == "record" and m.tape_written() == log
    clone = m.clone()
    m.run(m.cycle + 600)
    assert m.tape_position == 1
    m.run(m.cycle + 400)
    clone.run(m.cycle)
    assert m.tape_position == 2 and clone.digest() == m.digest()
    m.tape_rewind()
    m.tape_forward()
    assert m.tape_written() == log


@native
def test_seek_range_and_keys_without_a_tape():
    m = Machine(backend="native")
    for call in (m.tape_rewind, m.tape_forward, lambda: m.tape_seek(0)):
        with pytest.raises(RuntimeError, match="no tape"):
            call()
    m.insert_tape([])
    m.tape_seek(0)
    m.tape_forward()
    assert m.tape_position == 0
    m.insert_tape([100])
    m.tape_seek(m.tape_length)
    assert m.tape_position == 1 and m.tape_button == "stop"
    before = m.digest()
    for pulse in (-1, 2):
        with pytest.raises(ValueError, match="pulse"):
            m.tape_seek(pulse)
        assert m.digest() == before


def _turbo(data=DATA, drive=False):
    m = Machine(backend="native")
    if drive:
        m.attach_drive(8, "1541", rom=bytes([0xEA]) * 0x4000)
    labels = tapegen.place_loader(m.ram)
    m.insert_tape(tapegen.turbo_tape(0x2000, data))
    m.tape_play()
    start = m.reset(labels["start"])
    return m, start, labels


def _finish(m, labels, budget=8_000_000):
    m.breakpoint(labels["done"])
    m.run(m.cycle + budget)
    assert m.last_stop is not None and m.last_stop.pc == labels["done"]
    return m.last_stop.cycle


#: The cycle the turbo loader reaches ``done`` loading :data:`DATA`.
TURBO_DONE = 2_302_065


@native
def test_a_turbo_loader_loads_byte_exact_at_a_fixed_cycle():
    m, _, labels = _turbo()
    done = _finish(m, labels)
    assert bytes(m.ram[0x2000 : 0x2000 + len(DATA)]) == DATA
    assert done == TURBO_DONE and not m.tape_motor
    again, _, _ = _turbo()
    assert _finish(again, labels) == done and again.digest() == m.digest()


@native
def test_seek_to_the_second_program_skips_the_first():
    m = Machine(backend="native")
    labels = tapegen.place_loader(m.ram)
    first = tapegen.turbo_tape(0x2000, b"first")
    second = tapegen.turbo_tape(0x2000, DATA)
    m.insert_tape(tape.write_tap(np.concatenate((first, second))))
    m.tape_seek(len(first))
    m.tape_play()
    m.reset(labels["start"])
    assert _finish(m, labels) == TURBO_DONE
    assert bytes(m.ram[0x2000 : 0x2000 + len(DATA)]) == DATA


@native
def test_a_clone_mid_load_finishes_alike():
    m, start, labels = _turbo()
    m.run(start + 1_500_000)
    twin = m.clone()
    assert twin.digest() == m.digest()
    assert (twin.tape_position, twin.tape_button) == (m.tape_position, "play")
    assert _finish(twin, labels) == _finish(m, labels) == TURBO_DONE
    assert twin.digest() == m.digest()
    assert bytes(twin.ram[0x2000 : 0x2000 + len(DATA)]) == DATA


@native
def test_a_turbo_load_runs_alike_with_a_drive_attached():
    m, _, labels = _turbo(drive=True)
    assert _finish(m, labels) == TURBO_DONE
    assert bytes(m.ram[0x2000 : 0x2000 + len(DATA)]) == DATA


@native
def test_the_tape_is_in_the_digest():
    m, start, _ = _turbo()
    m.run(start + 300_000)
    plain = m.clone()
    plain.eject_tape()
    bare = Machine(backend="native")
    bare.reset(0xC000)
    assert plain.digest() != m.digest()
    assert (
        plain.canonical_state() == m.canonical_state()[: len(plain.canonical_state())]
    )
    assert m.canonical_state()[len(plain.canonical_state()) :][:4] == b"TAPE"
    moved = m.clone()
    moved.run(moved.cycle + 2000)
    plain.run(plain.cycle + 2000)
    m.run(m.cycle + 2000)
    assert moved.digest() == m.digest()
    m.tape_stop()
    assert moved.digest() != m.digest()


WRITE = """
start: LDA #$17
       STA $01
lp:    LDX #$1F
hi:    STX $01
       NOP
       LDX #$17
lo:    STX $01
       JMP lp
"""


@native
def test_the_write_line_is_logged_at_its_write_cycles_while_recording():
    m = Machine(backend="native")
    labels = place(m.ram, WRITE, 0xC000)
    m.insert_tape([])
    stores = []
    hi, lo = labels["hi"], labels["lo"]
    m.set_trap(lambda mc: stores.append((mc.cycle, mc.mpu.pc == hi)) or False, {hi, lo})
    start = m.reset(labels["start"])
    m.run(start + 100)
    assert m.tape_written() == []
    m.tape_record()
    m.run(m.cycle + 200)
    edges = m.tape_written(take=True)
    assert m.tape_written() == []
    expected = [(c + 2, high) for c, high in stores if c + 2 >= edges[0][0]]
    assert len(edges) > 20 and edges == expected[: len(edges)]
    assert tape.written_pulses(edges).tolist() == [15] * (len(edges) // 2 - 1)
    m.tape_play()
    m.run(m.cycle + 100)
    assert m.tape_written() == []


RMW = """
start: LDA #$17
       STA $01
lp:
hi:    INC $01
lo:    DEC $01
       JMP lp
"""


@native
def test_a_read_modify_write_moves_the_write_line_at_its_last_write():
    m = Machine(backend="native")
    labels = place(m.ram, RMW, 0xC000)
    m.insert_tape([])
    m.tape_record()
    stores = []
    hi, lo = labels["hi"], labels["lo"]
    m.set_trap(lambda mc: stores.append((mc.cycle, mc.mpu.pc == hi)) or False, {hi, lo})
    m.run(m.reset(labels["start"]) + 200)
    edges = [e for e in m.tape_written() if e[0] > stores[0][0]]
    expected = [(c + 4, high) for c, high in stores]
    assert len(edges) > 20 and edges == expected[: len(edges)]
