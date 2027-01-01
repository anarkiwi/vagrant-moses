"""The native 1541/1571: VIAs, BYTE READY into SO, SYNC, the stepper, writes, the bus,
the 1571's 6526 and WD1770, state, and the DOS ROMs booting and reading a GCR disk."""

from __future__ import annotations

import socket
from urllib.parse import urlparse

import numpy as np
import pytest

import gcr
from asm import assemble
from vagrant_moses import roms
from vagrant_moses.drive import RETURN_TRAP, Disk, Drive, Track
from vagrant_moses.iec import ATN, CLK, DATA, SRQ

CODE = 0x0300
IRQ_COUNT = 0x20


def nop_rom(model="1541", code=b"\x4c\x00\xc0", irq=b"\x40"):
    """NOPs with ``code`` at ``$C000``, ``irq`` at ``$C100`` and the vectors to them."""
    size = 0x4000 if model == "1541" else 0x8000
    rom = bytearray([0xEA]) * size
    base = size - 0x4000
    rom[base : base + len(code)] = code
    rom[base + 0x100 : base + 0x100 + len(irq)] = irq
    rom[-4:] = bytes([0x00, 0xC0, 0x00, 0xC1])
    return bytes(rom)


def dos_ready(d):
    """The chips as DOS leaves them: VIA1 on the bus, VIA2 reading, motor off."""
    d.poke(0x1802, 0x1A)
    d.poke(0x1800, 0x00)
    d.poke(0x1C0C, 0xEE)
    d.poke(0x1C02, 0x6F)
    d.poke(0x1C00, 0x00)
    d.halftrack = 36
    return d


def drive(model="1541", disk=None, irq=b"\x40", **kw):
    return dos_ready(Drive(model, disk=disk, rom=nop_rom(model, irq=irq), **kw))


def run_code(d, src, budget=500_000):
    """Assemble ``src`` at :data:`CODE`, call it and run to its return."""
    code, labels = assemble(src, CODE)
    d.write(CODE, code)
    d.call(CODE)
    assert d.run_until_halted(budget)
    return labels


HEADER = gcr.header_block(18, 3, b"01")


def header_track(header=HEADER, n=8000):
    """One SYNC and a GCR header in gap bytes, ``n`` cells."""
    cells = np.concatenate(
        (
            gcr.raw_bits([0x55] * 50),
            gcr.sync(),
            gcr.gcr_bits(header),
            gcr.raw_bits([0x55] * 50),
        )
    )
    return np.resize(cells, n)


READ_AFTER_SYNC = """
  LDA #$04
  STA $1C00
sync: BIT $1C00
  BMI sync
  CLV
  LDX #0
byte: BVC byte
  CLV
  LDA $1C01
  STA $0400,X
  INX
  CPX #10
  BNE byte
  RTS
"""


def test_models_tracks_and_disks_check_their_arguments():
    with pytest.raises(ValueError, match="unknown drive model"):
        Drive("1551", rom=b"")
    with pytest.raises(ValueError, match="weak"):
        Track(np.ones(8), np.ones(4))
    with pytest.raises(ValueError, match="ROM"):
        Drive("1541", rom=bytes(100))
    with pytest.raises(ValueError, match="unit"):
        Drive("1541", unit=12, rom=nop_rom())
    with pytest.raises(ValueError, match="splits a ROM page"):
        Drive("1541", rom=nop_rom(), expansion=[(0x8800, 0x9000)])
    disk = Disk({(0, 4): [1, 0, 2, 0]}, rpm=301.0, seed=3, write_protect=True)
    assert disk.tracks[(0, 4)].cells.tolist() == [1, 0, 1, 0]
    back = Drive("1541", disk=disk, rom=nop_rom()).disk()
    assert back.tracks[(0, 4)].cells.tolist() == [1, 0, 1, 0]
    assert (back.rpm, back.seed, back.write_protect) == (301.0, 3, True)
    assert back.tracks[(0, 4)].weak is None
    d = Drive("1541", disk={(0, 2): [1] * 16}, rom=nop_rom())
    assert list(d.disk().tracks) == [(0, 2)]


def test_memory_map_registers_and_peek_poke():
    d = Drive("1541", rom=nop_rom(), expansion=[(0x8000, 0xA000)])
    assert d.pc == 0xC000 and d.peek(0xC000) == 0x4C and d.peek(0xA000) == 0xEA
    d.write(0x8000, b"\x12\x34")
    assert d.read(0x8000, 2) == b"\x12\x34"
    d.poke(0x0012, 0x56)
    assert d.peek(0x2012) == 0x56 and d.peek(0x0900) == 0
    for reg in ("pc", "a", "x", "y", "sp"):
        setattr(d, reg, 0x42)
        assert getattr(d, reg) == 0x42
    d.p = 0xC3
    assert d.p & 0xC3 == 0xC3
    f = Drive("1571", rom=nop_rom("1571"))
    assert f.peek(0x6234) == f.peek(0x4004) and f.peek(0x8000) == 0xEA
    assert f.peek(0x1000) == 0
    assert Drive("1581", rom=nop_rom("1581")).peek(0x2345) == 0x23


def test_unit_jumpers_read_on_via1_pb5_6():
    for unit in (8, 9, 10, 11):
        d = Drive("1541", unit=unit, rom=nop_rom())
        assert d.peek(0x1800) >> 5 & 3 == unit - 8


def test_t1_one_shot_flags_n_plus_two_after_the_write():
    d = drive(trace=True)
    run_code(
        d,
        """
  LDA #$10
  STA $1804
  LDA #$00
  STA $1805
wait: BIT $180D
  BVC wait
  LDA $1804
  LDA $180D
  STA $10
  RTS
""",
    )
    acc = d.take_trace()["access"]
    start = acc[(acc["addr"] == 0x1805) & (acc["write"] == 1)]["cycle"][0]
    polls = acc[(acc["addr"] == 0x180D) & (acc["write"] == 0)]
    flagged = polls["value"] & 0x40 != 0
    first = polls["cycle"][np.argmax(flagged)]
    assert (
        first >= start + 0x12 and polls["cycle"][np.argmax(flagged) - 1] < start + 0x12
    )
    assert d.peek(0x10) & 0x40 == 0


def test_t1_free_run_irqs_every_latch_plus_two():
    irq = assemble(f"  INC ${IRQ_COUNT:02X}\n  BIT $1804\n  RTI\n", 0xC100)[0]
    d = drive(irq=irq, trace=True)
    labels = run_code(
        d,
        """
  SEI
  LDA #$40
  STA $180B
  LDA #$C0
  STA $180E
  LDA #$62
  STA $1804
  LDA #$00
  STA $1805
go: CLI
  LDX #0
loop: DEX
  BNE loop
  LDY #0
l2: DEY
  BNE l2
done: SEI
  RTS
""",
    )
    inst = d.take_trace()["inst"]
    span = np.ptp(inst["cycle"][np.isin(inst["pc"], [labels["go"], labels["done"]])])
    assert span > 2000 and abs(d.peek(IRQ_COUNT) - span / 0x64) < 2


def test_t2_one_shot_and_ifr_ier():
    d = drive()
    run_code(
        d,
        """
  SEI
  LDA #$20
  STA $1808
  LDA #$00
  STA $1809
  LDA #$A0
  STA $180E
wait: LDA $180D
  BPL wait
  STA $10
  LDA $1808
  LDA $180D
  STA $11
  LDA $180E
  STA $12
  RTS
""",
    )
    assert d.read(0x10, 3) == bytes([0xA0, 0x00, 0xA0])


def test_atn_edge_irqs_through_ca1_and_the_acknowledge_holds_data():
    irq = assemble(f"  INC ${IRQ_COUNT:02X}\n  LDA $1801\n  RTI\n", 0xC100)[0]
    d = drive(irq=irq, trace=True)
    d.write(
        CODE,
        assemble(
            "  LDA #$01\n  STA $180C\n  LDA #$82\n  STA $180E\n  CLI\nidle: JMP idle\n",
            CODE,
        )[0],
    )
    d.pc = CODE
    d.run(100)
    assert not d.host_lines["atn"] and d.lines["data"]
    d.set_lines(atn=True)
    d.run(100)
    assert d.peek(IRQ_COUNT) == 1
    assert not d.lines["atn"] and not d.lines["data"] and d.drive_lines["data"]
    assert d.host_lines["atn"]
    d.poke(0x1800, 0x10)
    assert d.lines["data"]
    d.set_lines(atn=False)
    d.run(100)
    assert not d.lines["data"] and d.peek(IRQ_COUNT) == 1
    d.poke(0x1800, 0x0A)
    d.run(10)
    assert not d.lines["clk"] and not d.lines["data"]
    assert d.peek(0x1800) & 0x85 == 0x05
    lines = d.take_trace()["lines"]
    both = 1 << ATN | 1 << DATA
    assert (lines["low"] & both == both).any()
    assert (np.diff(lines["cycle"].astype(np.int64)) >= 0).all()


def test_byte_ready_drives_so_through_bvc_loops():
    disk = Disk({(0, 36): header_track()})
    d = drive(disk=disk, trace=True)
    run_code(d, READ_AFTER_SYNC)
    assert gcr.gcr_decode(gcr.raw_bits(d.read(0x400, 10))) == HEADER
    inst = d.take_trace()["inst"]
    assert (inst["pc"] == RETURN_TRAP).sum() == 0 and len(inst) > 100


def test_soe_low_keeps_v_clear():
    d = drive(disk=Disk({(0, 36): header_track()}))
    d.poke(0x1C0C, 0xEC)
    d.write(
        CODE, assemble("  LDA #$04\n  STA $1C00\n  CLV\nw: BVC w\n  RTS\n", CODE)[0]
    )
    d.call(CODE)
    assert not d.run_until_halted(100_000)
    d.poke(0x1C0C, 0xEE)
    assert d.run_until_halted(10_000)


def test_sync_waits_on_pb7():
    wait = "  LDA #$04\n  STA $1C00\nsync: BIT $1C00\n  BMI sync\nend: BIT $1C00\n  BPL end\n  RTS\n"
    d = drive(disk=Disk({(0, 36): np.resize(gcr.raw_bits([0x55]), 8000)}))
    d.write(CODE, assemble(wait, CODE)[0])
    d.call(CODE)
    assert not d.run_until_halted(400_000)
    d = drive(disk=Disk({(0, 36): header_track()}))
    run_code(d, wait)


def test_stepper_moves_halftracks_and_bumps_at_track_zero():
    d = drive()
    step_in = "".join(f"  LDA #${p:02X}\n  STA $1C00\n" for p in (1, 2, 3, 0))
    run_code(d, step_in)
    assert d.halftrack == 40
    d.poke(0x1C00, 3)
    assert d.halftrack == 39
    for _ in range(30):
        for p in (2, 1, 0, 3):
            d.poke(0x1C00, p)
    assert d.halftrack < 4 and (d.halftrack + 2) & 3 == 3
    d.halftrack = 200
    assert d.halftrack == 84


def test_noise_reads_on_tracks_never_written():
    d = drive()
    d.write(CODE, assemble(READ_AFTER_SYNC, CODE)[0])
    d.call(CODE)
    d.run(300_000)
    assert d.disk().tracks == {}


WRITE = """
  LDA #$64
  STA $1C00
  LDA #$CE
  STA $1C0C
  LDA #$FF
  STA $1C03
  STA $1C01
  LDX #5
s: BVC s
  CLV
  DEX
  BNE s
  LDY #0
d: LDA data,Y
w: BVC w
  CLV
  STA $1C01
  INY
  CPY #8
  BNE d
t: BVC t
  CLV
t2: BVC t2
  LDA #$EE
  STA $1C0C
  LDA #$00
  STA $1C03
  RTS
data: .byte 52,54,b5,29,4b,7a,5e,55
"""


def test_write_mode_writes_at_the_selected_density():
    d = drive(disk=Disk({(0, 36): np.zeros(5000, np.uint8)}))
    run_code(d, WRITE)
    cells = d.disk().tracks[(0, 36)].cells
    assert len(cells) == gcr.track_cells(1)
    want = gcr.raw_bits(bytes([0xFF] * 5) + bytes.fromhex("5254b5294b7a5e55"))
    ring = np.concatenate((cells, cells[: len(want)]))
    windows = np.lib.stride_tricks.sliding_window_view(ring, len(want))
    hits = np.flatnonzero((windows == want).all(1))
    assert len(hits) == 1
    d.write(CODE + 0x80, assemble(READ_AFTER_SYNC, CODE + 0x80)[0])
    d.call(CODE + 0x80)
    assert d.run_until_halted(400_000)
    assert d.read(0x400, 8) == bytes.fromhex("5254b5294b7a5e55")


def test_write_protect_reads_on_pb4():
    assert drive(disk=Disk(write_protect=True)).peek(0x1C00) & 0x10 == 0
    assert drive(disk=Disk()).peek(0x1C00) & 0x10


def test_save_load_round_trips_and_replays():
    d = drive(disk=Disk({(0, 36): header_track()}))
    d.write(CODE, assemble(READ_AFTER_SYNC, CODE)[0])
    d.call(CODE)
    d.run(3000)
    d.set_lines(clk=True)
    mid = d.save()
    d.run(200_000)
    end = (d.save(), d.read(0x400, 10), d.cycles, d.halted)
    e = drive(disk=Disk({(0, 36): header_track()}))
    e.load(mid)
    assert e.save() == mid and e.host_lines["clk"]
    e.run(200_000)
    assert (e.save(), e.read(0x400, 10), e.cycles, e.halted) == end
    with pytest.raises(RuntimeError):
        e.load(mid[:50])


def test_reset_restarts_from_the_vector_keeping_time():
    d = drive()
    d.run(1000)
    t = d.cycles
    d.poke(0x180E, 0xC0)
    d.reset()
    assert d.pc == 0xC000 and d.cycles == t and d.peek(0x180E) == 0x80
    assert d.peek(0x1C02) == 0 and not d.halted


def cia_drive(**kw):
    d = drive("1571", **kw)
    d.poke(0x1803, 0x26)
    return d


def test_1571_cia_shifts_out_on_srq_and_data():
    d = cia_drive(trace=True)
    d.poke(0x1801, 0x02)
    run_code(
        d,
        """
  LDA #$01
  STA $4004
  LDA #$00
  STA $4005
  LDA #$51
  STA $400E
  LDA #$A5
  STA $400C
w: LDA $400D
  AND #$08
  BEQ w
  RTS
""",
    )
    lines = d.take_trace()["lines"]
    srq = lines["low"] >> SRQ & 1
    falls = np.flatnonzero(np.diff(srq.astype(np.int8)) == 1) + 1
    assert len(falls) == 8
    bits = [1 - (lines["low"][i] >> DATA & 1) for i in falls]
    assert bits == [1, 0, 1, 0, 0, 1, 0, 1]


def test_1571_cia_shifts_in_on_host_srq_edges():
    d = cia_drive()
    d.poke(0x1801, 0x00)
    for bit in (0, 1, 1, 0, 1, 0, 0, 1):
        d.set_lines(data=not bit, srq=True)
        d.run(20)
        d.set_lines(srq=False)
        d.run(20)
    assert d.peek(0x400C) == 0x69 and d.peek(0x400D) & 0x08


def test_1571_wd1770_status_index_and_track0_side():
    disk = Disk({(1, 36): header_track()})
    d = cia_drive(disk=disk)
    seen = 0
    d.poke(0x1C00, 0x04)
    for _ in range(400):
        d.run(600)
        seen |= d.peek(0x2000)
    assert seen & 0x02
    d.poke(0x2000, 0x80)
    assert d.peek(0x2000) & 1 and d.peek(0x3FFC) & 1
    d.poke(0x2000, 0xD0)
    assert not d.peek(0x2000) & 1
    d.poke(0x2003, 9)
    d.poke(0x2000, 0x18)
    assert d.peek(0x2001) == 9
    d.poke(0x1801, 0x04)
    run_code(d, READ_AFTER_SYNC)
    assert d.peek(0x1801) & 0x01
    d.halftrack = 4
    assert not d.peek(0x1801) & 0x01


def test_lines_report_each_line_and_clk_follows_pb3():
    d = drive()
    d.set_lines(srq=True, reset=True)
    assert d.lines == {
        "atn": True,
        "clk": True,
        "data": True,
        "srq": False,
        "reset": False,
    }
    d.poke(0x1800, 0x08)
    assert not d.lines["clk"] and d.peek(0x1800) & 0x04
    assert CLK == 1


def test_gcr_round_trip_and_disk_layout():
    data = bytes(range(256))
    block = gcr.data_block(data)
    assert gcr.gcr_decode(gcr.gcr_bits(block)) == block and len(block) == 260
    with pytest.raises(ValueError):
        gcr.data_block(b"")
    with pytest.raises(ValueError):
        gcr.gcr_decode(np.zeros(10, np.uint8))
    tracks = gcr.disk_1541({"A": b"\x01\x08" + bytes(600)}, name="NAME", id="XY")
    assert sorted(tracks) == [(0, 2 * t) for t in range(1, 36)]
    assert all(len(c) == gcr.track_cells(h // 2) for (_, h), c in tracks.items())
    with pytest.raises(ValueError, match="overflows"):
        gcr.track_bits(1, [bytes(256)] * 30, b"01")
    many = {f"F{i}": b"\x01\x08" for i in range(9)}
    assert len(gcr.disk_1541(many)) == 35


@pytest.fixture(scope="session", name="dos")
def fixture_dos():
    """``{model: ROM}`` of the real DOS ROMs; skips only when their mirror is unreachable."""
    try:
        return {m: roms.drive_rom(m) for m in ("1541", "1571")}
    except roms.RomFetchError as e:
        try:
            socket.getaddrinfo(urlparse(roms.DRIVE_ROM_MIRROR).hostname, 443)
        except OSError:
            pytest.skip(f"drive ROMs unavailable offline ({e})")
        raise


IDLE = range(0xEBFF, 0xECA0)


@pytest.mark.roms
@pytest.mark.parametrize("model,unit", [("1541", 8), ("1541", 9), ("1571", 10)])
def test_dos_boots_to_its_idle_loop(dos, model, unit):
    d = Drive(model, unit=unit, rom=dos[model])
    pcs = set()
    for _ in range(30):
        d.run(100_000)
        pcs.add(d.pc)
    assert d.read(0x77, 2) == bytes([0x20 + unit, 0x40 + unit])
    assert pcs & set(IDLE)
    assert all(d.lines[n] for n in ("atn", "clk", "data"))


@pytest.mark.roms
def test_dos_jobs_seek_and_read_a_gcr_disk(dos):
    prg = b"\x01\x08" + bytes(range(200))
    d = Drive(
        "1541", rom=dos["1541"], disk=Disk(gcr.disk_1541({"HELLO": prg}, "DISK", "AB"))
    )
    d.run(1_500_000)

    def job(code, track, sector):
        d.write(6, bytes([track, sector]))
        d.poke(0, code)
        for _ in range(300):
            d.run(10_000)
            if not d.peek(0) & 0x80:
                break
        return d.peek(0)

    assert job(0xB0, 18, 0) == 1 and d.read(0x12, 2) == b"AB"
    assert job(0x80, 18, 0) == 1 and d.read(0x390, 4) == b"DISK"
    assert job(0x80, 18, 1) == 1 and d.read(0x305, 5) == b"HELLO"
    track, sector = d.read(0x303, 2)
    assert job(0x80, track, sector) == 1 and d.read(0x302, 202) == prg
    assert d.halftrack == 2 * track
