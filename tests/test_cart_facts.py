"""Free-running cartridge code and data captured against an original reset ROM."""

from deity_informant_evidence.trace import Facts
from progs import assemble

from vagrant_moses import cartridge as crt
from vagrant_moses import freerun
from vagrant_moses.machine import Machine

_RESET = {0xE000: bytes(0x1FFC) + b"\x09\x80\x09\x80"}
_ENTRY = 0x8009


def _chip(bank, code, value, addr=0x8000):
    rom = bytearray(8192)
    rom[9 : 9 + len(code)] = code
    rom[0x100] = value
    return crt.Chip(crt.ROM, bank, addr, bytes(rom))


def test_magic_desk():
    switch, _ = assemble("""
.org $8009
  LDA $8100
  STA $0400
  LDA #$02
  STA $DE00
""")
    second, _ = assemble("""
.org $8009
  LDA $8100
  STA $0401
idle:
  JMP idle
.org $8014
  JMP $8009
""")
    chips = tuple(
        _chip(bank, (second if bank == 2 else switch)[_ENTRY:0x8017], 0x30 + bank)
        for bank in range(4)
    )
    cart = crt.Cartridge(crt.MAGIC_DESK, 0, 1, "BANKS", chips)
    m = Machine(roms=_RESET)
    facts = freerun.observe(m, _RESET, 200, cartridge=cart)
    assert facts.writes[0x400] == [0x30] and facts.writes[0x401] == [0x32]
    assert facts.banks[_ENTRY] == [0x4F, 0x14F]
    assert facts.for_bank(0x4F).accesses[_ENTRY + 3, True] == [0x400]
    assert facts.for_bank(0x14F).accesses[_ENTRY + 3, True] == [0x401]
    assert facts.cart_reads == {(_ENTRY, 0): [0x8100], (_ENTRY, 2): [0x8100]}
    assert not m.watchpoints()
    assert Facts.loads(facts.dumps()) == facts
    extended = facts.union(Facts(cart_reads={(_ENTRY, 2): [0x8101]}))
    assert extended.cart_reads[(_ENTRY, 2)] == [0x8100, 0x8101]


def test_normal_romh():
    code = bytes.fromhex("ad 00 a1 8d 00 04 4c 0f 80")
    cart = crt.Cartridge(
        crt.NORMAL, 0, 0, "HIGH", (_chip(0, code, 1), _chip(0, b"", 0x4D, 0xA000))
    )
    facts = freerun.run(b"", None, 1, (), _RESET, cartridge=crt.write_crt(cart))
    assert facts.writes[0x400] == [0x4D]
    assert facts.banks[_ENTRY] == [0x5F]
    assert facts.cart_reads == {(_ENTRY, 0): [0xA100]}


def test_disabled_cartridge_reads_ram():
    image, labels = assemble("""
.org $C000
  LDA #$80
  STA $DE00
read:
  LDA $8100
  STA $0400
idle:
  JMP idle
""")
    cart = crt.Cartridge(crt.MAGIC_DESK, 0, 1, "OFF", (_chip(0, b"\x4c\x00\xc0", 42),))
    m = Machine(roms=_RESET)
    m.ram[0x8100] = 0x11
    m.ram[0xC000:0xC010] = bytes(image[0xC000:0xC010])
    facts = freerun.observe(m, _RESET, 100, cartridge=cart)
    assert facts.writes[0x400] == [0x11]
    assert facts.banks[labels["read"]] == [0x47]
    assert not facts.cart_reads


def test_cartridge_replay_and_resume():
    code = bytes.fromhex("ad 00 81 8d 00 04 4c 0f 80")
    cart = crt.Cartridge(crt.NORMAL, 0, 1, "LOW", (_chip(0, code, 0x4D),))
    opts = {"roms": _RESET, "cartridge": cart}
    stages, end = freerun.stages(b"", None, 1, end=True, **opts)
    assert stages[0].pc == _ENTRY and stages[0].facts.cart_reads == {
        (_ENTRY, 0): [0x8100]
    }
    assert end.cart_state["mode"] == "8k"
    assert 0x400 in freerun.where([end], 0x4D)[0]
    writers = freerun.who_writes(b"", None, 1, 0x400, **opts)
    assert writers.last[0x400]["pc"] == _ENTRY + 3
    image = bytearray(65536)
    image[0xC000:0xC009] = code
    regs = {"pc": 0xC000}
    facts = freerun.resume(image, regs, 1, **opts)
    assert facts.cart_reads == {(0xC000, 0): [0x8100]}
    (state,) = freerun.states(image, regs, 1, **opts)
    assert state.ram[0x400] == 0x4D


def test_switch_edge():
    first = bytes.fromhex("a9 01 8d 00 de")
    second = bytes.fromhex("00 00 4c 14 80 ad 00 81 4c 0b 80 4c 14 80")
    chips = (_chip(0, first, 0), _chip(1, second, 42))
    cart = crt.Cartridge(crt.MAGIC_DESK, 0, 1, "SWITCH", chips)
    facts = freerun.observe(Machine(roms=_RESET), _RESET, 100, cartridge=cart)
    a, b = 0x4F, 0xCF
    edge = (0x800B, a, 0x800E, b)
    assert edge in facts.bank_edges
    assert edge in facts.for_bank(a).bank_edges
    assert facts.for_bank(a).io_beams[0x800B, 0xDE00, "write"]
    assert facts.for_bank(b).fetches[0x800B] == [0x4C]
    assert not facts.for_bank(b).io_beams
    assert (0x800B, 0x800E) not in facts.for_bank(b).edges
    assert facts.for_bank(a).accesses == {(0x800B, True): [0xDE00]}
    assert facts.for_bank(b).accesses == {(0x800E, False): [0x8100]}
    assert facts.for_bank(b).fetches[0x800E] == [0xAD]
    assert Facts.loads(facts.dumps()).union(facts) == facts


def test_copies_from_each_bank():
    """One loop copies the same window addresses of two banks and switches the bank back
    between each load and store: the copy keeps the bank it was loaded from."""
    image, labels = assemble("""
.org $8009
  LDX #$00
fetch:
  LDA code,X
  STA $0400,X
  INX
  CPX #$40
  BNE fetch
  JMP $0400
code:
""")
    loop, at = assemble("""
.org $0400
  LDY #$01
  JSR $0410
  LDY #$02
  JSR $0410
spin:
  JMP spin
.org $0410
  LDX #$03
next:
  STY $DE00
  LDA $8100,X
  PHA
  LDA #$00
  STA $DE00
  PLA
store:
  STA $0500,X
  DEX
  BPL next
  RTS
""")
    first = bytes(image[_ENTRY : labels["code"]]) + bytes(loop[0x400:0x440])
    chips = tuple(_chip(bank, first if not bank else b"", bank) for bank in range(3))
    cart = crt.Cartridge(crt.MAGIC_DESK, 0, 1, "COPY", chips)
    facts = freerun.observe(Machine(roms=_RESET), _RESET, 3000, cartridge=cart)
    rows = [[0x500, 0x8100, 4, False]]
    assert facts.cart_copies == {
        (labels["fetch"] + 3, 0): [[0x400, labels["code"], 0x40, False]],
        (at["store"], 1): rows,
        (at["store"], 2): rows,
    }
    assert facts.copy_pcs[at["store"], 0x4F] == rows and rows[0] in facts.copies
    assert Facts.loads(facts.dumps()) == facts


def test_shared_io_site():
    image, labels = assemble("""
.org $8009
border:
  STA $D020
  LDA #$01
  STA $DE00
  JMP border
""")
    idle, _ = assemble("""
.org $8009
  STA $D020
idle:
  JMP idle
.org $8011
  JMP $8009
""")
    chips = tuple(
        _chip(b, code[_ENTRY:0x8014], 0) for b, code in enumerate((image, idle))
    )
    cart = crt.Cartridge(crt.MAGIC_DESK, 0, 1, "SHARED", chips)
    facts = freerun.observe(Machine(roms=_RESET), _RESET, 100, cartridge=cart)
    site = labels["border"], 0xD020, "write"
    first, second = facts.io_beams[site]
    for trace in (facts, Facts.loads(facts.dumps()).union(facts)):
        assert trace.for_bank(0x4F).io_beams[site] == [first]
        assert trace.for_bank(0xCF).io_beams[site] == [second]


def test_frame_host_cart():
    cart = crt.Cartridge(
        crt.NORMAL, 0, 1, "START", (_chip(0, bytes.fromhex("ee 00 04 4c 09 80"), 0),)
    )
    m = freerun.start(Machine(roms=_RESET), _RESET, cartridge=cart)
    ref = m.clone()
    marks = []
    host = freerun.FrameHost(m, mark=lambda n, c: marks.append((n, c)))
    batches = []
    host.run_frames(2, accesses=lambda _, rows, events, log: batches.append(events))
    assert any(0x400 in batch["addr"] for batch in batches)
    assert not m.access_armed and not m.history_armed
    old = freerun._Host(ref, None, None, [])
    old.arm()
    for n in (1, 2):
        old.go(ref.cycle + freerun.frame_cycles())
        assert marks[n - 1] == (n, ref.cycle)
    assert ref.digest() == m.digest()
