import pytest

from vagrant_moses import kernal, memmap, regnames
from vagrant_moses.regnames import DEVICES, lookup


def canonical_registers(device):
    """Every (address, name, index) a device defines, group fields expanded."""
    out = [(e.addr + i, e.name, None) for e in device.entries for i in range(e.width)]
    for g in device.groups:
        for k in range(g.count):
            for i, f in enumerate(g.fields):
                out.append((g.base + k * g.stride + i, f, k))
    return out


def all_registers():
    return [r for d in DEVICES.values() for r in canonical_registers(d)]


def test_no_name_or_address_collides():
    regs = all_registers()
    names = [n for _, n, k in regs if k is None or k == 0]
    assert len(names) == len(set(names))
    addrs = [a for a, _, _ in regs]
    assert len(addrs) == len(set(addrs))
    for dev in DEVICES.values():
        assert all(n.startswith(dev.name + "_") for n in regnames.device_names(dev))


@pytest.mark.parametrize("addr,name,index", all_registers())
def test_every_register_resolves_to_itself(addr, name, index):
    assert lookup(addr) == regnames.Register(name, index, addr)


def test_register_counts():
    counts = {n: len(canonical_registers(d)) for n, d in DEVICES.items()}
    assert counts == {"SID": 29, "VIC": 47, "CIA1": 16, "CIA2": 16}


def test_sid_group_expansion():
    (g,) = regnames.SID.groups
    assert (g.base, g.stride, g.count) == (0xD400, 7, 3)
    assert g.fields[4] == "SID_V_CTRL"
    assert lookup(0xD404).index == 0
    assert lookup(0xD40B) == regnames.Register("SID_V_CTRL", 1, 0xD40B)
    assert lookup(0xD412) == regnames.Register("SID_V_CTRL", 2, 0xD412)
    assert lookup(0xD414).name == "SID_V_SR"


def test_sid_value_parts_across_voices_and_mirrors():
    expected = {
        0x15: ("SID_FC", 11, 0, 0x07),
        0x16: ("SID_FC", 11, 3, 0xFF),
    }
    for base in (0, 7, 14):
        expected[base] = ("SID_V_FREQ", 16, 0, 0xFF)
        expected[base + 1] = ("SID_V_FREQ", 16, 8, 0xFF)
        expected[base + 2] = ("SID_V_PW", 12, 0, 0xFF)
        expected[base + 3] = ("SID_V_PW", 12, 8, 0x0F)
    for addr in range(0xD400, 0xD800):
        assert regnames.value_part(addr) == expected.get(addr % 32)


@pytest.mark.parametrize(
    "base,low,high,expected",
    [
        (0xD400, 0x23, 0xF1, 0xF123),
        (0xD409, 0x23, 0xF1, 0x123),
        (0xD415, 0xFA, 0x81, 0x40A),
    ],
)
def test_sid_value_packing(base, low, high, expected):
    lo = regnames.value_part(base)
    hi = regnames.value_part(base + 1)
    assert isinstance(lo, regnames.ValuePart)
    assert lo.name == hi.name and lo.width == hi.width
    bits = (lo.mask << lo.shift) | (hi.mask << hi.shift)
    assert bits == (1 << lo.width) - 1
    assert ((high & hi.mask) << hi.shift) | ((low & lo.mask) << lo.shift) == expected


def test_unrelated_bytes_have_no_sid_value_part():
    for addr in (-1, 0x0000, 0xD000, 0xD3FF, 0xD800, 0xDC04, 0xDD05, 0x1D400):
        assert regnames.value_part(addr) is None


def test_sid_singles():
    assert lookup(0xD415).name == "SID_FC_LO"
    assert lookup(0xD418).name == "SID_MODE_VOL"
    assert [lookup(a).name for a in range(0xD419, 0xD41D)] == [
        "SID_POTX",
        "SID_POTY",
        "SID_OSC3",
        "SID_ENV3",
    ]
    assert regnames.SID.entries[-4].addr == memmap.SID_POTX


def test_sid_unnamed_tail():
    assert [lookup(a) for a in range(0xD41D, 0xD420)] == [None] * 3
    assert lookup(0xD7FF) is None


@pytest.mark.parametrize(
    "span,stride",
    [((0xD400, 0xD7FF), 0x20), ((0xD000, 0xD3FF), 0x40)]
    + [((0xDC00, 0xDCFF), 0x10), ((0xDD00, 0xDDFF), 0x10)],
)
def test_every_mirror_resolves_to_canonical(span, stride):
    base = span[0]
    seen = 0
    for addr in range(span[0], span[1] + 1):
        got = lookup(addr)
        canon = base + (addr - base) % stride
        assert got == lookup(canon)
        if got:
            assert got.canonical == canon
            seen += 1
    assert seen > 0


def test_mirror_windows_match_memmap():
    for addr in range(0xD000, 0xE000):
        want = memmap.io_register(addr)
        got = lookup(addr)
        if got is not None:
            assert got.canonical == want


def test_outside_devices_is_none():
    for addr in (0x0000, 0xCFFF, 0xD800, 0xDBFF, 0xDE00, 0xDF00, 0xFFFF):
        assert lookup(addr) is None


def test_known_names():
    assert lookup(0xD011).name == "VIC_SCROLY"
    assert lookup(0xD012).name == "VIC_RASTER"
    assert lookup(0xD019).name == "VIC_VICIRQ"
    assert lookup(0xD01A).name == "VIC_IRQMSK"
    assert lookup(0xD020).name == "VIC_EXTCOL"
    assert lookup(0xD021).name == "VIC_BGCOL0"
    assert lookup(0xD02E).name == "VIC_SP7COL"
    assert lookup(0xD02F) is None
    assert lookup(0xD3C0).name == "VIC_SP0X"
    assert lookup(0xDC0D).name == "CIA1_ICR"
    assert lookup(0xDD0E).name == "CIA2_CRA"
    assert lookup(0xDDFF).name == "CIA2_CRB"
    assert lookup(0xD5E4) == regnames.Register("SID_V_CTRL", 0, 0xD404)


def test_cia_order_matches_memmap():
    for dev, base in ((regnames.CIA1, 0xDC00), (regnames.CIA2, 0xDD00)):
        by_addr = {e.addr - base: e.name.split("_")[1] for e in dev.entries}
        assert by_addr[memmap.ICR] == "ICR"
        assert by_addr[memmap.TA_LO] == "TALO"
        assert by_addr[memmap.TB_HI] == "TBHI"
        assert by_addr[memmap.TOD_HR] == "TODHR"
        assert by_addr[memmap.CRB] == "CRB"


#: Each drive's register files: (prefix, base, names, last address of its window).
DRIVE_CHIPS = {
    "1541": [("VIA1_", 0x1800, regnames.VIA_NAMES, 0x1BFF)]
    + [("VIA2_", 0x1C00, regnames.VIA_NAMES, 0x1FFF)],
    "1571": [("VIA1_", 0x1800, regnames.VIA_NAMES, 0x1BFF)]
    + [
        ("VIA2_", 0x1C00, regnames.VIA_NAMES, 0x1FFF),
        ("WD_", 0x2000, "STATUS TRACK SECTOR DATA", 0x3FFF),
    ]
    + [("CIA_", 0x4000, regnames.CIA_NAMES, 0x400F)],
    "1581": [("CIA_", 0x4000, regnames.CIA_NAMES, 0x5FFF)]
    + [("WD_", 0x6000, "STATUS TRACK SECTOR DATA", 0x7FFF)],
}


@pytest.mark.parametrize("drive", sorted(DRIVE_CHIPS))
def test_drive_chips_name_every_address_of_their_window(drive):
    for prefix, base, names, last in DRIVE_CHIPS[drive]:
        names = names.split()
        assert len(names) == 4 or len(names) == 16
        for addr in range(base - 1, last + 2):
            got = lookup(addr, drive)
            if base <= addr <= last:
                canon = base + (addr - base) % len(names)
                assert got == regnames.Register(
                    prefix + names[canon - base], None, canon
                )
            elif got is not None:
                assert not got.name.startswith(prefix), hex(addr)


def test_drive_via_register_order():
    assert lookup(0x1C00, "1541") == regnames.Register("VIA2_PB", None, 0x1C00)
    assert lookup(0x1C0D, "1541").name == "VIA2_IFR"
    assert lookup(0x1C1E, "1541") == regnames.Register("VIA2_IER", None, 0x1C0E)
    assert lookup(0x180F, "1571").name == "VIA1_PANH"
    assert lookup(0x400D, "1581").name == "CIA_ICR"
    assert lookup(0x1800, "1581") is None and lookup(0x2000, "1541") is None
    assert lookup(0x5FFD, "1581") == regnames.Register("CIA_ICR", None, 0x400D)
    assert lookup(0x7FFF, "1581") == regnames.Register("WD_DATA", None, 0x6003)
    assert lookup(0x3FFF, "1581") is None and lookup(0x8000, "1581") is None
    assert lookup(0x7C01, "1541") == regnames.Register("VIA2_PA", None, 0x1C01)
    assert (
        lookup(0x3805, "1541").name == "VIA1_T1CH"
        and lookup(0x3805, "1571").name == "WD_TRACK"
    )
    assert lookup(0x3FFD, "1571") == regnames.Register("WD_TRACK", None, 0x2001)


@pytest.mark.parametrize("drive", ["1541", "1571"])
def test_dos_job_queue(drive):
    for k in range(6):
        assert lookup(k, drive) == regnames.Register(f"JOB{k}", None, k)
        assert lookup(6 + 2 * k, drive).name == f"TRACK{k}"
        assert lookup(7 + 2 * k, drive).name == f"SECTOR{k}"
    assert lookup(0x12, drive) is None
    for k in range(5):
        for off in (0, 0x80, 0xFF):
            base = 0x300 + 0x100 * k
            assert lookup(base + off, drive) == regnames.Register(f"BUF{k}", None, base)
    assert lookup(0x2FF, drive) is None and lookup(0x800, drive) is None
    assert lookup(0, "1581") is None


def test_symbols():
    c64 = regnames.symbols()
    assert c64["VIC_EXTCOL"] == 0xD020 and c64["CIA2_ICR"] == 0xDD0D
    assert c64["SID_V_CTRL0"] == 0xD404 and c64["SID_V_CTRL2"] == 0xD412
    assert len(c64) == len(all_registers())
    assert all(lookup(a).canonical == a for a in c64.values())
    drive = regnames.symbols("1571")
    assert (
        drive["WD_DATA"] == 0x2003
        and drive["CIA_CRB"] == 0x400F
        and drive["BUF4"] == 0x700
    )
    assert drive["SECTOR5"] == 0x11 and drive["VIA2_PANH"] == 0x1C0F
    assert all(lookup(a, "1571").name == n for n, a in drive.items())
    assert set(regnames.symbols("1581")) == {
        "CIA_" + n for n in regnames.CIA_NAMES.split()
    } | {"WD_" + n for n in regnames.WD1770_NAMES.split()}


@pytest.mark.parametrize(
    "addr,value,text",
    [
        (0x0001, 0x37, "BASIC in, KERNAL in, I/O in, cas motor off"),
        (0x0001, 0x00, "BASIC out, KERNAL out, char ROM in"),
        (0xD011, 0x9B, "RST8, ECM off, text, DEN, 25 rows, yscroll=3"),
        (0xD056, 0x37, "RES, MCM, 38 cols, xscroll=7"),
        (0xD015, 0x81, "sprites on: 0/7"),
        (0xD015, 0x00, "sprites on: none"),
        (0xD018, 0x17, "matrix=$0400, char=$1800"),
        (0xD01A, 0x05, "enable raster/sprite-sprite coll"),
        (0xD019, 0xF0, "enable none"),
        (0xD412, 0x59, "TRI+PUL GATE TEST"),
        (0xD5E4, 0x06, "wave off SYNC RING"),
        (0xD418, 0x9F, "vol=15, LP, V3 mute"),
        (0xDC0D, 0x7F, "disable TA/TB/TOD/SP/FLAG"),
        (0xDDFD, 0x80, "enable (no sources)"),
        (0xDC0E, 0x91, "start TA, continuous, force load, count φ2, TOD 50Hz"),
        (
            0xDD1F,
            0xEA,
            "stop TB, PB7 out, one-shot, count TA underflow & CNT, TOD-alarm-set mode",
        ),
    ],
)
def test_describe(addr, value, text):
    assert regnames.describe(addr, value) == text


def test_describe_only_what_has_a_description():
    """Every value of a described register has a text, wherever it is mirrored."""
    described = {a for a in range(0x10000) if regnames.describe(a, 0) is not None}
    names = {lookup(a).name for a in described - {memmap.CPU_PORT}}
    assert len(names) == 14 and "VIC_EXTCOL" not in names
    for addr in described - {memmap.CPU_PORT}:
        assert lookup(addr).canonical in described
        assert regnames.describe(addr, 0xA5) == regnames.describe(
            lookup(addr).canonical, 0xA5
        )
    for name in names:
        addr = next(a for a in described if a > 1 and lookup(a).name == name)
        assert all(regnames.describe(addr, value) for value in range(256))


def test_names_give_each_address_one_unique_name():
    names = regnames.names(sids={0xD400: "SID", 0xDE00: "SID2"})
    assert len(set(names.values())) == len(names) and list(names) == sorted(names)
    assert all(name.isidentifier() for name in names.values())
    assert {n: a for a, n in names.items()}.items() >= regnames.symbols().items()
    second = {a - 0x0A00: n for a, n in names.items() if 0xDE00 <= a < 0xDE20}
    first = {a: n for a, n in names.items() if 0xD400 <= a < 0xD420}
    assert len(second) == 29
    assert {a: n.replace("SID2_", "SID_") for a, n in second.items()} == first
    assert set(regnames.names(sids={})) == set(names) - set(first) - {
        a + 0x0A00 for a in second
    }


@pytest.mark.parametrize(
    "addr,name",
    [
        (0x0000, "CPU_DDR"),
        (0x0001, "CPU_PORT"),
        (0x002B, "TXTTAB"),
        (0x002C, "TXTTAB_HI"),
        (0x007A, "TXTPTR"),
        (0x0090, "STATUS"),
        (0x00AE, "EAL"),
        (0x00C6, "NDX"),
        (0x00FB, "FREKZP"),
        (0x0277, "KEYD"),
        (0x0278, None),
        (0x0286, "COLOR"),
        (0x02A6, "PALNTS"),
        (0x0314, "CINV"),
        (0x0315, "CINV_HI"),
        (0x033C, "TBUFFR"),
        (0x0400, "SCREEN_RAM"),
        (0x07C0, "LINZ24"),
        (0xD020, "VIC_EXTCOL"),
        (0xD800, "COLOUR_RAM"),
        (0xE544, "KERNAL_CLSR"),
        (0xFDF9, "KERNAL_SETNAM"),
        (0xFFBD, "SETNAM"),
        (0xFFFF, "CPU_IRQ_VECTOR_HI"),
    ],
)
def test_names(addr, name):
    assert regnames.names().get(addr) == name


def test_names_of_a_rom_are_optional():
    names = regnames.names()
    assert names[0xA437] == "BASIC_ERROR"
    bare = regnames.names(roms=())
    assert max(set(bare) - set(range(0xFFFA, 0x10000))) == memmap.CIA2_LAST
    assert regnames.names(roms=("kernal",)) == {
        a: n for a, n in names.items() if not n.startswith("BASIC_")
    }


def test_ram_cells_hold_the_library_s_pointers():
    for name in ("TXTTAB", "VARTAB", "ARYTAB", "STREND", "SAL", "EAL", "PALNTS"):
        assert memmap.RAM_CELLS[name][0] == getattr(memmap, name)
    for name in ("FRETOP", "MEMSIZ", "KEYD", "NDX"):
        assert memmap.RAM_CELLS[name][0] == getattr(kernal, name)
    spans = sorted(memmap.RAM_CELLS.values())
    assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))


@pytest.mark.parametrize(
    "addr,byte,expected",
    [
        (0xD417, 0xA5, {"SID_RESONANCE": 0xA0, "SID_FILTER_ROUTING": 5}),
        (0xD418, 0xC9, {"SID_VOICE3_OFF": 128, "SID_FILTER_MODE": 64, "SID_VOLUME": 9}),
        (0xD405, 0x43, {"SID_V_ATTACK": 64, "SID_V_DECAY": 3}),
        (0xD40D, 0x35, {"SID_V_SUSTAIN": 48, "SID_V_RELEASE": 5}),
        (
            0xD412,
            0x29,
            {
                "SID_V_GATE": 1,
                "SID_V_SYNC": 0,
                "SID_V_RING_MOD": 0,
                "SID_V_TEST": 8,
                "SID_V_WAVEFORM": 32,
            },
        ),
    ],
)
def test_packed_register_bits(addr, byte, expected):
    for mirror in range(addr, 0xD800, 32):
        fields = regnames.bit_fields(mirror)
        assert {f.name: byte & f.mask for f in fields} == expected
        assert sum(f.mask.bit_count() for f in fields) == 8
        assert sum(f.mask for f in fields) == 255


def test_unpacked_registers():
    for addr in (0xD400, 0xD416, 0xD419, 0xDC00, 0xFFFF):
        assert regnames.bit_fields(addr) == ()
