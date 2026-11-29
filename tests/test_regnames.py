import pytest

from vagrant_moses import memmap, regnames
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
