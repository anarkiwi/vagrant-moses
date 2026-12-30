"""Test-only reference for vagrant_moses.freerun's facts: the two-pass observation the native
trace facts replaced, with its own opcode table, a pass trapping memory sites for
opcodes and data addresses, a decode hook for what each mapping ran, and interrupt entries
named from the hardware vectors."""

from collections import defaultdict

import numpy as np
from deity_informant_evidence.trace import Facts
from deity_informant_6502.isa import (
    MEM_MODES,
    MODE_LEN,
    OPCODES,
    is_read,
    is_rmw,
    is_store,
)
from deity_informant_6502.opcodes import addresses

from vagrant_moses import freerun
from vagrant_moses import memmap as mm
from vagrant_moses import smc

_FORMS = ("zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy", "ind")
_REG = {"STA": 1, "STX": 2, "STY": 3, "SAX": 4}
_PUSHES = {"PHA": 1, "PHP": 1, "JSR": 2, "BRK": 3}
_INDEX = {"zp": None, "zpx": "x", "zpy": "y", "abs": None, "absx": "x", "absy": "y"}
_STATIC = ("zp", "abs")
_VECTORS = {"nmi": mm.CPU_NMI_VECTOR, "irq": mm.CPU_IRQ_VECTOR}


def trace_table():
    """The opcode table before vagrant_moses.smc.trace_table: the same, but the
    undocumented ``NOP`` with an operand has no read bit."""
    t = np.zeros(256, "<u2")
    for op, (mn, mode) in OPCODES.items():
        data = mode in MEM_MODES and mn not in ("JSR", "JMP")
        read = data and (is_read(op) or is_rmw(op))
        store = data and (is_store(op) or is_rmw(op))
        flags = read << 4 | store << 5 | _REG.get(mn, 0) << 6 | _PUSHES.get(mn, 0) << 9
        if flags or mode == "ind":
            t[op] = flags | (_FORMS.index(mode) + 1 if mode in _FORMS else 0)
    return t.tobytes()


def _access(out, pc, op, addr):
    if is_read(op) or is_rmw(op):
        out[(pc, False)].add(addr)
    if is_store(op) or is_rmw(op):
        out[(pc, True)].add(addr)


class SiteHost(freerun._Host):  # pylint: disable=protected-access
    """The trapping pass: each trapped site's opcode and data address."""

    def setup(self, sites, stored):
        """Trap ``sites``; ``stored`` is every value each address was stored."""
        self.fetches = defaultdict(set)
        self.accesses = defaultdict(set)
        self.stored = stored
        self.arm(sites)

    def _site(self, mc, pc):
        op = mc[pc]
        self.fetches[pc].add(op)
        mn, mode = OPCODES[op]
        if mode not in MEM_MODES or mn in ("JSR", "JMP") or mode in _STATIC:
            self._settle(mc, pc, mode)
        if mode not in MEM_MODES or mn in ("JSR", "JMP"):
            return
        r = mc.mpu
        lo = mc[(pc + 1) & 0xFFFF]
        if mode in _INDEX:
            index = 0 if _INDEX[mode] is None else getattr(r, _INDEX[mode])
            zp = mode.startswith("zp")
            base = lo if zp else lo | mc[(pc + 2) & 0xFFFF] << 8
            addr = (base + index) & (0xFF if zp else 0xFFFF)
        else:
            zp = (lo + r.x) & 0xFF if mode == "indx" else lo
            ptr = mc[zp] | mc[(zp + 1) & 0xFF] << 8
            addr = (ptr + r.y) & 0xFFFF if mode == "indy" else ptr
        _access(self.accesses, pc, op, addr)

    def _settle(self, mc, pc, mode):
        for k in range(MODE_LEN[mode]):
            a = (pc + k) & 0xFFFF
            if not self.stored.get(a, set()) <= {mc[a]}:
                return
        self.sites.discard(pc)
        self._rearm(mc)


class DecodeHost(freerun._Host):  # pylint: disable=protected-access
    """The pass whose decode hook pairs each instruction with the mapping it is decoded under."""

    def setup(self, table):
        self.table = np.frombuffer(table, "<u2").tolist()
        self.edges = set()
        self.fetches = defaultdict(set)
        self.accesses = defaultdict(set)
        self.previous = None
        self.m.set_decode_hook(self.decode)

    def _phase(self, mc, phase, sp=0):
        super()._phase(mc, phase, sp)
        if phase == smc.Tracer.CALL:
            self.decode(mc)

    def decode(self, mc):
        if not self.phased or not self.phased[-1][1]:
            return
        r = mc.mpu
        pc, mapping = r.pc, (mc.port_data | ~mc.port_dir) & 7
        if pc == self.idle:
            self.previous = None
            return
        if self.previous is not None:
            *site, cycle, phase = self.previous
            if phase == len(self.phased) and cycle != mc.cycle:
                self.edges.add((*site, pc, mapping))
        self.previous = pc, mapping, mc.cycle, len(self.phased)
        op = mc[pc]
        self.fetches[pc, mapping].add(op)
        for store, flag in ((False, 0x10), (True, 0x20)):
            if self.table[op] & flag:
                at = addresses(mc, pc, r.x, r.y, r.sp, r.a)["data"]
                self.accesses[pc, store, mapping].update(at)


def _lists(sets):
    return {k: sorted(v) for k, v in sorted(sets.items())}


def observe(m, roms, cycles, proto, _progress=False, _end=None):
    """The two-pass ``freerun._observe`` (its facts alone)."""
    # pylint: disable=protected-access,too-many-locals
    end = m.cycle + cycles
    first = m.clone()
    rec = smc.Recorder(first, bytes(first.ram), banked=True)
    idle = freerun.NOWHERE if proto.idle is None else proto.idle
    tr = smc.Tracer(rec, trace_table(), idle, freerun.WINDOW)
    rec.begin()
    one = proto.fork(first, rec, tr)
    one.__class__ = DecodeHost
    one.setup(smc.trace_table())
    one.arm()
    one.go(end)
    first.set_decode_hook(None)
    rec.finish()
    f = tr.facts()
    written = {a for a, _ in f.writes}
    bits = dict(f.banks)
    code = {
        s: {
            bytes(freerun._byte(first, roms, (s + k) & 0xFFFF, b) for k in range(3))
            for b in bits[s]
        }
        for s in f.starts
    }
    fixed = {
        s: next(iter(c))
        for s, c in code.items()
        if len(c) == 1 and not any((s + k) & 0xFFFF in written for k in range(3))
    }
    sites = {
        s for s in f.starts if s not in fixed or OPCODES[fixed[s][0]][1] not in _STATIC
    }
    accesses = defaultdict(set)
    for s, c in fixed.items():
        if OPCODES[c[0]][1] in _STATIC:
            _access(
                accesses,
                s,
                c[0],
                c[1] | (c[2] << 8 if OPCODES[c[0]][1] == "abs" else 0),
            )
    two = proto.fork(m)
    two.__class__ = SiteHost
    two.setup(sites, {a: set(v) for a, v in f.writes})
    two.go(end)
    m.set_trap(None, set())
    entries = {}
    for b in {b for v in bits.values() for b in v}:
        for kind, vec in _VECTORS.items():
            target = (
                freerun._byte(m, roms, vec, b) | freerun._byte(m, roms, vec + 1, b) << 8
            )
            if target in code:
                entries[target] = kind
    return Facts(
        starts=list(f.starts),
        edges=[tuple(e) for e in f.edges],
        writes={a: list(v) for a, v in f.writes},
        page1={p: [lo, hi] for p, lo, hi in f.page1},
        heights={a: list(v) for a, v in f.heights},
        entry_sp={a: sorted(v) for a, v in one.entry_sp.items()},
        banks={a: list(v) for a, v in f.banks},
        entry_port={a: sorted(map(list, v)) for a, v in one.entry_port.items()},
        fetches={
            s: sorted(two.fetches.get(s) or {c[0] for c in code[s]}) for s in f.starts
        },
        accesses={
            k: sorted(v | accesses[k])
            for k, v in sorted((two.accesses | accesses).items())
        },
        entries=dict(sorted(entries.items())),
        bank_edges=sorted(one.edges),
        bank_fetches=_lists(one.fetches),
        bank_accesses=_lists(one.accesses),
    )
