"""Test-only references for the native folds of a free run: the rings of
``vagrant_moses._run_watch.Watched`` and the copy log of ``vagrant_moses.copies.Recorder``, folded in
numpy."""

from collections import defaultdict

import numpy as np

from vagrant_moses import _run_watch as run_watch
from vagrant_moses import memmap as mm
from vagrant_moses import smc
from vagrant_moses._run_watch import _WIDTHS, Rows, phases
from vagrant_moses.copies import LIMIT, MEMORY, runs
from vagrant_moses.machine import ACCESS_CHIPS

_DEVICES = np.isin(ACCESS_CHIPS, sorted({*smc.TARGETS} - {"ram"}))
_CART = np.isin(ACCESS_CHIPS, ("roml", "romh"))
_SID = ACCESS_CHIPS.index("sid")
_TABLE = np.frombuffer(smc.trace_table(), "<u2")
_READS, _STORES = _TABLE & 0x10 != 0, _TABLE & 0x20 != 0
#: The pointer bytes each opcode reads before its data: two in the forms ``(zp,X)``, ``(zp),Y``.
_POINTER = 2 * np.isin(_TABLE & 0x0F, (7, 8))
#: Every entry's vector read has a multiple of this as its ``op``: 0 for ``BRK``, else 256.
_ENTRY = 256


class Kept:
    """The distinct rows added, for ``Watched.facts`` to read as the native fold's."""

    def __init__(self):
        self.added = {name: [] for name in _WIDTHS}

    def add(self, name, *columns):
        """Keep the rows of ``columns`` under ``name``."""
        self.added[name].append(Rows.of(_WIDTHS[name], *columns).keys)

    def rows(self):
        """The rows by name, as ``vagrant_moses._core.Watch.rows`` gives them."""
        none = np.zeros(0, np.uint64)
        return {
            k: np.unique(np.concatenate([none, *v])).tobytes()
            for k, v in self.added.items()
        }


class Watched(run_watch.Watched):
    """``vagrant_moses._run_watch.Watched`` with its takes folded in numpy."""

    sid = entered = None

    def __init__(self, m, phased, sentinel, cycles):
        super().__init__(m, phased, sentinel, cycles)
        self.fold, self.sentinel, self.held = Kept(), sentinel, m.access_array()[0]
        self.sid = np.zeros(mm.SID_STRIDE, np.uint8)
        self.entered = np.zeros((0, 3), np.int64)

    def take(self, last=False):
        """Fold the instructions run since the last take, the latest one's accesses only when
        it is the ``last``."""
        rows = np.concatenate([self.rows[-1:], self.m.history_array(take=True)])
        bus, lost = self.m.access_array()
        if lost:
            raise RuntimeError("incomplete CPU access trace")
        self.rows, bus = rows, np.concatenate([self.held, bus])
        if not rows.size:
            self.held = bus
            return
        cycle, pc, mapping = rows["cycle"].astype(np.int64), rows["pc"], rows["mapping"]
        index, live = phases(self.phased, cycle)
        live &= pc != self.sentinel
        self.fold.add("fetches", pc[live], mapping[live], rows["bytes"][live, 0])
        on = np.flatnonzero(live[:-1] & live[1:] & (index[:-1] == index[1:]))
        self.fold.add("edges", pc[on], mapping[on], pc[on + 1], mapping[on + 1])
        done = np.full(bus.size, True) if last else bus["start"] < cycle[-1]
        self.held, bus = bus[~done], bus[done & ~bus["dummy"]]
        self._entered(bus, cycle, pc, mapping)
        at = np.searchsorted(cycle, bus["start"])
        ran = (bus["op"] < 256) & (at < cycle.size)
        ran[ran] = live[at[ran]] & (cycle[at[ran]] == bus["start"][ran])
        self._bus(bus[ran], mapping[at[ran]])
        sid = bus[(bus["chip"] == _SID) & bus["write"]]
        self.sid[(sid["addr"] - mm.SID_BASE) % mm.SID_STRIDE] = sid["value"]

    def _entered(self, bus, cycle, pc, mapping):
        """Keep the first instruction after each interrupt vector read."""
        vector = (bus["addr"] == mm.CPU_NMI_VECTOR) | (bus["addr"] == mm.CPU_IRQ_VECTOR)
        vector &= (bus["op"] % _ENTRY == 0) & ~bus["write"]
        at = np.searchsorted(cycle, bus["cycle"][vector])
        at = at[at < cycle.size]
        new = np.stack([cycle[at], pc[at], mapping[at]], 1)
        self.entered = np.concatenate([self.entered, new])

    def _bus(self, bus, bank):
        """Fold the accesses ``bus`` of instructions fetched under the mappings ``bank``."""
        pc, op, addr, write, chip = (
            bus[k] for k in ("pc", "op", "addr", "write", "chip")
        )
        data = write & _STORES[op]
        reads = np.flatnonzero(~write)
        start = bus["start"][reads]
        nth = np.arange(reads.size) - np.searchsorted(start, start)
        data[reads] = _READS[op[reads]] & (nth == _POINTER[op[reads]])
        self.fold.add("accesses", pc[data], write[data], bank[data], addr[data])
        cart = _CART[chip] & ~write
        self.fold.add("cart_reads", pc[cart], bus["mapping"][cart] >> 7, addr[cart])
        io = _DEVICES[chip] & (addr >= mm.IO_BASE) & (addr <= mm.IO_LAST)
        self.fold.add(
            "io", pc[io], addr[io], write[io], bank[io], self._beam(bus["cycle"][io])
        )

    def _beam(self, cycles):
        _, line, cyc = self.m.beam(cycles)
        return np.asarray(line, np.int64) * self.per + np.asarray(cyc)


class Recorder:
    """The copies the C64 CPU of the native machine ``m`` makes from now, at cycles ``live``
    (a mask of a cycle array) accepts, but those at ``loaders``, ``(pc, src)`` pairs, while the
    KERNAL is mapped. ``mapping`` gives the mapping of the instruction fetched at each of an
    array of cycles. :meth:`take` keeps the log so far, often enough that fewer than ``limit``
    copies wait."""

    def __init__(self, m, live=None, limit=LIMIT, *, loaders=(), mapping=None):
        m.copies_arm(limit)
        self.m, self.live, self.loaders, self.mapping = m, live, loaders, mapping
        self.sites, self.carts = defaultdict(set), defaultdict(set)

    def take(self):
        """Keep the distinct pairs of the copies logged since the last take."""
        rows = [
            c
            for c in self.m.copies(take=True)
            if c.chip == "ram" and c.src_chip in MEMORY
        ]
        if not rows:
            return
        cycles = np.fromiter((c.cycle for c in rows), np.int64)
        keep = np.ones(len(rows), bool) if self.live is None else self.live(cycles)
        banks = (
            np.zeros(len(rows), np.int64)
            if self.mapping is None
            else self.mapping(cycles)
        )
        for c, bank in zip(
            (rows[i] for i in np.flatnonzero(keep)), banks[keep].tolist()
        ):
            if bank & mm.HIRAM and (c.pc, c.src) in self.loaders:
                continue
            key = c.dst << 17 | c.src << 1 | int(c.under_io)
            self.sites[c.pc, bank].add(key)
            if c.src_bank is not None:
                self.carts[c.pc, c.src_bank].add(key)

    def close(self):
        """The :class:`~deity_informant_evidence.trace.Facts` fields of the copies kept, the recorder then
        disarmed."""
        self.take()
        dropped = int(self.m.copies_dropped())
        self.m.copies_disarm()
        return {
            "copies": runs(list(set().union(*self.sites.values()))),
            "copy_pcs": {site: runs(list(keys)) for site, keys in self.sites.items()},
            "cart_copies": {
                site: runs(list(keys)) for site, keys in self.carts.items()
            },
            "copies_dropped": dropped,
        }
