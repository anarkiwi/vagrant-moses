"""Phase-aware observations of a free run, folded natively from the machine's instruction and
access rings."""

from bisect import bisect_right

import numpy as np

from . import memmap as mm
from . import smc
from ._core import Watch
from .machine import ACCESS_CHIPS

#: The trace's sentinel when there is no idle loop: an address the run is taken never to decode.
NOWHERE = 0xFFFF
#: The access ring's chip numbers of the parts whose I/O accesses have a beam, the cartridge's
#: windows and the SID.
_CHIPS = (
    [ACCESS_CHIPS.index(name) for name in smc.TARGETS if name != "ram"],
    [ACCESS_CHIPS.index(name) for name in ("roml", "romh")],
    ACCESS_CHIPS.index("sid"),
)
#: The bits of each column of the native fold's rows (``Watch.rows``).
_WIDTHS = {
    "edges": (16, 16, 16, 16),
    "fetches": (16, 16, 8),
    "accesses": (16, 1, 16, 16),
    "cart_reads": (16, 9, 16),
    "io": (16, 16, 1, 16, 15),
}


def _since(phased, cycle):
    """The index of the mark of ``phased`` that ``cycle`` is in, or of the first."""
    return max(0, bisect_right(phased, (int(cycle), True)) - 1)


def phases(phased, cycles):
    """``(index, open)`` of the trace's phase at each of ``cycles``, given the ``(cycle, open)``
    marks ``phased`` of a run, closed before the first."""
    if not cycles.size or not phased:
        return np.full(cycles.size, -1), np.zeros(cycles.size, bool)
    first = _since(phased, np.min(cycles))
    marks, opened = np.array(phased[first:], np.int64).T
    at = np.searchsorted(marks, cycles, "right") - 1
    return at + first, (at >= 0) & (opened[at] != 0)


class Rows:
    """Distinct rows of unsigned columns ``widths`` bits wide, at most 64 bits together, from
    their ascending ``keys``: the columns packed, the first highest."""

    def __init__(self, widths, keys):
        self.widths, self.keys = widths, keys

    @classmethod
    def of(cls, widths, *columns):
        """The distinct rows of ``columns``, one array per width."""
        key = np.zeros(len(columns[0]), np.uint64)
        for width, column in zip(widths, columns, strict=True):
            key = key << np.uint64(width) | np.asarray(column).astype(np.uint64)
        return cls(widths, np.unique(key))

    def columns(self):
        """The rows, ascending, as one integer array per column."""
        out, key = [], self.keys
        for width in reversed(self.widths):
            out.append((key & np.uint64((1 << width) - 1)).astype(np.int64))
            key = key >> np.uint64(width)
        return out[::-1]

    def without(self, k):
        """The distinct rows less column ``k``."""
        columns = self.columns()
        del columns[k]
        return Rows.of((*self.widths[:k], *self.widths[k + 1 :]), *columns)

    def grouped(self, decode=np.ndarray.tolist):
        """``[(key, values), ...]``, ascending: the last column, through ``decode``, listed by
        the tuple of the columns before it."""
        *keys, value = self.columns()
        if not value.size:
            return []
        new = np.flatnonzero(np.any([np.diff(k) != 0 for k in keys], axis=0)) + 1
        first = np.r_[0, new]
        names = zip(*(k[first].tolist() for k in keys))
        value, ends = decode(value), [*new.tolist(), value.size]
        return [(k, value[lo:hi]) for k, lo, hi in zip(names, first.tolist(), ends)]


class Watched:
    """What the instructions of the trace's open phases fetched and accessed under each
    mapping, their transfers, I/O beams, cartridge reads and interrupt entries, and the last
    value written to each SID register. :meth:`take` folds the rings of ``m``, to be called at
    most ``cycles`` cycles apart."""

    def __init__(self, m, phased, sentinel, cycles):
        if m.history_armed or m.access_armed:
            raise ValueError(
                "observation needs a machine with its instruction rings unarmed"
            )
        self.m, self.phased, self.t0 = m, phased, m.cycle
        video = mm.video(m.ntsc)
        self.per, self.frame = (
            video.cycles_per_line,
            video.lines * video.cycles_per_line,
        )
        self.fold = Watch(smc.trace_table(), *_CHIPS, sentinel, self.frame)
        m.history_arm(cycles + 2)
        m.access_arm(cycles + 2)
        self.rows = m.history_array()

    def take(self, last=False):
        """Fold the instructions run since the last take, the latest one's accesses only when
        it is the ``last``."""
        self.rows = np.concatenate([self.rows[-1:], self.m.history_array(take=True)])
        bus, lost = self.m.access_array()
        if lost:
            raise RuntimeError("incomplete CPU access trace")
        first = _since(self.phased, self.rows["cycle"][0]) if self.rows.size else 0
        self.fold.take(self.rows, bus, self.phased[first:], self._origin(), last)

    def _origin(self):
        """The beam's offset into a frame at cycle 0."""
        _, line, cycle = self.m.beam(0)
        return line * self.per + cycle

    @property
    def sid(self):
        """The last value written to each SID register."""
        return np.frombuffer(self.fold.sid(), np.uint8)

    @property
    def entered(self):
        """``(cycle, pc, mapping)`` rows: the first instruction after each interrupt vector
        read."""
        return np.frombuffer(self.fold.entered(), "<i8").reshape(-1, 3)

    def _beams(self, rows):
        return rows.grouped(lambda v: np.stack(np.divmod(v, self.per), 1).tolist())

    def mapping(self, cycles):
        """The mapping each instruction of the last take fetched at one of ``cycles`` ran in."""
        return self.rows["mapping"][np.searchsorted(self.rows["cycle"], cycles)].astype(
            np.int64
        )

    def close(self):
        """Fold what is left and disarm the rings."""
        self.take(last=True)
        self.m.history_disarm()
        self.m.access_disarm()

    def entry_beams(self, handlers):
        """The beam position each of ``handlers`` was entered at, by handler and by handler and
        mapping, from the machine's entry events in the open phases."""
        events = [
            c for c, name in self.m.events if c >= self.t0 and name.endswith("_entry")
        ]
        events = np.array(events, np.int64)
        cycle, pc, mapping = self.entered.T
        at = np.searchsorted(cycle, events)
        keep = phases(self.phased, events)[1] & (at < cycle.size)
        keep[keep] = np.isin(pc[at[keep]], list(handlers))
        at, beam = at[keep], (events[keep] + self._origin()) % self.frame
        rows = Rows.of((16, 16, 15), pc[at], mapping[at], beam)
        return {pc: v for (pc,), v in self._beams(rows.without(1))}, dict(
            self._beams(rows)
        )

    def facts(self, handlers):
        """The :class:`~deity_informant_evidence.trace.Facts` fields observed, given the interrupt
        ``handlers`` entered."""
        kinds = "read", "write"
        rows = self.fold.rows()
        rows = {k: Rows(w, np.frombuffer(rows[k], "<u8")) for k, w in _WIDTHS.items()}
        entry, bank_entry = self.entry_beams(handlers)
        io, accesses = rows["io"], rows["accesses"].grouped()
        return {
            "bank_edges": list(zip(*(c.tolist() for c in rows["edges"].columns()))),
            "bank_fetches": dict(rows["fetches"].grouped()),
            "bank_accesses": {(p, bool(w), b): v for (p, w, b), v in accesses},
            "cart_reads": dict(rows["cart_reads"].grouped()),
            "io_beams": {
                (p, a, kinds[w]): v for (p, a, w), v in self._beams(io.without(3))
            },
            "bank_io_beams": {
                (p, a, kinds[w], b): v for (p, a, w, b), v in self._beams(io)
            },
            "entry_beams": entry,
            "bank_entry_beams": bank_entry,
        }


def listen(m, host, bus, history, accesses):
    """Record SID writes and stream optional instruction and bus batches until the next fork."""
    window = (mm.SID_BASE, mm.SID_LAST + 1)
    rec = smc.Recorder(m, bytes(m.ram), banked=True)
    tr = smc.Tracer(rec, smc.trace_table(), NOWHERE, window, facts=False)
    rec.begin()
    tr.phase(smc.Tracer.CALL, m.mpu.sp)
    if bus is None and history is None and accesses is None:
        return rec, tr

    host.step = mm.video(m.ntsc).cycles_per_frame
    watch = rec.bus_watch(0, 65535, host.step + 2)

    def drain():
        log, dropped = rec.writes(watch)
        if dropped:
            raise RuntimeError("incomplete stage bus trace")
        if bus is not None:
            bus(m, log)
        if history is not None or accesses is not None:
            rows = m.history_array(take=True)
            if history is not None:
                history(m, rows, log)
            if accesses is not None:
                transfers, lost = m.access_array()
                if lost:
                    raise RuntimeError("incomplete CPU access trace")
                accesses(m, rows, transfers, log)

    host.tick = drain
    return rec, tr
