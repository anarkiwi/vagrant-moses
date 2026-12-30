"""Copy provenance of a free run (docs/freerun.md, *Copies*): the C64 CPU's stores to RAM of a
byte loaded unchanged from memory, from the copy recorder, kept as the distinct
``(dst, src, under_io)`` pairs and given as runs ``[dst, src, length, under_io]``."""

from __future__ import annotations

import numpy as np
from deity_informant_evidence.copies import runs

from . import memmap as mm
from ._core import Copies
from .cartridge import mapping as cartridge_of
from .machine import Copy

__all__ = ["LIMIT", "MEMORY", "Recorder"]

#: The copies the machine keeps between two takes.
LIMIT = 1 << 16
#: What a copy's load may reach: RAM, a ROM or a cartridge window, not an I/O chip or the port.
MEMORY = frozenset(("ram", "basic", "kernal", "chargen", "roml", "romh"))
_CART = ("roml", "romh")


class Recorder:
    """The copies the C64 CPU of the native machine ``m`` makes from now, at cycles ``live``
    (a mask of a cycle array) accepts, but those at ``loaders``, ``(pc, src)`` pairs, while the
    KERNAL is mapped. ``mapping`` gives the mapping of the instruction fetched at each of an
    array of cycles. :meth:`take` keeps the log so far, often enough that fewer than ``limit``
    copies wait."""

    def __init__(self, m, live=None, limit=LIMIT, *, loaders=(), mapping=None):
        m.copies_arm(limit)
        self.m, self.live, self.mapping = m, live, mapping
        self.fold = Copies(
            Copy._fields, sorted(MEMORY), _CART, sorted(loaders), mm.HIRAM
        )

    def take(self):
        """Keep the distinct pairs of the copies logged since the last take."""
        cycles = np.frombuffer(self.fold.read(self.m.copies(take=True)), "<i8")
        if not cycles.size:
            return
        mapping = (
            np.zeros(cycles.size, np.int64)
            if self.mapping is None
            else self.mapping(cycles)
        )
        if self.live is not None:
            mapping = np.where(self.live(cycles), mapping, -1)
        self.fold.keep(mapping)

    def close(self):
        """The :class:`~deity_informant_evidence.trace.Facts` fields of the copies kept, the recorder then
        disarmed."""
        self.take()
        dropped = int(self.m.copies_dropped())
        self.m.copies_disarm()
        sites, loads = (
            [(k, np.frombuffer(v, "<i8")) for k, v in g] for g in self.fold.pairs()
        )
        carts = {}
        for (pc, mapping), keys in loads:
            state = cartridge_of(mapping)
            if state is not None:
                carts.setdefault((pc, state.bank), []).append(keys)
        return {
            "copies": runs(
                np.concatenate([np.zeros(0, np.int64), *(keys for _, keys in sites)])
            ),
            "copy_pcs": {site: runs(keys) for site, keys in sites},
            "cart_copies": {
                site: runs(np.concatenate(keys)) for site, keys in carts.items()
            },
            "copies_dropped": dropped,
        }
