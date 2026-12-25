"""Capture VIC-visible memory on a C64's bus, with a time index per physical byte."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import memmap, smc

RAM, VIC, COLOUR, CIA = 0, 65536, 65600, 66624
SIZE = CIA + 16
ROM = SIZE
_ROM_BANK = 2  # the monitor's view with every ROM in
BASE = np.array([RAM, VIC, -1, COLOUR, -1, CIA, -1, -1])
MASK = np.array([65535, 63, 0, 1023, 0, 15, 0, 0])


def physical(log):
    """Map bus addresses and mirrors into disjoint device spans."""
    target = log["target"]
    return BASE[target] + (log["addr"] & MASK[target])


@dataclass
class Raster:
    """A frame's initial memory, setup and scanout writes, indexed by bus cycle."""

    frame: int
    start: int
    timing: memmap.Video
    initial: bytes
    log: np.ndarray

    def __post_init__(self):
        self.address = physical(self.log)
        self._stride = self.timing.cycles_per_frame + 2
        keys = (
            self.address * self._stride
            + 1
            + np.maximum(self.log["cycle"] - self.start, -1)
        )
        order = keys.argsort(kind="stable")
        self._keys = np.append(keys[order], -1)
        self._index = np.append(order, -1)
        self._data = np.frombuffer(self.initial, np.uint8)
        self._values = np.append(self.log["value"], np.uint8(0))

    def read(self, addr, cycle):
        """Values and writer indices just before PHI2 of the specified cycles."""
        key = np.asarray(addr, dtype=np.int64) * self._stride + 1 + (cycle - self.start)
        pos = np.searchsorted(self._keys[:-1], key) - 1
        index = np.where(self._keys[pos] // self._stride == addr, self._index[pos], -1)
        return (
            np.where(index < 0, self._data[addr], self._values[index]).astype(np.int64),
            index,
        )

    def value(self, addr, cycle):
        """Vector read in the physical address space."""
        return self.read(addr, cycle)[0]

    def changes(self):
        """VIC and VIC-bank writes, including setup, in bus order."""
        for i in np.flatnonzero(
            ((self.address >= VIC) & (self.address < COLOUR))
            | (self.address == CIA)
            | (self.address == CIA + 2)
        ):
            w = self.log[i]
            frame, at = divmod(
                int(w["cycle"]) - self.start, self.timing.cycles_per_frame
            )
            line, lc = divmod(at, self.timing.cycles_per_line)
            yield dict(
                frame=self.frame + frame,
                line=line,
                column=lc,
                **{k: int(w[k]) for k in self.log.dtype.names},
            )


def capture(machine, frames=1, chargen=None, progress=None):
    """Advance a native machine and retain the last of *frames* complete rasters.

    Setup RAM stores reduce to the last store per physical byte at frame boundaries.
    Register writes remain available across the entire run. *chargen* replaces the
    machine's own character ROM.
    """
    if frames < 1:
        raise ValueError("frames must be positive")
    if chargen is None:
        # pylint: disable-next=protected-access
        chargen = machine._monitor_read(0, memmap.CHARGEN_BASE, 4096, _ROM_BANK, False)
    if len(chargen) != 4096:
        raise ValueError("character ROM must contain 4096 bytes")
    timing = memmap.video(machine.ntsc)
    frame, line, lc = machine.beam(machine.cycle)
    first = frame + bool(line or lc)
    final = first + frames - 1
    start = machine.cycle_of(final, 0, 0)
    memory = b"".join(
        map(bytes, (machine.ram, machine.vic.regs, machine.colour, machine.cia2.regs))
    ) + bytes(chargen)
    history = []
    seen = np.zeros(SIZE, dtype=bool)
    setup = np.zeros(SIZE, dtype=smc.WRITE_FIELDS)
    rec = smc.Recorder(machine, memory[:VIC])
    try:
        rec.begin()
        watch = rec.bus_watch(0, 65535, timing.cycles_per_frame + 1)
        for n in range(frame, final + 1):
            until = machine.cycle_of(n + 1, 0, 0)
            machine.run(until)
            if machine.cycle < until:
                raise RuntimeError("machine stopped before raster completion")
            log, dropped = rec.writes(watch)
            if dropped:
                raise RuntimeError("incomplete bus trace")
            log = log[log["cycle"] < start + timing.cycles_per_frame]
            addr = physical(log)
            retain = (addr >= 0) & (
                (log["cycle"] >= start)
                | ((addr >= VIC) & (addr < COLOUR))
                | (addr >= CIA)
            )
            history.append(log[retain])
            if n < final:
                valid = (addr >= 0) & ~retain
                locations, newest = np.unique(addr[valid][::-1], return_index=True)
                setup[locations] = log[valid][::-1][newest]
                seen[locations] = True
            if progress and n >= first:
                progress(n - first + 1, frames)
    finally:
        rec.disarm()
    return Raster(final, start, timing, memory, np.concatenate([setup[seen], *history]))
