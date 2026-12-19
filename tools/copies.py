"""List the copies a PRG makes: boot the real ROMs, LOAD and RUN it with copy provenance armed.

``python tools/copies.py prog.prg --cycles 2000000 [--drive]``
"""

from __future__ import annotations

import argparse

from tqdm import tqdm

from vagrant_moses import kernal, roms
from vagrant_moses.machine import Machine

SLICES = 100


def copies(prg: bytes, cycles: int, drive: bool = False, limit: int = 65536):
    """The machine after ``cycles`` cycles of ``RUN`` of ``prg``, copy provenance armed."""
    m = kernal.boot(Machine(roms=roms.load_roms(), backend="native"))
    if drive:
        m.attach_drive(8, "1541", None, rom=roms.drive_rom("1541"))
    kernal.load_prg(m, prg)
    kernal.type_text(m, "RUN\r")
    m.copies_arm(limit)
    start = m.cycle
    with tqdm(total=cycles, unit="cyc", unit_scale=True) as bar:
        for k in range(1, SLICES + 1):
            m.run(start + cycles * k // SLICES)
            bar.update(m.cycle - start - bar.n)
    return m


def main():
    """Print each copy, and the count dropped."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prg")
    parser.add_argument("--cycles", type=int, default=2_000_000)
    parser.add_argument("--drive", action="store_true", help="a 1541 on the serial bus")
    parser.add_argument("--limit", type=int, default=65536)
    parser.add_argument("--all", action="store_true", help="the ROMs' copies too")
    args = parser.parse_args()
    with open(args.prg, "rb") as f:
        m = copies(f.read(), args.cycles, args.drive, args.limit)
    for c in m.copies():
        if args.all or c.pc < 0xA000:
            print(
                f"{c.cycle:>10} pc=${c.pc:04X} ${c.src:04X}({c.src_chip})"
                f" -> ${c.dst:04X}({c.chip}){' under_io' if c.under_io else ''}"
            )
    print(f"dropped: {m.copies_dropped()}")


if __name__ == "__main__":
    main()
