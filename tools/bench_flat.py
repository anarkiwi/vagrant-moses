"""Bench ``flat_mpu`` + ``run_to_rts`` on jennings' native core, in Mcycles/s.

The routine is a playroutine shape: spin on ``$D012`` until a raster line, update
SID registers, return. It is called back to back until the cycle budget is spent.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

from asm import assemble  # pylint: disable=wrong-import-position
from vagrant_moses import memmap as mm  # pylint: disable=wrong-import-position
from vagrant_moses.cpu import (  # pylint: disable=wrong-import-position
    flat_mpu,
    run_to_rts,
)

CODE = 0x1000
PLAY = """
play:  LDA #$80
wait:  CMP $D012
       BNE wait
       INC $D400
       LDX #$10
mix:   LDA $2000,X
       ADC $D401
       STA $D402
       DEX
       BNE mix
       RTS
"""


def bench(budget: int) -> float:
    """Mcycles/s running :data:`PLAY` repeatedly for ``budget`` cycles."""
    code, _ = assemble(PLAY, CODE)
    ram = bytearray(0x10000)
    ram[mm.CPU_DDR], ram[mm.CPU_PORT] = mm.DDR_DEFAULT, mm.BANK_DEFAULT
    ram[CODE : CODE + len(code)] = code
    mpu, mem = flat_mpu(ram)
    start = time.perf_counter()
    with tqdm(total=budget, desc="native", unit="cyc", unit_scale=True) as bar:
        while mpu.processorCycles < budget:
            before = mpu.processorCycles
            run_to_rts(mpu, mem, CODE, 0, mm.PAL.cycles_per_frame * 2)
            bar.update(mpu.processorCycles - before)
    return mpu.processorCycles / (time.perf_counter() - start) / 1e6


def main() -> None:
    """Print the native core's Mcycles/s."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cycles", type=int, default=20_000_000)
    args = ap.parse_args()
    print(f"native {bench(args.cycles):.2f} Mcycles/s")


if __name__ == "__main__":
    main()
