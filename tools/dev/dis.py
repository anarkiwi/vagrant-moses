"""Disassemble a ROM image's range: ``dis.py ROM BASE START END`` (py65 on the path)."""

import sys

from py65.devices.mpu6502 import MPU
from py65.disassembler import Disassembler


def main(argv):
    """Print the instructions of ``[start, end)``."""
    rom, base, start, end = argv[0], *(int(a, 16) for a in argv[1:4])
    mpu = MPU()
    data = open(rom, "rb").read()
    mpu.memory[base : base + len(data)] = list(data)
    dis, pc = Disassembler(mpu), start
    while pc < end:
        n, text = dis.instruction_at(pc)
        print(f"{pc:04X}  {text}")
        pc += n


if __name__ == "__main__":
    main(sys.argv[1:])
