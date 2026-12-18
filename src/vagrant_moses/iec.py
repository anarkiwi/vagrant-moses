"""The serial bus lines as numbered on jennings' shared wires (``moses_core::iec``)."""

ATN, CLK, DATA, SRQ, RESET = range(5)
LINES = {"atn": ATN, "clk": CLK, "data": DATA, "srq": SRQ, "reset": RESET}


def loopback(out: int) -> int:
    """CIA 2's PA6 (CLK) and PA7 (DATA) with only the C64 on the bus, its pins ``out``."""
    return (~out >> 4 & 1) << 6 | (~out >> 5 & 1) << 7


__all__ = ["ATN", "CLK", "DATA", "SRQ", "RESET", "LINES", "loopback"]
