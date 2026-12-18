"""The serial bus lines as numbered on jennings' shared wires (``moses_core::iec``)."""

ATN, CLK, DATA, SRQ, RESET = range(5)
LINES = {"atn": ATN, "clk": CLK, "data": DATA, "srq": SRQ, "reset": RESET}

__all__ = ["ATN", "CLK", "DATA", "SRQ", "RESET", "LINES"]
