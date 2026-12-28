"""The points of a free run to take its state at (docs/freerun.md, *Run states and stages*):
:class:`Cut` and its text form, :func:`cut`."""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["CUTS", "Cut", "cut"]

#: The kinds of :class:`Cut`.
CUTS = ("pc", "cycle", "stage", "unpacked", "end")


class Cut(NamedTuple):
    """A point of a run to take its state at: ``("pc", addr)`` the first execution of
    ``addr``, ``("cycle", n)`` the first instruction from cycle ``n`` of the run, ``("stage",
    k)`` the cut of stage ``k`` (``freerun.stages``; 0 the run's start), ``("unpacked",)`` the
    last stage's cut and ``("end",)`` the end of the run (where the CPU jammed, if it did).
    """

    kind: str
    value: int = 0


def cut(text):
    """The :class:`Cut` ``text`` names: ``end``, ``unpacked``, ``pc=ADDR``, ``cycle=N`` or
    ``stage=K``; a number is decimal, ``0x`` or ``$`` hexadecimal.

    Raises:
      ValueError: ``text`` names no cut.
    """
    kind, _, value = str(text).strip().lower().partition("=")
    if kind not in CUTS or (kind in ("end", "unpacked")) == bool(value):
        raise ValueError(
            f"not a cut: {text!r} (one of end, unpacked, pc=, cycle=, stage=)"
        )
    if not value:
        return Cut(kind)
    n = int(value[1:], 16) if value.startswith("$") else int(value, 0)
    if n < 0 or (kind == "pc" and n > 0xFFFF):
        raise ValueError(f"not a cut: {text!r}")
    return Cut(kind, n)
