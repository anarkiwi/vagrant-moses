"""Host inputs on both machine backends: joysticks, RESTORE, an input schedule and the beam.

Input events are ``(cycle, kind, *args)``: ``("key", row, col, down)``, ``("joy", port,
bits)`` and ``("restore", down)``. Native machines also accept ``("freeze",)``, ``("tape", key)``
and ``("tape", "seek", pulse)``. Each applies at the start of its cycle, before the chips
clock it. The beam helpers map machine cycles to ``(frame, line, line_cycle)`` and back.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

_ARITY = {"key": 3, "joy": 2, "restore": 1, "freeze": 0}
KINDS = (*_ARITY, "tape")
_TAPE_KEYS = ("play", "record", "stop", "rewind", "forward")
JOY_UP, JOY_DOWN, JOY_LEFT, JOY_RIGHT, JOY_FIRE = (1 << n for n in range(5))
NEVER = 1 << 62
Event = Tuple

#: The left SHIFT key's ``(row, col)``.
KEY_SHIFT = (1, 7)
_ = None
#: The PETSCII code each key types, by ``[row][col]`` (PA line, PB line); ``None`` for SHIFT,
#: CTRL and C=.
UNSHIFTED = (
    (0x14, 0x0D, 0x1D, 0x88, 0x85, 0x86, 0x87, 0x11),
    (*b"3WA4ZSE", _),
    tuple(b"5RD6CFTX"),
    tuple(b"7YG8BHUV"),
    tuple(b"9IJ0MKON"),
    tuple(b"+PL-.:@,"),
    (0x5C, *b"*;", 0x13, _, *b"=", 0x5E, *b"/"),
    (*b"1", 0x5F, _, *b"2 ", _, *b"Q", 0x03),
)
#: As :data:`UNSHIFTED`, with SHIFT held.
SHIFTED = (
    (0x94, 0x8D, 0x9D, 0x8C, 0x89, 0x8A, 0x8B, 0x91),
    (*b"#", 0xD7, 0xC1, *b"$", 0xDA, 0xD3, 0xC5, _),
    (*b"%", 0xD2, 0xC4, *b"&", 0xC3, 0xC6, 0xD4, 0xD8),
    (*b"'", 0xD9, 0xC7, *b"(", 0xC2, 0xC8, 0xD5, 0xD6),
    (*b")", 0xC9, 0xCA, *b"0", 0xCD, 0xCB, 0xCF, 0xCE),
    (0xDB, 0xD0, 0xCC, 0xDD, *b">[", 0xBA, *b"<"),
    (0xA9, 0xC0, *b"]", 0x93, _, *b"=", 0xDE, *b"?"),
    (*b"!", 0x5F, _, *b'"', 0xA0, _, 0xD1, 0x83),
)
del _


def _petscii_keys():
    keys = {}
    for shift, table in ((False, UNSHIFTED), (True, SHIFTED)):
        for row, codes in enumerate(table):
            for col, code in enumerate(codes):
                if code is not None:
                    keys.setdefault(code, (row, col, shift))
    return keys


#: ``{petscii: (row, col, shift)}``: the key typing each code, unshifted where both do.
PETSCII_KEYS = _petscii_keys()


def petscii(text) -> bytes:
    """``text`` as PETSCII the keyboard types (``ValueError`` for a code no key types):
    ``bytes`` as they are, a ``str`` as ASCII, letters on their unshifted keys, ``\\n`` RETURN.
    """
    if isinstance(text, str):
        text = text.upper().replace("\n", "\r")
        if not text.isascii():
            raise ValueError(f"{text!r} is not ASCII")
        text = text.encode("ascii")
    codes = bytes(text)
    bad = sorted({c for c in codes if c not in PETSCII_KEYS})
    if bad:
        raise ValueError(f"no key types PETSCII {[hex(c) for c in bad]}")
    return codes


def key_events(codes, start: int, hold: int, gap: int) -> List[Event]:
    """Input events typing PETSCII ``codes`` from cycle ``start``: each key (with SHIFT as
    it needs) held ``hold`` cycles, then all released ``gap`` cycles before the next."""
    out: List[Event] = []
    t = start
    for code in codes:
        row, col, shift = PETSCII_KEYS[code]
        keys = [KEY_SHIFT, (row, col)] if shift else [(row, col)]
        out += [(t, "key", r, c, True) for r, c in keys]
        out += [(t + hold, "key", r, c, False) for r, c in keys]
        t += hold + gap
    return out


def _int(value, what: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{what} must be an int, got {value!r}")
    return int(value)


def check_key(row: int, col: int) -> None:
    """Refuse a key off the 8 x 8 matrix."""
    if not (0 <= row < 8 and 0 <= col < 8):
        raise ValueError(f"key ({row}, {col}) is off the matrix")


def check_joystick(port: int, bits: int) -> None:
    """Refuse a port other than 1 or 2, or bits beyond the five lines."""
    if port not in (1, 2):
        raise ValueError(f"joystick port must be 1 or 2, got {port!r}")
    if not 0 <= bits <= 0x1F:
        raise ValueError(f"joystick bits must be 0 to $1F, got {bits!r}")


def _tape_control(args):
    if len(args) == 1 and args[0] in _TAPE_KEYS:
        return args
    if len(args) == 2 and args[0] == "seek":
        pulse = _int(args[1], "pulse")
        if pulse >= 0:
            return ("seek", pulse)
    raise ValueError(f"invalid tape control: {args!r}")


def normalise(events) -> List[Event]:
    """``events`` checked and as ``machine.inputs`` lists them."""
    out = []
    for event in events:
        event = tuple(event)
        if len(event) < 2 or event[1] not in KINDS:
            raise ValueError(f"an input is (cycle, kind, *args) of {KINDS}: {event!r}")
        cycle, kind, args = _int(event[0], "the cycle"), event[1], event[2:]
        if kind == "tape":
            out.append((cycle, kind, *_tape_control(args)))
            continue
        arity = _ARITY[kind]
        if len(args) != arity:
            raise ValueError(f"{kind!r} takes {arity} arguments: {event!r}")
        if kind == "key":
            row, col = _int(args[0], "row"), _int(args[1], "col")
            check_key(row, col)
            out.append((cycle, kind, row, col, bool(args[2])))
        elif kind == "joy":
            port, bits = _int(args[0], "port"), _int(args[1], "bits")
            check_joystick(port, bits)
            out.append((cycle, kind, port, bits))
        elif kind == "freeze":
            out.append((cycle, kind))
        else:
            out.append((cycle, kind, bool(args[0])))
    return out


def _scalar(*values) -> bool:
    return all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values
    )


def beam(cycle, origin: int, lines: int, cycles_per_line: int):
    """``(frame, line, line_cycle)`` of machine ``cycle`` (an int, or arrays for an array)
    for a beam ``origin`` cycles into a frame at cycle 0."""
    frame_cycles = lines * cycles_per_line
    if _scalar(cycle):
        frame, offset = divmod(int(cycle) + origin, frame_cycles)
        return (frame,) + divmod(offset, cycles_per_line)
    at = np.asarray(cycle, dtype=np.int64) + origin
    frame, offset = np.divmod(at, frame_cycles)
    line, line_cycle = np.divmod(offset, cycles_per_line)
    return frame, line, line_cycle


def cycle_of(frame, line, line_cycle, origin: int, lines: int, cycles_per_line: int):
    """The machine cycle of ``line_cycle`` of ``line`` in ``frame``: the inverse of
    :func:`beam`; arrays broadcast."""
    if _scalar(frame, line, line_cycle):
        if not (0 <= line < lines and 0 <= line_cycle < cycles_per_line):
            raise ValueError(f"beam ({line}, {line_cycle}) is off the raster")
        return (
            (int(frame) * lines + int(line)) * cycles_per_line
            + int(line_cycle)
            - origin
        )
    frame, line, line_cycle = (
        np.asarray(v, dtype=np.int64) for v in (frame, line, line_cycle)
    )
    off = (
        (line < 0)
        | (line >= lines)
        | (line_cycle < 0)
        | (line_cycle >= cycles_per_line)
    )
    if np.any(off):
        raise ValueError("a beam position is off the raster")
    return (frame * lines + line) * cycles_per_line + line_cycle - origin


class Inputs:
    """The Python machine's joysticks, RESTORE, input schedule and beam (a mixin of
    :class:`~vagrant_moses.machine.Machine`; the native machine has the same calls)."""

    # pylint: disable=no-member,attribute-defined-outside-init

    def _init_inputs(self) -> None:
        self.input_queue: List[Event] = []
        self.next_input = NEVER
        self.nmi_cia = self.restore = False

    @property
    def joystick(self) -> Tuple[int, int]:
        """The held bits of joystick ports 1 and 2."""
        return self.cia1.joy[0], self.cia1.joy[1]

    def set_joystick(self, port: int, bits: int) -> None:
        """Joystick ``port`` (1 or 2) holds ``bits``: bit 0 up, 1 down, 2 left, 3 right,
        4 fire."""
        check_joystick(port, bits)
        self.cia1.joy[port - 1] = bits

    def set_restore(self, down: bool) -> None:
        """Press (``down``) RESTORE now: a pulse on the NMI line; a release does nothing."""
        self._apply_input((self.t, "restore", bool(down)), self.t)

    @property
    def inputs(self) -> List[Event]:
        """The pending scheduled inputs in the order they apply."""
        return list(self.input_queue)

    def schedule_inputs(self, events) -> None:
        """Apply each ``(cycle, kind, *args)`` at the start of its cycle; inputs of one
        cycle apply in the order scheduled, a cycle already begun at the next."""
        queue = self.input_queue
        checked = normalise(events)
        if any(e[1] in ("freeze", "tape") for e in checked):
            raise NotImplementedError(
                "scheduled media controls require the native backend"
            )
        queue.extend(checked)
        queue.sort(key=lambda event: event[0])
        self.next_input = queue[0][0] if queue else NEVER

    def clear_inputs(self) -> None:
        """Drop every pending scheduled input."""
        self.input_queue.clear()
        self.next_input = NEVER

    def _apply_input(self, event: Event, t: int) -> None:
        kind = event[1]
        if kind == "key":
            self.set_key(*event[2:])
        elif kind == "joy":
            self.cia1.joy[event[2] - 1] = event[3]
        else:
            self.cc = self.base + self.idx
            if event[2]:
                self._nmi_line(self.nmi_cia, True, t)
                self._nmi_line(self.nmi_cia, False, t)

    def _inputs_due(self, t: int) -> None:
        queue = self.input_queue
        while queue and queue[0][0] <= t:
            self._apply_input(queue.pop(0), t)
        self.next_input = queue[0][0] if queue else NEVER

    def _nmi_line(self, cia: bool, restore: bool, cycle: int) -> None:
        was = self.nmi_cia or self.restore
        self.nmi_cia, self.restore = cia, restore
        if not was and (cia or restore):
            self.asserted[0] = True
            self.on_event(cycle, "nmi")
            self.nmi = True
            self._calc()

    def beam(self, cycle):
        """``(frame, line, line_cycle)`` of the beam at machine ``cycle`` (int or array)."""
        vic = self.vic
        return beam(cycle, vic.beam_origin(), vic.max_rasters, vic.cycles_per_line)

    def cycle_of(self, frame, line, line_cycle):
        """The machine cycle the beam is at ``line_cycle`` of ``line`` in ``frame``."""
        vic = self.vic
        return cycle_of(
            frame,
            line,
            line_cycle,
            vic.beam_origin(),
            vic.max_rasters,
            vic.cycles_per_line,
        )


__all__ = [
    "Inputs",
    "KEY_SHIFT",
    "PETSCII_KEYS",
    "SHIFTED",
    "UNSHIFTED",
    "key_events",
    "petscii",
    "JOY_DOWN",
    "JOY_FIRE",
    "JOY_LEFT",
    "JOY_RIGHT",
    "JOY_UP",
    "KINDS",
    "NEVER",
    "beam",
    "check_joystick",
    "check_key",
    "cycle_of",
    "normalise",
]
