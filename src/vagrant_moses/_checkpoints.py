"""Binary monitor checkpoints backed by native decode and bus-access stops."""

import copy
import operator
import re
import struct
from dataclasses import dataclass
from types import SimpleNamespace

from vice_driver.protocol import CHECKPOINT_INFO, OPCODE

from ._monitor_memory import _BANKS, _space

_COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}
_REGS = ("pc", "a", "x", "y", "sp", "p")
INFO = struct.Struct("<I?HH??B?II?B")  # a CHECKPOINT_INFO record
_NUMBER = r"(?:0x|\$)?[0-9a-f]+"
_BANK = {name.decode(): bank for bank, name in _BANKS}
_SOURCE = (
    rf"pc|a|x|y|sp|p|@\((?P<own>{_NUMBER})\)"
    rf"|@(?P<bank>\w+):(?:\((?P<wrapped>{_NUMBER})\)|(?P<bare>{_NUMBER}))"
)


def _number(text):
    return int(text.removeprefix("$"), 16)


def _condition(expr):
    """Compile one register or memory comparison, using the monitor's hex radix.

    ``@($c000)`` is a byte of the checkpoint's own memory space; VICE's
    ``@cpu:($c000)`` (or ``@io:$d012``) a byte of the computer's, in that bank."""
    if not expr:
        return None
    match = re.fullmatch(
        rf"(?P<source>{_SOURCE})\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<value>{_NUMBER})",
        expr.decode("ascii").strip().lower(),
    )
    if not match:
        raise ValueError("unsupported checkpoint condition")
    source, op, bank = match["source"], match["op"], match["bank"]
    expected = _number(match["value"])
    addr = match["own"] or match["wrapped"] or match["bare"]
    if addr:
        address = _number(addr)
        if address > 65535:
            raise ValueError("address out of range")
        if bank is not None and bank not in _BANK:
            raise ValueError(f"unknown bank {bank}")

    def holds(machine, space):
        if addr:
            where = (space, 0) if bank is None else (0, _BANK[bank])
            actual = machine.monitor_read(where[0], address, 1, where[1], False)[0]
        elif space:
            actual = machine.drive_cpu(space + 7)[_REGS.index(source)]
        else:
            actual = getattr(machine.mpu, source)
        return _COMPARE[op](actual, expected)

    return holds


@dataclass
class _Checkpoint:
    number: int
    lo: int
    hi: int
    stop: bool
    enabled: bool
    op: int
    temporary: bool
    space: int = 0
    silent: bool = False
    hits: int = 0
    condition: object = None
    watch: int | None = None
    execute: int | None = None

    def info(self, hit=False):
        return INFO.pack(
            self.number,
            hit,
            self.lo,
            self.hi,
            self.stop,
            self.enabled,
            self.op,
            self.temporary,
            self.hits,
            0,
            self.condition is not None,
            self.space,
        )

    def toggle(self, machine, enabled):
        unit = self.space + 7 if self.space else None
        if enabled:
            if self.op & 3 and self.watch is None:
                args = (self.lo, self.hi, ("", "r", "w", "rw")[self.op & 3])
                self.watch = (
                    machine.drive_watchpoint(unit, *args)
                    if unit
                    else machine.watchpoint(*args)
                )
            if self.op & 4 and self.execute is None:
                self.execute = machine._break_range(self.lo, self.hi, unit)
        else:
            if self.watch is not None:
                if unit:
                    machine.drive_clear_watchpoint(unit, self.watch)
                else:
                    machine.clear_watchpoint(self.watch)
                self.watch = None
            if self.execute is not None:
                if unit:
                    machine.drive_clear_breakpoint(unit, self.execute)
                else:
                    machine.clear_breakpoint(self.execute)
                self.execute = None
        self.enabled = enabled

    def matches(self, stop):
        if not self.enabled or self.space != (stop.unit - 7 if stop.unit else 0):
            return False
        if stop.reason == "break":
            return self.execute is not None and self.lo <= stop.pc <= self.hi
        return self.watch in stop.targets


class Checkpoints:
    """Own native handles for one monitor."""

    def __init__(self, machine):
        self.machine = machine
        self.points = {}
        self.last = 0

    def close(self):
        for point in self.points.values():
            point.toggle(self.machine, False)
        self.points.clear()

    def moved(self, machine):
        """These checkpoints, counts kept, armed on ``machine`` instead: a clone of
        the machine they were set on, which carries none of its handles."""
        twin = copy.copy(self)
        twin.machine, twin.points = machine, {}
        for number, point in self.points.items():
            point = twin.points[number] = copy.copy(point)
            point.watch = point.execute = None
            point.toggle(machine, point.enabled)
        return twin

    def add(self, *fields):
        """Set a checkpoint from CHECKPOINT_SET's fields, in their order."""
        point = _Checkpoint(self.last + 1, *fields)
        _space(self.machine, point.space)
        if point.lo > point.hi or not 1 <= point.op <= 7:
            raise ValueError("invalid checkpoint")
        point.toggle(self.machine, point.enabled)
        self.last = point.number
        self.points[point.number] = point
        return point

    def get(self, number):
        point = self.points.get(number)
        if point is None:
            raise LookupError(number)
        return point

    def delete(self, number):
        self.get(number).toggle(self.machine, False)
        del self.points[number]

    def toggle(self, number, enabled):
        self.get(number).toggle(self.machine, enabled)

    def condition(self, number, expr):
        self.get(number).condition = _condition(expr)

    def command(self, cmd, body):
        if cmd == OPCODE.CHECKPOINT_LIST:
            return [(CHECKPOINT_INFO, p.info()) for p in self.points.values()] + [
                (cmd, struct.pack("<I", len(self.points)))
            ]
        if cmd == OPCODE.CHECKPOINT_SET:
            if not 8 <= len(body) <= 10:
                raise ValueError("invalid checkpoint length")
            point = self.add(*struct.unpack("<HH??B?B?", body.ljust(10, b"\0")))
            return [(CHECKPOINT_INFO, point.info())]
        (number,) = struct.unpack_from("<I", body)
        point = self.get(number)
        if cmd == OPCODE.CHECKPOINT_GET:
            return [(cmd, point.info())]
        if cmd == OPCODE.CHECKPOINT_DELETE:
            self.delete(number)
        elif cmd == OPCODE.CHECKPOINT_TOGGLE:
            (enabled,) = struct.unpack("?", body[4:])
            point.toggle(self.machine, enabled)
        elif cmd == OPCODE.CONDITION_SET:
            if len(body) < 5 or len(body) != 5 + body[4]:
                raise ValueError("invalid condition length")
            point.condition = _condition(body[5:])
        else:
            raise ValueError("unsupported checkpoint command")
        return [(cmd, b"")]

    def hit(self, stop):
        """The checkpoints ``stop`` meets where their conditions hold, counted, each
        with its hit record; None for a stop that is no checkpoint's."""
        matched = [p for p in self.points.values() if p.matches(stop)]
        if not matched:
            return None
        hits = []
        for point in matched:
            if point.condition and not point.condition(self.machine, point.space):
                continue
            point.hits = (point.hits + 1) & 0xFFFFFFFF
            hits.append((point, point.info(True)))
            if point.temporary:
                self.delete(point.number)
        return hits

    def arrive(self, pc):
        """:meth:`hit` for the C64's CPU about to execute ``pc``."""
        return self.hit(SimpleNamespace(reason="break", pc=pc, unit=None)) or []
