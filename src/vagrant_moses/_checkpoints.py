"""Binary monitor checkpoints backed by native decode and bus-access stops."""

import operator
import re
import struct
from dataclasses import dataclass
from itertools import count

from ._monitor_memory import _space

_COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}
_REGS = ("pc", "a", "x", "y", "sp", "p")
_NUMBER = r"(?:0x|\$)?[0-9a-f]+"


def _condition(expr):
    """Compile one register or memory comparison, using the monitor's hex radix."""
    if not expr:
        return None
    match = re.fullmatch(
        rf"(pc|a|x|y|sp|p|@\(({_NUMBER})\))\s*(==|!=|<=|>=|<|>)\s*({_NUMBER})",
        expr.decode("ascii").strip().lower(),
    )
    if not match:
        raise ValueError("unsupported checkpoint condition")
    source, addr, op, value = match.groups()
    expected = int(value.lstrip("$"), 16)
    if addr:
        address = int(addr.lstrip("$"), 16)
        if address > 65535:
            raise ValueError("address out of range")

    def holds(machine, space):
        if addr:
            actual = machine._monitor_read(space, address, 1, 0, False)[0]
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
        return struct.pack(
            "<I?HH??B?II?B",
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
    """Own native handles for one monitor session."""

    def __init__(self, machine):
        self.machine = machine
        self.points = {}
        self.ids = count(1)

    def close(self):
        for point in self.points.values():
            point.toggle(self.machine, False)
        self.points.clear()

    def command(self, cmd, body):
        if cmd == 0x14:
            return [(0x11, p.info()) for p in self.points.values()] + [
                (cmd, struct.pack("<I", len(self.points)))
            ]
        if cmd == 0x12:
            if not 8 <= len(body) <= 10:
                raise ValueError("invalid checkpoint length")
            point = _Checkpoint(
                next(self.ids), *struct.unpack("<HH??B?B?", body.ljust(10, b"\0"))
            )
            _space(self.machine, point.space)
            if point.lo > point.hi or not 1 <= point.op <= 7:
                raise ValueError("invalid checkpoint")
            point.toggle(self.machine, point.enabled)
            self.points[point.number] = point
            return [(0x11, point.info())]
        (number,) = struct.unpack_from("<I", body)
        point = self.points.get(number)
        if point is None:
            raise LookupError(number)
        if cmd == 0x11:
            return [(cmd, point.info())]
        if cmd == 0x13:
            point.toggle(self.machine, False)
            del self.points[number]
        elif cmd == 0x15:
            (enabled,) = struct.unpack("?", body[4:])
            point.toggle(self.machine, enabled)
        elif cmd == 0x22:
            if len(body) < 5 or len(body) != 5 + body[4]:
                raise ValueError("invalid condition length")
            point.condition = _condition(body[5:])
        else:
            raise ValueError("unsupported checkpoint command")
        return [(cmd, b"")]

    def hit(self, stop):
        """Return whether to suspend execution and any unsolicited info records."""
        matched = [p for p in self.points.values() if p.matches(stop)]
        suspend = not matched
        events = []
        for point in matched:
            if point.condition and not point.condition(self.machine, point.space):
                continue
            point.hits = (point.hits + 1) & 0xFFFFFFFF
            suspend |= point.stop
            if not point.silent:
                events.append(point.info(True))
            if point.temporary:
                point.toggle(self.machine, False)
                del self.points[point.number]
        return suspend, events
