"""A jennings Python device forwarding to a capsule instance, for tools to wrap."""

from __future__ import annotations


class Proxy:
    """A jennings Python device over a capsule instance and its jennings parts."""

    def __init__(self, inst, parts):
        self.inst, self.parts = inst, parts
        self.writes_memory = inst.device.writes_memory

    # pylint: disable=missing-function-docstring
    def read(self, addr, t, flags):
        return self.inst.read(addr, t, flags)

    def write(self, addr, v, t, flags):
        self.inst.write(addr, v, t, flags)

    def ready(self, t):
        return self.inst.ready(t)

    def busy(self, t):
        return self.inst.busy(t)

    def steal_bound(self, n):
        return self.inst.device.steal_bound(n)

    def enter(self, t):
        self.inst.enter(t)

    def leave(self, t, mem):
        self.inst.leave(t, mem)

    def canon(self, part, t):
        return self.inst.canon(part, t)

    def save(self):
        return self.inst.save()

    def load(self, state):
        self.inst.load(state)


class Scheduling:
    """A :class:`Proxy` mixin for a capsule whose ``next_entry`` schedules the calls."""

    # pylint: disable=missing-function-docstring
    def next_entry(self, t):
        return self.inst.next_entry(t)

    def entry_regs(self, t):
        return bytes(self.inst.entry_regs(t))
