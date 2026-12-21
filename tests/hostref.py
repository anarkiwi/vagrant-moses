"""A host program stepped in Python over wait_low and set_host_low: the reference the
native :mod:`vagrant_moses.hostprog` must match, and its count of native calls."""

from __future__ import annotations

from vagrant_moses import hostprog as hp


class Counting:
    """A native drive's calls, counted, passed on to it."""

    def __init__(self, core):
        self.core, self.calls = core, 0

    def __getattr__(self, name):
        attr = getattr(self.core, name)
        self.calls += 1
        if not callable(attr):
            return attr

        def call(*args, **kw):
            return attr(*args, **kw)

        return call


def _union(follow, held: int) -> int:
    out = 0
    for when, then in follow:
        if held & when:
            out |= then
    return out


class Clock:
    """Adapter clocks as ticks of the wires (ns), from an origin tick."""

    def __init__(self, origin: int, hz: int = hp.CLOCK_HZ):
        self.origin, self.hz = origin, hz

    def tick(self, c: int) -> int:
        """Clock ``c``'s tick, rounded to the nearest (half up)."""
        whole, remainder = divmod(c * 1_000_000_000, self.hz)
        return max(0, self.origin + whole + (2 * remainder >= self.hz))

    def clock_from(self, t: int) -> int:
        """The first clock whose tick is at or after ``t``."""
        c = (t - self.origin) * self.hz // 1_000_000_000 - 1
        while self.tick(c) < t:
            c += 1
        return c


def _read(d, clock, c, sync):
    t = clock.tick(c - sync)
    if not d.halted:
        d.run_until((), until_us=t / 1000)
    return d.lines_low_at(t / 1000)


def _wait(d, clock, st, row, sync):
    _, a, first, period, d_ = row
    mask, low, bound = a & 0xFF, a >> 8 & a & 0xFF, d_ & (hp.CONT - 1)
    if not d_ & hp.CONT:
        st["poll"], st["polls"] = st["mark"] + first, 0
    while not bound or st["polls"] < bound:
        p = st["poll"]
        seen = _read(d, clock, p, sync)
        st["polls"], st["poll"] = st["polls"] + 1, p + max(period, 1)
        if seen & mask == low:
            st["mark"] = st["h"] = p
            return None
        if d.halted and clock.tick(p - sync) >= round(d.settled_us * 1000):
            return "timeout" if bound else "halted"
    return "timeout"


def reference(d, ops, n, data=None, *, follow=(), sync=0, hz=hp.CLOCK_HZ, state=None):
    """``(why, bytes, stamps, h_us, state)`` of ``ops`` stepped poll by poll on drive ``d``;
    ``state``, a result's, runs the table from its time as ``after`` does."""
    # pylint: disable=too-many-branches,too-many-locals
    if state is None:
        state = {
            "clock": Clock(round(d.now_us * 1000), hz),
            "held": d._core.host_low,
        }  # pylint: disable=protected-access
        state.update(mark=0, h=0, poll=0, polls=0)
    st, clock, held = dict(state), state["clock"], state["held"]
    out, stamps = [], []

    def stop(why):
        st["held"] = held
        return why, bytes(out), stamps, clock.tick(st["h"]) / 1000, st

    for i in range(n):
        acc = data[i] if data is not None else 0
        for row in hp.table(ops):
            op, a, b = row[:3]
            if op == hp.WAIT:
                why = _wait(d, clock, st, row, sync)
                if why:
                    return stop(why)
            elif op == hp.AT:
                if st["mark"] + a < st["h"]:
                    return stop("late")
                st["h"] = st["mark"] + a
            elif op == hp.MARK:
                st["mark"] = st["mark"] + a if b == 0 else st["h"] + a
            elif op in (hp.OUT, hp.PUT):
                t = clock.tick(st["h"])
                if not d.halted:
                    d.run_until((), until_us=t / 1000)
                if op == hp.OUT:
                    held = (held | a) & ~b
                elif ((acc >> (b & 0xFF)) & 1) != (b >> 8 & 1):
                    held |= a
                else:
                    held &= ~a
                d.set_host_low(held | _union(follow, held), at_us=t / 1000)
            elif op == hp.GET:
                acc |= int(bool(_read(d, clock, st["h"], sync) & a)) << b
            elif op == hp.EXPECT:
                if _read(d, clock, st["h"], sync) & a & 0xFF != a >> 8 & a & 0xFF:
                    return stop("expect")
            elif op == hp.STOP and (acc & a) in row[2:]:
                st["matched"] = True
                break
            elif op == hp.IDLE and not d.halted:
                d.run_until((), limit=a)
                st["h"] = max(st["h"], clock.clock_from(round(d.now_us * 1000)))
        out.append(acc & 0xFF)
        stamps.append(d.cycles)
        if st.pop("matched", False):
            return stop("match")
    return stop("done")
