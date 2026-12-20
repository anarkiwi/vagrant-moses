"""Host programs (``run_host``): adapter loop tables run natively beside the drives, checked
against the drives' own programs and against the same tables stepped poll by poll in
Python."""

from __future__ import annotations

import numpy as np
import pytest

from hostprogs import (
    ATN,
    BUF,
    DATA,
    sr_read,
    sr_read_tables,
    sr_receiver,
    sr_sender,
    sr_write_table,
    xb_read_tables,
    xb_sender,
)
from hostref import Clock, Counting, reference
from test_drive import CODE, drive
from vagrant_moses import hostprog as hp
from vagrant_moses.drive import LINES, Drives

PAYLOAD = bytes([0x00, 0xFF, 0x3C, 0xA5, 0x01, 0x80, 0x5A, 0xC3])
BUDGET = 200_000


def inverted(data):
    """``data`` with every bit flipped: a shift register's 1 leaves its line released."""
    return bytes(~b & 0xFF for b in data)


def same_traces(a, b):
    """Whether drives ``a`` and ``b`` ran the same instructions, accesses and mechanics.

    The line trace is left out: its host entries record the bus as known when the host
    acted, which depends on how far the drives had run by then."""
    ta, tb = a.take_trace(), b.take_trace()
    return all(np.array_equal(ta[k], tb[k]) for k in ("inst", "access", "mech"))


def halted_drive():
    """A drive whose ``call`` has returned."""
    d = drive()
    d.write(CODE, b"\x60")
    d.call(CODE)
    assert d.run_until_halted(100)
    return d


def xb_read(d, n, **kw):
    """The XB read tables for ``n`` bytes on ``d``: the body's result."""
    head, body = xb_read_tables(kw.get("sync", 1))
    kw = {"sync": 1, "budget": BUDGET, **kw}
    r = d.run_host(head, 1, **kw)
    assert r.why == "done"
    return d.run_host(body, n, after=r, **kw)


@pytest.mark.parametrize("model", ["1541", "1571"])
@pytest.mark.parametrize("sync", [0, 1, 3])
def test_an_xb_read_samples_the_pairs_the_drive_puts_out(model, sync):
    r = xb_read(xb_sender(PAYLOAD, model), len(PAYLOAD), sync=sync)
    assert (r.why, r.data) == ("done", PAYLOAD)


@pytest.mark.parametrize("model", ["1581", "1571"])
def test_an_srq_read_samples_the_bytes_the_6526_shifts_out(model):
    d = sr_sender(PAYLOAD, model)
    data, r = sr_read(d, len(PAYLOAD), sync=1, budget=BUDGET)
    assert (r.why, data) == ("done", inverted(PAYLOAD))
    assert d.hz == {"1581": 2_000_000, "1571": 1_000_000}[model]


@pytest.mark.parametrize("model", ["1581", "1571"])
def test_an_srq_write_clocks_bytes_into_the_6526(model):
    d = sr_receiver(len(PAYLOAD), model)
    r = d.run_host([(hp.OUT, DATA, 0)], 1)
    r = d.run_host(sr_write_table(), len(PAYLOAD), PAYLOAD, after=r)
    assert r.why == "done" and r.releases[LINES["srq"]] == 8 * len(PAYLOAD)
    assert d.run_until_halted(20_000) and d.read(BUF, len(PAYLOAD)) == PAYLOAD


def test_a_header_then_a_body_keeps_one_clock_without_drift():
    d = xb_sender(PAYLOAD)
    head, body = xb_read_tables()
    h = d.run_host(head, 1, sync=1)
    r = d.run_host(body, len(PAYLOAD), sync=1, after=h)
    assert r.state.mark - h.state.mark == len(PAYLOAD) * 65 * 16
    assert r.mark_us - h.mark_us == pytest.approx(len(PAYLOAD) * 65.0, abs=1e-9)


@pytest.mark.parametrize("sync,first,period", [(0, 0, 6), (2, 3, 7), (1, 5, 5)])
def test_a_wait_ends_on_the_first_poll_of_its_grid_that_sees_the_change(
    sync, first, period
):
    d = drive()
    start = d.now_us
    r = d.run_host(
        [(hp.AT, 100), (hp.OUT, ATN, 0), hp.wait(ATN, ATN, first, period)], 1, sync=sync
    )
    m = -(-(100 + sync - first) // period)
    assert r.why == "done" and r.state.mark == first + m * period
    assert r.mark_us == pytest.approx(start + r.state.mark / 16, abs=1e-3)


def test_a_continued_wait_keeps_its_grid_and_its_count():
    head, _ = xb_read_tables()
    r = xb_sender(PAYLOAD).run_host(head[:3], 1)
    assert (
        r.why == "done"
        and r.state.mark == 6 * (r.state.polls - 1)
        and r.state.polls > 5
    )


@pytest.mark.parametrize("sync", [0, 1])
def test_a_wait_runs_out_of_polls_with_the_drives_short_of_the_last(sync):
    d, ref = drive(), drive()
    start = d.now_us
    ops = [hp.wait(ATN, ATN, 4, 6, 50), (hp.AT, 0), (hp.OUT, DATA, 0)]
    r = d.run_host(ops, 1, sync=sync)
    last = 4 + 49 * 6
    assert (r.why, r.state.polls, r.state.pc, r.state.last_poll) == (
        "timeout",
        50,
        0,
        last,
    )
    assert r.state.last_poll_us == pytest.approx(start + last / 16, abs=1e-3)
    assert start + (last - sync - 16) / 16 < d.now_us <= start + (last - sync) / 16
    why, *_ = reference(ref, ops, 1, sync=sync)
    assert why == "timeout" and ref.cycles == d.cycles


def test_a_first_call_takes_the_lines_held_at_its_origin():
    d = drive()
    start = d.now_us
    d.set_host_low(ATN, at_us=start + 5)
    r = d.run_host([(hp.OUT, DATA, 0)], 1, at_us=start + 10)
    assert r.host_low == ATN | DATA and r.state.held == ATN | DATA


def test_stamps_carry_each_bytes_detection():
    d = xb_sender(PAYLOAD)
    head, body = xb_read_tables()
    h = d.run_host(head, 1, sync=1)
    r = d.run_host(body, len(PAYLOAD), sync=1, after=h, stamps=True)
    assert np.diff(r.marks_us) == pytest.approx([65.0] * (len(PAYLOAD) - 1), abs=1e-3)
    assert r.marks_us[0] == pytest.approx(h.mark_us + 65.0, abs=1e-3)
    assert d.run_host(body, 1, sync=1, after=r).marks_us is None


def test_a_long_wait_runs_the_drives_between_changes_not_poll_by_poll():
    d = drive()
    d._core = Counting(d._core)  # pylint: disable=protected-access
    r = d.run_host([hp.wait(ATN, ATN, 0, 6, 200_000)], 1)
    assert r.why == "timeout" and d._core.calls == 1  # pylint: disable=protected-access
    assert r.cycle >= 200_000 * 6 // 16 - 10


def test_at_never_moves_the_host_back():
    r = drive().run_host([(hp.AT, 10), (hp.AT, 10), (hp.AT, 5)], 1)
    assert (r.why, r.state.pc, r.state.h) == ("late", 2, 10)


def test_mark_strides_or_restarts_from_the_host():
    d = drive()
    r = d.run_host([(hp.AT, 30), (hp.MARK, 100, 0), (hp.AT, 5)], 1)
    assert (r.state.mark, r.state.h) == (100, 105)
    r = d.run_host([(hp.MARK, 7, 1), (hp.AT, 0)], 1, after=r)
    assert (r.state.mark, r.state.h) == (112, 112)


def test_expect_stops_on_other_levels():
    d = drive()
    ok = d.run_host([(hp.OUT, ATN, 0), (hp.AT, 4), hp.expect(ATN, ATN)], 1)
    assert ok.why == "done"
    bad = d.run_host([(hp.AT, 8), hp.expect(ATN, 0)], 1, after=ok)
    assert (bad.why, bad.state.pc) == ("expect", 1)


def test_outputs_land_at_the_host_time_with_the_drives_run_up_to_it():
    d = drive()
    start = d.now_us
    r = d.run_host([(hp.AT, 40), (hp.OUT, ATN, 0)], 1)
    assert r.h_us == pytest.approx(start + 2.5) and d.now_us <= r.h_us
    assert d.lines_at(start + 2.49)["atn"] and not d.lines_at(start + 2.5)["atn"]
    assert r.host_low == ATN


@pytest.mark.parametrize(
    "model,sync,rise_us", [("1541", 1, 0.0), ("1541", 0, 0.5), ("1571", 2, 0.0)]
)
def test_the_native_xb_read_steps_as_the_reference(model, sync, rise_us):
    head, body = xb_read_tables(sync)
    n = 5
    ref = xb_sender(PAYLOAD[:n], model, rise_us=rise_us)
    nat = xb_sender(PAYLOAD[:n], model, rise_us=rise_us)
    ref.set_trace(True)
    nat.set_trace(True)
    why, data, stamps, h_us, st = reference(ref, head, 1, sync=sync)
    assert why == "done"
    why, data, stamps, h_us, _ = reference(ref, body, n, sync=sync, state=st)
    r = nat.run_host(head, 1, sync=sync)
    r = nat.run_host(body, n, sync=sync, after=r, stamps=True)
    assert (r.why, r.data, list(r.stamps)) == (why, data, stamps) and data == PAYLOAD[
        :n
    ]
    assert r.h_us == pytest.approx(h_us) and nat.cycles == ref.cycles
    assert same_traces(nat, ref)


@pytest.mark.parametrize("model", ["1581", "1571"])
def test_the_native_srq_read_steps_as_the_reference(model):
    n = 4
    ref, nat = sr_sender(PAYLOAD[:n], model), sr_sender(PAYLOAD[:n], model)
    ref.set_trace(True)
    nat.set_trace(True)
    head, body, last = sr_read_tables(16_000_000 // ref.hz)
    got, st = b"", None
    for ops, count in ((head, 1), (body, n - 1), (last, 1)):
        why, data, _, h_us, st = reference(ref, ops, count, sync=1, state=st)
        got += data if ops is not head else b""
    data, r = sr_read(nat, n, sync=1)
    assert (r.why, data) == (why, got) and got == inverted(PAYLOAD[:n])
    assert r.h_us == pytest.approx(h_us) and nat.cycles == ref.cycles
    assert same_traces(nat, ref)


def test_a_burst_is_one_native_call_where_poll_stepping_makes_dozens_a_byte():
    n = len(PAYLOAD)
    ref = sr_sender(PAYLOAD, "1581")
    head, body, _ = sr_read_tables(8)
    st = reference(ref, head, 1, sync=1)[-1]
    ref._core = Counting(ref._core)  # pylint: disable=protected-access
    reference(ref, body, n - 1, sync=1, state=st)
    per_byte = ref._core.calls / (n - 1)  # pylint: disable=protected-access
    d = sr_sender(PAYLOAD, "1581")
    h = d.run_host(head, 1, sync=1)
    d._core = Counting(d._core)  # pylint: disable=protected-access
    r = d.run_host(body, n - 1, sync=1, after=h)
    assert r.why == "done" and d._core.calls == 1  # pylint: disable=protected-access
    assert per_byte >= 30


@pytest.mark.parametrize("model", ["1581", "1571"])
def test_a_stop_ends_the_burst_after_a_matching_byte(model):
    n, at = 6, 3
    head, body, _ = sr_read_tables(16_000_000 // sr_sender(b"", model).hz)
    ops = (
        body[:16] + [hp.stop(0xFF, 0x11, inverted(PAYLOAD[at : at + 1])[0])] + body[16:]
    )
    ref, nat = sr_sender(PAYLOAD[:n], model), sr_sender(PAYLOAD[:n], model)
    st = reference(ref, head, 1, sync=1)[-1]
    want = reference(ref, ops, n - 1, sync=1, state=st)
    r = nat.run_host(ops, n - 1, sync=1, after=nat.run_host(head, 1, sync=1))
    assert (r.why, r.data) == ("match", inverted(PAYLOAD[: at + 1]))
    assert (r.why, r.data) == want[:2] and r.h_us == pytest.approx(want[3])
    assert nat.cycles == ref.cycles and r.state.pc == 16
    with pytest.raises(ValueError):
        hp.stop(0xFF)


def test_bits_past_the_eighth_are_kept_as_words():
    d = drive()
    ops = [(hp.PUT, ATN, 0), (hp.AT, 4), (hp.GET, ATN, 8), (hp.GET, ATN, 15)]
    r = d.run_host(ops, 2, b"\x01\x02")
    assert r.data == b"\x01\x02" and r.words.tolist() == [0x8101, 0x0002]


def test_a_first_call_can_start_at_a_time_ahead():
    d = drive()
    start = d.now_us
    r = d.run_host([(hp.AT, 16), (hp.OUT, ATN, 0)], 1, at_us=start + 10)
    assert r.why == "done" and r.h_us == pytest.approx(start + 11)
    assert d.lines_at(start + 10.99)["atn"] and not d.lines_at(start + 11)["atn"]
    late = d.run_host([(hp.AT, 0)], 1, at_us=start)
    assert late.why == "late" and late.data == b""


def test_host_can_start_after_the_last_sample_before_a_cycle_ends():
    leader, reader = drive(), drive()
    leader.write(CODE, b"\xea")
    reader.write(CODE, b"\xad\x00\x18")
    leader.call(CODE)
    reader.call(CODE)
    bus = Drives([leader, reader])
    edge = leader.now_us + 1.75
    bus.run_until((), until_us=edge)
    assert reader.now_us < edge < leader.now_us
    ops = [(hp.OUT, DATA, 0)]
    assert reader.run_host(ops, 1, at_us=edge - 0.25).why == "late"
    assert reader.run_host(ops, 1, at_us=edge).why == "done"
    bus.run(4)
    assert reader.a & 1


def test_a_wait_past_its_budget_stops():
    d = drive()
    r = d.run_host([hp.wait(ATN, ATN, 0, 6)], 3, budget=5_000)
    assert r.why == "budget" and r.data == b"" and r.state.pc == 0


def test_a_wait_on_halted_drives_stops_halted_or_times_out():
    d = halted_drive()
    assert d.run_host([hp.wait(ATN, ATN, 0, 6)], 1).why == "halted"
    assert d.run_host([hp.wait(ATN, ATN, 0, 6, 9)], 1).why == "timeout"


def test_a_limit_resumes_to_the_same_end():
    n = len(PAYLOAD)
    whole = xb_read(xb_sender(PAYLOAD), n)
    d = xb_sender(PAYLOAD)
    head, body = xb_read_tables()
    r = d.run_host(head, 1, sync=1, budget=BUDGET)
    r, calls = d.run_host(body, n, sync=1, after=r, limit=40), 1
    while r.why == "limit":
        r, calls = d.run_host(body, n, sync=1, resume=r, limit=40), calls + 1
    assert calls > 5 and (r.why, r.data, r.cycle) == ("done", whole.data, whole.cycle)


@pytest.mark.parametrize("byte,outputs", [(0, 0), (0, 5), (1, 17), (2, 0)])
def test_a_cut_makes_that_many_outputs_from_its_byte_and_no_more(byte, outputs):
    d = sr_receiver(4)
    r = d.run_host(sr_write_table(), 4, PAYLOAD, cut=(byte, outputs))
    assert (r.why, r.done, r.cut_ops) == ("cut", byte + outputs // 32, outputs)


def test_follow_holds_lines_with_the_host_and_releases_them():
    d = drive()
    follow = [(ATN, DATA)]
    ops = [(hp.OUT, ATN, 0), (hp.AT, 16), (hp.GET, DATA, 0), (hp.OUT, 0, ATN)]
    r = d.run_host(ops + [(hp.AT, 32), (hp.GET, DATA, 1)], 1, follow=follow)
    assert r.data == b"\x01" and r.host_low == 0
    r = d.run_host([(hp.OUT, ATN, 0)], 1, follow=follow)
    assert r.host_low == ATN | DATA


def test_put_holds_a_line_for_a_bit_and_inverts_on_request():
    d = drive()
    r = d.run_host([(hp.PUT, ATN, 0), (hp.AT, 4), (hp.GET, ATN, 1)], 2, b"\x01\x00")
    assert r.data == b"\x03\x00"
    r = d.run_host(
        [(hp.PUT, ATN, 0 | 1 << 8), (hp.AT, 4), (hp.GET, ATN, 1)], 1, b"\x01"
    )
    assert r.data == b"\x01"


def test_idle_runs_the_drives_and_stops_on_halted_ones():
    d = drive()
    before = d.cycles
    r = d.run_host([(hp.IDLE, 1000)], 3)
    assert r.why == "done" and 3000 <= r.cycle - before < 3010
    assert r.state.h >= (r.cycle - before) * 16 - 16
    d = halted_drive()
    before = d.cycles
    assert d.run_host([(hp.IDLE, 1000)], 5).cycle == before


@pytest.mark.parametrize("sender_first", [True, False])
def test_two_drives_run_together_under_a_program(sender_first):
    a, b = xb_sender(PAYLOAD[:3]), drive("1571")
    bus = Drives([a, b] if sender_first else [b, a])
    head, body = xb_read_tables()
    r = bus.run_host(head, 1, sync=1, budget=BUDGET)
    r = bus.run_host(body, 3, sync=1, after=r)
    assert r.data == PAYLOAD[:3] and abs(a.now_us - b.now_us) < 8.0


def test_bad_programs_are_refused():
    d = drive()
    with pytest.raises(ValueError):
        d.run_host([(10, 0, 0)], 1)
    with pytest.raises(ValueError):
        d.run_host([(hp.PUT, DATA, 0)], 3, b"\x01")
    with pytest.raises(ValueError):
        d.run_host([(hp.AT, 0)], 1, clock_hz=0)
    r = d.run_host([(hp.AT, 0)], 1)
    with pytest.raises(ValueError):
        d.run_host([(hp.AT, 0)], 1, resume=r, after=r)
    assert hp.table(np.zeros(2, dtype=hp.OP_DTYPE)) == [(0,) * 5] * 2
    assert hp.table([(hp.AT, 3)]) == [(hp.AT, 3, 0, 0, 0)]


def test_a_prepared_table_runs_as_its_rows():
    head, body = xb_read_tables()
    prog = hp.prepare(body)
    assert hp.table(prog) is prog and list(prog) == hp.table(body)
    a, b = xb_sender(PAYLOAD), xb_sender(PAYLOAD)
    ra = a.run_host(body, 4, sync=1, after=a.run_host(head, 1, sync=1))
    rb = b.run_host(prog, 4, sync=1, after=b.run_host(head, 1, sync=1))
    assert (ra.data, ra.cycle, ra.h_us) == (rb.data, rb.cycle, rb.h_us)


def test_reference_half_ticks_round_up_and_clip_at_origin():
    clock = Clock(2, 400_000_000)
    assert [clock.tick(c) for c in range(-2, 3)] == [0, 0, 2, 5, 7]
