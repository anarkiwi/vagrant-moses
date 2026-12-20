"""The machine's whole state as canonical bytes, and their 16-byte digest.

:func:`canonical` gives the Python machine's bytes as the native ``canonical_state()`` does
(``docs/native.md``, Digest); :func:`hash_bytes` is jennings' ``FlatMemory.digest`` hash.
"""

from __future__ import annotations

import struct

import numpy as np

from .eventsched import PHI1, PHI2

VERSION = 1
_M64 = (1 << 64) - 1
_K = (
    0xA0761D6478BD642F,
    0xE7037ED1A0B428DB,
    0x8EBC6AF09C88C6E3,
    0x589965CC75374CC3,
)
_INPUT_KINDS = {"key": 0, "joy": 1, "restore": 2}
_BRK = 256


def _mum(a: int, b: int) -> int:
    r = a * b
    return (r ^ r >> 64) & _M64


def _mix(h0: int, h1: int, a: int, b: int):
    return (
        _mum(a ^ _K[2] ^ h0, b ^ _K[3]),
        _mum(a ^ _K[1] ^ h1, (b << 29 | b >> 35) & _M64 ^ _K[0]),
    )


def hash_bytes(data) -> bytes:
    """The 16-byte little-endian digest of ``data`` (jennings ``flat::Digest``)."""
    data = bytes(data)
    n, rest = len(data), len(data) % 16
    words = np.frombuffer(data[: n - rest] + bytes(16), "<u8").tolist()
    words[-2:] = struct.unpack("<QQ", data[n - rest :] + bytes(16 - rest))
    words[-1] ^= rest
    h0, h1 = _K[0], _K[1]
    for i in range(0, len(words), 2):
        h0, h1 = _mix(h0, h1, words[i], words[i + 1])
    h0, h1 = _mix(h0, h1, n, (n << 32 | n >> 32) & _M64)
    return (_mum(h0, _K[1]) << 64 | _mum(h1, _K[2])).to_bytes(16, "little")


def _relative(sched, events, out: bytearray) -> None:
    """``events``' pending ones in firing order as ``(index, trigger - now)``, padded."""
    index = {id(e): i for i, e in enumerate(events)}
    rows = [
        (index[id(e)], e.trigger - sched.now) for e in sched.queue if id(e) in index
    ]
    rows += [(0xFF, 0)] * (len(events) - len(rows))
    for i, rel in rows:
        out += struct.pack("<Bq", i, rel)


def _vic(m, out: bytearray) -> None:
    vic, sched = m.vic, m.sched
    sp = vic.sprites
    out += struct.pack("<B", m.ntsc)
    out += bytes(vic.regs)
    out += struct.pack("<BB", sp.exp_flop & 0xFF, sp.dma & 0xFF)
    out += bytes(sp.mc_base) + bytes(sp.mc)
    out += struct.pack(
        "<BBBHB????",
        vic.irq_flags,
        vic.irq_mask,
        vic.yscroll,
        vic.raster_y,
        vic.line_cycle,
        vic.bad_lines_enabled,
        vic.bad_line,
        vic.raster_cond,
        vic.vblanking,
    )
    out += struct.pack("<?q", m.rdy, vic.raster_clk - sched.time(PHI2))
    _relative(sched, [vic.event, vic.badline_event, vic.edge_event], out)


def _cia(sched, cia, out: bytearray) -> None:
    regs, src = cia.regs, cia.source
    now = sched.time(PHI2)
    out += bytes(regs[0:4]) + bytes((regs[12], regs[14], regs[15]))
    for t in (cia.timer_a, cia.timer_b):
        pause = t.pause - now if t.pause > 0 else t.pause
        out += struct.pack(
            "<HHIB?q", t.timer, t.latch, t.state, t.last_control, t.pb_toggle, pause
        )
    out += struct.pack(
        "<?BBB??qq",
        src.new,
        src.icr,
        src.idr,
        src.idr_temp,
        src.scheduled,
        src.asserted,
        min(now - src.last_clear, 2),
        min(now - src.last_set, 2),
    )
    a, b = cia.timer_a, cia.timer_b
    _relative(
        sched,
        [
            a.event,
            a.skip_event,
            b.event,
            b.skip_event,
            src.interrupt_event,
            src.update_idr_event,
            src.set_irq_event,
            src.clear_irq_event,
            cia.b_tick,
        ],
        out,
    )
    out += bytes(regs) + bytes(cia.keys) + bytes(cia.joy)


def _event_ids(m):
    ids = {
        id(m.vic.event): 0,
        id(m.vic.badline_event): 1,
        id(m.vic.edge_event): 2,
        id(m.clear_int): 3,
    }
    for n, cia in enumerate((m.cia1, m.cia2)):
        a, b, src = cia.timer_a, cia.timer_b, cia.source
        events = (
            a.event,
            a.skip_event,
            b.event,
            b.skip_event,
            src.interrupt_event,
            src.update_idr_event,
            src.set_irq_event,
            src.clear_irq_event,
            cia.b_tick,
        )
        for k, event in enumerate(events):
            ids[id(event)] = 4 + 9 * n + k
    return ids


def _cpu(m, out: bytearray) -> None:
    # pylint: disable=import-outside-toplevel
    from .machine import BRK_ENTRIES

    mpu = m.mpu
    layout = _BRK if m.ents is BRK_ENTRIES else m.base >> 3
    if m.reset_pending:
        layout = _BRK + 1
    out += struct.pack(
        "<BBBBBHHiii???HHHH??",
        mpu.a,
        mpu.x,
        mpu.y,
        mpu.sp,
        mpu.p,
        mpu.pc,
        layout,
        m.idx,
        m.base,
        m.exec_at,
        m.rmw,
        m.taken,
        m.cross,
        m.op_pc,
        m.dummy,
        m.vec_addr,
        m.target,
        m.d1x1,
        m.jammed,
    )


def _reu(reu, out: bytearray) -> None:
    out += struct.pack(
        "<IBBHHHHBBHHBBB???BIHIHI??B???BBBB",
        reu.size_kb,
        reu.status,
        reu.command,
        reu.c64,
        reu.c64_shadow,
        reu.base,
        reu.base_shadow,
        reu.bank,
        reu.bank_shadow,
        reu.length,
        reu.length_shadow,
        reu.int_mask,
        reu.control,
        reu.latch,
        reu.armed,
        reu.busy,
        reu.line,
        reu.kind,
        reu.left,
        reu.host,
        reu.raddr,
        reu.hstep,
        reu.rstep,
        bool(reu.phase),
        reu.gate == 1,
        reu.delay,
        reu.last,
        reu.over,
        reu.tail,
        reu.phantom,
        reu.mask,
        reu.value,
        reu.rv,
    )


def _lines(m, out: bytearray) -> None:
    out += struct.pack(
        "<i????i????BiBB",
        m.ic,
        m.pin,
        m.nmi,
        m.iflag,
        m.rdy,
        m.cc,
        *m.asserted,
        m.irq_cause,
        m.irq_count,
        m.nmi_cia,
        m.restore,
    )


def _sids(m, out: bytearray) -> None:
    out += struct.pack("<B", len(m.sids))
    for base in sorted(m.sids):
        dev = m.sids[base]
        out += struct.pack("<I", base)
        if hasattr(dev, "state_bytes"):
            state = bytes(dev.state_bytes(m.sched.time(PHI1)))
            out += struct.pack("<?I", True, len(state)) + state
        else:
            out += b"\0"


def canonical(machine) -> bytes:
    """The canonical bytes of the Python ``machine``: those of the native machine's
    ``canonical_state()`` in the same state. The chips settle on a clone first."""
    m = machine.clone()
    m.vic.sync()
    for cia in (m.cia1, m.cia2):
        for timer in (cia.timer_a, cia.timer_b):
            timer.sync()
            timer.wake()
    out = bytearray(struct.pack("<B?", VERSION, m.ntsc))
    _cpu(m, out)
    out += struct.pack(
        "<BBBI?H", m.port_dir, m.port_data, m.last_read, m.seed, m.dma, len(m.pending)
    )
    for addr, value in m.pending:
        out += struct.pack("<HB", addr, value)
    _lines(m, out)
    _vic(m, out)
    for cia in (m.cia1, m.cia2):
        _cia(m.sched, cia, out)
    ids = _event_ids(m)
    out += struct.pack("<B", len(m.sched.queue))
    for event in m.sched.queue:
        out += struct.pack("<Bq", ids[id(event)], event.trigger - m.sched.now)
    out += struct.pack("<I", len(m.input_queue))
    for event in m.input_queue:
        args = [int(a) for a in event[2:]] + [0, 0]
        out += struct.pack(
            "<qBBBB", max(event[0] - m.t, 0), _INPUT_KINDS[event[1]], *args[:3]
        )
    if m.reu is None:
        out += b"\0"
    else:
        out += b"\1"
        _reu(m.reu, out)
    _sids(m, out)
    out += bytes(-len(out) % 16)
    if m.reu is not None:
        out += bytes(m.reu.ram)
    out += bytes(m.colour) + bytes(m.ram)
    return bytes(out)


def digest(machine) -> bytes:
    """:func:`hash_bytes` of :func:`canonical`: the Python machine's ``digest()``."""
    return hash_bytes(canonical(machine))


__all__ = ["VERSION", "canonical", "digest", "hash_bytes"]
