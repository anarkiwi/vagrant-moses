"""vagrant_moses._run_watch's native fold of the instruction and access rings, and vagrant_moses.copies'
of the copy log, against the numpy folds of watch_reference: on free runs and on records made
for the cases a run seldom meets."""

import numpy as np
import pytest
import test_freerun_copies as TC
import test_freerun_native as TN
import test_freerun_media as TM
import watch_reference as R
from progs import assemble

from vagrant_moses import _core, cartridge, copies, freerun
from vagrant_moses import memmap as mm
from vagrant_moses import roms as vroms
from vagrant_moses import smc
from vagrant_moses._run_watch import Watched
from vagrant_moses.machine import ACCESS_CHIPS, ACCESS_DTYPE, HISTORY_DTYPE, Copy

LOOP = 0x0FF0
HANDLER = 0x3000
FRAME = freerun.frame_cycles()
CHIP = {name: i for i, name in enumerate(ACCESS_CHIPS)}


def seen(watch, handlers):
    """Everything ``watch`` gives, its mappings' order included."""
    cycles = watch.rows["cycle"]
    return repr(
        (
            watch.facts(handlers),
            watch.entry_beams(handlers),
            watch.entered.dtype,
            watch.entered.tolist(),
            watch.sid.dtype,
            watch.sid.tolist(),
            watch.mapping(cycles).dtype,
            watch.mapping(cycles).tolist(),
        )
    )


def _program(src):
    img, _, segments = TN._prog(src)  # pylint: disable=protected-access
    return lambda roms: freerun.run(img, 0xC000, 3, segments, roms)


SONG = """
.org $1000
init:
  STA $1100
  RTS
play:
  LDX $1100
  LDA tab,X
  STA $D400,X
  INC $1101
  RTS
tab:
  .byte 7,8,9
end:
"""


def _songs(roms):
    img, labels = assemble(SONG, 0x1000)
    entries = ((labels["init"], 0x37), (labels["play"], 0x37))
    return freerun.play(img, [(0x1000, labels["end"])], entries, [1, 3], 3, roms)


def _cartridge(roms):
    return freerun.play(b"", (), None, [1], 3, roms, cartridge=TM._autostart())


RUNS = {
    "raster": _program(TN.RASTER),
    "mapped": _program(TN.MAPPED),
    "nops": _program(TN.NOPS),
    "copies": _program(TC.TRICKS),
    "songs": _songs,
    "cartridge": _cartridge,
}


@pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)
@pytest.mark.parametrize("step", [None, 7])
@pytest.mark.parametrize("name", RUNS)
def test_a_free_run_gives_the_reference_s_facts(monkeypatch, name, step):
    """A fold a frame, and one every few cycles, which cuts inside instructions and entries."""
    roms = freerun.real_roms()
    go = freerun._Host.go  # pylint: disable=protected-access

    def stepped(self, *args):
        self.step = step or self.step
        go(self, *args)

    monkeypatch.setattr(
        freerun._Host, "go", stepped
    )  # pylint: disable=protected-access

    def ran(watched, recorder):
        got = []

        class Kept(watched):
            def __init__(self, *args):
                super().__init__(*args)
                got.append(self)

        monkeypatch.setattr(freerun, "Watched", Kept)
        monkeypatch.setattr(freerun, "_Copies", recorder)
        facts = RUNS[name](roms)
        return repr(facts), [seen(w, list(facts.entries)) for w in got]

    facts, got = ran(Watched, copies.Recorder)
    assert got and (facts, got) == ran(R.Watched, R.Recorder)


class Rings:
    """A stand-in for the native machine, its rings' batches given."""

    ntsc = False
    cycle = 0
    history_armed = access_armed = False

    def __init__(self, batches, events=()):
        self.batches, self.events, self.at = batches, list(events), -1

    def history_arm(self, limit):
        self.history_armed = limit > 0

    access_arm = history_arm

    def history_disarm(self):
        self.history_armed = False

    access_disarm = history_disarm

    def history_array(self, take=True):
        """The next batch's instructions; before the first, none."""
        assert take
        self.at += 1
        return self.batches[self.at - 1][0] if self.at else np.zeros(0, HISTORY_DTYPE)

    def access_array(self):
        """The batch's accesses and how many were lost."""
        if not self.at:
            return np.zeros(0, ACCESS_DTYPE), 0
        return self.batches[self.at - 1][1:]

    def beam(self, cycles):
        """The beam a hundred cycles into a frame at cycle 0."""
        per = mm.video(False).cycles_per_line
        frame, at = np.divmod(np.asarray(cycles) + 100, FRAME)
        return frame, at // per, at % per


def fetches(*rows):
    """Instruction ring records of ``(cycle, pc, mapping, opcode)``."""
    return np.array(
        [(c, pc, bank, (op, 0, 0)) for c, pc, bank, op in rows], HISTORY_DTYPE
    )


def accesses(*rows):
    """Access ring records of ``(cycle, start, pc, op, addr, chip, write)``, with a ``dummy``
    eighth."""
    made = [
        (c, start, pc, op, addr, 5 << 7 | 7, c & 0xFF, CHIP[chip], write, any(dummy))
        for c, start, pc, op, addr, chip, write, *dummy in rows
    ]
    return np.array(made, ACCESS_DTYPE)


def both(phased, *batches, events=(), handlers=(HANDLER,)):
    """The fold of ``batches``, the last taken as the ``last``, which gives what the reference
    does after every take."""
    native, old = (
        kind(Rings(batches, events), phased, LOOP, FRAME)
        for kind in (Watched, R.Watched)
    )
    for i in range(len(batches)):
        native.take(last=i == len(batches) - 1)
        old.take(last=i == len(batches) - 1)
        assert seen(native, handlers) == seen(old, handlers)
    return native


OPEN = [(0, True)]


def test_only_the_open_phases_are_observed():
    rows = [(10 * k, 0x1000 + k, 7, 0xEA) for k in range(1, 9)]
    phased = [(20, True), (40, False), (60, True), (70, True)]
    f = both(phased, (fetches(*rows), accesses(), 0)).facts(())
    assert [pc for pc, _ in f["bank_fetches"]] == [
        0x1002,
        0x1003,
        0x1006,
        0x1007,
        0x1008,
    ]
    assert [(a, b) for a, _, b, _ in f["bank_edges"]] == [
        (0x1002, 0x1003),
        (0x1007, 0x1008),
    ]


def test_nothing_is_observed_before_the_first_phase_or_at_the_idle_loop():
    batch = (
        fetches((5, 0x1000, 7, 0xEA), (7, LOOP, 7, 0x4C), (10, 0x1001, 7, 0xEA)),
        accesses(),
        0,
    )
    assert not both([], batch).facts(())["bank_fetches"]
    f = both(OPEN, batch).facts(())
    assert list(f["bank_fetches"]) == [(0x1000, 7), (0x1001, 7)] and not f["bank_edges"]


def test_the_last_instruction_s_accesses_wait_for_the_rest():
    """``LDA (zp),Y`` cut between its pointer's bytes: its third read is its data."""
    at = 10, 0x1000, 0xB1
    pointer = [(12, *at, 0xFB, "ram", False), (13, *at, 0xFC, "ram", False)]
    w = both(
        OPEN,
        (fetches((10, 0x1000, 6, 0xB1)), accesses(pointer[0]), 0),
        (fetches(), accesses(pointer[1]), 0),
        (fetches((15, 0x1002, 7, 0xEA)), accesses((14, *at, 0x2000, "ram", False)), 0),
    )
    assert w.facts(())["bank_accesses"] == {(0x1000, False, 6): [0x2000]}


def test_dummy_accesses_are_left_out():
    """``INC $D019``'s second store is its data, its first a dummy."""
    at = 10, 0x1000, 0xEE, 0xD019, "vic"
    bus = accesses(*((13 + k, *at, k > 0, k == 1) for k in range(3)))
    f = both(OPEN, (fetches((10, 0x1000, 7, 0xEE)), bus, 0)).facts(())
    beams = {kind: v for (_, _, kind), v in f["io_beams"].items()}
    assert beams == {"read": [[1, 50]], "write": [[1, 52]]}


def test_vector_reads_enter_the_next_instruction():
    """An IRQ's entry, a ``BRK``'s, and an NMI's with no instruction yet after it."""
    rows = (10, 0x1000, 7, 0xEA), (20, HANDLER, 5, 0x00), (30, HANDLER + 1, 5, 0xEA)
    bus = accesses(
        (17, 12, 0x1001, 256, 0xFFFE, "kernal", False),
        (18, 12, 0x1001, 256, 0xFFFF, "kernal", False),
        (25, 20, HANDLER, 0x00, 0xFFFE, "kernal", False),
        (41, 32, HANDLER, 512, 0xFFFA, "kernal", False),
    )
    w = both(OPEN, (fetches(*rows), bus, 0), events=[(13, "irq_entry"), (14, "irq")])
    assert w.entered.tolist() == [[20, HANDLER, 5], [30, HANDLER + 1, 5]]
    assert w.entry_beams([HANDLER]) == ({HANDLER: [[1, 50]]}, {(HANDLER, 5): [[1, 50]]})


def test_io_and_cartridge_reads_and_the_sid():
    """Only what a chip answered in the I/O page has a beam; a SID store counts in any phase."""
    bus = accesses(
        (13, 10, 0x1000, 0xAD, 0xD012, "vic", False),
        (23, 20, 0x1003, 0xAD, 0xD012, "ram", False),
        (33, 30, 0x1006, 0xAD, 0x8000, "roml", False),
        (43, 40, 0x1009, 0x8D, 0xD438, "sid", True),
        (FRAME + 13, FRAME + 10, 0x1000, 0xAD, 0xD012, "vic", False),
    )
    starts = [(int(a["start"]), int(a["pc"]), 7, int(a["op"])) for a in bus]
    w = both([(0, True), (40, False), (50, True)], (fetches(*starts), bus, 0))
    f = w.facts(())
    assert f["bank_io_beams"] == {(0x1000, 0xD012, "read", 7): [[1, 50]]}
    assert f["cart_reads"] == {(0x1006, 5): [0x8000]}
    assert np.flatnonzero(w.sid).tolist() == [0x18] and w.sid[0x18] == 43


def test_empty_takes_keep_what_waits():
    none = fetches(), accesses(), 0
    bus = accesses((3, 0, 0x1000, 0x8D, 0x2000, "ram", True))
    w = both(
        OPEN, none, (fetches(), bus, 0), (fetches((0, 0x1000, 7, 0x8D)), accesses(), 0)
    )
    assert w.facts(())["bank_accesses"] == {(0x1000, True, 7): [0x2000]}
    assert not any(both(OPEN, none, none).facts(()).values())


def test_a_lost_access_is_an_error():
    w = Watched(
        Rings([(fetches((0, 0x1000, 7, 0xEA)), accesses(), 1)]), OPEN, LOOP, FRAME
    )
    with pytest.raises(RuntimeError, match="incomplete CPU access trace"):
        w.take()


@pytest.mark.parametrize("seed", range(20))
def test_random_rings_give_the_reference_s_facts(seed):
    """Streams of instructions with random accesses, phases and entries, cut anywhere."""
    rng = np.random.default_rng(seed)
    n = 400
    start = np.cumsum(rng.integers(2, 200, n))
    pc = rng.choice([0x1000, 0x1003, 0x1006, LOOP, HANDLER], n)
    bank = rng.choice([5, 7, 0x2C7], n)
    ops = rng.integers(0, 256, n)
    rows = list(zip(start.tolist(), pc.tolist(), bank.tolist(), ops.tolist()))
    bus = []
    for at, p, _, op in rows:
        for k in range(rng.integers(0, 6)):
            chip = rng.choice(ACCESS_CHIPS)
            addr = rng.choice(
                [0xD012, 0xD418, 0xD43F, 0x8000, 0xFFFA, 0xFFFE, 0xCFFF, 0xE000]
            )
            kind = rng.choice([op, op, op, 256, 512, 257])
            write, dummy = rng.random(2) < 0.3
            bus.append(
                (at + k // 2, at + (kind > 255), p, kind, addr, chip, write, dummy)
            )
    marks = np.sort(rng.integers(0, start[-1], 30)).tolist()
    phased = [(c, bool(rng.random() < 0.7)) for c in marks]
    cuts = np.sort(rng.integers(0, start[-1] + 9, 12))
    batches = [
        (fetches(*r), accesses(*b), 0)
        for r, b in zip(_cut(rows, cuts, 0), _cut(bus, cuts, 0), strict=True)
    ]
    events = [(int(c), "irq_entry") for c in start[::7]]
    w = both(phased, *batches, events=events)
    assert all(
        w.facts([HANDLER])[k] for k in ("bank_edges", "bank_io_beams", "entry_beams")
    )


def _cut(rows, cuts, key):
    """``rows``, ascending in column ``key``, cut at each of ``cuts``."""
    at = np.searchsorted([r[key] for r in rows], cuts).tolist()
    return [rows[lo:hi] for lo, hi in zip([0, *at], [*at, len(rows)])]


def _watch(table=smc.trace_table(), frame=FRAME):
    return _core.Watch(table, [1], [12], 2, LOOP, frame)


def test_records_of_another_layout_are_refused():
    w, none = _watch(), (fetches(), accesses())
    w.take(*none, [], 0, False)
    moved = np.dtype({**HISTORY_DTYPE.fields, "pc": (np.dtype("<u2"), 10)})
    renamed = np.dtype(
        [(n.replace("start", "began"), k) for n, k in ACCESS_DTYPE.descr]
    )
    signed = np.dtype(
        [(n, "<i8" if n == "cycle" else HISTORY_DTYPE[n]) for n in HISTORY_DTYPE.names]
    )
    for bad in (
        moved,
        signed,
        np.dtype("u1"),
        np.dtype(HISTORY_DTYPE.descr + [("a", "u1")]),
    ):
        with pytest.raises(ValueError, match="records are"):
            w.take(np.zeros(1, bad), none[1], [], 0, False)
    with pytest.raises(ValueError, match="records are"):
        w.take(none[0], np.zeros(1, renamed), [], 0, False)
    with pytest.raises(ValueError):
        w.take(np.zeros(4, HISTORY_DTYPE)[::2], none[1], [], 0, False)


def test_a_fold_needs_a_whole_table_and_a_frame():
    with pytest.raises(ValueError, match="one entry per opcode"):
        _watch(table=bytes(510))
    with pytest.raises(ValueError, match="no cycles"):
        _watch(frame=0)


class Log(TC._Machine):  # pylint: disable=protected-access
    """A stand-in for the native machine's copy recorder, each take's log given."""

    def __init__(self, logs):
        super().__init__([], 3)
        self.logs = list(logs)

    def copies(self, take=False):
        return self.logs.pop(0) if self.logs else []


def test_random_copies_give_the_reference_s_runs():
    rng = np.random.default_rng(1)
    chips = sorted(copies.MEMORY) + ["vic"]
    mappings = [7, 5, 1 << 7 | 0x47, 2 << 7 | 0x47, 2 << 7 | 0x4F]
    logs = [
        [
            Copy(
                int(rng.integers(100)),
                int(rng.choice([0x1000, 0xFB41])),
                0x400 + int(rng.integers(40)),
                int(rng.choice([0xBD, 0x8000, 0x8001])),
                str(rng.choice(["ram", "ram", "sid"])),
                str(rng.choice(chips)),
                bool(rng.integers(2)),
                int(rng.choice(mappings)),
                7,
            )
            for _ in range(rng.integers(0, 60))
        ]
        for _ in range(12)
    ]
    kw = {"loaders": {(0xFB41, 0xBD)}, "mapping": lambda cycles: 4 + cycles % 4}

    def folded(kind):
        rec = kind(Log(logs), lambda cycles: cycles < 70, **kw)
        for _ in logs:
            rec.take()
        return repr(rec.close())

    got = folded(copies.Recorder)
    assert got == folded(R.Recorder)
    assert cartridge.mapping(mappings[2]).bank == 1 and "(4096, 1): [[" in got


def test_a_copy_log_of_another_shape_is_refused():
    made = [("ram",), ("roml",), [], 2]
    with pytest.raises(ValueError, match="a copy's fields"):
        _core.Copies(Copy._fields[::-1], *made)
    fold = _core.Copies(Copy._fields, *made)
    fold.read([Copy(1, 2, 3, 4, "ram", "ram", False)])
    with pytest.raises(ValueError, match="one mapping per copy"):
        fold.keep(np.zeros(2, np.int64))
