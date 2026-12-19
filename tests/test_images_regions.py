"""Intervals of one revolution: syncs, blocks, gaps and illegal GCR (from nybulah)."""

import numpy as np

from vagrant_moses.images import gcr, regions
from vagrant_moses.images.regions import (
    Block,
    Blocks,
    agreement,
    canonical,
    chains,
    longest_chain,
    nominal_widths,
    pair_blocks,
    parse,
    ranges,
    windows,
)
from vagrant_moses.images.sector import SectorError
from imagegen import track_bits


def test_primitives():
    bits = np.array([0, 1] + [1] * 40 + [0, 1, 0] * 3, np.uint8)
    assert canonical(bits).tolist() == [0] + [1] * 10 + [0, 1, 0] * 3
    assert len(canonical(np.ones(50, np.uint8))) == gcr.SYNC_MIN_BITS
    starts, ends = np.array([0, 10, 100]), np.array([5, 20, 110])
    assert longest_chain(starts, ends, link=8) == 20
    assert longest_chain(starts[:0], ends[:0]) == 0
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 2, 5000, np.uint8)
    probe = np.roll(ref, -1234)
    probe[100:110] ^= 1
    agree, z, lag, miss = agreement(ref, probe)
    assert lag == 1234 and agree == 1 - 10 / 5000 and z > 60
    assert np.flatnonzero(miss).tolist() == list(range(100, 110))
    assert np.isnan(agreement(ref, ref[:0])[0])
    assert regions.ROTATION_CLASS[0xAA] == regions.ROTATION_CLASS[0x55] == 0x55
    assert ranges([5, 100], [2, 3], 4).tolist() == [5, 9, 100, 104, 108]
    assert windows(np.arange(5), [3], 4).tolist() == [[3, 4, 0, 1]]


def test_parse_edge_tracks():
    killer = parse(np.ones(800, np.uint8))
    assert killer.killer and len(killer.gaps.length) == 0
    assert len(killer.blocks.length) == 0
    blank = parse(np.tile(np.array([0, 1, 0, 1], np.uint8), 200))
    assert not blank.killer and blank.gaps.length.tolist() == [800]
    assert blank.gap_after.tolist() == [Block.NONE]
    assert len(blank.gaps.bytes) == 100 and blank.gap_classes()[1].tolist() == [100]
    starts, ends, members = chains(np.array([0, 10, 100]), np.array([5, 20, 110]), 8)
    assert starts.tolist() == [0, 100] and ends.tolist() == [20, 110]
    assert members.tolist() == [2, 1]
    assert [len(c) for c in chains([], [])] == [0, 0, 0]


def test_dos_track_blocks_and_checksums():
    errors = np.full(gcr.sectors_per_track(1), SectorError.OK, np.uint8)
    errors[3] = SectorError.DATA_CHECKSUM
    rev = parse(track_bits(1, errors=errors))
    n = gcr.sectors_per_track(1)
    assert rev.n == len(rev.bits) and not rev.killer
    assert (rev.block_kind == Block.HEADER).sum() == n
    assert (rev.block_kind == Block.DATA).sum() == n == len(rev.data.index)
    hdr = rev.hdr[rev.block_kind == Block.HEADER]
    assert sorted(hdr[:, 2].tolist()) == list(range(n)) and (hdr[:, 3] == 1).all()
    assert regions.headers_ok(rev.hdr, rev.valid).sum() == n
    bad = rev.data.checksum != 0
    assert bad.sum() == 1 and rev.data.payload.all() and rev.data.whole.all()
    sector = rev.hdr[rev.data.index[bad] - 1, 2]
    assert sector.tolist() == [3]
    assert (rev.gap_after == rev.block_kind).all()
    top, hits = rev.gap_classes()
    assert (top[rev.gaps.length >= 8] == regions.ROTATION_CLASS[0x55]).all()
    assert (hits <= rev.gaps.length // 8).all()
    assert len(rev.zero_start) == 0


def test_nominal_widths():
    kind = np.array([Block.HEADER, Block.DATA, Block.OTHER, Block.DATA], np.uint8)
    length = np.array([1000, 5000, 77, 100])
    widths = nominal_widths(kind, length).tolist()
    assert widths == [regions.HEADER_BITS, regions.DATA_BITS, 77, 100]


def test_pair_blocks_across_rotation_and_turns():
    bits = track_bits(18, seed=3)
    ref = parse(bits)
    turned = np.roll(bits, -2345)
    rev = parse(turned)
    i, j, turn = pair_blocks(rev.blocks, ref.blocks)
    assert len(i) == len(ref.sync_start) and set(turn.tolist()) <= {0, 1}
    mapped = (rev.block_start[i] + 2345) % ref.n
    assert (mapped == ref.block_start[j]).all()
    twice = np.concatenate((turned, turned))
    starts, lengths = gcr.runs_of_ones(twice)
    keep = (starts > 0) & (starts + lengths < len(twice))
    ends = starts[keep] + lengths[keep]
    seg = np.diff(np.append(starts[keep], len(twice))) - lengths[keep]
    kind = regions.block_kinds(twice, ends)[0]
    i, j, turn = pair_blocks(Blocks(twice, ends, seg, kind), ref.blocks)
    assert len(i) == len(ends) and np.bincount(j).max() == 2
    assert ((ends[i] + 2345) % ref.n == ref.block_start[j]).all()
    assert (np.diff(turn[np.argsort(ends[i])]) >= 0).all() and np.ptp(turn) >= 1
