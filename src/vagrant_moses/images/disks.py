"""Disk images to and from the drives' media: :class:`~vagrant_moses.drive.Disk` (GCR
cells by ``(side, halftrack)``) and :class:`~vagrant_moses.drive.MfmDisk` (1581 bytes).

:func:`sniff` names an image's kind from its content, :func:`parse` reads it into its
format's object, :func:`to_disk` turns that into media and :func:`from_disk` back.
A KryoFlux stream set is a directory, a stream file's path, a zip or a
``{name: bytes}`` mapping (:func:`kryoflux.read_streams`).
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Mapping

import numpy as np

from ..drive import MARK, Disk, MfmDisk, MfmTrack, Track
from . import d81 as _d81
from . import image as _image
from . import imd, kryoflux, mfm
from .convert import d64_to_g64, d71_to_g64, g64_to_d64, g64_to_d71, nib_to_g64
from .d64 import D64_SIZES, read_d64, write_d64
from .d71 import D71_SIZES, read_d71, write_d71
from .d81 import D81, D81_SIZES, read_d81, write_d81
from .g64 import FIRST_HALFTRACK, G64, G64_HALFTRACKS, G64_SIGNATURE, G71_SIGNATURE
from .g64 import SIDE1, G64Track, read_g64, write_g64
from .gcr import density, to_bits, to_bytes
from .nbz import lz_decompress, read_nbz, write_nbz
from .nib import NB2_PASSES, NIB_HEADER, NIB_SIGNATURE, NIB_TABLE, NIB_TRACK, Nib
from .nib import NibEntry, read_nib, write_nib
from .p64 import P64, P64_SIGNATURE, read_p64, track_cells, track_from_bits
from .p64 import track_zone, write_p64
from .scp import is_scp, read_scp

GCR_KINDS = ("d64", "d71", "g64", "g71", "nib", "nb2", "nbz", "p64", "scp", "kryoflux")
MFM_KINDS = ("d81", "imd")
KINDS = GCR_KINDS + MFM_KINDS
WRITABLE = ("d64", "d71", "g64", "g71", "nib", "nbz", "p64", "d81")
#: The drive model (``drive.MODELS``) of each image kind.
DRIVE_MODELS = {kind: "1541" for kind in GCR_KINDS} | {
    "d71": "1571",
    "g71": "1571",
    "d81": "1581",
    "imd": "1581",
}
LAST_HALFTRACK = FIRST_HALFTRACK + G64_HALFTRACKS - 1


def _bytes(data_or_path) -> bytes:
    if isinstance(data_or_path, (bytes, bytearray, memoryview)):
        return bytes(data_or_path)
    return pathlib.Path(os.fspath(data_or_path)).read_bytes()


def is_nb2(buf) -> bool:
    """Whether a MNIB-1541-RAW image holds sixteen passes per entry (NB2)."""
    table = np.frombuffer(buf, np.uint8, NIB_HEADER - NIB_TABLE, NIB_TABLE)
    table = table.reshape(-1, 2)
    entries = int(np.argmin(np.append(table[:, 0], 0) != 0))
    size = NIB_HEADER + entries * 4 * NB2_PASSES * NIB_TRACK
    return entries > 0 and len(buf) >= size


def signature_kind(buf):
    """The kind an image's signature names (G64/G71, P64, NIB/NB2, SCP, IMD, a zip of
    KryoFlux streams), or None."""
    for signature, kind in (
        (G64_SIGNATURE, "g64"),
        (G71_SIGNATURE, "g71"),
        (P64_SIGNATURE, "p64"),
        (imd.MAGIC, "imd"),
    ):
        if buf.startswith(signature):
            return kind
    if buf.startswith(NIB_SIGNATURE):
        return "nb2" if is_nb2(buf) else "nib"
    if is_scp(buf):
        return "scp"
    if kryoflux.is_stream_set(buf):
        return "kryoflux"
    return None


def _is_path(data_or_path):
    return not isinstance(data_or_path, (bytes, bytearray, memoryview, Mapping))


def sniff(data_or_path) -> str:
    """The kind of an image (a :data:`KINDS` name) from its signature or size; a
    directory, stream file path or mapping of KryoFlux streams is ``kryoflux``."""
    if isinstance(data_or_path, Mapping) or (
        _is_path(data_or_path)
        and (
            os.path.isdir(data_or_path)
            or kryoflux.stream_name(pathlib.Path(data_or_path).name)
        )
    ):
        if kryoflux.is_stream_set(data_or_path):
            return "kryoflux"
        raise ValueError(f"no KryoFlux stream files in {data_or_path!r}")
    buf = _bytes(data_or_path)
    kind = signature_kind(buf)
    if kind is not None:
        return kind
    for kind, sizes in (("d64", D64_SIZES), ("d71", D71_SIZES), ("d81", D81_SIZES)):
        if len(buf) in sizes:
            return kind
    try:
        if lz_decompress(buf, len(NIB_SIGNATURE)).tobytes() == NIB_SIGNATURE:
            return "nbz"
    except ValueError:
        pass
    raise ValueError(f"unrecognised disk image of {len(buf)} bytes")


def parse(data_or_path, kind=None):
    """``(kind, image)``: the image read into its format's object (``D64``, ``G64``...;
    a KryoFlux set as ``{(cylinder, side): FluxTrack}``)."""
    kind = sniff(data_or_path) if kind is None else kind
    if kind == "kryoflux":
        return kind, kryoflux.read_streams(data_or_path)
    buf = _bytes(data_or_path)
    readers = {
        "d64": read_d64,
        "d71": read_d71,
        "d81": read_d81,
        "g64": read_g64,
        "g71": read_g64,
        "nib": read_nib,
        "nb2": lambda b: read_nib(b, nb2=True),
        "nbz": lambda b: read_nbz(b, is_nb2(lz_decompress(b).tobytes())),
        "p64": read_p64,
        "scp": read_scp,
        "imd": imd.read_imd,
    }
    if kind not in readers:
        raise ValueError(f"unknown image kind {kind!r}")
    return kind, readers[kind](buf)


def _key(side, halftrack):
    return halftrack | (SIDE1 if side else 0)


def _side_halftrack(key):
    return int(bool(key & SIDE1)), int(key & ~SIDE1)


def g64_tracks(image: G64) -> dict:
    """``{(side, halftrack): cells}`` of a G64/G71, each track's bytes as cells."""
    return {_side_halftrack(k): to_bits(t.data) for k, t in image.tracks.items()}


def p64_tracks(image: P64) -> dict:
    """``{(side, halftrack): (cells, weak)}`` of a P64 at each track's density."""
    return {
        _side_halftrack(key): track_cells(track, track_zone(track, key))
        for key, track in image.tracks.items()
    }


def to_disk(kind, image, rpm=300.0, seed=0, write_protect=None, progress=False):
    """The :class:`Disk` (GCR kinds) or :class:`MfmDisk` (``d81``, ``imd``) holding
    ``image``.

    D64/D71 are formatted at the standard densities with their error info as bad
    sectors; NIB/NB2/NBZ captures are cut to one revolution per track, SCP and
    KryoFlux flux to the best revolution of each track (:func:`image.to_g64`). IMD
    tracks outside ``imd.MODE_MFM_250``, or with more sector bytes than a track holds,
    raise ``ValueError``.
    """
    if kind in MFM_KINDS:
        if kind == "d81":
            media = _d81.to_tracks(image, progress)
        else:
            media = imd.to_tracks(image)
        tracks = {
            key: MfmTrack(data, mark.astype(np.uint8) * MARK)
            for key, (data, mark) in media.items()
        }
        return MfmDisk(tracks, rpm, seed=seed, write_protect=bool(write_protect))
    if kind == "p64":
        tracks = {
            k: Track(c, w if w.any() else None)
            for k, (c, w) in p64_tracks(image).items()
        }
        wp = image.write_protect if write_protect is None else write_protect
        return Disk(tracks, rpm, seed, bool(wp))
    if kind == "d64":
        image = d64_to_g64(image, progress)
    elif kind == "d71":
        image = d71_to_g64(image, progress)
    elif kind in ("nib", "nb2", "nbz"):
        image = nib_to_g64(image, progress=progress)
    elif kind == "scp":
        image = _image.to_g64(_image.from_scp(image, progress=progress), progress)
    elif kind == "kryoflux":
        captures = _image.from_kryoflux(image, progress=progress)
        image = _image.to_g64(captures, progress)
    elif kind not in ("g64", "g71"):
        raise ValueError(f"unknown image kind {kind!r}")
    return Disk(g64_tracks(image), rpm, seed, bool(write_protect))


def cell_bytes(cells) -> np.ndarray:
    """One revolution of cells as bytes, the final partial byte completed circularly."""
    cells = np.asarray(cells, np.uint8)
    return to_bytes(np.concatenate((cells, np.resize(cells, -len(cells) % 8))))


def disk_g64(disk) -> G64:
    """A G64 (a G71 with side 1 tracks) of a :class:`Disk`; weak cells read as stored."""
    out = G64()
    for (side, half), track in sorted(disk.tracks.items()):
        if not FIRST_HALFTRACK <= half <= LAST_HALFTRACK:
            raise ValueError(f"halftrack {half} has no G64 entry")
        zone = density(len(track.cells), disk.rpm)
        out.tracks[_key(side, half)] = G64Track(cell_bytes(track.cells), zone)
    return out


def _single_sided(disk, kind):
    if any(side for side, _ in disk.tracks):
        raise ValueError(f"{kind} holds one side")


def disk_nib(disk) -> Nib:
    """A NIB of a :class:`Disk`: each track read from the index for a whole capture."""
    _single_sided(disk, "nib")
    entries = []
    for (_, half), track in sorted(disk.tracks.items()):
        bits = np.resize(track.cells, 8 * NIB_TRACK)
        zone = density(len(track.cells), disk.rpm)
        entries.append(NibEntry(half, zone, to_bytes(bits)))
    return Nib(entries, halftracks=any(h % 2 for _, h in disk.tracks))


def weak_spans(weak):
    """``(start, length)`` runs of ones in a 0/1 array."""
    edges = np.diff(np.concatenate(([0], np.asarray(weak, np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), (ends - starts).tolist()))


def disk_p64(disk) -> P64:
    """A P64 of a :class:`Disk`: a pulse per one cell, weak cells as weak pulses."""
    out = P64(write_protect=disk.write_protect)
    for (side, half), track in sorted(disk.tracks.items()):
        weak = () if track.weak is None else weak_spans(track.weak)
        out.tracks[_key(side, half)] = track_from_bits(track.cells, weak)
    out.sides = 2 if any(side for side, _ in disk.tracks) else 1
    return out


def mfm_d81(disk, progress=False) -> D81:
    """A D81 of an :class:`MfmDisk`: the best read of every sector of every track."""
    decodes = {
        key: [mfm.decode_track(t.data, t.flags & MARK > 0, True)]
        for key, t in disk.tracks.items()
    }
    return _d81.from_decodes(decodes, progress)


def from_disk(disk, kind, progress=False) -> bytes:
    """The image bytes of ``disk`` as ``kind`` (one of :data:`WRITABLE`)."""
    if kind == "d81":
        return write_d81(mfm_d81(disk, progress))
    if kind not in WRITABLE:
        raise ValueError(f"cannot write {kind!r}")
    if kind == "p64":
        return write_p64(disk_p64(disk))
    if kind in ("nib", "nbz"):
        nib = disk_nib(disk)
        return write_nib(nib) if kind == "nib" else write_nbz(nib)
    g64 = disk_g64(disk)
    if kind == "d64":
        _single_sided(disk, kind)
        return write_d64(g64_to_d64(g64, progress=progress))
    if kind == "d71":
        return write_d71(g64_to_d71(g64, progress=progress))
    return write_g64(g64)


def load(data_or_path, kind=None, **kw):
    """The :class:`Disk` or :class:`MfmDisk` of an image file or its bytes."""
    return to_disk(*parse(data_or_path, kind), **kw)


__all__ = [
    "DRIVE_MODELS",
    "GCR_KINDS",
    "KINDS",
    "MFM_KINDS",
    "WRITABLE",
    "cell_bytes",
    "disk_g64",
    "disk_nib",
    "disk_p64",
    "from_disk",
    "g64_tracks",
    "is_nb2",
    "load",
    "mfm_d81",
    "p64_tracks",
    "parse",
    "signature_kind",
    "sniff",
    "to_disk",
]
