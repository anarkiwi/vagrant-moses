"""KryoFlux stream files (``trackNN.S.raw``), one per cylinder and side, and stream sets:
a directory, a zip, or a ``{name: bytes}`` mapping of a dump's files."""

import io
import os
import pathlib
import re
import zipfile
from collections.abc import Mapping

import numba
import numpy as np

from .scp import FluxTrack

MCK_HZ = 18_432_000 * 73 / 14 / 2
SCK_HZ = MCK_HZ / 2
STREAM_NAME = re.compile(r"(\d{2})\.([01])\.raw$", re.IGNORECASE)
OP_NOP1, OP_NOP2, OP_NOP3, OP_OVL16, OP_FLUX3, OP_OOB = 8, 9, 10, 11, 12, 13
OOB_STREAM_INFO, OOB_INDEX, OOB_STREAM_END, OOB_KFINFO, OOB_EOF = 1, 2, 3, 4, 13
_SCK = re.compile(rb"sck=([0-9.eE+]+)")


@numba.njit(cache=True)
def _oob_blocks(buf):
    """``(type, payload offset, size)`` of every out-of-band block."""
    out = np.empty((len(buf) // 4 + 1, 3), np.int64)
    n, pos = 0, 0
    while pos < len(buf):
        op = buf[pos]
        if op == OP_OOB:
            if pos + 4 > len(buf):
                break
            kind = buf[pos + 1]
            size = np.int64(buf[pos + 2]) | (np.int64(buf[pos + 3]) << 8)
            out[n, 0], out[n, 1], out[n, 2] = kind, pos + 4, size
            n += 1
            if kind == OOB_EOF:
                break
            pos += 4 + size
        elif op in (OP_FLUX3, OP_NOP3):
            pos += 3
        elif op <= 7 or op == OP_NOP2:
            pos += 2
        else:
            pos += 1
    return out[:n]


@numba.njit(cache=True)
def _flux(buf, index_pos, index_counter):
    """Intervals (sample clocks) and the sample time of each index pulse."""
    flux = np.empty(len(buf), np.int64)
    index = np.zeros(len(index_pos), np.int64)
    n, pos, stream, value, elapsed, k = 0, 0, 0, 0, 0, 0
    while pos < len(buf):
        while k < len(index_pos) and stream >= index_pos[k]:
            index[k] = elapsed + value + index_counter[k]
            k += 1
        op = buf[pos]
        step, emit = 1, False
        need = 2 if op <= 7 else 3 if op == OP_FLUX3 else 4 if op == OP_OOB else 1
        if pos + need > len(buf):
            break
        if op <= 7:
            value += (np.int64(op) << 8) + buf[pos + 1]
            step, emit = 2, True
        elif op in (OP_NOP1, OP_NOP2, OP_NOP3):
            step = op - 7
        elif op == OP_OVL16:
            value += 0x10000
        elif op == OP_FLUX3:
            value += (np.int64(buf[pos + 1]) << 8) + buf[pos + 2]
            step, emit = 3, True
        elif op == OP_OOB:
            if buf[pos + 1] == OOB_EOF:
                break
            pos += 4 + (np.int64(buf[pos + 2]) | (np.int64(buf[pos + 3]) << 8))
            continue
        else:
            value += op
            emit = True
        if emit:
            flux[n] = value
            elapsed += value
            n += 1
            value = 0
        pos += step
        stream += step
    while k < len(index_pos) and stream >= index_pos[k]:
        index[k] = elapsed + value + index_counter[k]
        k += 1
    return flux[:n], index[:k]


def read_stream(buf):
    """Parse one KryoFlux stream file into a :class:`FluxTrack`."""
    raw = np.frombuffer(bytes(buf), np.uint8)
    wide = raw.astype(np.int64)
    blocks = _oob_blocks(wide)
    sample_hz = SCK_HZ
    for _, offset, size in blocks[blocks[:, 0] == OOB_KFINFO]:
        found = _SCK.search(raw[offset : offset + size].tobytes())
        sample_hz = float(found.group(1)) if found else sample_hz
    offsets = blocks[blocks[:, 0] == OOB_INDEX, 1]
    fields = np.zeros((len(offsets), 2), np.int64)
    for row, offset in enumerate(offsets):
        fields[row] = np.frombuffer(raw, "<u4", 2, int(offset))
    intervals, times = _flux(wide, fields[:, 0], fields[:, 1])
    return FluxTrack(intervals, times.astype(np.float64), sample_hz)


def _oob(kind, payload):
    return bytes([OP_OOB, kind]) + len(payload).to_bytes(2, "little") + payload


def write_stream(track):
    """Serialise a :class:`FluxTrack` as a KryoFlux stream (sample clock kept)."""
    out, stream = bytearray(), 0
    index_times = np.asarray(track.index, np.int64)
    k, elapsed = 0, 0
    for value in np.asarray(track.intervals, np.int64).tolist():
        while k < len(index_times) and index_times[k] < elapsed + value:
            counter = int(index_times[k] - elapsed)
            fields = np.array([stream, counter, 0], "<u4").tobytes()
            out += _oob(OOB_INDEX, fields)
            k += 1
        elapsed += value
        code = bytes([OP_OVL16]) * (value >> 16)
        value &= 0xFFFF
        if 0x0E <= value <= 0xFF:
            code += bytes([value])
        elif value < 0x800:
            code += bytes([value >> 8, value & 0xFF])
        else:
            code += bytes([OP_FLUX3, value >> 8, value & 0xFF])
        out += code
        stream += len(code)
    for when in index_times[k:]:
        out += _oob(OOB_INDEX, np.array([stream, when - elapsed, 0], "<u4").tobytes())
    info = f"sck={track.sample_hz}, ick={track.sample_hz / 8}".encode() + b"\0"
    end = _oob(OOB_STREAM_END, np.array([stream, 0], "<u4").tobytes())
    return (
        _oob(OOB_KFINFO, info) + bytes(out) + end + bytes([OP_OOB, OOB_EOF, 0x0D, 0x0D])
    )


def stream_name(name):
    """``(prefix, cylinder, side)`` of a stream file name, or None for other names."""
    found = STREAM_NAME.search(name)
    if found is None:
        return None
    return name[: found.start()], int(found.group(1)), int(found.group(2))


def stream_sets(names):
    """Stream file names grouped by set: ``{prefix: {(cylinder, side): name}}``."""
    sets = {}
    for name in sorted(names):
        key = stream_name(name)
        if key is not None:
            sets.setdefault(key[0], {})[key[1:]] = name
    return sets


def _is_zip(source):
    return isinstance(source, (bytes, bytearray, memoryview)) and bytes(
        source[:4]
    ).startswith(b"PK\x03\x04")


def _zip_names(buf):
    try:
        with zipfile.ZipFile(io.BytesIO(bytes(buf))) as archive:
            return [i.filename for i in archive.infolist() if not i.is_dir()]
    except zipfile.BadZipFile:
        return []


def is_stream_set(source):
    """Whether ``source`` names KryoFlux streams: a mapping or zip holding stream
    files, a directory holding them, or a stream file's path."""
    if isinstance(source, Mapping):
        return bool(stream_sets(source))
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _is_zip(source) and bool(stream_sets(_zip_names(source)))
    path = pathlib.Path(os.fspath(source))
    if path.is_dir():
        return bool(stream_sets(p.name for p in path.iterdir() if p.is_file()))
    return stream_name(path.name) is not None


def _select(names, read, prefix):
    """``{(cylinder, side): FluxTrack}`` of the named streams with ``prefix`` (any
    prefix when None; a later set's stream replaces an earlier one's)."""
    streams = {}
    for name in sorted(names):
        key = stream_name(name)
        if key is not None and prefix in (None, key[0]):
            streams[key[1:]] = read_stream(read(name))
    if not streams:
        raise ValueError("no KryoFlux stream files")
    return streams


def read_streams(source, prefix=None):
    """``{(cylinder, side): FluxTrack}`` of a stream set.

    ``source`` is a ``{name: bytes}`` mapping, zip bytes, or a path: a directory,
    a zip file, or one stream file (which selects the streams sharing its prefix
    in its directory). ``prefix`` selects one set by the name before ``NN.S.raw``.
    """
    if isinstance(source, Mapping):
        return _select(source, source.__getitem__, prefix)
    if not isinstance(source, (bytes, bytearray, memoryview)):
        path = pathlib.Path(os.fspath(source))
        key = None if path.is_dir() else stream_name(path.name)
        if path.is_dir() or key is not None:
            folder = path if key is None else path.parent
            if prefix is None and key is not None:
                prefix = key[0]
            names = [p.name for p in folder.iterdir() if p.is_file()]
            return _select(names, lambda n: (folder / n).read_bytes(), prefix)
        source = path.read_bytes()
    if not _is_zip(source):
        raise ValueError("KryoFlux streams need their names: a directory, zip or map")
    with zipfile.ZipFile(io.BytesIO(bytes(source))) as archive:
        names = [i.filename for i in archive.infolist() if not i.is_dir()]
        return _select(names, archive.read, prefix)
