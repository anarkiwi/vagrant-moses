"""Native extraction of C64 files from release media.

:func:`iter_prgs` walks zip/gzip nesting down to disk images (GCR, flux and IMD ones
through their decoded sectors, KryoFlux stream sets inside a zip), TAP and T64 tapes and
``.p00`` wrappers. Disk images are recognised by size (35/40/42-track d64, d71, d81,
each with or without an error-info block) and read by one CBM DOS directory walk.
:data:`CHARSETS` render bytes as ASCII, PETSCII or screen codes for a hex dump.
"""

from __future__ import annotations

import gzip
import io
import zipfile
from dataclasses import dataclass, field
from functools import cache
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from retrochipformat import disk as _disk
from retrochipformat import layout, petscii
from retrochipformat import t64 as _t64
from retrochipformat.layout import FormatError as MediaError

from .cartridge import SIGNATURE as CRT_SIGNATURE
from .drive import Disk, MfmDisk
from .tape import SIGNATURES as TAP_SIGNATURES

SECTOR_SIZE = _disk.SECTOR
FILE_TYPES = tuple(name.upper() for name in _disk.FILE_TYPES)
TYPE_PRG = _disk.FILE_TYPES["prg"]
_P00 = layout("p00").records["header"]

#: Byte to character: printable ASCII as itself, anything else ``.``.
ASCII = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in range(256))
#: Byte to character in the C64's unshifted PETSCII, letters shown as their case pair
#: (``$41-$5A`` lower case, ``$61-$7A`` and ``$C1-$DA`` upper case), graphics ``.``.
PETSCII = petscii.ascii_table(petscii.PETSCII["lower"])
#: Byte to character of a screen code (the character ROM's order), reversed codes
#: (``$80-$FF``) as their plain ones.
SCREEN = petscii.ascii_table(petscii.SCREEN["lower"])
CHARSETS = {"ascii": ASCII, "petscii": PETSCII, "screen": SCREEN}


def decode_text(data: bytes, charset: str = "petscii") -> str:
    """``data`` as text in charset ``charset`` (a key of :data:`CHARSETS`)."""
    chars = CHARSETS[charset]
    return "".join(chars[b] for b in data)


@cache
def _codes(charset: str) -> Dict[str, int]:
    chars = CHARSETS[charset]
    plain = chars[:0x80] if charset == "screen" else chars
    return {c: b for b, c in enumerate(plain)} | {".": ord(".")}


def encode_text(text: str, charset: str = "petscii") -> bytes:
    """``text`` in charset ``charset``, the inverse of :func:`decode_text`.

    Case is :func:`decode_text`'s: lower case is the unshifted letters (PETSCII
    ``$41-$5A``, screen codes ``$01-$1A``), which the power-on character set shows as
    capitals, and upper case the shifted ones (``$C1-$DA``, ``$41-$5A``). Screen codes are
    the plain ones. :class:`ValueError` for a character the charset has not."""
    codes = _codes(charset)
    if missing := set(text) - codes.keys():
        raise ValueError(f"not in charset {charset}: {''.join(sorted(missing))!r}")
    return bytes(codes[c] for c in text)


ErrorHandler = Optional[Callable[[str, Exception], None]]


class Geometry(_disk.Geometry):
    """A CBM DOS image layout: sectors per track (track 1 first) and directory start."""

    @property
    def dir_ts(self) -> Tuple[int, int]:
        """Track and sector of the first directory sector."""
        return self.directory


GEOMETRIES = tuple(Geometry(name, g.table) for name, g in _disk.GEOMETRIES.items())
# An error-info block appends one status byte per sector.
GEOMETRY_BY_SIZE: Dict[int, Geometry] = {
    g.blocks * n: g for g in GEOMETRIES for n in (SECTOR_SIZE, SECTOR_SIZE + 1)
}
DISK_EXTS = (".d64", ".d71", ".d81")
#: Extensions of GCR and flux images, read through a D64 or D71 decode of their tracks.
GCR_EXTS = (".g64", ".g71", ".nib", ".nbz", ".p64", ".scp")
_GCR_SIGNATURES = (b"GCR-1541", b"GCR-1571", b"P64-1541", b"MNIB-1541-RAW")
#: Extensions of MFM images, read through a D81 decode of their tracks.
MFM_EXTS = (".imd",)


@dataclass(frozen=True)
class MediaFile:
    """One file recovered from media. ``data`` of a PRG starts with its load address.

    ``error`` is set when a broken sector link cut the file short, as a drive would.
    """

    name: str
    data: bytes
    ftype: int = TYPE_PRG
    locked: bool = False
    error: str = ""
    header: bytes = field(default=b"", compare=False, repr=False)
    family: str = ""
    start: Optional[int] = None
    end: Optional[int] = None

    @property
    def type_name(self) -> str:
        """CBM DOS file type mnemonic."""
        return FILE_TYPES[self.ftype]


def _petscii_name(raw: bytes) -> str:
    return raw.rstrip(b"\xa0").decode("latin-1")


@dataclass(frozen=True)
class DirectoryEntry:
    """One occupied directory slot, retaining the PETSCII padding and status bits."""

    raw_name: bytes
    type_byte: int
    track: int
    sector: int
    blocks: int
    side_track: int
    side_sector: int
    record_length: int

    @property
    def name(self):
        return _petscii_name(self.raw_name)

    @property
    def ftype(self):
        return self.type_byte & 0x0F

    @property
    def locked(self):
        return bool(self.type_byte & _disk.FLAGS["locked"])

    @property
    def closed(self):
        return bool(self.type_byte & _disk.FLAGS["closed"])


@dataclass(frozen=True)
class Directory:
    """CBM DOS disk header, free block count and directory slots in link order."""

    name: str
    disk_id: str
    dos_type: str
    blocks_free: int
    entries: Tuple[DirectoryEntry, ...]


def _entry(row) -> DirectoryEntry:
    fields = ("name", "file_type", "track", "sector", "blocks")
    return DirectoryEntry(
        *(row[k] for k in (*fields, "side_track", "side_sector", "record_length"))
    )


def _geometry(data, geom):
    geom = geom or GEOMETRY_BY_SIZE.get(len(data))
    if geom is None or len(data) < geom.blocks * SECTOR_SIZE:
        raise MediaError(f"not a disk image: {len(data)} bytes")
    return geom


def read_directory(data: bytes, geom: Optional[Geometry] = None) -> Directory:
    """Read metadata without following file links. Include named scratched slots."""
    found = _disk.read_directory(data, _geometry(data, geom))
    return Directory(
        *(raw.decode("latin-1") for raw in found[:3]),
        found.blocks_free,
        tuple(map(_entry, found.entries)),
    )


def read_disk(data: bytes, geom: Optional[Geometry] = None) -> List[MediaFile]:
    """Closed files in directory order. A broken chain sets MediaFile.error."""
    files = []
    for row, body, error in _disk.read_files(data, _geometry(data, geom)):
        entry = _entry(row)
        files.append(MediaFile(entry.name, body, entry.ftype, entry.locked, error))
    return files


def _raw(text) -> bytes:
    return text.encode("latin-1") if isinstance(text, str) else bytes(text)


def write_p00(name, data: bytes) -> bytes:
    """Wrap a PRG in a PC64 header."""
    return _P00.pack(name=_raw(name)) + data


def format(geometry, name, disk_id) -> bytearray:  # pylint: disable=redefined-builtin
    """Format a mutable disk by geometry or geometry name, with raw PETSCII labels."""
    geom = next((g for g in GEOMETRIES if geometry in (g, g.name)), None)
    if not geom:
        raise MediaError("unsupported geometry")
    return _disk.new(geom, _raw(name), _raw(disk_id))


def write_file(image: bytearray, name, data: bytes, ftype="PRG"):
    """Save a sequential chain in place, planning allocation before any mutation."""
    return _disk.write_file(image, _raw(name), data, ftype.lower())


def read_tap(data: bytes) -> List[MediaFile]:
    """KERNAL programs, fast-loader PRGs and unreadable sections in tape order.

    A header without readable data retains the load address and an error.
    Unidentified sections have no name or data and an error giving their pulse range.
    """
    from . import tape

    try:
        pulses = tape.read_tap(data, ntsc=False)
    except ValueError as exc:
        raise MediaError(str(exc)) from exc
    return list(_tape_files(pulses))


def _tape_files(pulses):
    from . import _tap, fasttape

    def standard(start, end):
        for name, prg, error, header in _tap.programs(pulses[start:end], start):
            yield MediaFile(name.decode("latin-1"), prg, error=error, header=header)

    names = set()
    offset = 0
    for block in fasttape.programs(pulses):
        if block.start < offset:
            continue
        if block.start > offset:
            yield from standard(offset, block.start)
        name = block.name
        if not name or name in names:
            name = f"{block.family} @{block.start}"
        names.add(name)
        yield MediaFile(
            name, block.data, family=block.family, start=block.start, end=block.end
        )
        offset = block.end
    if offset < len(pulses):
        yield from standard(offset, len(pulses))


def read_t64(data: bytes) -> List[MediaFile]:
    """Every normal file on a ``.t64`` tape image, load address prepended.

    End addresses are unreliable in the wild (0, or a fixed bogus value), so a
    file's length is clamped to the gap before the next file's offset.
    """
    if not data.startswith(b"C64") or data.startswith((CRT_SIGNATURE, *TAP_SIGNATURES)):
        raise MediaError("not a t64: bad signature")
    return [
        MediaFile(f.name.decode("latin-1"), f.start.to_bytes(2, "little") + f.data)
        for f in _t64.read(data)
    ]


def read_p00(data: bytes) -> MediaFile:
    """The file inside a PC64 ``.p00`` wrapper."""
    head = _P00.unpack(data)
    name = head["name"].rstrip(b"\0").decode("latin-1")
    return MediaFile(name, data[_P00.size :])


def _is_gcr(data: bytes) -> bool:
    if data.startswith(_GCR_SIGNATURES):
        return True
    if not data.startswith(b"SCP"):
        return False
    from .images import scp  # pylint: disable=import-outside-toplevel

    return scp.is_scp(data)


def _is_mfm(data: bytes) -> bool:
    return data.startswith(b"IMD ") and b"\x1a" in data


def gcr_sectors(data) -> bytes:
    """The D64 (or, for a two-sided image, D71) of a GCR or flux image's decoded
    sectors. Accepts an already decoded Disk, image bytes or KryoFlux streams."""
    try:
        disk = data if isinstance(data, Disk) else Disk.from_image(data)
        return disk.to_image("d71" if any(side for side, _ in disk.tracks) else "d64")
    except ValueError as exc:
        raise MediaError(f"unreadable GCR image: {exc}") from exc


def mfm_sectors(data: bytes | MfmDisk) -> bytes:
    """The D81 of a decoded MfmDisk or IMD image."""
    from .images import disks  # pylint: disable=import-outside-toplevel

    try:
        if isinstance(data, MfmDisk):
            return data.to_image()
        kind, image = disks.parse(data)
        if kind not in disks.MFM_KINDS:
            raise ValueError(f"{kind} is not an MFM image")
        return disks.to_disk(kind, image).to_image()
    except ValueError as exc:
        raise MediaError(f"unreadable MFM image: {exc}") from exc


def _stream_sets(names) -> dict:
    """KryoFlux stream sets among zip member names: ``{prefix: {key: name}}``."""
    raw = [n for n in names if n.lower().endswith(".raw")]
    if not raw:
        return {}
    from .images import kryoflux  # pylint: disable=import-outside-toplevel

    return kryoflux.stream_sets(raw)


def _stream_set_prgs(name: str, streams: dict, on_error: ErrorHandler):
    try:
        yield from _disk_prgs(name, gcr_sectors(streams), on_error)
    except MediaError as exc:
        if on_error is None:
            raise
        on_error(name, exc)


def _disk_prgs(name: str, data: bytes, on_error: ErrorHandler):
    for f in read_disk(data):
        if f.error and on_error:
            on_error(f"{name}/{f.name}", MediaError(f.error))
        if f.ftype == TYPE_PRG and (f.data or not f.error):
            yield f"{name}/{f.name}", f.data


def iter_prgs(
    name: str,
    data: bytes | Disk | MfmDisk,
    on_error: ErrorHandler = None,
    disks: bool = True,
    *,
    tapes: bool = True,
) -> Iterator[Tuple[str, bytes]]:
    """``(path, bytes)`` for every leaf reached through gzip/zip/disk/tap/t64/p00 nesting.

    A loaded Disk or MfmDisk uses its current tracks, yielding the sector image
    with ``disks=False``. Containers are detected by content (disk images by size or
    signature, or by extension when truncated); KryoFlux stream files in a zip are read as one disk per
    set (``prefix/FILE`` paths); paths join names with ``/``; ``disks=False`` yields
    disk images (and stream files) whole. CRT images are returned whole, as are
    TAP images with ``tapes=False``.
    ``on_error(path, exc)`` receives unreadable members and truncated disk files, and
    iteration continues; without it, only unreadable members raise.
    """
    low = name.lower()
    try:
        if isinstance(data, (Disk, MfmDisk)):
            sectors = gcr_sectors(data) if isinstance(data, Disk) else mfm_sectors(data)
            if disks:
                yield from _disk_prgs(name, sectors, on_error)
            else:
                yield name, sectors
        elif data[:2] == b"\x1f\x8b":
            inner = name[:-3] if low.endswith(".gz") else name
            yield from iter_prgs(
                inner, gzip.decompress(data), on_error, disks, tapes=tapes
            )
        elif data[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                sets = _stream_sets(i.filename for i in infos) if disks else {}
                for prefix, members in sets.items():
                    streams = {n: zf.read(n) for n in members.values()}
                    yield from _stream_set_prgs(f"{name}/{prefix}", streams, on_error)
                in_sets = {n for m in sets.values() for n in m.values()}
                for info in infos:
                    if info.filename not in in_sets:
                        member = f"{name}/{info.filename}"
                        yield from iter_prgs(
                            member, zf.read(info), on_error, disks, tapes=tapes
                        )
        elif data.startswith(CRT_SIGNATURE) or (
            not tapes and data.startswith(TAP_SIGNATURES)
        ):
            yield name, data
        elif data.startswith(TAP_SIGNATURES) or low.endswith(".tap"):
            for f in read_tap(data):
                path = f"{name}/{f.name}" if f.name else name
                if f.error:
                    if on_error:
                        on_error(path, MediaError(f.error))
                else:
                    yield path, f.data
        elif not disks and (
            len(data) in GEOMETRY_BY_SIZE
            or low.endswith(DISK_EXTS + GCR_EXTS + MFM_EXTS)
            or _is_gcr(data)
            or _is_mfm(data)
        ):
            yield name, data
        elif _is_gcr(data) or low.endswith(GCR_EXTS):
            yield from _disk_prgs(name, gcr_sectors(data), on_error)
        elif _is_mfm(data) or low.endswith(MFM_EXTS):
            yield from _disk_prgs(name, mfm_sectors(data), on_error)
        elif len(data) in GEOMETRY_BY_SIZE or low.endswith(DISK_EXTS):
            yield from _disk_prgs(name, data, on_error)
        elif data.startswith(_P00.fields["magic"].allowed):
            f = read_p00(data)
            yield f"{name}/{f.name}", f.data
        elif data.startswith(b"C64"):
            for f in read_t64(data):
                yield f"{name}/{f.name}", f.data
        else:
            yield name, data
    except (MediaError, OSError, EOFError, zipfile.BadZipFile) as exc:
        if on_error is None:
            raise
        on_error(name, exc)


def iter_leaves(
    name: str, data: bytes, on_error: ErrorHandler = None
) -> Iterator[Tuple[str, bytes, str]]:
    """Walk archives and disk directories with intact CRT and TAP images.

    Each result is ``(path, payload, kind)``. Other leaves follow :func:`iter_prgs`
    and have kind ``"prg"``.
    """
    for path, payload in iter_prgs(name, data, on_error, tapes=False):
        if payload.startswith(CRT_SIGNATURE):
            kind = "crt"
        elif payload.startswith(TAP_SIGNATURES):
            kind = "tap"
        else:
            kind = "prg"
        yield path, payload, kind
