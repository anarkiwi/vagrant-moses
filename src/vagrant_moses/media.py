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
from itertools import accumulate
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from .cartridge import SIGNATURE as CRT_SIGNATURE
from .drive import Disk, MfmDisk
from .tape import SIGNATURE as TAP_SIGNATURE

SECTOR_SIZE = 256
FILE_TYPES = ("DEL", "SEQ", "PRG", "USR", "REL")
TYPE_PRG = 2
_CLOSED, _LOCKED = 0x80, 0x40

#: Byte to character: printable ASCII as itself, anything else ``.``.
ASCII = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in range(256))
#: Byte to character in the C64's unshifted PETSCII, letters shown as their case pair
#: (``$41-$5A`` lower case, ``$61-$7A`` and ``$C1-$DA`` upper case), graphics ``.``.
PETSCII = "".join(
    (
        chr(b + 0x20)
        if 0x41 <= b <= 0x5A
        else (
            chr(b - 0x20)
            if 0x61 <= b <= 0x7A
            else chr(b - 0x80) if 0xC1 <= b <= 0xDA else c
        )
    )
    for b, c in enumerate(ASCII[:0x60] + "." * 0xA0)
)
#: Byte to character of a screen code (the character ROM's order), reversed codes
#: (``$80-$FF``) as their plain ones.
SCREEN = (
    "".join(
        PETSCII[(s + 0x40, s, s + 0x80, 0)[s >> 5]] if s < 0x60 else "."
        for s in range(128)
    )
    * 2
)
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


_ZONES_1541 = (21,) * 17 + (19,) * 7 + (18,) * 6 + (17,) * 5

ErrorHandler = Optional[Callable[[str, Exception], None]]


class MediaError(ValueError):
    """Malformed media: a bad track/sector link, a chain loop, or a short image."""


@dataclass(frozen=True)
class Geometry:
    """A CBM DOS image layout: sectors per track (track 1 first) and directory start."""

    name: str
    sectors: Tuple[int, ...]
    dir_ts: Tuple[int, int]
    starts: Tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "starts", (0, 0, *accumulate(self.sectors)))

    @property
    def blocks(self) -> int:
        """Total sector count."""
        return self.starts[-1]

    def offset(self, track: int, sector: int) -> int:
        """Byte offset of ``track``/``sector``; :class:`MediaError` if off the disk."""
        if not 1 <= track <= len(self.sectors):
            raise MediaError(f"{self.name}: track out of range: {track}")
        if not 0 <= sector < self.sectors[track - 1]:
            raise MediaError(f"{self.name}: sector out of range T{track}S{sector}")
        return (self.starts[track] + sector) * SECTOR_SIZE


GEOMETRIES = (
    Geometry("d64", _ZONES_1541, (18, 1)),
    Geometry("d64-40", _ZONES_1541 + (17,) * 5, (18, 1)),
    Geometry("d64-42", _ZONES_1541 + (17,) * 7, (18, 1)),
    Geometry("d71", _ZONES_1541 * 2, (18, 1)),
    Geometry("d81", (40,) * 80, (40, 3)),
)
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


def _chain(data: bytes, geom: Geometry, track: int, sector: int):
    """``(sectors, error)`` along a T/S link chain, stopping at a bad or looping link."""
    blocks: List[bytes] = []
    seen = set()
    while track:
        if (track, sector) in seen:
            return blocks, f"sector chain loops at T{track}S{sector}"
        seen.add((track, sector))
        try:
            off = geom.offset(track, sector)
        except MediaError as exc:
            return blocks, str(exc)
        blocks.append(data[off : off + SECTOR_SIZE])
        track, sector = blocks[-1][0], blocks[-1][1]
    return blocks, ""


def _payload(block: bytes) -> bytes:
    """A sector's data; a terminal link names its last used index, below 2 meaning all."""
    return block[2 : block[1] + 1] if block[0] == 0 and block[1] > 1 else block[2:]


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
        return self.type_byte & 15

    @property
    def locked(self):
        return bool(self.type_byte & _LOCKED)

    @property
    def closed(self):
        return bool(self.type_byte & _CLOSED)


@dataclass(frozen=True)
class Directory:
    """CBM DOS disk header, free block count and directory slots in link order."""

    name: str
    disk_id: str
    dos_type: str
    blocks_free: int
    entries: Tuple[DirectoryEntry, ...]


def _bam(geom, track):
    """Offsets of the track's free count, bitmap and bitmap length."""
    base = geom.offset(geom.dir_ts[0], 0)
    if geom.name == "d81":
        page, index = divmod(track - 1, 40)
        count = base + 256 * (1 + page) + 16 + 6 * index
        return count, count + 1, 5
    if geom.name == "d71" and track > 35:
        return base + 221 + track - 36, geom.offset(53, 0) + 3 * (track - 36), 3
    count = base + (4 * track if track <= 35 else 0xAC + 4 * (track - 36))
    return count, count + 1, 3


def _geometry(data, geom=None):
    geom = geom or GEOMETRY_BY_SIZE.get(len(data))
    if geom is None or len(data) < geom.blocks * SECTOR_SIZE:
        raise MediaError(f"not a disk image: {len(data)} bytes")
    return geom


def _slots(data, geom, strict=False):
    dirs, error = _chain(data, geom, *geom.dir_ts)
    if not dirs or (strict and error):
        raise MediaError(f"no directory: {error}")
    ts = geom.dir_ts
    for block in dirs:
        base = geom.offset(*ts)
        for slot in range(2, 256, 32):
            yield ts, base + slot, block[slot : slot + 30]
        ts = block[0], block[1]


def _entries(data, geom):
    return (
        DirectoryEntry(
            bytes(e[3:19]),
            e[0],
            e[1],
            e[2],
            int.from_bytes(e[28:30], "little"),
            *e[19:22],
        )
        for _, _, e in _slots(data, geom)
        if e[0] or any(e[3:19])
    )


def read_directory(data: bytes, geom: Optional[Geometry] = None) -> Directory:
    """Read metadata without following file links. Include named scratched slots."""
    geom = _geometry(data, geom)
    entries = tuple(_entries(data, geom))
    track = geom.dir_ts[0]
    start = geom.offset(track, 0) + (4 if geom.name == "d81" else 144)
    header = data[start : start + 23]
    free = sum(
        data[_bam(geom, t)[0]]
        for t in range(1, len(geom.sectors) + 1)
        if t != track and not (geom.name == "d71" and t == 53)
    )
    return Directory(
        _petscii_name(header[:16]),
        _petscii_name(header[18:20]),
        _petscii_name(header[21:23]),
        free,
        entries,
    )


def read_disk(data: bytes, geom: Optional[Geometry] = None) -> List[MediaFile]:
    """Closed files in directory order. A broken chain sets MediaFile.error."""
    geom = _geometry(data, geom)
    files = []
    for entry in _entries(data, geom):
        if entry.closed and 0 < entry.ftype < len(FILE_TYPES):
            blocks, error = _chain(data, geom, entry.track, entry.sector)
            files.append(
                MediaFile(
                    entry.name,
                    b"".join(map(_payload, blocks)),
                    entry.ftype,
                    entry.locked,
                    error,
                )
            )
    return files


def _name(name, pad=b"\xa0"):
    raw = name.encode("latin-1") if isinstance(name, str) else bytes(name)
    if len(raw) > 16:
        raise MediaError("name exceeds 16 PETSCII bytes")
    return raw.ljust(16, pad)


def write_p00(name, data: bytes) -> bytes:
    """Wrap a PRG in a PC64 header."""
    return b"C64File\0" + _name(name, b"\0") + b"\0\0" + data


def _set_free(image, geom, track, mask):
    count, start, size = _bam(geom, track)
    image[count] = mask.bit_count()
    image[start : start + size] = mask.to_bytes(size, "little")


def format(geometry, name, disk_id) -> bytearray:  # pylint: disable=redefined-builtin
    """Format a mutable disk by geometry or geometry name, with raw PETSCII labels."""
    geom = next((g for g in GEOMETRIES if geometry in (g, g.name)), None)
    if not geom:
        raise MediaError("unsupported geometry")
    ident = disk_id.encode("latin-1") if isinstance(disk_id, str) else bytes(disk_id)
    if len(ident) != 2:
        raise MediaError("disk ID must be two bytes")
    image = bytearray(geom.blocks * 256)
    dt, ds = geom.dir_ts
    base = geom.offset(dt, 0)
    mfm = geom.name == "d81"
    dual = geom.name == "d71"
    image[base : base + 4] = bytes((dt, ds, 68 if mfm else 65, 128 if dual else 0))
    start = base + (4 if mfm else 144)
    label = _name(name) + b"\xa0\xa0" + ident + b"\xa0" + (b"3D" if mfm else b"2A")
    label = label.ljust(25 if mfm else 27, b"\xa0")
    image[start : start + len(label)] = label
    if mfm:
        for page, link in enumerate((b"\x28\x02", b"\0\xff"), 1):
            pos = base + 256 * page
            image[pos : pos + 7] = link + b"D\xbb" + ident + b"\xc0"
    image[geom.offset(dt, ds) + 1] = 255
    for track, n in enumerate(geom.sectors, 1):
        mask = (1 << n) - 1
        if track == dt:
            mask ^= (1 << (ds + 1)) - 1
        elif dual and track == 53:
            mask = 0
        _set_free(image, geom, track, mask)
    return image


def _allocate(masks, geom, t, s, step):
    """First free sector from the DOS interleave position, wrapping once."""
    mask = masks[t]
    if not mask:
        raise MediaError("disk full")
    n = geom.sectors[t - 1]
    start = s + step
    if start >= n:
        start = max(0, start - n - 1)
    available = (mask & (-1 << start)) or mask
    bit = available & -available
    masks[t] ^= bit
    return bit.bit_length() - 1


def _reserve(masks, geom, count):
    dt = geom.dir_ts[0]
    step = {"d81": 1, "d71": 6}.get(geom.name, 10)
    lower = range(dt - 1, 0, -1)
    upper = range(dt + 1, len(masks))
    first = min(
        (t for t in (*lower, *upper) if masks[t]),
        key=lambda t: abs(t - dt),
        default=None,
    )
    if first is None:
        raise MediaError("disk full")
    sides = (lower, upper) if first < dt else (upper, lower)
    chain = []
    for side in sides:
        sector = 0
        for t in side:
            while masks[t]:
                sector = _allocate(masks, geom, t, sector, step if chain else 0)
                chain.append((t, sector))
                if len(chain) == count:
                    return chain
    raise MediaError("disk full")


def write_file(image: bytearray, name, data: bytes, ftype="PRG"):
    """Save a sequential chain in place, planning allocation before any mutation."""
    geom = _geometry(image)
    if ftype not in ("PRG", "SEQ", "USR"):
        raise MediaError("unsupported file type")
    if not data:
        raise MediaError("empty file")
    raw = _name(name)
    slot = None
    for ts, pos, entry in _slots(image, geom, strict=True):
        if entry[0] and entry[3:19] == raw:
            raise MediaError("file exists")
        if not entry[0] and slot is None:
            slot = pos
    masks = [0]
    for t in range(1, len(geom.sectors) + 1):
        count, start, size = _bam(geom, t)
        masks.append(
            int.from_bytes(image[start : start + size], "little")
            & ((1 << geom.sectors[t - 1]) - 1)
        )
        if masks[t].bit_count() != image[count]:
            raise MediaError(f"invalid BAM count on track {t}")
    before = masks.copy()
    chain = _reserve(masks, geom, (len(data) + 253) // 254)
    if slot is None:
        dt = geom.dir_ts[0]
        ds = _allocate(masks, geom, dt, ts[1], 1 if geom.name == "d81" else 3)
        last = geom.offset(*ts)
        image[last : last + 2] = bytes((dt, ds))
        slot = geom.offset(dt, ds) + 2
        image[slot - 2 : slot + 254] = b"\0\xff" + bytes(254)
    image[slot : slot + 30] = (
        bytes((_CLOSED | FILE_TYPES.index(ftype), *chain[0]))
        + raw
        + bytes(9)
        + len(chain).to_bytes(2, "little")
    )
    block = bytearray(256)
    for i, ts in enumerate(chain):
        payload = data[i * 254 : (i + 1) * 254]
        block[:2] = bytes(chain[i + 1] if i + 1 < len(chain) else (0, len(payload) + 1))
        block[2 : 2 + len(payload)] = payload
        pos = geom.offset(*ts)
        image[pos : pos + 256] = block
    for t, mask in enumerate(masks):
        if mask != before[t]:
            _set_free(image, geom, t, mask)
    return image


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
    if (
        len(data) < 0x40
        or not data.startswith(b"C64")
        or data.startswith((CRT_SIGNATURE, TAP_SIGNATURE))
    ):
        raise MediaError("not a t64: bad signature")
    slots = min(data[0x22] | data[0x23] << 8, (len(data) - 0x40) // 32)
    entries = [data[0x40 + 32 * i : 0x60 + 32 * i] for i in range(slots)]
    entries = [e for e in entries if e[0] == 1]
    ends = sorted({int.from_bytes(e[8:12], "little") for e in entries} | {len(data)})
    files = []
    for e in entries:
        start, end = e[2] | e[3] << 8, e[4] | e[5] << 8
        off = int.from_bytes(e[8:12], "little")
        room = next((o for o in ends if o > off), off) - off
        size = (end - start) & 0xFFFF
        size = size if 0 < size <= room else room
        name = _petscii_name(e[16:32]).rstrip(" ")
        files.append(MediaFile(name, e[2:4] + data[off : off + size]))
    return files


def read_p00(data: bytes) -> MediaFile:
    """The file inside a PC64 ``.p00`` wrapper."""
    if not data.startswith(b"C64File\0") or len(data) < 26:
        raise MediaError("not a p00: bad signature")
    return MediaFile(data[8:24].rstrip(b"\0").decode("latin-1"), data[26:])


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
            not tapes and data.startswith(TAP_SIGNATURE)
        ):
            yield name, data
        elif data.startswith(TAP_SIGNATURE) or low.endswith(".tap"):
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
        elif data.startswith(b"C64File\0"):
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
        elif payload.startswith(TAP_SIGNATURE):
            kind = "tap"
        else:
            kind = "prg"
        yield path, payload, kind
