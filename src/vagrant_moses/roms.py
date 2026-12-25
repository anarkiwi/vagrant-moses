"""The C64 ROMs: sidplayfp's ROM-less stand-ins, and the real ones fetched on demand.

The real ROMs are Commodore copyright and never shipped: :func:`fetch_rom` caches
them, SHA-256 verified. Without them, :func:`kernal_stub` is libsidplayfp's ROM-less
KERNAL, and BASIC and the character ROM read zero, as sidplayfp runs a tune.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

from fixturecache import Cache, Entry
from fixturecache.fetch import acquire

from . import memmap as mm

# VICE's own C64 ROM set at an immutable mirror tag; ``$C64_ROM_MIRROR`` overrides.
DEFAULT_ROM_MIRROR = (
    "https://raw.githubusercontent.com/VICE-Team/svn-mirror/r46192/vice/data/C64"
)


class Rom(NamedTuple):
    """One fetched asset: mirror filename, mapped base, size and SHA-256.

    ``url`` pins the asset to one upstream location instead of the ROM mirror.
    """

    filename: str
    base: int
    size: int
    sha256: str
    url: Optional[str] = None


ROMS: Dict[str, Rom] = {
    "kernal": Rom(
        "kernal-901227-03.bin",
        mm.KERNAL_BASE,
        0x2000,
        "83c60d47047d7beab8e5b7bf6f67f80daa088b7a6a27de0d7e016f6484042721",
    ),
    "basic": Rom(
        "basic-901226-01.bin",
        mm.BASIC_BASE,
        0x2000,
        "89878cea0a268734696de11c4bae593eaaa506465d2029d619c0e0cbccdfa62d",
    ),
    "chargen": Rom(
        "chargen-901225-01.bin",
        mm.CHARGEN_BASE,
        0x1000,
        "fd0d53b8480e86163ac98998976c72cc58d5dd8eb824ed7b829774e74213b420",
    ),
}

# VICE's drive DOS ROMs at the same mirror tag, each at its base in the drive's map.
DRIVE_ROM_MIRROR = (
    "https://raw.githubusercontent.com/VICE-Team/svn-mirror/r46192/vice/data/DRIVES"
)

DRIVE_ROMS: Dict[str, Rom] = {
    "dos1541": Rom(
        "dos1541-325302-01+901229-05.bin",
        0xC000,
        0x4000,
        "d1d45afb46fd4e2b48d93ca367b889d75654a3b7acf73044e51f6d880c09369e",
        f"{DRIVE_ROM_MIRROR}/dos1541-325302-01+901229-05.bin",
    ),
    "dos1571": Rom(
        "dos1571-310654-05.bin",
        0x8000,
        0x8000,
        "1fd73459b54a72a737609a879c283645acc37835de2c121633153db9fac81d45",
        f"{DRIVE_ROM_MIRROR}/dos1571-310654-05.bin",
    ),
    "dos1581": Rom(
        "dos1581-318045-02.bin",
        0x8000,
        0x8000,
        "8f689277f36be357f5f105e6e606c35c42e73c581cdeec14b58f31850dfbcfcb",
        f"{DRIVE_ROM_MIRROR}/dos1581-318045-02.bin",
    ),
}

# libsidplayfp's RLE image of the RAM a booted KERNAL leaves at $0000-$03FF.
ASSETS: Dict[str, Rom] = {
    "poweron": Rom(
        "poweron.bin",
        0x0000,
        1777,
        "dcb750bd025598645b89d8fc2840eaa809d0c662bbbf77aa6965442a2d3113fb",
        "https://raw.githubusercontent.com/libsidplayfp/libsidplayfp/"
        "9c464110fd471e3989a6c794c0dbf8a218727e13/src/poweron.bin",
    ),
}

# CHARGEN excluded: at $D000 it aliases the I/O page a flat image must keep.
DEFAULT_ROMS = ("kernal", "basic")

KERNAL_BOOT = (0xFD15, 0xFDA3, 0xFF5B)  # RESTOR, IOINIT, CINT
BASIC_BOOT = (0xE453, 0xE3BF)  # BASIC vectors, BASIC RAM
BASIC_RUN = 0xA7B1  # BASIC interpreter main loop, where RUN enters

# KERNAL jump-table entries and the routines they call, each an RTS in the stub.
KERNAL_CALLS = (
    0xFF81, 0xFF5B, 0xFF84, 0xFDA3, 0xFF87, 0xFD50, 0xFF8A, 0xFD15, 0xFF8D, 0xFD1A,
    0xFF90, 0xFE18, 0xFF93, 0xEDB9, 0xFF96, 0xEDC7, 0xFF99, 0xFE25, 0xFF9C, 0xFE34,
    0xFF9F, 0xEA87, 0xFFA2, 0xFE21, 0xFFA5, 0xEE13, 0xFFA8, 0xEDDD, 0xFFAB, 0xEDEF,
    0xFFAE, 0xEDFE, 0xFFB1, 0xED0C, 0xFFB4, 0xED09, 0xFFB7, 0xFE07, 0xFFBA, 0xFE00,
    0xFFBD, 0xFDF9, 0xFFC0, 0xF34A, 0xFFC3, 0xF291, 0xFFC6, 0xF20E, 0xFFC9, 0xF250,
    0xFFCC, 0xF333, 0xFFCF, 0xF157, 0xFFD2, 0xF1CA, 0xFFD5, 0xF49E, 0xFFD8, 0xF5DD,
    0xFFDB, 0xF6E4, 0xFFDE, 0xF6DD, 0xFFE1, 0xF6ED, 0xFFE4, 0xF13E, 0xFFE7, 0xF32F,
    0xFFEA, 0xF69B, 0xFFED, 0xE505, 0xFFF0, 0xE50A, 0xFFF3, 0xE500,
)  # fmt: skip

# The KERNAL's RAM vectors $0314-$0333 as RESTOR leaves them, as ``(addr, bytes)``.
KERNAL_VECTORS = (
    (
        mm.RAM_IRQ_VECTOR_LO,
        b"".join(
            v.to_bytes(2, "little")
            for v in (0xEA31, 0xFE66, 0xFE47, 0xF34A, 0xF291, 0xF20E, 0xF250, 0xF333)
            + (0xF157, 0xF1CA, 0xF6ED, 0xF13E, 0xF32F, 0xFE66, 0xF4A5, 0xF5ED)
        ),
    ),
)

#: ``{address: name}`` of documented KERNAL ROM routines, by the labels of Commodore's
#: source: each jump-table entry's body (``kernal.JUMP_TABLE`` names the entries, and a body
#: may share its entry's name), the bodies the RAM vectors start at, and the reset and
#: interrupt entries; then the other routines a ``JSR`` or ``JMP`` in the ROM names.
KERNAL_ROUTINES = {
    0xE500: "IOBASE",
    0xE505: "SCRORG",
    0xE50A: "PLOT",
    0xEA31: "KEY",
    0xEA87: "SCNKEY",
    0xED09: "TALK",
    0xED0C: "LISTN",
    0xEDB9: "SECND",
    0xEDC7: "TKSA",
    0xEDDD: "CIOUT",
    0xEDEF: "UNTLK",
    0xEDFE: "UNLSN",
    0xEE13: "ACPTR",
    0xF13E: "NGETIN",
    0xF157: "NBASIN",
    0xF1CA: "NBSOUT",
    0xF20E: "NCHKIN",
    0xF250: "NCKOUT",
    0xF291: "NCLOSE",
    0xF32F: "NCLALL",
    0xF333: "NCLRCH",
    0xF34A: "NOPEN",
    0xF49E: "LOADSP",
    0xF4A5: "NLOAD",
    0xF5DD: "SAVESP",
    0xF5ED: "NSAVE",
    0xF69B: "UDTIM",
    0xF6DD: "RDTIM",
    0xF6E4: "SETTIM",
    0xF6ED: "NSTOP",
    0xFCE2: "START",
    0xFD15: "RESTOR",
    0xFD1A: "VECTOR",
    0xFD50: "RAMTAS",
    0xFDA3: "IOINIT",
    0xFDF9: "SETNAM",
    0xFE00: "SETLFS",
    0xFE07: "READSS",
    0xFE18: "SETMSG",
    0xFE21: "SETTMO",
    0xFE25: "MEMTOP",
    0xFE34: "MEMBOT",
    0xFE43: "NMI",
    0xFE47: "NNMI",
    0xFE66: "TIMB",
    0xFF48: "PULS",
    0xFF5B: "PCINT",
} | {
    int(entry[:4], 16): entry[5:] for entry in """
    E518=CINT  E544=CLSR  E566=NXTD  E56C=STUPT  E5A0=PANIC  E5B4=LP2  E684=QTSWC
    E6B6=WLOGIC  E6DA=WLOG30  E6ED=FINDST  E701=BKLN  E716=PRT  E87C=NXLN
    E8A1=CHKBAK  E8B3=CHKDWN  E8CB=CHKCOL  E8EA=SCROL  E965=NEWLIN  E9C8=SCRLIN
    E9E0=TOFROM  E9F0=SETPNT  E9FF=CLRLN  EA13=DSPP  EA1C=DSPP2  EA24=SCOLOR
    ED11=LIST1  ED36=ISOURA  ED40=ISOUR  EDBE=SCATN  EDCC=TKATN  EE06=DLADLH
    EE85=CLKHI  EE8E=CLKLO  EE97=DATAHI  EEA0=DATALO  EEA9=DEBPIA  EEB3=W1MS
    EEBB=RSTRAB  EF06=RSTBGN  EF3B=OENABL  EF4A=BITCNT  F00D=CKDSRX  F017=BSO232
    F028=BSO100  F086=BSI232  F0A4=RSP232  F12F=MSG  F14E=GN232  F199=JTGET
    F1DD=CASOUT  F2F2=JXRMV  F30F=LOOKUP  F314=JLTLK  F31F=JZ100  F3D5=OPENI
    F483=CLN232  F5AF=LUKING  F5D2=LODING  F642=CLSEI  F68F=SAVING  F6BC=UD60
    F72C=FAH  F76A=TAPEH  F7D0=ZZZ  F7D7=LDAD1  F7EA=FAF  F80D=JTP20  F817=CSTE1
    F82E=CS10  F838=CSTE2  F841=RBLK  F84A=TRD  F864=WBLK  F867=TWRT  F86B=TWRT2
    F8D0=TSTOP  F8E2=STT1  FB8E=RD300  FB97=NEWCH  FBA6=WRITE  FBAD=WRTW  FBAF=WRT1
    FBB1=WRTX  FC93=TNIF  FCBD=BSIV  FCCA=TNOF  FCD1=CMPSTE  FCDB=INCSAL  FD02=A0INT
    FDDD=IOKEYS  FE1C=UDST  FE27=GETTOP  FE2D=SETTOP  FED6=T2NMI  FF07=FLNMI
    FF2E=POPEN
    """.split()
}

#: ``{address: name}`` of documented BASIC ROM routines (``$A000-$BFFF`` and the BASIC code
#: at ``$E000-$E4D2``), by the labels of Commodore's source. Names may repeat those of
#: :data:`KERNAL_ROUTINES`; a consumer needing unique labels qualifies them by ROM.
BASIC_ROUTINES = {
    0xA437: "ERROR",
    0xA474: "READY",
    0xA480: "MAIN",
    0xA483: "NMAIN",
    0xA533: "LNKPRG",
    0xA560: "INLIN",
    0xA579: "CRUNCH",
    0xA57C: "NCRNCH",
    0xA613: "FNDLIN",
    0xA68E: "STXPT",
    0xA71A: "NQPLOP",
    0xA7AE: "NEWSTT",
    0xA7E4: "NGONE",
    0xAB1E: "STROUT",
    0xAD8A: "FRMNUM",
    0xAD9E: "FRMEVL",
    0xAE86: "NEVAL",
    0xAEFD: "CHKCOM",
    0xAF08: "SNERR",
    0xB1BF: "AYINT",
    0xB391: "GIVAYF",
    0xB79E: "GETBYT",
    0xB7EB: "GETNUM",
    0xB7F7: "GETADR",
    0xB850: "FSUB",
    0xB867: "FADD",
    0xBA28: "FMULT",
    0xBB0F: "FDIVT",
    0xBBA2: "MOVFM",
    0xBBD4: "MOVMF",
    0xBC9B: "QINT",
    0xBCF3: "FIN",
    0xBDCD: "LINPRT",
    0xBDDD: "FOUT",
    0xE38B: "NERROX",
    0xE394: "INIT",
    0xE3BF: "INITCZ",
    0xE453: "INITV",
}

#: ``{keyword: address}`` of the BASIC statement and function handlers the ROM's dispatch
#: tables (``$A00C``, ``$A052``) give; ``USR`` jumps through RAM (``memmap.RAM_VECTORS``).
BASIC_KEYWORDS = {
    "END": 0xA831,
    "FOR": 0xA742,
    "NEXT": 0xAD1E,
    "DATA": 0xA8F8,
    "INPUT#": 0xABA5,
    "INPUT": 0xABBF,
    "DIM": 0xB081,
    "READ": 0xAC06,
    "LET": 0xA9A5,
    "GOTO": 0xA8A0,
    "RUN": 0xA871,
    "IF": 0xA928,
    "RESTORE": 0xA81D,
    "GOSUB": 0xA883,
    "RETURN": 0xA8D2,
    "REM": 0xA93B,
    "STOP": 0xA82F,
    "ON": 0xA94B,
    "WAIT": 0xB82D,
    "LOAD": 0xE168,
    "SAVE": 0xE156,
    "VERIFY": 0xE165,
    "DEF": 0xB3B3,
    "POKE": 0xB824,
    "PRINT#": 0xAA80,
    "PRINT": 0xAAA0,
    "CONT": 0xA857,
    "LIST": 0xA69C,
    "CLR": 0xA65E,
    "CMD": 0xAA86,
    "SYS": 0xE12A,
    "OPEN": 0xE1BE,
    "CLOSE": 0xE1C7,
    "GET": 0xAB7B,
    "NEW": 0xA642,
    "SGN": 0xBC39,
    "INT": 0xBCCC,
    "ABS": 0xBC58,
    "FRE": 0xB37D,
    "POS": 0xB39E,
    "SQR": 0xBF71,
    "RND": 0xE097,
    "LOG": 0xB9EA,
    "EXP": 0xBFED,
    "COS": 0xE264,
    "SIN": 0xE26B,
    "TAN": 0xE2B4,
    "ATN": 0xE30E,
    "PEEK": 0xB80D,
    "LEN": 0xB77C,
    "STR$": 0xB465,
    "VAL": 0xB7AD,
    "ASC": 0xB78B,
    "CHR$": 0xB6EC,
    "LEFT$": 0xB700,
    "RIGHT$": 0xB72C,
    "MID$": 0xB737,
}

_SAVE, _RESTORE = b"\x48\x8a\x48\x98\x48", b"\x68\xa8\x68\xaa\x68"
_STUB = (
    (0xEA31, b"\x4c\x7e\xea"),  # JMP $EA7E
    (0xEA7E, b"\x0c\x0d\xdc"),  # NOP $DC0D: the CIA #1 acknowledge as a dummy read
    (0xEA81, _RESTORE + b"\x40"),
    (0xFCE2, b"\x02"),  # RESET jams
    (0xFE43, b"\x78\x6c\x18\x03"),  # NMI: SEI; JMP ($0318)
    (0xFE47, _SAVE),
    (0xFEBC, _RESTORE + b"\x40"),
    (0xFF48, _SAVE + b"\x6c\x14\x03"),  # IRQ: save A/X/Y; JMP ($0314)
    (0xFFFA, bytes((0x43, 0xFE, 0xE2, 0xFC, 0x48, 0xFF))),
)


class RomFetchError(RuntimeError):
    """A ROM is unavailable, or the fetched bytes failed their checksum."""


def kernal_stub() -> bytes:
    """sidplayfp's ROM-less KERNAL (``SystemROMBanks.h``): NOPs and a few stubs."""
    rom = bytearray(b"\xea" * 0x2000)
    for addr, code in _STUB:
        rom[addr - mm.KERNAL_BASE : addr - mm.KERNAL_BASE + len(code)] = code
    for addr in KERNAL_CALLS:
        rom[addr - mm.KERNAL_BASE] = 0x60
    return bytes(rom)


def rom_less() -> Dict[int, bytes]:
    """sidplayfp's ROM-less ROM set by base: the KERNAL stub, zero BASIC and CHAR."""
    return {
        mm.BASIC_BASE: bytes(0x2000),
        mm.CHARGEN_BASE: bytes(0x1000),
        mm.KERNAL_BASE: kernal_stub(),
    }


def default_rom_cache() -> Path:
    """``$VAGRANT_MOSES_ROMCACHE``, else ``$XDG_CACHE_HOME/vagrant-moses/roms``."""
    env = os.environ.get("VAGRANT_MOSES_ROMCACHE")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(xdg) / "vagrant-moses" / "roms"


def _spec(name: str) -> Rom:
    spec = ROMS.get(name) or ASSETS.get(name) or DRIVE_ROMS.get(name)
    if spec is None:
        known = ", ".join(sorted({**ROMS, **ASSETS, **DRIVE_ROMS}))
        raise RomFetchError(f"unknown ROM {name!r} (known: {known})")
    return spec


def _verified(spec: Rom, data: bytes) -> bool:
    return len(data) == spec.size and hashlib.sha256(data).hexdigest() == spec.sha256


def _atomic_write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    with os.fdopen(fd, "wb") as out:
        out.write(data)
    os.replace(tmp, dest)


def fetch_rom(
    name: str, *, cache_dir=None, mirror: str = DEFAULT_ROM_MIRROR, force=False
) -> Path:
    """Fetch the ``name`` ROM into ``cache_dir``; return its verified path.

    A cached copy whose SHA-256 matches is returned untouched; otherwise the
    asset's pinned URL, else ``mirror``/``filename`` (``$C64_ROM_MIRROR``
    overrides), is downloaded, verified and written atomically.

    Raises:
      RomFetchError: unknown name, unreachable mirror, or a checksum mismatch.
    """
    spec = _spec(name)
    dest = Path(cache_dir or default_rom_cache()) / spec.filename
    if not force and dest.exists() and _verified(spec, dest.read_bytes()):
        return dest
    base = os.environ.get("C64_ROM_MIRROR", mirror).rstrip("/")
    try:
        store = Cache(os.getenv("FIXTURECACHE_DIR") or dest.parent / ".fixturecache")
        entry = Entry(spec.sha256, sources=(spec.url or f"{base}/{spec.filename}",))
        source = acquire(store, entry) if force else store.resolve(entry)
        data = source.read_bytes()
    except OSError as exc:
        raise RomFetchError(f"{name}: unavailable ({exc})") from exc
    except ValueError as exc:
        raise RomFetchError(f"{name}: checksum mismatch ({exc})") from exc
    if len(data) != spec.size:
        raise RomFetchError(f"{name}: unexpected size ({len(data)} bytes)")
    _atomic_write(dest, data)
    return dest


#: Where an installed VICE keeps its C64 ROMs (distribution packages may leave them out).
VICE_DIRS = (
    "/usr/share/vice/C64",
    "/usr/lib/vice/C64",
    "/usr/local/share/vice/C64",
    "/usr/local/lib/vice/C64",
    "~/.local/share/vice/C64",
)


def local_rom_dirs(local_env: str = "C64_ROMS") -> List[Path]:
    """The directories searched for ROMs before the cache and the network: ``$C64_ROMS``
    (``os.pathsep``-separated), then :data:`VICE_DIRS` and their ``DRIVES`` siblings."""
    local = os.environ.get(local_env, "")
    dirs = [Path(d) for d in local.split(os.pathsep) if d]
    vice = [Path(d).expanduser() for d in VICE_DIRS]
    return dirs + vice + [d.parent / "DRIVES" for d in vice]


def resolve_rom(name: str, *, cache_dir=None, local_env: str = "C64_ROMS"):
    """Path to the ``name`` ROM, or ``None`` when it is genuinely unavailable.

    Checks :func:`local_rom_dirs` (the VICE filename or the plain name, SHA-256 verified),
    then the cache, then the mirror.
    """
    spec = _spec(name)
    for d in local_rom_dirs(local_env):
        for cand in (d / spec.filename, d / name):
            if cand.is_file() and _verified(spec, cand.read_bytes()):
                return cand
    try:
        return fetch_rom(name, cache_dir=cache_dir)
    except RomFetchError:
        return None


def load_roms(names: Iterable[str] = DEFAULT_ROMS, **kwargs) -> Dict[int, bytes]:
    """``{base: bytes}`` of the named ROMs; ``kwargs`` go to :func:`resolve_rom`.

    Raises:
      RomFetchError: a ROM is unavailable (offline and uncached).
    """
    out = {}
    for name in names:
        path = resolve_rom(name, **kwargs)
        if path is None:
            raise RomFetchError(f"{name}: unavailable (offline, not cached)")
        out[_spec(name).base] = path.read_bytes()
    return out


def apply_roms(
    mem: bytearray,
    names: Iterable[str] = DEFAULT_ROMS,
    *,
    bank: Optional[int] = mm.BANK_DEFAULT,
    **kwargs,
) -> bytearray:
    """Overlay the named ROMs on the flat address-space image ``mem``; return it.

    ``bank`` (``None`` to skip) goes to ``$01`` with ``DDR_DEFAULT`` in ``$00``.
    A flat image has no RAM under its ROMs; :class:`~vagrant_moses.bus.Bus` banks.
    """
    if len(mem) != 0x10000:
        raise RomFetchError(f"image is {len(mem)} bytes, expected 65536")
    for base, data in load_roms(names, **kwargs).items():
        mem[base : base + len(data)] = data
    if bank is not None:
        mem[mm.CPU_DDR], mem[mm.CPU_PORT] = mm.DDR_DEFAULT, bank
    return mem


def rom_image(names: Iterable[str] = DEFAULT_ROMS, **kwargs) -> bytearray:
    """A zeroed address-space image with the named ROMs mapped (:func:`apply_roms`)."""
    return apply_roms(bytearray(0x10000), names, **kwargs)


def drive_rom(model: str, **kwargs) -> bytes:
    """The DOS ROM of drive ``model`` (``"1541"``, ``"1571"`` or ``"1581"``); ``kwargs`` go to
    :func:`resolve_rom`.

    Raises:
      RomFetchError: an unknown model, or the ROM is unavailable (offline and uncached).
    """
    name = f"dos{model}"
    if name not in DRIVE_ROMS:
        raise RomFetchError(f"no DOS ROM for drive {model!r}")
    path = resolve_rom(name, **kwargs)
    if path is None:
        raise RomFetchError(f"{name}: unavailable (offline, not cached)")
    return path.read_bytes()


def roms_available(names: Iterable[str] = DEFAULT_ROMS, **kwargs) -> bool:
    """Every named ROM resolves (local, cached or fetchable)."""
    return all(resolve_rom(n, **kwargs) is not None for n in names)


def decode_poweron(text: str) -> List[Tuple[int, bytes]]:
    """libsidplayfp's ``poweron.bin`` source as ``(address, bytes)`` runs.

    Each run (``copyPoweronPattern``) is an offset byte; when its bit 7 is set, a
    count follows (bit 7: one repeated value); then the data.
    """
    stream = [int(v, 16) for v in re.findall(r"0x([0-9a-fA-F]{2})", text)]
    runs, addr, i = [], 0, 0
    while i < len(stream):
        off, count, repeat = stream[i], 0, False
        i += 1
        if off & 0x80:
            off, count, repeat = off & 0x7F, stream[i] & 0x7F, bool(stream[i] & 0x80)
            i += 1
        addr += off
        count += 1
        size = 1 if repeat else count
        data = bytes(stream[i : i + size])
        runs.append((addr, data * count if repeat else data))
        i += size
        addr += count
    return runs


def poweron_writes(**kwargs) -> Optional[List[Tuple[int, bytes]]]:
    """The booted-KERNAL RAM image as ``(address, bytes)`` runs; ``None`` offline."""
    path = resolve_rom("poweron", **kwargs)
    return None if path is None else decode_poweron(path.read_text("ascii"))


__all__ = [
    "ASSETS",
    "BASIC_BOOT",
    "BASIC_KEYWORDS",
    "BASIC_ROUTINES",
    "BASIC_RUN",
    "DEFAULT_ROMS",
    "DEFAULT_ROM_MIRROR",
    "KERNAL_BOOT",
    "KERNAL_CALLS",
    "KERNAL_ROUTINES",
    "KERNAL_VECTORS",
    "ROMS",
    "Rom",
    "RomFetchError",
    "VICE_DIRS",
    "apply_roms",
    "decode_poweron",
    "default_rom_cache",
    "fetch_rom",
    "kernal_stub",
    "load_roms",
    "local_rom_dirs",
    "poweron_writes",
    "resolve_rom",
    "rom_image",
    "rom_less",
    "roms_available",
]
