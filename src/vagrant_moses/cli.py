"""``vagrant-moses`` command line: ``media extract SRC... -o DIR`` and
``tape convert RECORDING [-o TAP] [--repair]``."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from functools import partial
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from tqdm import tqdm

from . import tapeaudio
from .media import iter_prgs
from .tape import C64, CLOCKS


def _sources(srcs: List[str]) -> Iterator[Tuple[Path, str]]:
    """Each input file with its name relative to the directory argument it came from."""
    for src in map(Path, srcs):
        if src.is_dir():
            for f in sorted(p for p in src.rglob("*") if p.is_file()):
                yield f, f.relative_to(src).as_posix()
        else:
            yield src, src.name


def safe_path(path: str) -> str:
    """``path`` with each component reduced to a portable, non-traversing name."""
    parts = (re.sub(r"[^A-Za-z0-9._+-]", "_", p) for p in path.split("/"))
    return "/".join("_" if not p.strip(".") else p for p in parts)


def index_line(data: bytes, rel: str) -> str:
    """``sha256 size $load path`` as in a ``prg_index.txt``."""
    load = f"${data[0] | data[1] << 8:04X}" if len(data) > 1 else "-"
    return f"{hashlib.sha256(data).hexdigest()} {len(data):6d} {load} {rel}"


def extract(srcs: List[str], out: Path) -> int:
    """Write every leaf file under ``out`` and print its index line; returns errors."""
    errors = []

    def on_error(path, exc):
        errors.append(path)
        tqdm.write(f"ERROR {path}: {exc}", file=sys.stderr)

    written = set()
    files = list(_sources(srcs))
    for src, name in tqdm(files, unit="file", desc="extract"):
        for path, data in iter_prgs(name, src.read_bytes(), on_error):
            rel = base = safe_path(path)
            n = 1
            while rel in written:
                n += 1
                rel = f"{base}~{n}"
            written.add(rel)
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            print(index_line(data, rel), flush=True)
    return len(errors)


def convert(src: Path, out: Path, ntsc: bool, repair: bool = False) -> None:
    """Write the recording ``src`` as the TAP image ``out``, repaired on request."""
    import soundfile

    clock = CLOCKS[C64][ntsc]
    frames = soundfile.info(src).frames
    bar = partial(tqdm, unit="frame", unit_scale=True)
    if repair:
        from . import taperecover

        samples, rate = soundfile.read(src, dtype="float32", always_2d=True)
        with bar(total=frames * len(taperecover.MODELS), desc="repair") as shown:
            pulses, repairs = taperecover.recover(
                samples.mean(axis=1), rate, clock, progress=shown.update
            )
        for fix in repairs:
            print(
                f"repaired {fix.start / rate:.3f}s-{fix.end / rate:.3f}s {fix.model}:"
                f" {fix.pulses} pulses, {fix.guessed} guessed"
            )
    else:
        with bar(total=frames, desc="convert") as shown:
            pulses = tapeaudio.read_audio(src, clock, shown.update)
    out.write_bytes(tapeaudio.to_tap(pulses, video=int(ntsc)))
    print(f"{pulses.size} pulses {out}")


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="vagrant-moses")
    sub = parser.add_subparsers(dest="group", required=True)
    media = sub.add_parser("media").add_subparsers(dest="cmd", required=True)
    ext = media.add_parser("extract", help="extract PRGs from nested release media")
    ext.add_argument("src", nargs="+", help="files or directories")
    ext.add_argument("-o", "--out", type=Path, required=True)
    tapes = sub.add_parser("tape").add_subparsers(dest="cmd", required=True)
    conv = tapes.add_parser("convert", help="convert a cassette recording to a TAP")
    conv.add_argument("src", type=Path, help="WAV, FLAC or other sound file")
    conv.add_argument("-o", "--out", type=Path, help="default: SRC with .tap")
    conv.add_argument("--ntsc", action="store_true", help="time pulses in NTSC cycles")
    conv.add_argument(
        "--repair", action="store_true", help="search damaged parts with loaders' rules"
    )
    args = parser.parse_args(argv)
    if args.group == "tape":
        out = args.out or args.src.with_suffix(".tap")
        if out.resolve() == args.src.resolve():
            parser.error("the output would replace the recording")
        convert(args.src, out, args.ntsc, args.repair)
        return 0
    return 1 if extract(args.src, args.out) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
