"""Write the C of the cgen tests' programs, to compare translations across versions.

``python tools/cgendump.py OUT_DIR``: each program of ``tests/test_cgen.py`` (the player with
each note table, the polling, jump-table and X-song programs) through
:func:`vagrant_moses.cgen.translate_c64` as ``NAME.c`` and ``NAME.h``; ``diff -r`` two runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
# pylint: disable-next=wrong-import-position
import test_cgen as T  # noqa: E402


def programs():
    """``{name: (source, translate_c64 keywords)}`` of the cgen tests' programs."""
    out = {f"player{i}": (T.player(n), {}) for i, n in enumerate(T.NOTES)}
    out |= {
        "poll": (T.POLL, {}),
        "jump": (T.JUMP, {}),
        "song_x": (T.SONG_X, {"song_reg": "x"}),
    }
    return out


def main(argv=None):
    """Translate every program into the output directory."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (src, kw) in tqdm(programs().items(), desc="cgen", unit="prog"):
        _, _, c, h, _ = T.lift(src, **kw)
        (out / f"{name}.c").write_text(c, encoding="utf-8")
        (out / f"{name}.h").write_text(h, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
