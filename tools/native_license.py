#!/usr/bin/env python3
"""Set pyproject.toml's licence metadata for the native wheels before ``maturin build``.

The native wheels link libresidfp, so they are a combined work distributed under
GPL-2.0-or-later and carry libresidfp's licence text; the sources stay Apache-2.0.
"""

from __future__ import annotations

import sys
from pathlib import Path

LIBRESIDFP_COPYING = "crates/moses-core/pylibresidfp/extern/libresidfp/COPYING"
APACHE = 'license = { file = "LICENSE" }'
GPL = (
    f'license = "GPL-2.0-or-later"\nlicense-files = ["LICENSE", "{LIBRESIDFP_COPYING}"]'
)
CLASSIFIER = '    "License :: OSI Approved :: Apache Software License",\n'


def native(text: str) -> str:
    """``text``, a pyproject.toml, with the native wheels' licence metadata."""
    if APACHE not in text or CLASSIFIER not in text:
        raise ValueError("pyproject.toml has no Apache-2.0 licence metadata to replace")
    return text.replace(APACHE, GPL).replace(CLASSIFIER, "")


def main(argv=None) -> int:
    """CLI: rewrite the pyproject.toml given (default ./pyproject.toml) in place."""
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0] if args else "pyproject.toml")
    if not (path.parent / LIBRESIDFP_COPYING).is_file():
        raise FileNotFoundError(f"{LIBRESIDFP_COPYING}: check out submodules")
    path.write_text(native(path.read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
