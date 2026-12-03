"""The native wheels' licence metadata (tools/native_license.py)."""

from __future__ import annotations

import os
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import native_license  # pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parent.parent


def test_native_metadata_is_gpl_with_libresidfp_text():
    text = (ROOT / "pyproject.toml").read_text()
    project = tomllib.loads(native_license.native(text))["project"]
    assert project["license"] == "GPL-2.0-or-later"
    assert project["license-files"] == ["LICENSE", native_license.LIBRESIDFP_COPYING]
    assert not any(c.startswith("License ::") for c in project["classifiers"])
    assert tomllib.loads(text)["project"]["license"] == {"file": "LICENSE"}


def test_rewrite_refuses_twice_and_without_submodule(tmp_path):
    with pytest.raises(ValueError):
        native_license.native(
            native_license.native((ROOT / "pyproject.toml").read_text())
        )
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    with pytest.raises(FileNotFoundError):
        native_license.main([str(tmp_path / "pyproject.toml")])
    copying = tmp_path / native_license.LIBRESIDFP_COPYING
    copying.parent.mkdir(parents=True)
    copying.write_text("GPL")
    assert native_license.main([str(tmp_path / "pyproject.toml")]) == 0
    assert "GPL-2.0-or-later" in (tmp_path / "pyproject.toml").read_text()
