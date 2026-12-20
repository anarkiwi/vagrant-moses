"""The image codecs import and convert with neither jennings nor the native core."""

import subprocess
import sys

CODE = """
import sys
sys.modules["jennings"] = None
sys.modules["vagrant_moses._core"] = None
from vagrant_moses.images import convert, d64, d71, d81, g64, nbz, nib, p64, stats
from vagrant_moses.images import image, imd, kryoflux, mfmcap, scp
from vagrant_moses.drive import Disk, MfmDisk
print("ok")
"""


def test_the_images_need_no_jennings_and_no_native_core():
    done = subprocess.run(
        [sys.executable, "-c", CODE], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr
