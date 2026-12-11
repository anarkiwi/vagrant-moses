"""One BLAS thread per xdist worker (numpy is imported by every worker); the real ROMs."""

import os
import socket
from urllib.parse import urlparse

import pytest

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from vagrant_moses import roms  # noqa: E402 pylint: disable=wrong-import-position


@pytest.fixture(scope="session", name="real")
def fixture_real():
    """The verified real BASIC, CHARGEN and KERNAL by base and the booted-KERNAL image;
    skips only when their mirror is unreachable."""
    try:
        if roms.poweron_writes() is None:
            raise roms.RomFetchError("poweron: unavailable")
        return roms.load_roms(("basic", "chargen", "kernal"))
    except roms.RomFetchError as e:
        host = urlparse(
            os.environ.get("C64_ROM_MIRROR", roms.DEFAULT_ROM_MIRROR)
        ).hostname
        try:
            socket.getaddrinfo(host, 443)
        except OSError:
            pytest.skip(f"real ROMs unavailable offline ({e})")
        raise
