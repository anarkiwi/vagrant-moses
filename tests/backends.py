"""The machine backends to run on, and a fixture running a module's tests on each."""

from __future__ import annotations

import functools
import threading
import time

import pytest

from vagrant_moses import machine as vm
from vagrant_moses.machine import Machine

BACKENDS = ["python"] + ["native"] * vm.NATIVE


def every_backend():
    """An autouse fixture, named ``backend`` where it is bound, that rebinds the module's
    ``Machine`` to each backend in turn."""

    @pytest.fixture(autouse=True, params=BACKENDS)
    def backend(request, monkeypatch):
        """Run every test on each machine backend."""
        monkeypatch.setattr(
            request.module, "Machine", functools.partial(Machine, backend=request.param)
        )
        return request.param

    return backend


def threads_wall(target, count):
    """Seconds for ``count`` threads each calling ``target`` once."""
    pool = [threading.Thread(target=target) for _ in range(count)]
    began = time.perf_counter()
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    return time.perf_counter() - began
