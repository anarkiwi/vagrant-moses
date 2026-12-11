"""The machine backends to run on, and a fixture running a module's tests on each."""

from __future__ import annotations

import functools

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
