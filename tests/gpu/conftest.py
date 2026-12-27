"""GPU test helpers and opt-in CuPy isolation for CPU arena tests."""
import sys

from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


# The pytest console script in importlib mode omits the checkout. Keep an
# installed EasyGraph first and expose the uninstalled verification scripts.
if find_spec("scripts") is None:
    sys.path.append(str(Path(__file__).resolve().parents[2]))


def _arena_modules():
    return [
        name
        for name in tuple(sys.modules)
        if name == "easygraph.gpu._arena" or name.startswith("easygraph.gpu._arena.")
    ]


@pytest.fixture
def arena_imports(monkeypatch):
    import easygraph.gpu as gpu

    @contextmanager
    def isolated():
        cp = ModuleType("cupy")
        cp.RawModule = cp.RawKernel = Mock(
            side_effect=AssertionError("No CUDA in host tests")
        )
        # Import a separate package tree. Some constructors capture RawModule
        # in their defaults, and nested packages retain their child modules.
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "cupy", cp)
            patch.delattr(gpu, "_arena", raising=False)
            for name in _arena_modules():
                patch.delitem(sys.modules, name)
            try:
                yield cp
            finally:
                vars(gpu).pop("_arena", None)
                for name in _arena_modules():
                    del sys.modules[name]

    return isolated


@pytest.fixture
def arena_cupy(arena_imports):
    with arena_imports() as cp:
        yield cp
