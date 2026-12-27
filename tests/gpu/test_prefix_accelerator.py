"""Probe the optional CuPy in-place scan without importing CUDA on CPU CI."""
import sys

from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from easygraph.gpu._prefix import inclusive


@pytest.mark.parametrize(
    "case", ["native", "disable", "order", "absent", "unsupported", "runtime"]
)
def test_scan_obeys_routine_preference(monkeypatch, case):
    runtime = SimpleNamespace(is_hip=False, getDevice=lambda: 1)
    cp = ModuleType("cupy")
    cp.int32, cp.int64, cp.uint32 = np.int32, np.int64, np.uint32
    cp.cuda = ModuleType("cupy.cuda")
    cp.cuda.runtime = runtime
    cp._core = ModuleType("cupy._core")
    chosen = {"disable": [], "order": [4, 1]}.get(case, [1])
    cp._core._accelerator = SimpleNamespace(
        get_routine_accelerators=lambda: chosen, ACCELERATOR_CUB=1
    )
    source = SimpleNamespace(
        size=256,
        ndim=1,
        dtype=np.dtype("int32"),
        flags=SimpleNamespace(c_contiguous=True),
        data=SimpleNamespace(ptr=512),
        device=SimpleNamespace(id=1),
    )
    calls = []

    def scan(array, op):
        assert array is source and op == 11
        calls.append("native")
        if case == "unsupported":
            return None
        if case == "runtime":
            raise RuntimeError("failed scan")
        return source

    def public(values, dtype, out):
        assert values is source and dtype == np.int32 and out is values
        calls.append("public")
        return out

    cp.cumsum = public
    if case != "absent":
        cp.cuda.cub = SimpleNamespace(cub_scan=scan, CUPY_CUB_CUMSUM=11)
    for mod in (cp, cp.cuda, cp._core):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.delitem(sys.modules, "cupy.cuda.cub", raising=False)
    if case == "runtime":
        with pytest.raises(RuntimeError, match="failed scan"):
            inclusive(source)
        assert calls == ["native"]
    else:
        assert inclusive(source) is source
        assert calls == {"native": ["native"], "unsupported": ["native", "public"]}.get(
            case, ["public"]
        )
