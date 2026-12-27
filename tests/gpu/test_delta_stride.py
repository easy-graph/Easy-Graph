"""Check arena SSSP dispatch at int32 limits using only array metadata."""
import sys

from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def dispatch(monkeypatch):
    cp = SimpleNamespace(
        int32=np.int32,
        float64=np.float64,
        RawKernel=Mock(),
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(getDevice=lambda: 0),
            get_current_stream=lambda: SimpleNamespace(ptr=0),
        ),
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    loaded = set(sys.modules)
    from easygraph.gpu._arena import device_delta_ieee_v3 as delta
    from easygraph.gpu._arena import kernel_sssp_v4
    from easygraph.gpu._arena import sssp_policy

    for module in (delta, sssp_policy):
        monkeypatch.setattr(module, "cp", cp)
    for module in (delta, kernel_sssp_v4):
        monkeypatch.setattr(module, "static_sm_count", lambda: 1)
    lib = SimpleNamespace(eggpu_device_delta_ieee_v3=Mock(return_value=0))
    monkeypatch.setattr(delta.ctypes, "CDLL", lambda path: lib)
    workspace = MagicMock()
    workspace[:4].view.return_value.get.return_value = [
        129
    ]  # Out-degree selects delta.
    base = SimpleNamespace(
        nmax=2**31 - 1,
        source_capacity=1,
        workspace=workspace,
        workspace_bytes=1,
        output=MagicMock(),
    )

    def column(size, dtype=np.int32):
        return SimpleNamespace(
            size=size,
            dtype=dtype,
            ndim=1,
            flags=SimpleNamespace(c_contiguous=True),
            device=SimpleNamespace(id=0),
            data=SimpleNamespace(ptr=1),
        )

    def run(n, m=129, count=1):
        engine = delta.DeviceResidentDeltaSSSP(base)
        engine.run(column(n + 1), column(m), column(m, np.float64), column(count))
        return engine.last

    yield run, lib, cp.RawKernel

    # Later CUDA tests must not reuse modules imported with this CuPy stub.
    for name in sys.modules.keys() - loaded:
        parent, _, child = name.rpartition(".")
        if parent == "easygraph.gpu._arena":
            sys.modules.pop(name)
            vars(sys.modules[parent]).pop(child, None)


def test_delta_scan_boundary_with_old_and_new_libraries(dispatch):
    run, lib, _ = dispatch
    # The last vertex advances to INT_MAX at the safe limit, then INT_MAX + 1.
    limit = 2**31 - 65535 * 256
    assert run(limit)["selected_kernel"] == "parallel_delta"
    with pytest.raises(ValueError, match="64-bit"):
        run(limit + 1)
    launch = lib.eggpu_device_delta_ieee_v3
    assert launch.call_count == 1
    assert launch.call_args[0][4:8] == (2130706688, 129, 1, 32)
    assert run(limit + 1, count=0)["min_edge_rebuilds"] == 0
    lib.eggpu_device_delta_ieee_v3_cursor_bits = lambda: 64
    assert run(limit + 1)["selected_kernel"] == "parallel_delta"
    assert launch.call_args[0][4:8] == (2130706689, 129, 1, 32)


@pytest.mark.parametrize("n,m", [(2**31 - 1, 129), (2**30, 2**31 - 1)])
def test_wide_delta_skips_unsafe_sparse_cursors(dispatch, n, m):
    run, lib, raw_kernel = dispatch
    lib.eggpu_device_delta_ieee_v3_cursor_bits = lambda: 64
    last = run(n, m)
    raw_kernel.assert_not_called()
    assert last["selected_kernel"] == "parallel_delta"
    assert lib.eggpu_device_delta_ieee_v3.call_args[0][4:8] == (n, m, 1, 32)
