"""Graph summaries must match for native, strided and NumPy-only outputs."""

import math
import sys

import numpy as np
import pytest

from easygraph.gpu._csr_metrics import component_count
from easygraph.gpu._prepared_graph import _native


@pytest.fixture
def native_summary():
    reduce = getattr(_native(), "_graph_result_summary", None)
    if reduce is None:
        pytest.skip("requires the optional native result reducer")
    return reduce


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_paths_omit_unreachable_at_block_boundaries(native_summary, dtype):
    n = (1 << 18) + 3
    raw = bytearray(1 + n * np.dtype(dtype).itemsize)
    values = np.frombuffer(raw, dtype=dtype, count=n, offset=1)
    values.fill(-1)
    values[0] = 0
    values[-4] = 1
    values[-3] = 17
    if values.dtype.kind == "f":
        values[1:5] = [-np.inf, np.inf, np.nan, -0.0]
        values[-1] = 17.5
        expected = (5, 17.5)
    else:
        expected = (3, 17.0)
    values.flags.writeable = False
    assert native_summary(values, False) == expected
    assert native_summary(values[6:13], False) == (0, 0.0)
    for view in (
        values.reshape(1, -1),
        values[::-1],
        values.astype(values.dtype.newbyteorder()),
    ):
        assert native_summary(view, False) is None


@pytest.mark.parametrize("python_only", [True, False])
def test_fixed_points_instead_of_adjacent_label_runs(monkeypatch, python_only, request):
    if python_only:
        monkeypatch.setitem(sys.modules, "cpp_easygraph", None)
    else:
        native_summary = request.getfixturevalue("native_summary")
    n = (1 << 18) + 1
    for dt in (np.int32, np.uint32, np.int64):
        a = np.arange(n, dtype=dt) % 7
        a[-1] = n - 1
        if not python_only:
            assert native_summary(a, True) == 8
        for labels in (a, np.repeat(a, 2)[::2], a.astype(a.dtype.newbyteorder())):
            assert component_count(labels) == 8
        assert component_count(a[:0]) == 0


def test_optional_reduction_reads_special_floats_without_coercion(native_summary):
    reduce = native_summary
    for dtype in (np.float32, np.float64):
        tiny = np.nextafter(dtype(0), dtype(1))
        high = np.finfo(dtype).max
        values = np.array(
            [tiny, -tiny, np.inf, -np.inf, np.nan, -0.0, high], dtype=dtype
        )
        assert reduce(values, False) == (3, float(high))
        assert reduce(values[:2], False) == (1, float(tiny))
        assert reduce(values[::2], False) is None
        assert reduce(values.astype(values.dtype.newbyteorder()), False) is None
        assert reduce(values, True) is None
        count, farthest = reduce(values[5:6], False)
        assert count == 1 and farthest == 0.0 and math.copysign(1, farthest) == 1
    assert reduce(np.array([0, 1, 0], dtype=np.int32), True) == 2
    assert reduce(np.array([0, -1, 7], dtype=np.int32), False) == (2, 7.0)
