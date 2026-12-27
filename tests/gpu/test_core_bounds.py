"""Boundary cases shared by direct CUDA, compact and graph-object peeling."""

import numpy as np
import pytest


def _example(kind):
    n = 2053
    rows = [set() for _ in range(n)]
    expected = [0] * n

    def band(first, last, width):
        # In the width-th power of a path the minimum degree is width.
        # Removing vertices from the left gives the matching upper bound.
        for v in range(first, last):
            expected[v] = width
            for w in range(v + 1, min(last, v + width + 1)):
                rows[v].add(w)
                rows[w].add(v)

    if kind == "partial":
        # The prefix clique survives the certified suffix. The loop counts
        # twice and the final isolate must never acquire a core number.
        band(0, 5, 4)
        band(5, n - 2, 2)
        rows[n - 2].add(n - 2)
        expected[n - 2] = 2
    elif kind == "restart":
        # The estimate travels from both ends, for more than 64 rounds.
        band(0, 32, 31)
        band(32, n, 3)
    else:
        band(0, 47, 46)
        band(47, 130, 9)
        band(130, 198, 8)
        band(198, n, 7)
        # A bridge changes both starting degrees but neither final core.
        rows[1].add(130)
        rows[130].add(1)
    ptr = np.array([0] + [len(row) for row in rows], dtype="i4").cumsum(dtype="i4")
    col = np.array([u for row in rows for u in sorted(row)], dtype="i4")
    return ptr, col, expected


@pytest.mark.gpu
@pytest.mark.parametrize("shape", ["partial", "restart", "bridged"])
def test_core_number_bounds_preserve_all_vertices(shape):
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip("requires one CUDA device")
    import easygraph as eg

    ptr, col, expected = _example(shape)
    graph = eg.gpu.from_csr(ptr, col, directed=False)
    with cp.cuda.Device(0), eg.gpu.use(devices=(0,)):
        first = eg.k_core(graph)
        assert isinstance(first, list) and first == expected
        assert eg.gpu.last_execution()["backend"] == "cooperative"
        first[1] = -1
        assert eg.k_core(graph) == expected

        from easygraph.gpu._prepared_graph import _native

        cpp = _native()
        if hasattr(getattr(cpp, "_CompactWorkflow", None), "_core"):
            layout = cpp._CompactWorkflow(0, ptr, col, None, False)
            np.testing.assert_array_equal(layout._core(directed=False), expected)
        if hasattr(cpp, "cpp_gpu_constraint_dense") and hasattr(cpp, "_graph_core_csr"):
            g = cpp.cpp_graph_from_csr_arrays(ptr, col, directed=False)
            np.testing.assert_array_equal(
                cpp.cpp_gpu_k_core(g)["values_dense"], expected
            )
