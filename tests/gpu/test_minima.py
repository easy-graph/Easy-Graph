"""A device CSR hit and a reusable Dijkstra minimum-edge array are distinct."""

import os

import numpy as np
import pytest


pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def cuda():
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        pytest.skip("no visible CUDA device")
    cpp = pytest.importorskip("cpp_easygraph")
    probe = getattr(cpp, "cpp_egmgpu_probe_topology", None)
    if not probe or not probe()["device_count"]:
        pytest.skip("requires the CUDA extension and a visible device")
    return cpp


@pytest.mark.parametrize("legacy", ["0", "1"])
def test_switch_weight_column_and_register_again(cuda, monkeypatch, legacy):
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", "0")
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_LEGACY_DENSE", legacy)
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_PARALLEL_DELTA_MIN_VERTICES", "1")
    graph = cuda.DiGraph()
    graph.add_nodes(list(range(6)))
    for u, v, w in [(0, 1, 1), (0, 3, 10), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)]:
        graph.add_edge(u, v, fast=w, slow=50 if u == 1 else w)

    # Only the third edge differs. A stale minimum settles 3 at distance
    # 10 too early and leaves the wrong distances on 4 and 5.
    def check(key, expected):
        result = cuda.cpp_gpu_dijkstra_multisource_dense(graph, [0, 5], weight=key)
        np.testing.assert_array_equal(result["values_dense"][0], expected)

    cuda.cpp_gpu_reset_device_csr_cache()
    check("slow", [0, 1, 51, 10, 11, 12])
    cuda.cpp_gpu_reset_device_csr_cache()
    check("fast", [0, 1, 2, 3, 4, 5])
    check("slow", [0, 1, 51, 10, 11, 12])
    check("fast", [0, 1, 2, 3, 4, 5])


def test_repeated_delta_skips_unreachable_hub_scan(cuda, monkeypatch):
    if os.environ.get("EASYGRAPH_GPU_DISABLE_DEVICE_CSR_CACHE", "").lower() in (
        "1",
        "true",
        "on",
        "yes",
    ):
        pytest.skip("device CSR reuse disabled")
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_LEGACY_DENSE", "0")
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_PARALLEL_DELTA_MIN_VERTICES", "1")
    # One long row makes a redundant serial scan visible in CUDA event
    # times without a large graph or a device-specific time limit.
    degree = 1 << 18
    offsets = np.zeros(degree + 4, "i4")
    offsets[-1] = degree
    costs = np.ones(degree, "f8")
    costs[-1] = 2
    graph = cuda.cpp_graph_from_csr_arrays(
        offsets, np.arange(2, degree + 2, dtype="i4"), directed=True, weights=costs
    )
    query = cuda.cpp_gpu_dijkstra_multisource_dense
    expected = np.full((2, degree + 3), np.inf)
    expected[0, 0] = expected[1, 1] = 0
    hits = cuda.cpp_gpu_device_csr_cache_stats()["weight_hits"]
    rebuilt, reused = [], []
    for _ in range(5):
        # A single-source frontier uses the same storage for epoch tags.
        monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", "1")
        query(graph, [0])
        monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", "0")
        first = query(graph, [0, 1])
        repeat = query(graph, [1, 0])
        np.testing.assert_array_equal(first["values_dense"], expected)
        np.testing.assert_array_equal(repeat["values_dense"], expected[::-1])
        rebuilt.append(first["kernel_seconds"])
        reused.append(repeat["kernel_seconds"])
    assert cuda.cpp_gpu_device_csr_cache_stats()["weight_hits"] - hits >= 2 * len(
        reused
    )
    assert np.median(reused) < 0.5 * np.median(rebuilt)
