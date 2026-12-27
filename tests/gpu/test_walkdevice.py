"""Native CUDA path queries. The CPU extension also exposes the dense API."""

import os
import shutil
import subprocess

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest


pytestmark = pytest.mark.gpu

# Collection may run with denormal flushing enabled. Constant-folding
# 2.0**-1074 then silently turns the intended nonzero edge into a zero.
_MIN_SUBNORMAL = np.array(1, dtype=np.uint64).view(np.float64).item()


@pytest.fixture(scope="module")
def cuda():
    cpp = pytest.importorskip("cpp_easygraph")
    probe = getattr(cpp, "cpp_egmgpu_probe_topology", None)
    if not probe or os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        pytest.skip("requires the CUDA extension and a visible device")
    if not probe()["device_count"]:
        pytest.skip("no CUDA device")
    return cpp


def _csr(cpp, n, edges):
    offsets = np.zeros(n + 1, "i4")
    for u, _, _ in edges:
        offsets[u + 1] += 1
    offsets.cumsum(out=offsets)
    edges = sorted(edges)
    return cpp.cpp_graph_from_csr_arrays(
        offsets,
        np.array([v for _, v, _ in edges], "i4"),
        directed=True,
        weights=np.array([w for _, _, w in edges], "f8"),
    )


@pytest.mark.parametrize("legacy", ["0", "1"])
def test_cached_graph_and_frontier_switch(cuda, monkeypatch, legacy):
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    monkeypatch.delenv("EASYGRAPH_GPU_SSSP_FRONTIER", raising=False)
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_LEGACY_DENSE", legacy)
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_PARALLEL_DELTA_MIN_VERTICES", "1")
    start = Barrier(2)

    # The binding holds the GIL. Check each thread's cache across calls.
    def query(w):
        a = cuda.DiGraph()
        a.add_nodes([0, 1, 2])
        a.add_edge(0, 1, weight=w)
        a.add_edge(1, 2, weight=w)
        b = _csr(cuda, 3, [(2, 0, 1)])
        rows = cuda.cpp_dijkstra_rows
        expected = [[0, w, 2 * w], [np.inf, 0, w]]
        first = rows(a, [0, 1], weight="weight")
        start.wait(timeout=30)
        np.testing.assert_array_equal(
            rows(b, [0, 1], weight="weight"), [[0, np.inf, np.inf], [np.inf, 0, np.inf]]
        )
        before = cuda.cpp_gpu_device_csr_cache_stats()
        assert before["structure_misses"] >= 2
        np.testing.assert_array_equal(rows(a, [0, 1], weight="weight"), expected)
        if before["active_entries"] >= 2:
            assert (
                cuda.cpp_gpu_device_csr_cache_stats()["weight_hits"]
                > before["weight_hits"]
            )

        # Leave B's minima in the workspace before warming the changed A.
        np.testing.assert_array_equal(
            rows(b, [0, 2]), [[0, np.inf, np.inf], [1, np.inf, 0]]
        )
        a.add_edge(0, 1, weight=3 * w)
        np.testing.assert_array_equal(rows(a, [0]), [[0, 3 * w, 4 * w]])
        np.testing.assert_array_equal(
            rows(a, [0, 2]), [[0, 3 * w, 4 * w], [np.inf, np.inf, 0]]
        )
        np.testing.assert_array_equal(first, expected)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(query, [1, 5]))


def test_native_frontier_rounds_and_workers(cuda, tmp_path, monkeypatch):
    nvcc = shutil.which("nvcc")
    root = Path(__file__).resolve().parents[2] / "gpu_easygraph"
    if not nvcc or not root.is_dir():
        pytest.skip("requires nvcc and the CUDA source checkout")
    source = tmp_path / "walk.cu"
    binary = tmp_path / "walk"
    source.write_text(
        r"""
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <chrono>
#include <numeric>
#include <thread>
#include "path/sssp_dijkstra.cu"
using namespace gpu_easygraph;

__managed__ int offsets[] = {0, 0, 1, 2, 2}, columns[] = {3, 3}, current[] = {1, 2};
__managed__ int next_nodes[2], count, flags = 0, epoch[4] = {};
__managed__ double weights[] = {9, 6}, labels[] = {0, 1, 1, 100};

int main() {
    // One lane visits 1 then 2. Both improve 3, but reserve only one slot.
    for (int round = 1; round <= 2; ++round) {
        count = 0;
        d_sssp_frontier_relax<<<1, 1>>>(offsets, columns, weights, current, 2,
            labels, next_nodes, &count, &flags, 2, 1, epoch, round);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!flags && count == 1 && next_nodes[0] == 3 && labels[3] == 8 - round);
        labels[2] = 0;  // Another improvement must enqueue 3 in the next round.
    }

    using Clock = std::chrono::steady_clock;
    Clock::time_point start[2], stop[2];
    double seconds[2];
    std::atomic<int> ready{0};
    auto run = [&](int id) {
        assert(cudaSetDevice(0) == cudaSuccess);
        DeviceCsrCacheScope scope(id + 1);
        const int n = 2048, cost = 1 + 4 * id;
        std::vector<int> row(n + 1), col(n - 1);
        std::iota(row.begin(), row.end(), 0);
        row[n] = n - 1;
        std::iota(col.begin(), col.end(), 1);
        std::vector<double> w(n - 1, cost), out(n);
        int origin = 0;
        auto query = [&] {
            assert(cuda_sssp_dijkstra(row.data(), col.data(), w.data(), &origin,
                n, n - 1, 1, -1, 1, out.data(), &seconds[id]) == EG_GPU_SUCC);
        };
        query();  // Warm both workspaces before measuring concurrent calls.
        ++ready;
        while (ready < 2) std::this_thread::yield();
        start[id] = Clock::now();
        query();
        stop[id] = Clock::now();
        for (int v = 0; v < n; ++v) assert(out[v] == v * cost);
    };
    std::thread a(run, 0), b(run, 1);
    a.join();
    b.join();
    // Disjoint CUDA event intervals cannot exceed the enclosing wall time.
    std::chrono::duration<double> span = std::max(stop[0], stop[1]) - std::min(start[0], start[1]);
    assert(seconds[0] + seconds[1] > span.count());
}
""",
        encoding="utf8",
    )
    common = root / "common"
    subprocess.run(
        [
            nvcc,
            "--default-stream",
            "per-thread",
            "-Xcompiler=-pthread",
            "-I",
            common,
            "-I",
            root / "functions",
            source,
            common / "device_graph_cache.cu",
            common / "adaptive_transfer_policy.cpp",
            "-o",
            binary,
        ],
        check=True,
        cwd=tmp_path,
    )
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", "1")
    subprocess.run([binary], check=True, cwd=tmp_path, timeout=60)


def test_competing_frontier_improvements(cuda, monkeypatch):
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", "1")
    edges = [(0, 1, 1), (0, 2, 1), (1, 132, 9), (2, 131, 1), (2, 132, 6), (131, 132, 1)]
    edges.extend((1, i, 1) for i in range(3, 131))
    edges.extend((132, i, 1) for i in range(133, 389))
    graph = _csr(cuda, 389, edges)
    dense = cuda.cpp_gpu_dijkstra_multisource_dense
    row = [0, 1, 1] + [2] * 129 + [3] + [4] * 256
    other = [np.inf] * 131 + [0, 1] + [2] * 256
    np.testing.assert_array_equal(dense(graph, [0])["values_dense"], [row])
    np.testing.assert_array_equal(
        dense(graph, [0, 131, 0])["values_dense"], [row, other, row]
    )

    for w in (0.0, 2.0**900):
        diamond = _csr(cuda, 5, [(0, 1, w), (0, 2, w), (1, 3, w), (2, 3, w), (3, 0, w)])
        np.testing.assert_array_equal(
            dense(diamond, [0])["values_dense"], [[0, w, w, 2 * w, np.inf]]
        )


@pytest.mark.parametrize(
    "edges",
    [
        [(0, 1, -1e308), (1, 0, -1e308)],
        [(0, 1, 2**54), (1, 1, -1)],
        [(0, 1, 2**54), (1, 2, -1), (2, 1, 0.5)],
        [(0, 1, 1e308), (1, 2, 1e308), (2, 3, -1), (3, 2, 0)],
        [(0, 1, 0), (1, 2, -(2.0**900)), (2, 3, -_MIN_SUBNORMAL), (3, 1, 2.0**900)],
    ],
)
def test_only_reachable_negative_cycles_raise(cuda, edges):
    bellman = cuda.cpp_gpu_bellman_ford_multisource_dense
    graph = _csr(cuda, 5, edges)
    with pytest.raises(RuntimeError, match="negative weight cycle"):
        bellman(graph, [4, 0])
    cut = _csr(cuda, 5, edges[1:])
    np.testing.assert_array_equal(
        bellman(cut, [0])["values_dense"], [[0, np.inf, np.inf, np.inf, np.inf]]
    )


def test_bellman_zero_cycle_and_overflowing_chain(cuda):
    bellman = cuda.cpp_gpu_bellman_ford_multisource_dense
    graph = _csr(cuda, 3, [(0, 1, 2**54), (1, 2, -1), (2, 1, 1)])
    np.testing.assert_array_equal(
        bellman(graph, [0])["values_dense"], [[0, 2**54, 2**54]]
    )
    for cost in (1e308, -1e308):
        with pytest.raises(OverflowError, match="float64"):
            bellman(_csr(cuda, 4, [(0, 1, cost), (1, 2, cost)]), [0])


def test_bellman_cancellation_keeps_source_and_successors(cuda):
    big = 2.0**54
    graph = _csr(cuda, 6, [(0, 1, 1), (1, 2, big), (2, 3, -big), (3, 0, -1), (0, 4, 0)])
    bellman = cuda.cpp_gpu_bellman_ford_multisource_dense
    row = [0, 1, big, 1, 0, np.inf]
    np.testing.assert_array_equal(bellman(graph, [0])["values_dense"], [row])
    np.testing.assert_array_equal(
        bellman(graph, [5, 0])["values_dense"], [[np.inf] * 5 + [0], row]
    )


def test_bellman_subnormal_cycles_with_flush_denormal(cuda):
    torch = pytest.importorskip("torch")
    bellman = cuda.cpp_gpu_bellman_ford_multisource_dense

    def query():
        if not torch.set_flush_denormal(False):
            pytest.skip("denormal flushing is unavailable")
        big, tiny = 2.0**54, _MIN_SUBNORMAL
        path = [(0, 1, tiny), (1, 2, big), (2, 3, -big)]
        zero = _csr(cuda, 4, path + [(3, 0, -tiny)])
        negative = _csr(cuda, 4, path + [(3, 0, -2 * tiny)])
        torch.set_flush_denormal(True)
        row = bellman(zero, [0])["values_dense"][0]
        # Floating-point comparisons can treat both distances as zero.
        assert row.view(np.uint64)[[1, 3]].tolist() == [1, 1]
        assert tiny + tiny == 0
        with pytest.raises(RuntimeError, match="negative weight cycle"):
            bellman(negative, [0])
        assert tiny + tiny == 0

    # Keep the thread-local flush setting out of the pytest thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(query).result()


def test_bellman_rounds_once_after_cancellation(cuda):
    big, tiny = 2.0**54, _MIN_SUBNORMAL
    edges = [(0, 1, big), (1, 2, 2), (2, 3, tiny), (3, 4, -big), (4, 5, -2)]
    row = cuda.cpp_gpu_bellman_ford_multisource_dense(_csr(cuda, 6, edges), [0])
    np.testing.assert_array_equal(
        row["values_dense"], [[0, big, big, big + 4, 2, tiny]]
    )


def test_bellman_negative_cycle_precedes_overflow_in_another_row(cuda):
    edges = [(0, 1, 1e308), (1, 2, 1e308), (3, 4, 2**54), (4, 5, -1), (5, 4, 0)]
    graph = _csr(cuda, 6, edges)
    bellman = cuda.cpp_gpu_bellman_ford_multisource_dense
    with pytest.raises(OverflowError, match="float64"):
        bellman(graph, [0])
    with pytest.raises(RuntimeError, match="negative weight cycle"):
        bellman(graph, [0, 3])


def test_bellman_tight_reverse_chain_with_inexact_branch(cuda):
    n, big = 100_000, 2.0**54
    edges = [(0, i, i) for i in range(1, n + 1)]
    edges.extend((i, i - 1, -1) for i in range(2, n + 1))
    edges.extend([(0, n + 1, big), (n + 1, n + 2, -1), (n + 2, n + 3, -big)])
    graph = _csr(cuda, n + 4, edges)
    row = cuda.cpp_gpu_bellman_ford_multisource_dense(graph, [0])["values_dense"][0]
    np.testing.assert_array_equal(row, np.r_[np.arange(n + 1), big, big, -1])


@pytest.mark.parametrize("frontier,legacy", [("1", "0"), ("0", "1"), ("0", "0")])
def test_large_finite_distances_and_overflow(cuda, monkeypatch, frontier, legacy):
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", frontier)
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_LEGACY_DENSE", legacy)
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_PARALLEL_DELTA_MIN_VERTICES", "1")
    dense = cuda.cpp_gpu_dijkstra_multisource_dense
    chain = [(0, 1, 1e308), (1, 2, 1e308)]
    with pytest.raises(OverflowError, match="float64"):
        dense(_csr(cuda, 4, chain), [3, 0])
    late = _csr(cuda, 4, [(0, 1, 1), (1, 2, 1e308), (2, 3, 1e308)])
    np.testing.assert_array_equal(
        dense(late, [0], target=1)["values_dense"], [[0, 1, np.inf, np.inf]]
    )
    with pytest.raises(OverflowError, match="float64"):
        dense(late, [0])
    graph = _csr(cuda, 4, chain + [(0, 2, 1e200)])
    np.testing.assert_array_equal(
        dense(graph, [0, 1])["values_dense"],
        [[0, 1e308, 1e200, np.inf], [np.inf, 0, 1e308, np.inf]],
    )


def test_unweighted_rows_across_conversion_batches(cuda):
    n = 65536
    graph = _csr(cuda, n, [(0, 1, 7), (1, n - 1, 8)])
    sources = [n - 1] + list(range(2, 256)) + [1, 0, 1]
    dense = cuda.cpp_gpu_dijkstra_multisource_dense
    # Grow the same worker's conversion workspace from 255 to 256 rows.
    warm = dense(graph, sources[:255], weight=None)["values_dense"]
    np.testing.assert_array_equal(warm[np.arange(255), sources[:255]], 0)
    del warm
    rows = dense(graph, sources, weight=None)["values_dense"]
    assert rows.shape == (len(sources), n)
    for source, row in zip(sources, rows):
        expected = np.full(n, np.inf)
        expected[source] = 0
        if source < 2:
            expected[1] = 1 - source
            expected[-1] = 2 - source
        np.testing.assert_array_equal(row, expected)
