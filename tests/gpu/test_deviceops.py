"""Small regression graphs for the native single-device kernels."""

import math
import shutil
import subprocess

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def native(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    probe = getattr(cpp, "cpp_egmgpu_probe_topology", None)
    if probe is None or not hasattr(cpp, "cpp_gpu_device_csr_cache_stats"):
        pytest.skip("requires the CUDA extension with a topology probe")
    topology = probe()
    if not topology["runtime_available"] or topology["device_count"] < 1:
        pytest.skip("requires a visible CUDA device")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    return cpp


@pytest.mark.gpu
def test_core_cascades(native, monkeypatch):
    monkeypatch.setenv("EASYGRAPH_GPU_KCORE_SINGLE_BLOCK", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_KCORE_SINGLE_BLOCK_THREADS", "1024")
    g = native.Graph()
    g.add_nodes_from(range(5))
    g.add_edges_from([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4)])
    for n in (5, 7):
        if n == 7:
            g.add_edges_from([(1, 5), (5, 6)])
        for _ in range(32):
            core = native.cpp_gpu_k_core(g)["values_dense"]
            np.testing.assert_array_equal(core, [2, 2, 2] + [1] * (n - 3))

    monkeypatch.setenv("EASYGRAPH_GPU_KCORE_RESIDENT", "0")
    directed = native.DiGraph()
    directed.add_nodes_from(range(6))
    directed.add_edges_from([(0, 1), (1, 0), (1, 2), (2, 3), (4, 4)])
    np.testing.assert_array_equal(
        native.cpp_gpu_k_core(directed)["values_dense"], [2, 2, 1, 1, 2, 0]
    )


@pytest.mark.gpu
def test_phased_core_with_isolates(native, monkeypatch):
    monkeypatch.setenv("EASYGRAPH_GPU_KCORE_SINGLE_BLOCK", "0")
    g = native.Graph()
    g.add_nodes_from(range(513))
    g.add_edge(0, 512)
    np.testing.assert_array_equal(
        native.cpp_gpu_k_core(g)["values_dense"], [1] + [0] * 511 + [1]
    )


@pytest.mark.gpu
def test_wcc_one_way_bridge(native):
    # The third edge of row zero links to the far end of a chain.
    edges = [(0, 1), (0, 2), (0, 8)] + [(v, v - 1) for v in range(4, 9)]
    expected = dict.fromkeys(range(9), 0)
    expected["isolated"] = 9
    for order in (range(9), [5, 6, 2, 3, 1, 0, 4, 7, 8]):
        g = native.DiGraph()
        g.add_nodes_from(order)
        g.add_node("isolated")
        g.add_edges_from(edges)
        for _ in range(32):
            result = native.cpp_gpu_connected_component_labels(g, directed=False)
            assert result["labels"] == expected


@pytest.mark.gpu
def test_scc_rewired_middle_edge(native):
    graph = native.DiGraph()
    graph.add_nodes_from(range(3))
    graph.add_edges_from([(0, 1), (1, 0), (2, 0)])
    for _ in range(8):
        for old, new, groups in [(0, 2, [[0, 1], [2]]), (2, 0, [[0, 1, 2]])]:
            result = native.cpp_gpu_connected_components_sets(graph, directed=True)
            assert sorted(map(sorted, result["components"])) == groups
            graph.remove_edge(1, old)
            graph.add_edge(1, new)


@pytest.mark.gpu
def test_raw_csr_uploads_and_scc_rewire(native, tmp_path):
    # Python graph construction copies the CSR. Use the native API to keep
    # both addresses fixed and to exercise callers without a graph ID.
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("raw C++ CSR regression requires the CUDA build toolkit")
    source = tmp_path / "raw_csr.cpp"
    program = tmp_path / "raw_csr"
    source.write_text(
        r"""
#undef NDEBUG
#include <cassert>
#include <utility>
#include "gpu_easygraph.h"

using namespace gpu_easygraph;

int main() {
    std::vector<int> labels;
    const std::vector<int> rows{0, 1, 2}, cols{1, 0};
    reset_device_csr_cache();
    for (int i = 0; i < 2; ++i) {
        const int status = connected_components(rows, cols, false, labels);
        assert(status == EG_GPU_SUCC && labels.size() == 2);
        assert(labels[0] == 0 && labels[1] == 0);
    }
    const auto stats = get_device_csr_cache_stats();
    assert(stats.structure_misses == 2 && stats.structure_hits == 0);
    assert(stats.structure_bytes_copied == 40);

    const std::vector<int> V{0, 1, 2, 3, 4};
    std::vector<int> E{1, 0, 3, 2};
    auto check = [&](bool cycle) {
        const int status = connected_components(V, E, true, labels);
        assert(status == EG_GPU_SUCC && labels.size() == 4);
        assert(labels[0] >= 0 && labels[2] >= 0);
        assert(labels[0] == labels[1] && labels[2] == labels[3]);
        assert((labels[1] == labels[2]) == cycle);
    };
    check(false);
    std::swap(E[1], E[2]);
    check(true);
    std::swap(E[1], E[2]);
    { DeviceCsrCacheScope graph(1); check(false); }
    std::swap(E[1], E[2]);
    { DeviceCsrCacheScope graph(2); check(true); }
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            nvcc,
            "-I.",
            "-Icommon",
            "-Ifunctions",
            source,
            "functions/components/components.cpp",
            "functions/components/connected.cu",
            "common/device_graph_cache.cu",
            "common/adaptive_transfer_policy.cpp",
            "-o",
            program,
        ],
        cwd=Path(__file__).resolve().parents[2] / "gpu_easygraph",
        check=True,
    )
    subprocess.run([program], cwd=tmp_path, check=True)


def _weighted_graph():
    import easygraph as eg

    g = eg.Graph()
    g.add_nodes_from(["a", "b", "c", "d", "e", "alone"])
    g.add_weighted_edges_from(
        [
            ("a", "b", 2),
            ("b", "c", 3),
            ("a", "c", math.inf),
            ("c", "d", -math.inf),
            ("d", "e", math.inf),
        ]
    )
    return g


def test_mst_special_weights():
    import easygraph as eg

    g = _weighted_graph()
    tree = eg.minimum_spanning_tree(g)
    assert list(tree) == list(g)
    assert sorted(d["weight"] for _, _, d in tree.edges) == [-math.inf, 2, 3, math.inf]
    g.add_edge("alone", "alone", weight=math.nan)
    with pytest.raises(ValueError, match="NaN"):
        eg.minimum_spanning_tree(g)
    assert len(eg.minimum_spanning_tree(g, ignore_nan=True).edges) == 4


@pytest.mark.gpu
def test_native_mst_weights_and_replacement(native):
    g = native.cpp_graph_from_easygraph(_weighted_graph())
    expected = [
        ("a", "b", 2),
        ("b", "c", 3),
        ("c", "d", -math.inf),
        ("d", "e", math.inf),
    ]
    assert sorted(native.cpp_gpu_mst_edges(g)["edges"]) == expected
    for u, v in [("alone", "alone"), ("a", "c")]:
        g.add_edge(u, v, weight=math.nan)
        for call in (native.cpp_gpu_mst_tree, native.cpp_gpu_mst_edges):
            with pytest.raises(ValueError, match="NaN"):
                call(g)
        assert len(native.cpp_gpu_mst_edges(g, weight=None)["edges"]) == 4
        g.remove_edge(u, v)
        assert sorted(native.cpp_gpu_mst_edges(g)["edges"]) == expected

    # Two dense cliques with only one bridge, heavier than all clique edges.
    dense = native.Graph()
    dense.add_nodes_from(range(17))
    for start in (0, 8):
        for u in range(start, start + 8):
            for v in range(u + 1, start + 8):
                dense.add_edge(u, v, weight=v - u)
    dense.add_edge(7, 8, weight=math.inf)
    assert sorted(native.cpp_gpu_mst_edges(dense)["edges"]) == [
        (u, u + 1, math.inf if u == 7 else 1) for u in range(15)
    ]


@pytest.mark.gpu
@pytest.mark.parametrize("switch", [False, True], ids=["single", "switch"])
def test_components_and_mst_reuse(native, switch):
    if switch:
        cp = pytest.importorskip("cupy")
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip("requires two visible CUDA devices")

    def ints(values):
        return np.array(values, dtype=np.int32)

    pairs, cycle = [
        native.cpp_graph_from_csr_arrays(ints(range(5)), ints(col), directed=True)
        for col in ([1, 0, 3, 2], [1, 3, 0, 2])
    ]
    high, low = np.nextafter(1.0, 2.0), 5e-324
    lower = ints([0, 2, 3, 3, 3])
    targets = ints([1, 2, 2])
    projection = dict(
        unique_edge_count=3,
        lower_V=lower,
        lower_E=targets,
        upper_V=ints([0, 0, 1, 3, 3]),
        upper_E=ints([0, 0, 1]),
        degree=ints([2, 2, 2, 0]),
        forward_V=lower,
        forward_E=targets,
        weights=np.array([high, 1.0, low]),
    )
    graphs = [
        native.cpp_graph_from_csr_arrays(
            ints([0, 2, 4, 6, 6]),
            ints([1, 2, 0, 2, 0, 1]),
            weights=np.array([high, 1.0, high, low, 1.0, low]),
            undirected_projection=view,
        )
        for view in (None, projection)
    ]
    components = native.cpp_gpu_connected_components_sets
    assert sorted(map(sorted, components(pairs, True)["components"])) == [
        [0, 1],
        [2, 3],
    ]

    def check():
        for strong in (False, True):
            assert components(cycle, strong)["components"] == [set(range(4))]
        for g in graphs:
            edges = native.cpp_gpu_mst_edges(g)["edges"]
            assert sorted(edges) == [(0, 2, 1.0), (1, 2, low)]

    if not switch:
        check()
        check()
        return
    for device in (0, 1, 1, 0):
        with cp.cuda.Device(device):
            check()
            assert cp.cuda.runtime.getDevice() == device
