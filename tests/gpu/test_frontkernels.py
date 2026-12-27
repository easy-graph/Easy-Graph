"""Regression cases for clustering, shortest paths and centrality."""

import numpy as np
import pytest

import easygraph as eg

from easygraph._gpu_context import call_without_gpu
from easygraph._gpu_context import cuda_devices_hidden
from easygraph._gpu_context import gpu_runtime_enabled


@pytest.fixture
def native_cuda(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    # CPU builds also export the clustering and dense Dijkstra entry points.
    probe = getattr(cpp, "cpp_egmgpu_probe_topology", None)
    if probe is None:
        pytest.skip("requires the CUDA extension")
    if cuda_devices_hidden() or not gpu_runtime_enabled():
        pytest.skip("CUDA execution disabled")
    topology = probe()
    if not topology["runtime_available"] or not topology["device_count"]:
        pytest.skip("no visible CUDA device")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    return cpp, topology["device_count"]


def _check_clustering_edits(cpp=None):
    graph = eg.Graph()
    graph.add_nodes_from(["alone", 0, 1, 2, "loop"])
    graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    expected = {"alone": 0, 0: 1, 1: 1, 2: 1, "loop": 0}

    assert dict(eg.clustering(graph)) == expected
    graph.add_edges_from([(0, 0), ("loop", "loop")])
    assert dict(eg.clustering(graph)) == expected
    assert eg.clustering(graph, [2, "loop", 0]) == {2: 1, "loop": 0, 0: 1}
    if cpp is not None:
        assert cpp.cpp_gpu_clustering(graph.cpp())["values"] == expected
    graph.remove_edge(1, 2)
    assert dict(eg.clustering(graph)) == dict.fromkeys(expected, 0)


def test_clustering_ignores_loops_after_edits():
    call_without_gpu(_check_clustering_edits)


@pytest.mark.gpu
def test_native_clustering_ignores_loops_after_edits(native_cuda):
    cpp, _ = native_cuda
    _check_clustering_edits(cpp)


@pytest.mark.gpu
@pytest.mark.parametrize("directed", [False, True])
def test_clustering_switches_devices_on_one_thread(native_cuda, directed):
    cpp, count = native_cuda
    if count < 2:
        pytest.skip("requires two CUDA devices")
    cp = pytest.importorskip("cupy")
    graph = eg.DiGraph() if directed else eg.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    # The directed snapshot uses the validated undirected projection.
    snapshot = cpp.cpp_egmgpu_freeze_graph_snapshot(graph)
    for device in (0, 1, 0):
        with cp.cuda.Device(device):
            assert cpp.cpp_gpu_clustering(snapshot)["values"] == {0: 1, 1: 1, 2: 1}


@pytest.mark.gpu
def test_dijkstra_revisits_chain_after_sinks(native_cuda, monkeypatch):
    cpp, _ = native_cuda
    monkeypatch.setenv("EASYGRAPH_GPU_SSSP_FRONTIER", "0")
    inf = np.inf
    chain = cpp.DiGraph()
    chain.add_weighted_edges_from([(0, 1, 1), (1, 2, 1)])

    def rows(graph, target=None):
        return cpp.cpp_gpu_dijkstra_multisource_dense(
            graph, [0, 1], weight="weight", target=target
        )["values_dense"]

    for _ in range(2):
        # Python always binds a CSR generation. A fresh graph forces the
        # same upload as an unversioned caller while the chain stays cached.
        sinks = cpp.DiGraph()
        sinks.add_nodes_from([0, 1, 2])
        sinks.add_weighted_edges_from([(2, 0, 1)])
        np.testing.assert_array_equal(rows(sinks), [[0, inf, inf], [inf, 0, inf]])
        np.testing.assert_array_equal(rows(chain), [[0, 1, 2], [inf, 0, 1]])
    np.testing.assert_array_equal(rows(chain, 1), [[0, 1, inf], [inf, 0, inf]])


@pytest.mark.parametrize(
    "edges, cost, scaled, bc",
    [
        ([(0, 1), (0, 2), (0, 3)], 2.5e307, [0, 1, 0, 1], [0, 0, 0, 0]),
        ([(0, 1), (0, 2), (0, 3)], 1e308, [0, 1, 0, 1], [0, 0, 0, 0]),
        ([(0, 1), (1, 2), (2, 3)], 4e307, [0, 1 / 2, 4 / 9, 1 / 2], [0, 4, 3, 0]),
    ],
)
def test_closeness_large_finite_distances(monkeypatch, edges, cost, scaled, bc):
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "1")
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(u, v, cost) for u, v in edges])
    params = dict(weight="weight", sources=[3, 0, 1, 0])
    scores = eg.closeness_centrality(graph, **params)
    pair = call_without_gpu(
        lambda: eg.gpu.centralities(graph, normalized=False, **params)
    )
    # Uniform costs scale closeness inversely. Compare in unit-edge lengths
    # so even a subnormal expected score cannot pass as zero.
    for result in (scores, pair.last("closeness")):
        np.testing.assert_allclose(
            np.asarray(result) * cost, scaled, rtol=5e-15, atol=0
        )
    np.testing.assert_array_equal(pair.last("bc"), bc)
