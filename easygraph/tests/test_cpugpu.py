"""CPU checks of the legacy CUDA adapter and its native result contracts."""

import sys

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.classes._csr_view import ReadOnlyCSR
from easygraph.classes._native_graphs import _cpp
from easygraph.utils import gpu_eggpu_backend as backend


@pytest.fixture
def native(monkeypatch):
    # Simulate the bindings only. Keep the process's CUDA visibility unchanged.
    module = SimpleNamespace(
        cpp_gpu_device_csr_cache_stats=lambda: pytest.fail("unexpected probe"),
        cpp_graph_from_easygraph=lambda graph, directed: graph,
    )
    monkeypatch.setitem(sys.modules, "cpp_easygraph", module)
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "ON")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "TRUE")
    monkeypatch.setattr(backend, "cuda_devices_hidden", lambda: False)
    return module


def test_cpu_stubs_do_not_claim_components(native, monkeypatch):
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "FALSE")
    assert backend.eggpu_backend_enabled()
    del native.cpp_gpu_device_csr_cache_stats
    native.cpp_gpu_connected_components_sets = lambda *a, **kw: {"components": []}
    native.cpp_gpu_dijkstra_multisource_dense = lambda *a, **kw: pytest.fail(
        "CPU stub called as CUDA"
    )
    graph = eg.Graph()
    graph.add_edge(0, 1)
    graph.add_node(2)
    assert not backend.eggpu_backend_enabled()
    assert list(eg.connected_components(graph)) == [{0, 1}, {2}]
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "TRUE")
    with pytest.raises(RuntimeError, match="CUDA"):
        eg.bfs(graph, 0)
    for cost in (1, 2**53 + 1):
        graph[0][1]["weight"] = cost
        with pytest.raises(RuntimeError, match="CUDA"):
            eg.single_source_dijkstra(graph, 0)


def test_masked_native_adapter_uses_host_distances(monkeypatch):
    if not hasattr(_cpp, "cpp_dijkstra_multisource"):
        pytest.skip("requires native path bindings")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "ON")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "FALSE")
    monkeypatch.setattr(
        _cpp,
        "cpp_gpu_dijkstra_multisource_dense",
        lambda *a, **kw: pytest.fail("masked CUDA call"),
        raising=False,
    )
    graph = eg.DiGraphC()
    graph.add_edge("s", 1, weight=2)
    assert not backend.eggpu_backend_enabled()
    assert backend.single_source_bfs(graph, "s") == {"s": 0, 1: 1}
    assert backend.single_source_dijkstra(graph, "s") == {"s": 0, 1: 2}
    assert backend.get_last_kernel_time("dijkstra") == 0
    exact = eg.Graph()
    exact.add_edge(0, 1, weight=2**53 + 1)
    assert backend.single_source_dijkstra(exact, 0)[1] == 2**53 + 1


@pytest.mark.parametrize("order", [(2, 1), (1, 2)])
@pytest.mark.parametrize("target", [1, None])
def test_native_bfs_keeps_public_order_across_adjacency_reads(native, order, target):
    if not hasattr(_cpp, "cpp_bfs_distances"):
        pytest.skip("requires native BFS")
    graph = eg.GraphC()
    graph.add_nodes_from(range(3))
    graph.add_edges_from([(0, v) for v in order])
    native.cpp_gpu_dijkstra_multisource_dense = lambda *a, **kw: {
        "values_dense": [[0, 1, 1]],
        "kernel_seconds": 0.125,
    }
    expected = list(_cpp.cpp_bfs_distances(graph, 0, target).items())
    assert list(eg.bfs(graph, 0, target=target).items()) == expected
    assert backend.get_last_kernel_time("bfs") == 0.125
    assert set(graph.adj[0]) == {1, 2}
    assert list(eg.bfs(graph, 0, target=target).items()) == expected


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_lazy_mst_paths_keep_isolate_in_place(native, monkeypatch, implicit, weighted):
    graph = eg.Graph()
    graph.add_nodes_from(range(3))
    graph.add_edge(0, 2, cost=3)
    if implicit:
        graph._eggpu_bulk_csr = True
        graph.num_entries = 2

    def tree_result(_, weight):
        tree = eg.Graph()
        if not implicit:
            tree.add_nodes_from(range(3))
            tree._adj = {}
        tree.cache["_lazy_edge_arrays"] = ([0], [2], [3.0], weight)
        return {"tree": tree}

    calls = []

    def distances(tree, sources, weight, target):
        calls.append(weight)
        values = np.full((len(sources), 3), np.inf)
        index = tree.node_index
        for i, source in enumerate(sources):
            values[i, index[source]] = 0
            for v, attrs in tree[source].items():
                values[i, index[v]] = attrs.get(weight, 1)
        return {"values_dense": values}

    if not hasattr(_cpp, "cpp_graph_from_easygraph"):
        monkeypatch.setattr(eg.Graph, "cpp", lambda self: self)
    else:
        native.cpp_graph_from_easygraph = _cpp.cpp_graph_from_easygraph
    native.cpp_gpu_mst_tree = tree_result
    native.cpp_gpu_dijkstra_multisource_dense = distances
    for read_first in (False, True):
        tree = eg.minimum_spanning_tree(graph, weight="cost")
        if read_first:
            assert tree.adj[0][2]["cost"] == 3
        for _ in range(2):
            if weighted:
                assert eg.single_source_dijkstra(tree, 0, "cost") == {0: 0, 2: 3}
            else:
                assert eg.bfs(tree, 0) == {0: 0, 2: 1}
        assert eg.bfs(tree, np.int64(1)) == {1: 0}
        tree[0][2]["cost"] = 7
        if implicit:
            attrs = tree.nodes[1] if read_first else tree[0][2]
            attrs["color"] = "red"
        calls.clear()
        assert eg.bfs(tree, 0) == {0: 0, 2: 1}
        assert eg.single_source_dijkstra(tree, 0) == {0: 0, 2: 1}
        assert eg.single_source_dijkstra(tree, 0, "cost")[np.int32(2)] == 7
        assert calls == [None, "weight", "cost"]


@pytest.mark.parametrize("cost", [1e30, 1e31, -1e30, -1e31])
def test_finite_distances_and_unreachable_nodes(native, cost):
    graph = eg.DiGraph()
    graph.add_edge("s", 2, cost=cost)
    graph.add_node("alone")
    rows = {"s": [0, cost, np.inf], 2: [np.inf, 0, np.inf]}

    def distances(_, sources, weight, target):
        return {"values_dense": [rows[node] for node in sources]}

    if cost < 0:
        native.cpp_gpu_bellman_ford_multisource_dense = distances
        single, multi = eg.single_source_bellman_ford, eg.multi_source_bellman_ford
    else:
        native.cpp_gpu_dijkstra_multisource_dense = distances
        single, multi = eg.single_source_dijkstra, eg.multi_source_dijkstra
    batch = multi(graph, [2, "s"], weight="cost")
    assert list(batch) == [2, "s"]
    np.testing.assert_array_equal(batch.to_numpy(), [rows[2], rows["s"]])
    for row in (batch["s"], single(graph, "s", weight="cost")):
        assert len(row) == 2 and list(row) == ["s", 2]
        assert 2 in row and row[2] == row.get(2) == cost
        assert "alone" not in row and row.get("alone") is None
        with pytest.raises(KeyError):
            row["alone"]
    expected = {2: cost} if cost < 0 else {"s": 0, 2: cost}
    assert single(graph, "s", weight="cost", target=2) == expected


@pytest.mark.parametrize("cost", [2**53 + 1, 2**1024])
def test_integer_paths_preserve_exact_cost_and_target_after_edits(native, cost):
    graph = eg.DiGraph()
    graph.add_edge(0, 1, weight=cost)
    with pytest.warns(RuntimeWarning, match="FP64"):
        assert eg.single_source_dijkstra(graph, 0)[1] == cost
        assert eg.single_source_dijkstra(graph, 0, target=1)[1] == cost
    graph[0][1]["weight"] = np.int64(2**53)
    graph.add_edge(1, 2, weight=1)
    with pytest.warns(RuntimeWarning, match="FP64"):
        rows = eg.multi_source_dijkstra(graph, [1, 0], target=2)
        assert rows[0][2] == 2**53 + 1 and rows[1][2] == 1
    graph[0][1]["weight"] = -(2**53 + 1)
    with pytest.warns(RuntimeWarning, match="FP64"):
        assert eg.single_source_bellman_ford(graph, 0, target=1) == {1: -(2**53 + 1)}
    graph[0][1]["weight"] = 2**53 - 1
    native.cpp_gpu_dijkstra_multisource_dense = lambda *a, **kw: {
        "values_dense": [[0, 2**53 - 1, 2**53]],
        "kernel_seconds": 0.125,
    }
    assert eg.single_source_dijkstra(graph, 0, target=2)[2] == 2**53
    assert backend.get_last_kernel_time("dijkstra") == 0.125


def test_dense_graph_with_exact_integer_paths_keeps_native_batch(native):
    graph = eg.DiGraph()
    cost = 10**12 + 1
    graph.add_nodes_from(range(100))
    graph.add_weighted_edges_from(
        (u, v, cost) for u in range(100) for v in range(100) if u != v
    )
    calls = []

    def distances(_, sources, weight, target):
        calls.append(sources)
        matrix = np.full((len(sources), 100), float(cost))
        matrix[np.arange(len(sources)), sources] = 0
        return {"values_dense": matrix}

    native.cpp_gpu_dijkstra_multisource_dense = distances
    rows = eg.multi_source_dijkstra(graph, [17, 0])
    assert calls == [[17, 0]]
    assert rows[0][17] == rows[17][0] == cost


@pytest.mark.parametrize("algorithm", ["dijkstra", "bellman_ford"])
def test_bulk_implicit_unit_paths(native, monkeypatch, algorithm):
    offsets, indices = np.array([0, 1, 1], "i4"), np.array([1], "i4")
    if hasattr(_cpp, "cpp_graph_from_csr_arrays"):
        graph = _cpp.cpp_graph_from_csr_arrays(offsets, indices, directed=True)
    else:
        graph = ReadOnlyCSR()
        graph._bind(offsets, indices, None, None, True, True, 0)
    monkeypatch.setattr(backend, "_BFS_MAX_CELLS", 2)
    calls = []

    def distances(snapshot, sources, weight, target):
        assert snapshot is graph and weight is None
        calls.append(sources)
        matrix = [[0, 1], [np.inf, 0]]
        return {"values_dense": [matrix[s] for s in sources], "kernel_seconds": 0.25}

    setattr(native, f"cpp_gpu_{algorithm}_multisource_dense", distances)
    single = getattr(eg, "single_source_" + algorithm)
    multi = getattr(eg, "multi_source_" + algorithm)
    for options in ({}, {"weight": "cost"}, {"weight": None}):
        assert single(graph, 0, **options) == {0: 0, 1: 1}
        assert multi(graph, [1, 0], **options) == {1: {1: 0}, 0: {0: 0, 1: 1}}
        if algorithm == "dijkstra":
            assert backend.get_last_kernel_time("sssp") == 0.5
        assert single(graph, 0, target=0, **options) == {0: 0}
        assert backend.get_last_kernel_time(algorithm) == 0.25
    batch = [[1], [0]] if algorithm == "dijkstra" else [[1, 0]]
    assert calls == [[0], *batch, [0]] * 3


def test_target_uses_loaded_csr_order_even_when_files_change(native, tmp_path):
    graph = ReadOnlyCSR()
    graph.offsets_path = tmp_path / "offsets"
    graph.indices_path = tmp_path / "indices"
    graph.weights_path = tmp_path / "weights"
    offsets = np.array([0, 2, 2, 2, 2], dtype=np.int32)
    columns = np.array([2, 1], dtype=np.int32)
    costs = np.array([3.0, 3.0])
    offsets.tofile(graph.offsets_path)
    columns.tofile(graph.indices_path)
    costs.tofile(graph.weights_path)
    graph._bind(offsets, columns, costs, "cost", True, False, 0)

    def distances(_, sources, weight, target):
        d = 1 if weight is None else 3
        return {"values_dense": [[0, d, d, np.inf]]}

    native.cpp_gpu_dijkstra_multisource_dense = distances
    row = eg.single_source_dijkstra(graph, np.int32(0), "cost")
    assert row[np.int64(2)] == 3 and np.uint32(3) not in row
    assert row.get(1.5) is None and np.array(1) not in row
    graph.indices_path.rename(tmp_path / "original")
    for replaced in (False, True):
        if replaced:
            columns[::-1].tofile(graph.indices_path)
        assert list(eg.bfs(graph, 0, target=1).items()) == [(0, 0), (2, 1), (1, 1)]
        assert eg.single_source_dijkstra(graph, 0, "cost", target=2) == {0: 0, 2: 3}


@pytest.mark.parametrize("legacy", [False, True])
def test_bfs_batch_boundary_keeps_source_order_and_time(native, monkeypatch, legacy):
    graph = eg.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
    monkeypatch.setattr(backend, "_BFS_MAX_CELLS", 8)
    calls = []

    def distances(_, sources, weight, target):
        calls.append(sources)
        matrix = np.abs(np.subtract.outer(sources, np.arange(4)))
        if legacy:
            data = {s: dict(enumerate(row)) for s, row in zip(sources, matrix)}
            return {"values": data, "kernel_seconds": 0.125}
        return {
            "values_dense": np.c_[-np.ones(len(sources)), matrix],
            "kernel_seconds": 0.125,
        }

    if legacy:
        native.cpp_dijkstra_multisource = distances
    else:
        native.cpp_gpu_dijkstra_multisource_dense = distances
    assert eg.multi_source_bfs(graph, [3, 0])[3][0] == 3
    rows = eg.multi_source_bfs(graph, [3, 0, 2])
    assert calls == [[3, 0], [3, 0], [2]]
    assert list(rows) == [3, 0, 2]
    assert list(rows[3]) == [3, 2, 1, 0]
    assert list(rows[3].values()) == [0, 1, 2, 3]
    assert backend.get_last_kernel_time("bfs") == 0.25
    if not legacy:
        assert not rows.to_numpy().flags.writeable
        np.testing.assert_array_equal(
            rows.to_numpy(), [[3, 2, 1, 0], [0, 1, 2, 3], [2, 1, 0, 1]]
        )
    for source in rows:
        assert rows[source] == eg.bfs(graph, source)


@pytest.mark.parametrize("query, last", [(eg.bfs, 2), (eg.single_source_dijkstra, 1)])
@pytest.mark.parametrize("bulk", [False, True])
def test_dense_path_order_keeps_zero_cost_ties_and_source_alias(
    native, query, last, bulk
):
    if bulk:
        graph = ReadOnlyCSR()
        graph._bind(
            np.array([0, 2, 3, 4, 4, 4, 4], "i4"),
            np.array([2, 1, 3, 4], "i4"),
            np.array([1, 1, 0, 0], "f8"),
            "weight",
            True,
            False,
            0,
        )
    else:
        graph = eg.DiGraph()
        graph.add_nodes_from(range(6))
        graph.add_weighted_edges_from([(0, 2, 1), (0, 1, 1), (2, 4, 0), (1, 3, 0)])
    matrix = [[0, 1, 1, last, last, np.inf]]
    native.cpp_gpu_dijkstra_multisource_dense = lambda *a, **kw: {
        "values_dense": matrix
    }
    source = np.int64(0)
    row = query(graph, source)
    expected = [(0, 0), (2, 1), (1, 1), (4, last), (3, last)]
    assert list(query(graph, source, target=5).items()) == expected
    if not bulk:
        graph.remove_edge(0, 2)
    assert next(iter(row)) is source
    assert list(row.items()) == expected and list(row.keys()) == list(dict(expected))
    assert list(row.values()) == [0, 1, 1, last, last]
    np.testing.assert_array_equal(row.to_numpy(), matrix[0])


@pytest.mark.parametrize(
    "metric", ["effective_size", "efficiency", "constraint", "hierarchy"]
)
def test_structural_batch_with_tuple_vertex_and_one_binding(
    native, monkeypatch, metric
):
    graph = eg.Graph()
    graph.add_edge(0, 1, cost=2)
    graph.add_node((0, 1))
    graph.add_edge(0, 2, cost=1)
    query = getattr(eg, metric)
    binding = "effective_size" if metric == "efficiency" else metric
    with monkeypatch.context() as cpu:
        cpu.setenv("EASYGRAPH_ENABLE_GPU", "OFF")
        expected = query(graph, weight="cost")
        scores = getattr(eg, binding)(graph, weight="cost")
    calls = []

    def compute(_, nodes, weight):
        calls.append(nodes)
        return {"values_dense": [scores[v] for v in graph], "kernel_seconds": 0.125}

    del native.cpp_gpu_device_csr_cache_stats
    setattr(native, f"cpp_gpu_{binding}_dense", compute)
    for strict, request, keys in (
        ("TRUE", iter([0, 1]), [0, 1]),
        ("FALSE", [1, 0, 1], [1, 0]),
    ):
        monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", strict)
        result = query(graph, nodes=request, weight="cost")
        assert list(result) == keys and len(result) == 2
        assert list(result.values()) == pytest.approx([expected[v] for v in keys])
        assert backend.get_last_kernel_time(metric) == 0.125
    assert calls == [[0, 1], [1, 0]]


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_efficiency_counts_both_loop_incidences(native, kind):
    graph = kind()
    graph.add_edge(0, 0, cost=2)
    graph.add_edge(0, 1, cost=2)
    graph.add_node(2)
    native.cpp_gpu_effective_size_dense = lambda *a, **kw: {
        "values_dense": [0.5, 0, np.nan]
    }
    for weight, expected in ((None, 1 / 6), ("cost", 1 / 12)):
        scores = eg.efficiency(graph, nodes=iter([2, 0, 1]), weight=weight)
        assert list(scores) == [2, 0, 1] and np.isnan(scores[2])
        assert scores[0] == expected and scores[1] == 0


def test_undirected_edge_multiplicities_and_keys():
    a = ("a", 1, "x", {"cost": [2]})
    b = (1, "a", "y", {"cost": [2]})
    loop = (1, 1)
    for left, right in (([], [a]), ([a, b, loop], [a, loop, loop])):
        for data in (False, True):
            assert not eg.edges_equal(iter(left), iter(right), need_data=data)
            assert not eg.edges_equal(iter(right), iter(left), need_data=data)
    assert eg.edges_equal([a, b, loop], [loop, b, a])
    assert not eg.edges_equal([a, b], [a, a])
    assert eg.edges_equal([a, b], [a, a], need_data=False)
