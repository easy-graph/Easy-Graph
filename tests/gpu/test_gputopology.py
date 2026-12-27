"""Topology result contracts and CUDA paths that depend on the graph layout."""

import os

from collections import OrderedDict
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_topology as topology
from easygraph.gpu._cooperative_cuda import UnsupportedInput
from easygraph.gpu._cooperative_cuda import cooperative_blocks
from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph
from easygraph.gpu._prepared_graph import RequestGraph


class TaggedGraph(eg.Graph):
    pass


def _tree_input(kind=TaggedGraph, factory=dict, extra=0):
    graph = kind()
    if factory is not dict:
        graph.edge_attr_dict_factory = factory
    graph.graph["name"] = "source"
    graph.add_nodes_from(["a", ("b", 1), 3, "alone"])
    graph.nodes["alone"]["color"] = "red"
    graph.add_nodes_from(range(10, 10 + extra))
    graph.add_edges_from(
        [
            ("a", ("b", 1), {"weight": 7, "edge_attr": {}}),
            (("b", 1), 3, {"weight": 2, 42: "kept"}),
        ]
    )
    return graph


def _check_tree(graph, tree, expected):
    assert type(tree) is type(graph)
    assert list(tree) == list(graph)
    assert tree.graph == expected.graph and tree.nodes == expected.nodes
    assert tree.edges == expected.edges and len(tree.edges) == 2
    assert not tree["alone"]
    for u, v, data in tree.edges:
        assert isinstance(data, graph.edge_attr_dict_factory)
        assert data == graph[u][v] and data is not graph[u][v]
        assert data is tree[v][u]
        data["weight"] += 1
        assert graph[u][v]["weight"] == expected[u][v]["weight"]


@pytest.mark.parametrize(
    "kind,factory,extra",
    [
        (TaggedGraph, dict, 0),
        (TaggedGraph, OrderedDict, 0),
        (eg.Graph, dict, 0),
        (eg.Graph, dict, 256),
    ],
)
def test_forest_materialization_and_matrix(kind, factory, extra):
    graph = _tree_input(kind, factory, extra)
    request = RequestGraph(PreparedGraph(graph, DeviceViews(0)), "weight")
    u, v, _ = request.edges("weight")

    def result(ranks):
        return topology._forest_result(
            request, "kruskal", u, v, np.array([1, 0]), np.array(ranks, dtype=np.int64)
        )

    _check_tree(graph, result([1, 0]), eg.minimum_spanning_tree(graph))
    request.array_output = True
    edges = result([1, 0])
    assert edges.dtype == np.int64
    np.testing.assert_array_equal(edges, [[1, 2], [0, 1]])
    assert result([]).shape == (0, 2)


def test_forest_preserves_attributes_from_public_edge_order():
    class CostGraph(eg.Graph):
        @property
        def edges(self):
            return [
                (u, v, dict(data, cost=2 * data["base"]))
                for u, v, data in reversed(super().edges)
            ]

    graph = CostGraph()
    graph.add_edge(0, 1, base=3, tag="first")
    graph.add_edge(0, 2, base=3, tag="second")
    request = RequestGraph(PreparedGraph(graph, DeviceViews(0)), "cost")
    u, v, _ = request.edges("cost", ordered=True)
    tree = topology._materialize(request, u, v, [0, 1])
    expected = eg.minimum_spanning_tree(graph, weight="cost")
    assert list(tree[0]) == list(expected[0]) == [2, 1]
    assert tree[0][1] == expected[0][1] == {"base": 3, "tag": "first", "cost": 6}
    tree[0][1]["base"] = 7
    assert graph[0][1] == {"base": 3, "tag": "first"}


def test_clustering_partitions_across_hubs_and_empty_rows(monkeypatch):
    monkeypatch.setattr(topology, "_WORK_BLOCK", 7)
    rows = [[], list(range(13, 20))] + [[]] * 11 + [list(range(25)), [13]] + [[]] * 11
    ptr = np.cumsum([0] + [len(row) for row in rows])
    col = np.array([v for row in rows for v in row])
    expected = [0]
    for row in rows:
        work = 1 + len(row) ** 2 + sum(len(rows[v]) for v in row)
        expected.append(expected[-1] + work)
    prefix = topology._clustering_work(ptr, col)
    np.testing.assert_array_equal(prefix, expected)
    cut = next(i for i, value in enumerate(expected) if value >= expected[-1] // 2)
    assert list(topology._balanced_centres(prefix, [0, 1])) == [
        (0, 0, cut),
        (1, cut, len(rows)),
    ]


@pytest.mark.parametrize(
    "weights",
    [(np.nan, 1.0), (1.0, np.nan), (np.inf, 1.0), (1.0, -np.inf), (-1e300, 1e-100)],
)
def test_invalid_clustering_projection_leaves_source_intact(weights):
    graph = eg.Graph()
    graph.add_weighted_edges_from([(0, 1, weights[0]), (1, 2, weights[1])])
    request = RequestGraph(PreparedGraph(graph, DeviceViews(0)), "weight")
    with np.errstate(over="raise"), pytest.raises(UnsupportedInput):
        topology._clustering_view(request, "weight")
    np.testing.assert_equal(request.edges("weight")[2], weights)


@pytest.fixture(
    params=[
        (eg.DiGraph, [-1e308] * 3, 1.0, -5e307),
        (eg.DiGraph, [-1e308] * 6, 1.0, -1e308),
        (eg.DiGraph, [4e-308] * 6, 1.0, 4e-308),
        (
            eg.Graph,
            np.array([2**-120, -(2**120), -(2**120)], np.float32),
            np.float32(2**40),
            1.0,
        ),
        (eg.Graph, [1e-300, 1e300, 1e300], 1e300, 0.0),
    ],
    ids=["cycle", "reciprocal", "tiny", "float32", "underflow"],
)
def weighted_triangle(request):
    kind, weights, maximum, score = request.param
    graph = kind()
    edges = [(0, 1), (1, 2), (2, 0)]
    if len(weights) == 6:
        edges += [(v, u) for u, v in edges]
    for (u, v), w in zip(edges, weights):
        graph.add_edge(u, v, cost=w)
    graph.add_edge(3, 4, cost=maximum)
    return graph, [score, score, score, 0.0, 0.0]


def test_clustering_finite_weights(weighted_triangle):
    graph, expected = weighted_triangle
    request = RequestGraph(PreparedGraph(graph, DeviceViews(0)), "cost")
    original = request.edges("cost")[2].copy()
    with np.errstate(over="raise", under="raise"):
        scores = eg.clustering(graph, weight="cost")
        average = eg.average_clustering(graph, weight="cost")
        topology._clustering_view(request, "cost")
    np.testing.assert_allclose([scores[v] for v in graph], expected, rtol=1e-12)
    assert average == pytest.approx(expected[0] * (3 / len(graph)), rel=1e-12, abs=0)
    np.testing.assert_array_equal(request.edges("cost")[2], original)


def test_clustering_when_only_the_normalized_edge_exceeds_fp64():
    graph = eg.Graph()
    graph.add_weighted_edges_from([(0, 1, -1e300), (1, 2, 1e-99), (2, 0, 1e-99)])
    # The ordinary fallback can take the cube root before dividing.
    scores = eg.clustering(graph, weight="weight")
    np.testing.assert_allclose(list(scores.values()), [-1e133] * 3, rtol=1e-12)


def _cuda(count, *, cooperative=False):
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if available < count:
        pytest.skip(f"requires {count} visible CUDA devices")
    if cooperative and not all(
        cooperative_blocks(os.getpid(), d) for d in range(count)
    ):
        pytest.skip("requires cooperative launch on each device")
    return cp


@pytest.fixture(params=[(0,), (0, 1)])
def devices(request):
    _cuda(len(request.param))
    return request.param


@pytest.mark.gpu
def test_subclass_forest(devices):
    graph = _tree_input()
    expected = eg.minimum_spanning_tree(graph)
    with eg.gpu.use(devices=devices):
        tree = eg.minimum_spanning_tree(graph)
        info = eg.gpu.last_execution()
        assert info["backend"] == "cooperative" and info["devices"] == devices
    _check_tree(graph, tree, expected)


@pytest.mark.gpu
def test_cuda_clustering_finite_weights(devices, weighted_triangle):
    graph, expected = weighted_triangle
    with eg.gpu.use(devices=devices), np.errstate(over="raise", under="raise"):
        scores = eg.clustering(graph, weight="cost")
        assert eg.gpu.last_execution()["backend"] == "cooperative"
    np.testing.assert_allclose([scores[v] for v in graph], expected, rtol=1e-12)


@pytest.mark.gpu
def test_clustering_weight_order_and_edits(devices):
    from easygraph.utils.gpu_runtime import call_without_gpu

    def check(graph, backend):
        actual = eg.clustering(graph, weight="cost")
        info = eg.gpu.last_execution()
        expected = call_without_gpu(lambda: eg.clustering(graph, weight="cost"))
        assert info["backend"] == backend
        assert info["devices"] == (devices if backend == "cooperative" else ())
        assert list(actual) == list(expected)
        np.testing.assert_allclose(
            list(actual.values()), list(expected.values()), rtol=1e-12, equal_nan=True
        )

    triangle = [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)]
    invalid = [(3, 4, np.nan)]
    chain = [(0, 1, -1e300), (1, 2, 1e-100)]
    with eg.gpu.use(devices=devices):
        for edges in (
            invalid + triangle,
            triangle + invalid,
            [(3, 3, np.nan)] + triangle,
            chain,
        ):
            graph = eg.Graph()
            graph.add_weighted_edges_from(edges, weight="cost")
            check(graph, "default")
        graph = eg.Graph()
        graph.add_weighted_edges_from(triangle + [(3, 4, 1.0)], weight="cost")
        graph[0][1]["cost"] = -8.0
        check(graph, "cooperative")
        graph[3][4]["cost"] = np.nan
        check(graph, "default")
        graph[3][4]["cost"] = 1.0
        check(graph, "cooperative")


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [0, 1 << 20])
def test_core_reuses_staged_columns_after_reciprocity_probe(monkeypatch, budget):
    from easygraph.gpu import _transpose
    from easygraph.gpu._cooperative_cuda import stage_columns

    _cuda(2, cooperative=True)
    upload = _transpose.upload_vector
    sent = [0, 0]

    def stage(graph, devices, rows, columns):
        # Exercise the large-column broadcast on a small reciprocal graph.
        copies = stage_columns(((columns, devices),), np.int32)[0]
        for d, col in copies.items():
            sent[d] += col.nbytes
        return {d: (None, col) for d, col in copies.items()}

    def track(*args):
        result = upload(*args)
        sent[result.device.id] += result.nbytes
        return result

    monkeypatch.setattr(_transpose, "forward_copies", stage)
    monkeypatch.setattr(_transpose, "upload_vector", track)
    graph = eg.DiGraph()
    graph.add_nodes_from(range(129))
    graph.add_edges_from((i, (i + j) % 128) for i in range(128) for j in (-1, 1))
    with eg.gpu.use(devices=(0, 1), cache_bytes=budget):
        for core, arcs in ((4, 256), (3, 255)):
            sent[:] = [0, 0]
            if arcs == 255:
                # The remaining unpaired arc is outside the 64 probe positions.
                graph.remove_edge(0, 1)
            assert eg.k_core(graph) == [core] * 128 + [0]
            assert eg.gpu.last_execution()["backend"] == "cooperative"
            assert sent == [4 * (len(graph) + 1 + arcs)] * 2


@pytest.mark.gpu
def test_forest_host_staging_and_order(monkeypatch):
    from easygraph.gpu import _device_output
    from easygraph.gpu import _forest

    cp = _cuda(2, cooperative=True)
    sizes = []
    allocate = _device_output.pinned_array

    def track(*args):
        buf = allocate(*args)
        sizes.append(buf.nbytes)
        return buf

    def no_peer(*args):
        raise cp.cuda.runtime.CUDARuntimeError(801)

    monkeypatch.setattr(_forest, "can_read_peers", lambda *args: False)
    monkeypatch.setattr(cp.cuda.runtime, "memcpyPeerAsync", no_peer)
    monkeypatch.setattr(_device_output, "pinned_array", track)
    n = (1 << 20) + 7
    graph = SimpleNamespace(n=n, device_cache=lambda d, k, build, dependency: build())
    edges = np.array(
        [(0, 1), (2, 3), (1, 2), (4, 5), (3, 4), (5, n - 1), (0, 2), (2, 5)]
    )
    for ordered, expected in ((False, range(6)), (True, [0, 1, 3, 5, 2, 4])):
        tree = _forest.run(
            graph, (0, 1), "weight", False, *edges.T, np.arange(8), ordered, True
        )
        assert tree.dtype == cp.int64
        np.testing.assert_array_equal(tree.get(), edges[expected])
    assert sizes and max(sizes) <= 4 << 20


@pytest.mark.gpu
def test_component_labels_at_patch_limit(devices, monkeypatch):
    from easygraph.gpu import _components

    n = 4111
    limit = n // 48

    def check(count):
        graph = eg.DiGraph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from((i, i // 2) for i in range(1, n - count))
        graph.add_edges_from((i // 2, i) for i in range(2, n - count))
        # The tail includes a chain with a nonzero root and an isolate.
        graph.add_edges_from((i, i - 1) for i in range(n - count + 1, n - 1))
        ref = nx.DiGraph()
        ref.add_nodes_from(graph)
        ref.add_edges_from((a, b) for a, b, _ in graph.edges)
        run = eg.gpu.run(graph, ["wcc", "scc"], output="array", devices=devices)
        weak, strong = run.steps
        for step, groups in (
            (weak, nx.weakly_connected_components(ref)),
            (strong, nx.strongly_connected_components(ref)),
        ):
            expected = np.empty(n, dtype=np.int32)
            for group in groups:
                expected[list(group)] = min(group)
            assert step.backend == "cooperative"
            assert step.value.dtype == np.int32
            np.testing.assert_array_equal(step.value, expected)

    check(limit)
    # Keep the true patch capacity while exercising both download paths.
    patches = []
    sparse = _components._sparse_labels

    def record(n, patch, labels=None):
        patches.append(len(patch))
        return sparse(n, patch, labels)

    monkeypatch.setattr(_components, "_sparse_labels", record)
    monkeypatch.setattr(_components, "_LARGE", 1)
    monkeypatch.setattr(_components, "_PREFILL_LIMIT", 1)
    for count in (0, limit - 1, limit, limit + 1):
        check(count)
    assert patches == [0, limit - 1, limit]
