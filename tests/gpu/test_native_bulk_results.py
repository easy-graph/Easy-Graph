"""Public labels, partial paths and unit columns at native CUDA entry points."""

import gc

import numpy as np
import pytest

import easygraph as eg


pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def native():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_single_execute"):
        pytest.skip("requires a native CUDA build")
    if not eg.gpu.info().count:
        pytest.skip("no visible device")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")
        yield cpp


@pytest.fixture(scope="module")
def cupy(native):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no device visible to CuPy")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CuPy runtime unavailable")
    return cp


def _graph(cpp, directed, *, costs=True):
    # A triangle, a tail, a separate pair and an isolate.
    a = np.zeros((7, 7))
    for i, j, value in [(0, 1, 7), (1, 2, 2), (2, 0, 4), (2, 3, 9), (4, 5, 3)]:
        a[i, j] = value
        if not directed:
            a[j, i] = value
    r, c = np.nonzero(a)
    ptr = np.r_[0, np.cumsum(np.count_nonzero(a, axis=1))].astype("i4")
    return cpp.cpp_graph_from_csr_arrays(
        ptr, c.astype("i4"), directed=directed, weights=a[r, c] if costs else None
    )


@pytest.mark.parametrize("costs", [True, False])
def test_full_bulk_label_domain_and_owned_rank(native, costs):
    g = _graph(native, False, costs=costs)
    previous = []
    for key in [None, "weight", None] if costs else [None]:
        params = dict(alpha=0.85, max_iterator=51, threshold=0.0, weight=key)
        d = native.cpp_gpu_pagerank(g, **params)["values"]
        x = native.cpp_gpu_pagerank_dense(g, **params)["values_dense"]
        assert list(d) == list(range(7))
        assert sum(d.values()) == pytest.approx(1)
        np.testing.assert_allclose(x, list(d.values()), rtol=2e-6)
        previous.append((x, x.copy()))
        tree = native.cpp_gpu_mst_edges(g, weight=key)["edges"]
        assert len(tree) == 4
        assert set(v for u, v, _ in tree) | set(u for u, v, _ in tree) == set(range(6))
        assert sum(t[2] for t in tree) == (18 if key else 4)
    if costs:
        assert not np.allclose(previous[0][0], previous[1][0])
        np.testing.assert_allclose(previous[0][0], previous[-1][0], rtol=2e-6)
    clustering = native.cpp_gpu_clustering(g)["values"]
    assert set(clustering) == set(range(7))
    expected = [1, 1, 1 / 3, 0, 0, 0, 0]
    np.testing.assert_array_equal([clustering[i] for i in range(7)], expected)
    dense = native.cpp_gpu_clustering_dense(g)["values_dense"]
    np.testing.assert_array_equal(dense, expected)
    del g
    gc.collect()
    for actual, retained in previous:
        np.testing.assert_equal(actual, retained)


def _projected_graph(native, n, edges=()):
    graph = eg.DiGraph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return native.cpp_egmgpu_freeze_graph_snapshot(graph)


@pytest.mark.parametrize("kind", ["weighted", "unit", "projected", "graph"])
def test_clustering_owned_results(native, kind):
    labels = range(7)
    if kind == "projected":
        g = _projected_graph(native, 7, [(0, 1), (1, 2), (2, 0), (2, 3), (4, 5)])
    elif kind == "graph":
        g = native.Graph()
        labels = list("abcdefg")
        g.add_nodes_from(labels)
        g.add_edges_from(
            [("a", "b"), ("b", "c"), ("c", "a"), ("c", "d"), ("c", "d"), ("e", "f")]
        )
    else:
        g = _graph(native, False, costs=kind == "weighted")
    expected = [1, 1, 1 / 3, 0, 0, 0, 0]
    assert native.cpp_gpu_clustering(g)["values"] == dict(zip(labels, expected))
    x = native.cpp_gpu_clustering_dense(g)["values_dense"]
    assert x.dtype == np.float64 and x.flags.c_contiguous
    assert x.flags.owndata and x.flags.writeable
    np.testing.assert_array_equal(x, expected)
    x[0] = -1
    y = native.cpp_gpu_clustering_dense(g)["values_dense"]
    assert not np.shares_memory(x, y)
    np.testing.assert_array_equal(y, expected)
    view = x[::2]
    del g, x, y
    gc.collect()
    np.testing.assert_array_equal(view, [-1, 1 / 3, 0, 0])


@pytest.mark.parametrize("kind", ["empty", "isolates", "loop", "projected"])
def test_clustering_zero_results(native, kind):
    n = 0 if kind == "empty" else 2
    if kind == "projected":
        g = _projected_graph(native, 2)
    else:
        g = native.Graph()
        g.add_nodes_from(list(range(n)))
        if kind == "loop":
            g.add_edge(0, 0)
    d = native.cpp_gpu_clustering(g)
    result = native.cpp_gpu_clustering_dense(g)
    x = result["values_dense"]
    assert x.shape == (n,) and x.dtype == np.float64
    np.testing.assert_array_equal(x, np.zeros(n))
    assert d["values"] == dict.fromkeys(range(n), 0.0)
    assert d["kernel_seconds"] == result["kernel_seconds"] == 0.0


def test_clustering_requires_projection(native):
    g = native.DiGraph()
    g.add_edge("a", "b")
    for fn in (native.cpp_gpu_clustering, native.cpp_gpu_clustering_dense):
        with pytest.raises(RuntimeError, match="unsupported graph type"):
            fn(g)


@pytest.mark.parametrize("strong", [False, True])
def test_bulk_components_and_isolate(native, strong):
    g = _graph(native, True)
    expected = (
        [{0, 1, 2}, {3}, {4}, {5}, {6}] if strong else [{0, 1, 2, 3}, {4, 5}, {6}]
    )
    groups = native.cpp_gpu_connected_components_sets(g, directed=strong)["components"]
    mapping = native.cpp_gpu_connected_component_labels(g, directed=strong)["labels"]
    assert sorted(map(sorted, groups)) == sorted(map(sorted, expected))
    assert set(mapping) == set(range(7))
    assert len(set(mapping.values())) == len(groups)
    for group in groups:
        assert len({mapping[v] for v in group}) == 1


@pytest.fixture(scope="module", params=[True, False])
def path_graph(native, request):
    # Reuse the same immutable handle for native paths and public workflows.
    return _graph(native, True, costs=request.param), request.param


def test_implicit_unit_and_weighted_paths_with_reused_device_csr(native, path_graph):
    graph, costs = path_graph
    for key in ["weight", None, "weight", None] if costs else [None]:
        result = native.cpp_dijkstra_multisource(graph, iter([0, 4]), weight=key)[
            "values"
        ]
        assert set(result) == {0, 4}
        assert result[0] == dict(enumerate([0, 7, 9, 18] if key else [0, 1, 2, 3]))
        assert result[4] == {4: 0.0, 5: 3.0 if key else 1.0}
        for func in (
            native.cpp_gpu_dijkstra_multisource_dense,
            native.cpp_gpu_bellman_ford_multisource_dense,
        ):
            dense = func(graph, [0, 4], weight=key)["values_dense"]
            for i, node in enumerate([0, 4]):
                np.testing.assert_equal(
                    dense[i], [result[node].get(v, np.inf) for v in range(7)]
                )
            partial = func(graph, [0], weight=key, target=3)["values_dense"]
            assert partial[0, 3] == result[0][3]


def test_bulk_cooperative_paths(path_graph, cupy):
    graph, costs = path_graph
    with eg.gpu.use(devices=[0]):
        with pytest.warns(UserWarning, match="Source node"):
            assert eg.single_source_bfs(graph, "0") == {}
        assert eg.single_source_bfs(graph, 0)[3] == 3
        assert eg.gpu.last_execution()["backend"] == "cooperative"
        run = graph.run(["bfs", "sssp"], source=0)
        hops = {0: 0, 1: 1, 2: 2, 3: 3}
        assert run.last("bfs") == hops
        assert run.last("sssp") == {0: {0: 0, 1: 7, 2: 9, 3: 18} if costs else hops}
        assert all(step.backend == "cooperative" for step in run.steps)
        last = eg.gpu.last_execution()
        assert last["operation"] == run.steps[-1].operation == "sssp"
        assert last["devices"] == run.steps[-1].devices == (0,)
        assert (
            last.get("shared_with")
            == run.steps[-1].shared_with
            == (None if costs else "bfs")
        )


def test_native_target_uses_csr_position(native):
    graph = native.DiGraph()
    # The target is first in insertion order and last in BFS order.
    labels = ["end", "begin", "a", "b", "c"]
    graph.add_nodes_from(labels)
    order = labels[1:] + labels[:1]
    graph.add_edges_from(list(zip(order, order[1:])))
    out = native.cpp_dijkstra_multisource(
        graph, (v for v in ["begin"]), weight=None, target="end"
    )
    assert out["values"]["begin"]["end"] == 4
    rank = native.cpp_gpu_pagerank(graph, weight=None)
    assert set(rank["values"]) == set(labels)


def test_direct_gpu_adapter_filters_missing_sources_before_native_dispatch(native):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 2), (1, 2, 3), (2, 3, 1)])
    from easygraph.utils import gpu_eggpu_backend as backend

    for g in (graph, graph.cpp()):
        for fn in (backend.multi_source_dijkstra, backend.multi_source_bellman_ford):
            with pytest.warns(UserWarning, match="Source node 4"):
                rows = fn(g, iter([0, 4, 1]))
            assert rows[0][3] == 6 and rows[4] == {} and rows[1][3] == 4
        with pytest.warns(UserWarning, match="Source node 4"):
            assert backend.single_source_bfs(g, 4) == {}
        assert backend.single_source_bfs(g, 0)[3] == 3
        g[0][1]["weight"] = 4
        assert backend.single_source_dijkstra(g, 0)[3] == 8
        assert backend.single_source_bellman_ford(g, 0, target=2) == {2: 7}


def test_native_partial_rows_hide_tentative_distances(native):
    g = native.DiGraph()
    g.add_edges_from([(0, 1, {"cost": 2}), (0, 2, {"cost": 99}), (1, 2, {"cost": 2})])
    g.add_node(3)
    raw = native.cpp_dijkstra_multisource(g, [0], weight="cost", target=1)
    assert raw["values"] == {0: {0: 0, 1: 2}}
    with pytest.warns(UserWarning, match="Source node 'x'"):
        result = eg.multi_source_dijkstra(g, [0, "x", 1], "cost", 1)
    np.testing.assert_equal(result[0], [0, 2, np.inf, np.inf])
    assert np.isnan(result[1]).all()
    np.testing.assert_equal(result[2], [np.inf, 0, np.inf, np.inf])
    np.testing.assert_equal(
        eg.multi_source_dijkstra(g, [0], "cost")[0], [0, 2, 4, np.inf]
    )
    g[0][1]["cost"] = -1
    with pytest.raises(ValueError, match="finite nonnegative"):
        eg.multi_source_dijkstra(g, [0], "cost")
    g[0][1]["cost"] = 0.5
    assert eg.multi_source_dijkstra(g, [0], "cost")[0, 2] == 2.5


def test_huge_finite_distances_and_retained_dense_views(native):
    g = native.DiGraph()
    g.add_edge("s", "a", cost=1.25e110)
    g.add_edge("a", "b", cost=1.25e110)
    g.add_node("alone")
    retained = []
    for fn in (
        native.cpp_gpu_dijkstra_multisource_dense,
        native.cpp_gpu_bellman_ford_multisource_dense,
    ):
        rows = fn(g, ["s", "alone"], "cost")["values_dense"]
        assert rows.shape == (2, 4) and rows.flags.c_contiguous
        np.testing.assert_equal(rows[0], [0, 1.25e110, 2.5e110, np.inf])
        np.testing.assert_equal(rows[1], [np.inf, np.inf, np.inf, 0])
        retained.append(rows[0, 1:])
        assert fn(g, [], "cost")["values_dense"].shape == (0, 4)
        del rows
    g["s"]["a"]["cost"] = 3
    assert native.cpp_dijkstra_multisource(g, ["s"], "cost")["values"]["s"]["a"] == 3
    del g
    gc.collect()
    assert not np.shares_memory(*retained)
    for view in retained:
        np.testing.assert_equal(view, [1.25e110, 2.5e110, np.inf])


def test_bulk_settles_equal_costs_in_public_order(native):
    ptr = np.array([0, 2, 3, 3, 3], dtype=np.int32)
    col = np.array([1, 2, 3], dtype=np.int32)
    g = native.cpp_graph_from_csr_arrays(
        ptr, col, directed=True, weights=np.array([1.0, 1.0, 0.0])
    )
    for key in (None, "weight"):
        for t, want in [
            (0, [0, np.inf, np.inf, np.inf]),
            (1, [0, 1, np.inf, np.inf]),
            (2, [0, 1, 1, np.inf]),
        ]:
            result = native.cpp_gpu_dijkstra_multisource_dense(
                g, [0], weight=key, target=t
            )
            np.testing.assert_equal(result["values_dense"], [want])


@pytest.fixture(scope="module")
def scaled_rank(native):
    ptr = np.array([0, 2, 3, 4, 4], np.int32)
    col = np.array([1, 2, 0, 3], np.int32)

    def graph(weights):
        return native.cpp_graph_from_csr_arrays(
            ptr, col, directed=True, weights=np.asarray(weights, np.float64)
        )

    def scores(g):
        return native.cpp_gpu_pagerank_dense(
            g, weight="weight", max_iterator=43, threshold=0.0
        )["values_dense"]

    return scores, graph([1.6e308, 8e307, 5e-324, 7]), graph([2, 1, 1, 1])


def test_native_scaled_strengths(scaled_rank):
    scores, large, small = scaled_rank
    np.testing.assert_allclose(scores(large), scores(small), atol=1e-7)


def test_native_scaled_strengths_and_changed_devices(cupy, scaled_rank):
    scores, large, small = scaled_rank
    expected = scores(small)
    ids = (0, 1, 0) if cupy.cuda.runtime.getDeviceCount() > 1 else (0,)
    for device in ids:
        with cupy.cuda.Device(device):
            np.testing.assert_allclose(scores(large), expected, atol=1e-7)
            assert cupy.cuda.runtime.getDevice() == device
