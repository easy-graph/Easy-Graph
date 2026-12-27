"""A bad query label does not turn into a vertex or shift any score."""

import warnings

from pathlib import Path

import numpy as np
import pytest

import easygraph as eg


def _require_native(*symbols):
    # The unbuilt source directory is also importable as a namespace package.
    cpp = pytest.importorskip("cpp_easygraph")
    for name in symbols:
        if not callable(getattr(cpp, name, None)):
            pytest.skip(f"requires cpp_easygraph.{name}")
    return cpp


def _graph(kind, *symbols):
    if kind.endswith("C"):
        _require_native(kind[:-1], *symbols)
    return getattr(eg, kind)()


@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "GraphC", "DiGraphC"])
def test_tuple_and_numpy_labels_in_target_paths_and_mutations(kind):
    graph = _graph(kind)
    source, via, target = ("x", 1), np.int64(42), np.int64(77)
    graph.add_edge(source, target, weight=12)
    graph.add_edge(source, via, weight=2)
    graph.add_edge(via, target, weight=2)
    assert eg.single_source_bfs(graph, source, target=target)[target] == 1
    assert eg.single_source_dijkstra(graph, source, target=target) == {
        source: 0,
        via: 2,
        target: 4,
    }

    copy = graph.copy()
    copy.add_edge(via, 42)
    assert copy.number_of_edges() == 4
    copy.remove_node(42)
    assert copy.number_of_edges() == 1
    assert graph.number_of_edges() == 3
    assert eg.single_source_dijkstra(copy, source)[target] == 12


@pytest.mark.parametrize("kind", ["Graph", "DiGraph"])
def test_raw_native_graph_retains_dense_rows_with_missing_sources(kind):
    cpp = _require_native(kind, "cpp_dijkstra_rows", "cpp_bfs_distances")
    graph = getattr(cpp, kind)()
    graph.add_edges_from(
        [(0, 1, {"cost": 2}), (0, 2, {"cost": 99}), (1, 2, {"cost": 2})]
    )
    graph.add_node(3)
    with pytest.warns(UserWarning, match="Source node '0'") as caught:
        rows = eg.multi_source_dijkstra(graph, [0, "0", 1], weight="cost", target=1)
    assert len(caught) == 1
    np.testing.assert_equal(rows[0], [0, 2, np.inf, np.inf])
    assert np.isnan(rows[1]).all()
    np.testing.assert_equal(rows[2], [np.inf, 0, np.inf, np.inf])
    assert eg.multi_source_dijkstra(graph, [0], weight="cost")[0, 2] == 4
    with pytest.warns(UserWarning, match="Source node '0'"):
        assert eg.single_source_bfs(graph, "0") == {}
    assert eg.single_source_bfs(graph, 0) == {0: 0, 1: 1, 2: 1}


@pytest.fixture(params=["Graph", "DiGraph", "GraphC", "DiGraphC"])
def graph(request):
    g = _graph(request.param, "cpp_dijkstra_multisource")
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_node(4)
    return g


@pytest.fixture
def backend(monkeypatch):
    from easygraph.utils import gpu_eggpu_backend as backend

    monkeypatch.setattr(backend, "_LAST_KERNEL_SECONDS", {})
    return backend


def test_direct_path_backend_rejects_missing_labels_before_cuda(
    graph, backend, monkeypatch
):
    # The compatibility adapter returns mappings even with native graphs.
    # Do not enter a kernel or reuse its last time for a wholly invalid batch.
    with monkeypatch.context() as m:
        m.setattr(backend, "_graph_context", lambda g: pytest.fail("unexpected upload"))
        for op in ("bfs", "dijkstra", "bellman_ford"):
            query = getattr(backend, "single_source_" + op)
            for invalid in ("1", [1], np.array(1), {}):
                backend.set_last_kernel_time(op, 1)
                with pytest.warns(UserWarning, match="Source node") as caught:
                    assert query(graph, invalid) == {}
                assert len(caught) == 1
                assert backend.get_last_kernel_time(op) == 0

    isolated = type(graph)()
    isolated.add_node(1)
    isolated.add_node(2)
    for op in ("bfs", "dijkstra", "bellman_ford"):
        batch = getattr(backend, "multi_source_" + op)
        with pytest.warns(UserWarning, match="Source node '1'") as caught:
            rows = batch(isolated, iter([2, "1", 1, 2, 9]), target=1)
        assert len(caught) == 1
        assert list(rows) == [2, "1", 1, 9]
        assert rows == {2: {2: 0}, "1": {}, 1: {1: 0}, 9: {}}
        with pytest.warns(UserWarning, match="Target node"):
            assert batch(isolated, [2], target=9) == {2: {2: 0}}


def test_path_adapter_keeps_hop_and_named_weight_rows_separate(backend, monkeypatch):
    graph = eg.Graph()
    graph.add_edge(1, 2, **{"None": 3})
    calls = []

    def query(prepared, G, sources, weight, target):
        assert G is graph and list(sources) == [1] and target is None
        calls.append(weight)
        return {1: {1: 0, 2: G[1][2].get(weight, 1)}}, 0.25

    monkeypatch.setattr(backend.adaptive_policy, "prefer_sssp_host", lambda _: False)
    monkeypatch.setattr(backend, "_cpp_gpu_multi_source_dijkstra", query)
    with pytest.warns(UserWarning, match="Source node"):
        assert backend.multi_source_bfs(graph, [1, "bad"]) == {
            1: {1: 0, 2: 1},
            "bad": {},
        }
    for _ in range(2):
        assert backend.single_source_dijkstra(graph, 1, weight="None") == {1: 0, 2: 3}
        assert backend.single_source_bfs(graph, 1, target=2) == {1: 0, 2: 1}
    assert calls == [None, "None", None, "None", None]


def test_path_adapter_uses_native_labels_without_expanding_adjacency(backend):
    cpp = _require_native("DiGraph", "cpp_dijkstra_multisource")

    class Native(cpp.DiGraph):
        @property
        def adj(self):
            pytest.fail("native path expanded the whole Python adjacency")

    graph = Native()
    graph.add_edges_from([("s", 1, {"weight": 2}), (1, 2, {"weight": 3})])
    graph.add_node(3)
    graph.remove_node(3)
    for cost in (2, 4):
        graph["s"][1]["weight"] = cost
        with pytest.warns(UserWarning, match="Source node"):
            rows = backend.multi_source_dijkstra(graph, iter(["s", "x", 1]))
        assert dict(rows["s"]) == {"s": 0, 1: cost, 2: cost + 3}
        assert rows["x"] == {} and rows[1][2] == 3
        assert backend.single_source_bfs(graph, "s")[2] == 2


def test_course_example_and_aliases(graph):
    # Students often read "1" from a CSV and query a graph of integers.
    before = list(graph)
    for fn in (eg.single_source_bfs, eg.bfs, eg.BFS, eg.Dijkstra, eg.BellmanFord):
        with pytest.warns(UserWarning, match="Source node '1' is not in") as caught:
            assert fn(graph, "1") == {}
        assert len(caught) == 1
        assert Path(caught[0].filename).name == Path(__file__).name
    if graph.cflag:
        with pytest.warns(UserWarning, match="Source node 9"):
            assert eg.Spfa(graph, node=9) == []
        assert eg.Spfa(graph, node=1)[:3] == [0, 1, 2]
    assert list(graph) == before
    assert eg.single_source_bfs(graph, 1) == {1: 0, 2: 1, 3: 2}


def test_missing_is_not_unreachable_or_isolated(graph):
    for fn in (
        eg.single_source_bfs,
        eg.single_source_dijkstra,
        eg.single_source_bellman_ford,
    ):
        with pytest.warns(UserWarning, match="Source node 8") as caught:
            assert fn(G=graph, source=8, target=8) == {}
        assert len(caught) == 1
        with pytest.warns(UserWarning, match="Target node 8"):
            assert fn(graph, 1, target=8) == fn(graph, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert fn(graph, 4) == {4: 0}
            assert fn(graph, 1, target=4) == {1: 0, 2: 1, 3: 2}
    with pytest.warns(UserWarning, match="Node 8"):
        assert eg.connected_component_of_node(graph, 8) == set()
    assert eg.connected_component_of_node(graph, 4) == {4}
    with pytest.warns(UserWarning, match="Node 8"):
        assert not eg.is_isolate(graph, 8)
    assert eg.is_isolate(graph, 4)


def test_unhashable_source_does_not_drop_or_shift_other_queries(graph):
    labels = [1, [2], 4, np.array(1), 1, "x"]
    with pytest.warns(UserWarning, match=r"Source node \[2\]") as warnings_seen:
        result = eg.multi_source_bfs(graph, iter(labels))
    assert len(warnings_seen) == 1
    assert result == {**eg.multi_source_bfs(graph, [1, 4]), "x": {}}
    with pytest.warns(UserWarning, match="not in the graph"):
        result = eg.multi_source_dijkstra(graph, labels)
    expected = eg.multi_source_dijkstra(graph, [1, 4, 1])
    if graph.cflag:
        assert result.shape == (6, len(graph))
        assert np.isnan(result[[1, 3, 5]]).all()
        np.testing.assert_equal(result[[0, 2, 4]], expected)
    else:
        assert result == {**expected, "x": {}}
    with pytest.warns(UserWarning, match="not in the graph"):
        result = np.asarray(eg.closeness_centrality(graph, sources=labels))
    assert np.isnan(result[[1, 3, 5]]).all()
    np.testing.assert_equal(
        result[[0, 2, 4]], eg.closeness_centrality(graph, sources=[1, 4, 1])
    )


def test_mixed_path_rows_and_generator_order(graph):
    labels = [1, "x", 4, 1, "y"]
    for fn in (
        eg.multi_source_bfs,
        eg.multi_source_dijkstra,
        eg.multi_source_bellman_ford,
    ):
        with pytest.warns(UserWarning, match="Source node 'x'") as caught:
            result = fn(graph, iter(labels))
        assert len(caught) == 1
        if fn is eg.multi_source_dijkstra and graph.cflag:
            assert result.shape == (5, 4)
            assert np.isnan(result[[1, 4]]).all()
            np.testing.assert_equal(result[[0, 2, 3]], fn(graph, [1, 4, 1]))
            with pytest.warns(UserWarning, match="Target node"):
                np.testing.assert_equal(fn(graph, [1], target=42), fn(graph, [1]))
        else:
            assert list(result) == [1, "x", 4, "y"]
            assert result == {1: {1: 0, 2: 1, 3: 2}, "x": {}, 4: {4: 0}, "y": {}}


def test_metric_alignment(graph):
    labels = [2, 99, 1, 2]
    with pytest.warns(UserWarning, match="Source node 99"):
        scores = eg.closeness_centrality(graph, sources=iter(labels))
    assert np.isnan(scores[1])
    np.testing.assert_equal(
        np.asarray(scores)[[0, 2, 3]], eg.closeness_centrality(graph, sources=[2, 1, 2])
    )
    with pytest.warns(UserWarning, match="Source node 99"):
        bc = eg.betweenness_centrality(graph, sources=labels)
    np.testing.assert_equal(bc, eg.betweenness_centrality(graph, sources=[2, 1, 2]))
    for fn in (eg.effective_size, eg.efficiency, eg.constraint, eg.hierarchy):
        with pytest.warns(UserWarning, match="Node 99"):
            scores = fn(graph, nodes=iter(labels))
        expected = fn(graph, nodes=[2, 1, 2])
        if isinstance(scores, np.ndarray):
            assert np.isnan(scores[1])
            np.testing.assert_equal(scores[[0, 2, 3]], expected)
        else:
            assert list(scores) == [2, 99, 1] and np.isnan(scores[99])
            assert {s: scores[s] for s in expected} == dict(expected)


@pytest.mark.parametrize(
    "kind", ["Graph", "DiGraph", "MultiGraph", "MultiDiGraph", "GraphC", "DiGraphC"]
)
def test_pair_count_is_zero_for_either_missing_endpoint(kind):
    graph = _graph(kind)
    graph.add_edges_from([(1, "a"), (1, 1)])
    assert graph.number_of_edges("1", "a") == graph.number_of_edges(1, "x") == 0
    assert graph.number_of_edges(1, "a") == graph.number_of_edges(1, 1) == 1
    assert graph.number_of_edges("a", 1) == int(not graph.is_directed())
    assert graph.number_of_edges() == 2


def test_missing_dfs_root_yields_no_phantom_event():
    from easygraph.functions.path.bridges import chain_decomposition
    from easygraph.functions.path.bridges import dfs_labeled_edges

    graph = eg.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    for traverse in (dfs_labeled_edges, chain_decomposition):
        with pytest.warns(UserWarning, match="Source node '0'") as caught:
            assert list(traverse(graph, "0")) == []
        assert len(caught) == 1
        assert list(traverse(graph, 0))


def test_empty_graph_and_removed_source_do_not_leak_cached_results():
    g = eg.Graph()
    with pytest.warns(UserWarning):
        assert eg.single_source_bfs(g, 0) == {}
    assert eg.multi_source_bfs(g, []) == {}
    with pytest.warns(UserWarning):
        assert eg.multi_source_bfs(g, [0, 1, 0]) == {0: {}, 1: {}}
    g.add_edge(0, 1)
    assert eg.single_source_bfs(g, 0)[1] == 1
    g.remove_node(0)
    with pytest.warns(UserWarning):
        assert eg.single_source_bfs(g, 0) == {}
    g.add_node(0)
    assert eg.single_source_bfs(g, 0) == {0: 0}


def test_isolation_is_topological(graph):
    graph.add_edge(4, 5, weight=0)
    graph.add_edge(5, 6, weight=-1)
    graph.add_edge(6, 4, weight=1)
    graph.add_edge(7, 7, weight=0)
    graph.add_node(8)
    assert list(eg.isolates(graph)) == [8]
    assert eg.number_of_isolates(graph) == 1
    assert [n for n in graph if eg.is_isolate(graph, n)] == [8]


def test_predecessor_keeps_all_shortest_parents_and_early_stops(graph):
    graph.add_edges_from([(1, 5), (5, 3), (3, 6)])
    with pytest.warns(UserWarning, match="Source node 9"):
        assert eg.predecessor(graph, 9, return_seen=True) == ({}, {})
    with pytest.warns(UserWarning, match="Target node 9"):
        assert eg.predecessor(graph, 1, target=9, return_seen=True) == ([], -1)
    for g in (graph, eg.gpu.from_csr([0, 2, 3, 3, 3, 4], [1, 4, 2, 2])):
        a, b, c, isolate, d = range(1, 6) if g is graph else range(5)
        assert eg.predecessor(g, a, cutoff=0, return_seen=True) == ({a: []}, {a: 0})
        assert eg.predecessor(g, a, target=a, return_seen=True) == ([], 0)
        assert eg.predecessor(g, a, target=c, cutoff=1) == []
        assert eg.predecessor(g, a, target=isolate, return_seen=True) == ([], -1)
        parents, hops = eg.predecessor(g, a, target=c, return_seen=True)
        assert set(parents) == {b, d} and hops == 2
        with pytest.warns(UserWarning, match="Node 9"):
            assert list(g.neighbors(9)) == []


def test_compact_graph_checks_labels_without_touching_cuda():
    graph = eg.gpu.from_csr(
        np.array([0, 1, 1, 1], dtype="i4"), np.array([1], dtype="i4")
    )
    with pytest.warns(UserWarning):
        assert eg.bfs(graph, 3) == {}
    assert graph.has_node(2) and not graph.has_node("2")
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == graph.number_of_edges(0, 1) == 1
    assert graph.number_of_edges("0", 1) == graph.number_of_edges(0, 3) == 0
    assert list(eg.isolates(graph)) == [2]
    assert not eg.is_isolate(graph, 1) and eg.is_isolate(graph, 2)


def test_compact_sources_must_be_hashable_even_with_an_integer_index():
    graph = eg.gpu.from_csr([0, 1, 2, 2], [1, 2])
    source = np.array(1)
    assert source not in graph and not graph.has_edge(source, 2)
    for query in (
        eg.single_source_bfs,
        eg.single_source_dijkstra,
        eg.single_source_bellman_ford,
        eg.predecessor,
    ):
        with pytest.warns(UserWarning, match="Source node") as caught:
            assert query(graph, source) == {}
        assert len(caught) == 1
    assert eg.single_source_bfs(graph, np.int64(1)) == {1: 0, 2: 1}


def test_invalid_query_stops_before_dispatch(monkeypatch):
    from easygraph.functions.path import path
    from easygraph.gpu import _cooperative

    graph = eg.Graph()
    graph.add_node(1)

    def unexpected(*args, **kwargs):
        pytest.fail("backend touched for a missing source")

    monkeypatch.setattr(_cooperative, "dispatch", unexpected)
    monkeypatch.setattr(path, "_path_gpu_runtime_dispatch", unexpected)
    for fn in (eg.bfs, eg.BFS, eg.single_source_bfs, eg.single_source_dijkstra):
        with pytest.warns(UserWarning, match="Source node 0"):
            assert fn(graph, 0) == {}


def test_single_graph_sequence_explains_misplaced_index():
    with pytest.raises(ValueError, match="operation, options"):
        eg.gpu.run(eg.path_graph(4), [(0, "bfs", {"source": 1})])


def test_valid_input_does_not_mask_backend_or_weight_errors(monkeypatch):
    from easygraph.functions.path import path

    graph = eg.DiGraph()
    graph.add_edge(0, 1, weight=-1)
    graph.add_edge(1, 0, weight=-1)
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        eg.single_source_bellman_ford(graph, 0)

    def fail(*args, **kwargs):
        raise KeyError("corrupt index")

    monkeypatch.setattr(path, "_path_gpu_runtime_dispatch", fail)
    with pytest.raises(KeyError, match="corrupt index"):
        eg.single_source_bfs(graph, 0)


def test_indexed_metrics_and_keyword_graph_arguments(graph):
    for fn, key in ((eg.clustering, "nodes"), (eg.eccentricity, "v")):
        with pytest.warns(UserWarning, match="Node 99"):
            assert np.isnan(fn(G=graph, **{key: 99}))
    with pytest.warns(UserWarning, match="Node 99"):
        assert eg.clustering(G=graph, nodes=[2, 99, 1]) == {2: 0, 1: 0}
    assert eg.clustering(G=graph, nodes=1) == 0
    # The graph argument may be passed by name through Python/C++ decorators.
    expected = eg.multi_source_dijkstra(graph, [1])
    np.testing.assert_equal(eg.multi_source_dijkstra(G=graph, sources=[1]), expected)
    singleton = type(graph)()
    singleton.add_node(4)
    assert eg.eccentricity(G=singleton, v=4) == 0


@pytest.mark.parametrize("cost", [-1.0, float("nan"), float("inf")])
def test_dijkstra_invalid_cost_is_not_a_missing_node(graph, cost):
    graph[1][2]["cost"] = cost
    for query in (eg.single_source_dijkstra, eg.multi_source_dijkstra):
        source = 1 if query is eg.single_source_dijkstra else [1]
        with pytest.raises(ValueError, match="finite nonnegative"):
            query(graph, source, weight="cost")
    assert eg.single_source_dijkstra(graph, 1, weight=None)[2] == 1
    graph[1][2]["cost"] = 0.25
    assert eg.single_source_dijkstra(graph, 1, weight="cost")[2] == 0.25


def test_dijkstra_does_not_settle_before_checking_hidden_costs(graph):
    graph.add_edge(1, 3, cost=2)
    graph[1][2]["cost"] = 3
    assert eg.single_source_dijkstra(graph, 1, "cost", target=3)[3] == 2
    graph[2][3]["cost"] = -5
    # Early return would report 2. The directed path via 2 actually costs -2.
    for source in (1, 4):
        with pytest.raises(ValueError, match="finite nonnegative"):
            eg.single_source_dijkstra(graph, source, "cost", target=3)
    if graph.is_directed():
        assert eg.single_source_bellman_ford(graph, 1, "cost", 3) == {3: -2}
    else:
        with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
            eg.single_source_bellman_ford(graph, 1, "cost")
    assert eg.single_source_bellman_ford(graph, 4, "cost") == {4: 0}
    graph[2][3]["cost"] = 0
    assert eg.single_source_dijkstra(graph, 1, "cost")[3] == 2
    assert eg.single_source_dijkstra(graph, 1, "other")[3] == 1


@pytest.mark.parametrize("cost", [float("inf"), float("-inf"), float("nan")])
def test_bellman_ford_nonfinite_costs(graph, cost):
    graph[2][3]["cost"] = cost
    with pytest.raises(ValueError, match="finite"):
        eg.single_source_bellman_ford(graph, 1, "cost", target=2)
    assert eg.single_source_bellman_ford(graph, 1, None, target=2) == {2: 1}


def test_bellman_ford_rounds_and_integer_precision(monkeypatch):
    from easygraph.classes._native_graphs import _cpp

    # Exercise the pure Python validator even when the extension is present.
    monkeypatch.delattr(_cpp, "_graph_path_weight_flags", raising=False)
    g = eg.DiGraph()
    g.add_nodes_from(reversed(range(257)))
    g.add_weighted_edges_from((i, i + 1, -1) for i in range(255))
    g.add_edge(255, 256, weight=2**55 + 1)
    assert eg.single_source_bellman_ford(g, 0, target=256) == {256: 2**55 - 254}
    with pytest.raises(ValueError, match="finite nonnegative"):
        eg.single_source_dijkstra(g, 0, target=0)
    g.add_edge(256, 255, weight=-(2**55 + 2))
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        eg.single_source_bellman_ford(g, 0, target=2)
    g[256][255]["weight"] += 1
    assert eg.single_source_bellman_ford(g, 0)[255] == -255


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (np.int8(64), np.int8(64), 128),
        (np.int64(2**62), np.int64(2**62), 2**63),
        (np.uint64(2**63), np.uint64(2**63), 2**64),
        (np.float32(2**24), np.float32(1), 2**24 + 1),
    ],
)
def test_shortest_path_sums_do_not_wrap_at_numpy_storage_width(a, b, expected):
    graph = eg.Graph()
    graph.add_edge(0, 1, cost=a)
    graph.add_edge(1, 2, cost=b)
    with np.errstate(over="raise"):
        assert eg.Dijkstra(graph, 0, "cost")[2] == expected
        assert eg.BellmanFord(graph, 0, "cost")[2] == expected
        assert eg.Floyd(graph, "cost")[0][2] == expected
    assert graph[0][1]["cost"] is a


def test_stable_zero_cost_ties_and_wrapping_distance_buckets():
    g = eg.DiGraph()
    g.add_nodes_from(range(258))
    g.add_weighted_edges_from(
        [
            (0, 5, 255),
            (0, 2, 1),
            (0, 1, 1),
            (0, 6, 5),
            (2, 4, 1),
            (2, 3, 0),
            (1, 6, 0),
            (1, 8, 1),
            (3, 7, 1),
            (3, 5, 1),
            (4, 90, 255),
            (90, 9, 255),
            (6, 1, 0),
        ]
    )
    expected = [
        (0, 0),
        (2, 1),
        (1, 1),
        (3, 1),
        (6, 1),
        (4, 2),
        (8, 2),
        (7, 2),
        (5, 2),
        (90, 257),
        (9, 512),
    ]
    assert list(eg.Dijkstra(g, 0).items()) == expected
    for i, (target, _) in enumerate(expected):
        answer = eg.single_source_dijkstra(g, 0, target=target)
        assert list(answer.items()) == expected[: i + 1]
    g[0][5]["weight"] = 0
    assert list(eg.single_source_dijkstra(g, 0, target=5).items()) == [(0, 0), (5, 0)]
    assert eg.Dijkstra(g, 0)[5] == 0
    g[0][5]["weight"] = -1
    with pytest.raises(ValueError, match="finite nonnegative"):
        eg.Dijkstra(g, 0)


def test_small_reachable_component_does_not_build_whole_graph_index(monkeypatch):
    from easygraph.functions import _host_paths

    g = eg.DiGraph()
    g.add_nodes_from(range(4096))
    g.add_weighted_edges_from((i, i + 1, 2) for i in range(7))
    monkeypatch.setattr(
        _host_paths, "_snapshot", lambda *a, **k: pytest.fail("unnecessary full layout")
    )
    assert eg.single_source_bfs(g, 0) == {i: i for i in range(8)}
    assert eg.Dijkstra(g, 0) == {i: 2 * i for i in range(8)}
    g.add_edge(4094, 4095, weight=-1)
    with pytest.raises(ValueError, match="finite nonnegative"):
        eg.Dijkstra(g, 0)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_bfs_reuses_topology_without_reusing_distances(kind):
    from easygraph.functions._host_paths import _snapshot

    g = kind()
    g.add_nodes_from(range(1024))
    g.add_weighted_edges_from((i, i + 1, 2) for i in range(1023))
    weighted = _snapshot(g, "weight")
    if weighted is None or not hasattr(weighted.view, "ordered_hops"):
        pytest.skip("requires the ordered CPU path view")

    key = np.int64(0)
    distances = eg.single_source_bfs(g, key)
    assert next(iter(distances)) is key
    assert list(distances.items()) == [(i, i) for i in range(1024)]
    assert _snapshot(g, "weight", create=False) is weighted
    assert eg.Dijkstra(g, 0)[1023] == 2046

    g.add_edge(0, 900, weight=0)
    order = [0, 1, 900, 2, 901 if g.is_directed() else 899]
    updated = eg.bfs(g, 0)
    assert list(updated)[:5] == order and updated[900] == 1
    assert eg.bfs(g, 0, target=900) == {0: 0, 1: 1, 900: 1}
    assert distances[900] == 900
    g.remove_edge(0, 900)
    assert eg.bfs(g, 0)[900] == 900


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_wide_bfs_preserves_order_aliases_and_edits(kind):
    from easygraph.functions._host_paths import _snapshot

    g = kind()
    g.add_nodes_from(range(512))
    g.add_weighted_edges_from((0, v, 2) for v in range(510, 0, -1))
    g.add_edge(0, 0, weight=1)
    key = np.int64(0)
    before = eg.single_source_bfs(g, key)
    assert next(iter(before)) is key
    assert list(before.items()) == [(0, 0)] + [(v, 1) for v in range(510, 0, -1)]
    assert eg.Dijkstra(g, 0.0)[1] == 2
    saved = _snapshot(g, "weight", create=False)
    if saved is not None:
        assert saved.index[1.0] == saved.index[True] == saved.index[np.int64(1)] == 1
        assert saved.index[511] == 511
    g.add_edge(1, 511, weight=3)
    assert eg.single_source_bfs(g, 0)[511] == 2
    assert eg.Dijkstra(g, 0)[511] == 5
    assert 511 not in before
    g.remove_node(17)
    g.add_edge(511, 17, weight=4)
    assert eg.single_source_bfs(g, 0)[17] == 3
    assert eg.Dijkstra(g, 0)[17] == 9


def test_numbered_view_checks_every_row_and_label_before_using_integer_ids():
    build = _require_native("_graph_numbered_rows")._graph_numbered_rows
    adj = {0: {1: {}}, 1: {}, 2: {}}
    assert build(adj, (0, 1, 2), None, dict, True) is not None
    for labels in [(0, 2), (0, 2, 1), (0, True, 2), (0, 1 << 90, 2), (0, "1", 2)]:
        assert build(adj, labels, None, dict, True) is None
    for rows in [
        {1: {}, 0: {}, 2: {}},
        {0: {}, 1: [], 2: {}},
        {0: {3: {}}, 1: {}, 2: {}},
    ]:
        assert build(rows, (0, 1, 2), None, dict, True) is None


def test_native_ordered_paths_check_labels_and_bounds():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(getattr(cpp, "_CentralityRows", None), "ordered_lengths"):
        pytest.skip("native path view unavailable")
    from easygraph.functions._host_paths import _snapshot

    g = eg.DiGraph()
    g.add_edge("u", "v", weight=3)
    saved = _snapshot(g, "weight")
    labels, view = saved.labels, saved.view
    assert view.ordered_lengths(labels, 0, 1) == {"u": 0, "v": 3}
    for args in [((), 0, 1), (labels, -1, 0), (labels, 0, 2)]:
        with pytest.raises(ValueError, match="indices"):
            view.ordered_lengths(*args)
    if hasattr(view, "ordered_hops"):
        for label_ids, start in [((), 0), (labels, -1), (labels, 2)]:
            with pytest.raises(ValueError, match="indices"):
                view.ordered_hops(label_ids, start, "u")


def test_distance_and_hops_are_independent_after_a_cost_edit():
    g = eg.DiGraph()
    g.add_nodes_from(range(512))
    g.add_weighted_edges_from((i, i + 1, 2) for i in range(511))
    g.add_edge(0, 99, weight=250)
    hops = eg.single_source_bfs(g, 0)
    costs = eg.Dijkstra(g, 0)
    g[0][99]["weight"] = 3
    assert eg.Dijkstra(g, 0)[99] == 3
    assert eg.single_source_bfs(g, 0) == hops
    assert hops[99] == 1 and costs[99] == 198


def test_floyd_exact_integer_distance():
    g = eg.Graph()
    cost = (1 << 55) + 1
    g.add_edge("a", "b", cost=cost)
    g.add_edge("b", "c", cost=1)
    assert eg.Floyd(g, "cost")["a"]["c"] == cost + 1


@pytest.mark.parametrize("name", ["Graph", "GraphC"])
def test_floyd_preserves_missing_weights_and_checks_cycles(name):
    g = _graph(name, "cpp_Floyd")
    assert eg.Floyd(g) == {}
    g.add_nodes_from(["drop", 42, "a", ("b", 1), "alone"])
    g.remove_node("drop")
    g.add_edge("a", 42)
    g.add_edge(42, ("b", 1), cost=0.5)
    g.add_edge(42, 42, cost=7)
    result = eg.Floyd(g, "cost")
    assert result["a"] == {"a": 0, 42: 1, ("b", 1): 1.5, "alone": np.inf}
    assert eg.Floyd(g, None)["a"][("b", 1)] == 2
    # Rebuild any Python views before checking the underlying graph.
    g.add_node("new")
    assert "cost" not in g["a"][42]
    assert eg.Floyd(g, "cost")[42][42] == 0
    g[42][("b", 1)]["cost"] = -1
    with pytest.raises(ValueError, match="Negative weight cycle"):
        eg.Floyd(g, "cost")
    g[42][("b", 1)]["cost"] = 1
    g[42][42]["cost"] = -1
    with pytest.raises(ValueError, match="Negative weight cycle"):
        eg.Floyd(g, "cost")
    assert eg.Floyd(g, None)[42][42] == 0


def test_dijkstra_returns_only_settled_labels(graph):
    g = type(graph)()
    g.add_edges_from([(0, 1, {"cost": 2}), (0, 2, {"cost": 99}), (1, 2, {"cost": 2})])
    g.add_node(3)
    # Stopping at 1 must not report 99 for 2. The final cost is 4.
    assert eg.single_source_dijkstra(g, 0, "cost", 1) == {0: 0, 1: 2}
    assert eg.single_source_dijkstra(g, 0, "cost")[2] == 4
    for target in (1, 0, 3, None):
        partial = eg.multi_source_dijkstra(g, [0, 1], "cost", target)
        for row, source in enumerate((0, 1)):
            settled = eg.single_source_dijkstra(g, source, "cost", target)
            if g.cflag:
                np.testing.assert_equal(
                    partial[row], [settled.get(v, np.inf) for v in g]
                )
            else:
                assert partial[source] == settled


def test_native_distance_ties_and_mutations(graph):
    g = type(graph)()
    a, b = ("a", 1), 2
    g.add_edge("s", a, cost=1)
    g.add_edge("s", b)
    g.add_edge(a, "t", cost=0)
    g.add_edge(b, "t")
    g.add_edge("s", "s", cost=0)
    for new_cost in (None, 4, 0):
        if new_cost is not None:
            g.adj["s"][a]["cost"] = new_cost
        order = list(g.adj["s"])
        first = next(v for v in order if v != "s")
        if new_cost is None:
            assert list(eg.single_source_dijkstra(g, "s", "cost", first)) == [
                "s",
                first,
            ]
        length = eg.single_source_dijkstra(g, "s", "cost")["t"]
        assert length == (1 if new_cost is None else min(new_cost, 2))
        assert eg.single_source_dijkstra(g, "s", None)["t"] == 2


def test_hop_distance_preserves_public_target_order(graph):
    graph.add_edge(1, 3, weight=8)
    graph.add_edge(1, 5, weight=0)
    graph.add_edge(3, 6)
    for target in (None, 1, 2, 3, 4, 5, 6):
        hops = eg.single_source_bfs(graph, 1, target)
        result = eg.single_source_dijkstra(graph, 1, weight=None, target=target)
        assert list(result.items()) == list(hops.items())
    assert eg.single_source_dijkstra(graph, 1)[3] == 2
    assert eg.single_source_dijkstra(graph, 1)[5] == 0


def test_reciprocal_triangle_with_opposite_signs(graph):
    g = type(graph)()
    center, other, leaf = ("a", 1), 2, "3"
    g.add_weighted_edges_from(
        [(center, other, -1), (center, leaf, 1), (leaf, other, 1), (center, center, 1)]
    )
    if g.is_directed():
        g.add_edge(other, center, weight=1)
    expected = 0.5 if g.is_directed() else 1
    signed = 0 if g.is_directed() else -1
    assert eg.clustering(g, center) == expected
    assert eg.clustering(g, nodes=[center], weight="weight") == {center: signed}
    g[center][other]["weight"] = 1
    assert eg.clustering(g, weight="weight")[center] == expected


def test_small_batches_preserve_every_label_in_order():
    from easygraph.utils.misc import split
    from easygraph.utils.misc import split_len

    assert split_len([]) == []
    assert split_len([1]) == [[1]]
    assert split([1, "2"], 2) == [[1], ["2"]]
    for batch in (range(13), np.arange(13)):
        parts = split_len(batch, 6)
        assert list(map(len, parts)) == [6, 7]
        assert [x for part in parts for x in part] == list(batch)
    for fn in (split, split_len):
        with pytest.raises(ValueError, match="positive"):
            fn([1], 0)


def test_zero_weight_triangle_and_source_type(graph):
    g = type(graph)()
    g.add_weighted_edges_from([(1, 2, 0), (2, 3, 0), (3, 1, 0)])
    assert eg.clustering(g, weight="weight", n_workers=1) == {1: 0, 2: 0, 3: 0}
    assert eg.average_clustering(g, weight="weight") == 0
    assert eg.clustering(g, nodes=1) > 0
    with pytest.raises(ValueError, match="n_workers"):
        eg.clustering(g, n_workers=0)


def test_batch_selector_never_becomes_a_tuple_vertex(graph, monkeypatch):
    graph.add_edge(3, 1)
    pair = (1, 2)
    graph.add_edges_from([(3, pair), (pair, 3), (4, 3), (3, 4)])
    expected = eg.clustering(graph, [1, 2])
    assert eg.clustering(graph, pair) == 0
    assert expected[1] > 0
    for items in (iter([1, 2]), np.array([1, 2]), range(1, 3)):
        assert eg.clustering(graph, items) == expected
    assert eg.eccentricity(graph, pair) == max(
        eg.single_source_bfs(graph, pair).values()
    )
    assert eg.eccentricity(graph, iter([1, 2])) == eg.eccentricity(graph, [1, 2])
    assert eg.average_clustering(graph, iter([1, 2])) == sum(expected.values()) / 2
    for missing in ([9], iter([9]), "missing"):
        with pytest.warns(UserWarning, match="not in the graph") as warnings_seen:
            assert np.isnan(eg.average_clustering(graph, missing, count_zeros=False))
        assert len(warnings_seen) == 1
    if not graph.cflag:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        for container in (list, tuple):
            steps = container([("lcc", {"nodes": iter([1, 2])})])
            assert graph.run(steps).last("lcc") == expected


@pytest.mark.parametrize("kind", ["Graph", "GraphC"])
def test_weighted_eccentricity_and_diameter(kind):
    g = _graph(kind, "cpp_dijkstra_distances", "cpp_bfs_distances", "cpp_eccentricity")
    pair = (1, 2)
    g.add_node("gone")
    g.add_weighted_edges_from([(1, 2, 8), (2, 3, 6), (3, pair, 2)])
    g.remove_node("gone")
    assert eg.diameter(g) == 16
    assert eg.diameter(g, weight=None) == 3
    assert eg.eccentricity(g, pair) == 16
    assert eg.eccentricity(g, range(1, 3)) == {1: 16, 2: 8}
    costs = {pair: {1: 16, 2: 8, 3: 2, pair: 0}}
    assert eg.eccentricity(g, pair, sp=costs) == 16
    with pytest.raises(eg.EasyGraphError, match="No distances"):
        eg.eccentricity(g, 2, sp=costs)
    with pytest.raises(eg.EasyGraphError, match="Unexpected target"):
        eg.eccentricity(g, pair, sp={pair: {1: 16, 2: 8, 3: 2, "x": 0}})
    g[2][3]["weight"] = 0
    assert eg.diameter(g) == 10
    g.add_edge(1, 3, weight=2)
    assert eg.diameter(g) == 4
    g.remove_node(3)
    with pytest.raises(eg.EasyGraphError, match="not connected"):
        eg.diameter(g)


def test_empty_scalar_metrics_are_undefined():
    with pytest.warns(UserWarning, match="No eccentricities"):
        assert np.isnan(eg.diameter(eg.Graph()))
    with pytest.warns(UserWarning, match="No clustering coefficients"):
        assert np.isnan(eg.average_clustering(eg.path_graph(3), count_zeros=False))
    assert eg.average_clustering(eg.path_graph(3), nodes=1) == 0


def test_streamed_native_edges_keep_weights_and_incoming_rows(graph):
    def rows():
        yield "s", "t", 4
        # Reading a cached view midway must not hide the next update.
        assert graph.adj["s"]["t"]["cost"] == 4
        assert len(graph.edges) > 0
        yield "s", "t", 0
        yield "t", "v", 2

    graph.add_weighted_edges_from(rows(), weight="cost", tag=7)
    assert graph["s"]["t"] == {"cost": 0, "tag": 7}
    assert eg.single_source_dijkstra(graph, "s", weight="cost")["v"] == 2
    if graph.is_directed():
        assert graph.pred["t"]["s"]["cost"] == 0
        assert not graph.has_edge("t", "s")
    else:
        assert graph["t"]["s"]["cost"] == 0


def test_native_bfs_uses_public_row_order_after_deletion(graph):
    graph.remove_node(2)
    graph.add_edges_from([(1, 2), (1, 3), (1, "x"), (2, 4), (3, 4), (3, 1)])
    graph.add_edge("x", "x")
    adjacent = graph.adj
    for source in graph:
        if source == 1:
            source = np.int64(1)
        # Independent reference, including traversal order and unreachable nodes.
        queue = [source]
        distances = {source: 0}
        for u in queue:
            for v in adjacent[u]:
                if v not in distances:
                    queue.append(v)
                    distances[v] = distances[u] + 1
        for target in [None, *graph]:
            stop = queue.index(target) + 1 if target in distances else len(queue)
            actual = eg.single_source_bfs(graph, source, target)
            assert list(actual.items()) == [(n, distances[n]) for n in queue[:stop]]
            assert next(iter(actual)) is source


@pytest.mark.parametrize(
    "kind",
    [
        "Graph",
        "DiGraph",
        "MultiGraph",
        "MultiDiGraph",
        "GraphC",
        "DiGraphC",
        "compact",
        "bulk",
    ],
)
def test_missing_endpoint_queries_agree_across_graph_types(kind):
    if kind in ("compact", "bulk"):
        rows = np.array([0, 2, 2, 2], dtype="i4")
        if kind == "bulk":
            cpp = _require_native("cpp_graph_from_csr_arrays")
            g = cpp.cpp_graph_from_csr_arrays(
                rows, np.array([2, 1], dtype="i4"), directed=True
            )
        else:
            g = eg.gpu.from_csr(rows, [1, 2], directed=True)
    else:
        g = _graph(kind)
        g.add_edge(0, 1)
        g.add_edge(0, 2)
    sentinel = object()
    for bad in (None, "1", [], np.array(1), np.array([1, 2])):
        assert not g.has_node(bad)
        for u, v in ((0, bad), (bad, 1)):
            assert not g.has_edge(u, v)
            assert g.number_of_edges(u, v) == 0
            assert g.get_edge_data(u, v, default=sentinel) is sentinel
        for fn in [g.neighbors, g.all_neighbors] + (
            [g.predecessors] if g.is_directed() else []
        ):
            with pytest.warns(UserWarning, match="is not in the graph") as caught:
                assert list(fn(bad)) == []
            assert len(caught) == 1
    assert g.number_of_edges() == 2
    assert g.has_edge(0, np.int64(1)) and g.number_of_edges(0, 1) == 1
    assert g.get_edge_data(0, 1, default=sentinel) is not sentinel
    assert set(g.neighbors(0)) == {1, 2}


def test_single_edge_lookup_is_live_before_and_after_adjacency_is_cached(graph):
    for cost in [3, 4]:
        row = graph.get_edge_data(1, 2)
        row["weight"] = cost
        assert graph.adj[1][2]["weight"] == cost
        assert graph.get_edge_data(1, 2)["weight"] == cost
        if graph.is_directed():
            assert graph.get_edge_data(2, 1) is None
        else:
            assert graph.get_edge_data(2, 1)["weight"] == cost
    before = list(graph)
    with pytest.warns(UserWarning, match="is not in the graph"):
        assert len(graph.ego_subgraph([])) == 0
    assert list(graph) == before


def test_missing_neighbor_requests_are_iterable(graph):
    methods = ["neighbors", "all_neighbors"]
    if graph.is_directed():
        methods += ["successors", "predecessors"]
    for name in methods:
        with pytest.warns(UserWarning, match="Node 42"):
            assert list(getattr(graph, name)(42)) == []
    with pytest.warns(UserWarning, match="Node 42"):
        empty = graph.ego_subgraph(42)
    assert type(empty) is type(graph) and len(empty) == 0
    assert set(graph.ego_subgraph(2)) == {1, 2, 3}
    assert 42 not in graph


def test_same_query_on_compact_and_mutable_inputs():
    g = eg.gpu.from_csr(
        np.array([0, 2, 3, 4, 4, 4], dtype="i4"),
        np.array([1, 2, 3, 3], dtype="i4"),
        np.array([4, 1, 2, 1], dtype="f8"),
    )
    plain = eg.DiGraph()
    plain.add_nodes_from(range(5))
    plain.add_weighted_edges_from([(0, 1, 4), (0, 2, 1), (1, 3, 2), (2, 3, 1)])
    for fn in (
        eg.single_source_bfs,
        eg.single_source_dijkstra,
        eg.single_source_bellman_ford,
    ):
        for target in (0, 2, 4, None):
            assert fn(g, 0, target=target) == fn(plain, 0, target=target)
    for fn in (
        eg.multi_source_bfs,
        eg.multi_source_dijkstra,
        eg.multi_source_bellman_ford,
    ):
        assert fn(g, [0, 1], target=2) == fn(plain, [0, 1], target=2)
    assert eg.connected_component_of_node(g, 0) == {0, 1, 2, 3}
    for fn in (eg.single_source_bfs, eg.BFS, "single_source_bfs"):
        result = g.run(fn, source=0)
        np.testing.assert_equal(result.last("bfs"), [0, 1, 1, 2, -1])


@pytest.mark.parametrize(
    "name,key", [("bc", "sources"), ("closeness", "sources"), ("ego_metrics", "nodes")]
)
def test_workflow_rejects_invalid_rows_before_starting(monkeypatch, name, key):
    from easygraph.gpu import _cooperative

    def unexpected(*args, **kwargs):
        pytest.fail("partial workflow ran before all labels were checked")

    monkeypatch.setattr(_cooperative, "dispatch", unexpected)
    with pytest.raises(ValueError, match="Node 9"):
        eg.gpu.run(eg.path_graph(4), ["pr", (name, {key: [2, 9]})])


@pytest.mark.parametrize("node", [9, "absent"])
def test_workflow_checks_whole_scalar_labels(node):
    with pytest.raises(ValueError, match=f"Node {node!r} for lcc is not in graph 0"):
        eg.gpu.run(eg.path_graph(4), [("lcc", {"nodes": node})], dry_run=True)


@pytest.mark.gpu
def test_missing_and_mixed_sources_during_gpu_use():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires one CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires the CUDA driver")
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 2), (1, 2, 3), (2, 3, 1)])
    with eg.gpu.use(devices=[0]):
        with pytest.warns(UserWarning, match="Source node 4"):
            assert eg.single_source_bfs(graph, 4, target=4) == {}
        assert eg.single_source_bfs(graph, 0)[3] == 3
        assert eg.gpu.last_execution()["backend"] == "cooperative"
        for fn in (eg.multi_source_dijkstra, eg.multi_source_bellman_ford):
            with pytest.warns(UserWarning, match="Source node 4"):
                result = fn(graph, iter([0, 4, 1]))
            assert result[0][3] == 6 and result[4] == {} and result[1][3] == 4
            assert eg.gpu.last_execution()["backend"] == "cooperative"
        graph[0][1]["weight"] = -1
        with pytest.raises(ValueError, match="finite nonnegative"):
            eg.single_source_dijkstra(graph, 0)
        assert eg.single_source_bellman_ford(graph, 0)[3] == 3
        graph[0][1]["weight"] = 2
        assert eg.single_source_dijkstra(graph, 0)[3] == 6
        graph[2][3]["weight"] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            eg.single_source_bellman_ford(graph, 0, target=1)
        graph[2][3]["weight"] = 1
        results = eg.multi_source_bellman_ford(graph, [1, 0, 1])
        assert list(results) == [1, 0]
        assert results[0][3] == 6 and results[1][3] == 4


def test_node_iterator_reads_only_as_far_as_requested(graph):
    consumed = []

    def requests():
        for label in (9, 2, [], 2, 1):
            consumed.append(label)
            yield label
        raise RuntimeError("broken input")

    items = graph.nbunch_iter(requests())
    assert not consumed
    assert next(items) == 2
    assert consumed == [9, 2]
    assert next(items) == 2 and next(items) == 1
    with pytest.raises(RuntimeError, match="broken input"):
        next(items)


def test_node_iterator_treats_labels_as_whole_values(graph):
    graph.add_node("a")
    graph.add_node((1, 2))
    assert list(graph.nbunch_iter()) == list(graph)
    assert list(graph.nbunch_iter((1, 2))) == [(1, 2)]
    assert list(graph.nbunch_iter(["a", "bad", "a"])) == ["a", "a"]
    for key in (99, "a1", b"a1", np.array(9)):
        with pytest.warns(UserWarning, match="not in the graph") as caught:
            assert list(graph.nbunch_iter(key)) == []
        assert len(caught) == 1


def test_node_iterator_keeps_compact_ids_distinct():
    g = eg.gpu.from_csr([0, 1, 1], [1])
    assert list(g.nbunch_iter(nodes=[1, [], "1", 0, 1])) == [1, 0, 1]
    with pytest.warns(UserWarning, match="Node 2"):
        assert list(g.nbunch_iter(2)) == []
