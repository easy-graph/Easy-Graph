"""Host path calls keep their roots, partial results and label order."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg


@pytest.fixture(params=("python", "native"))
def convert(request):
    if request.param == "python":
        return lambda graph: graph
    extension = pytest.importorskip("cpp_easygraph")
    if not hasattr(extension, "cpp_Prim") or not hasattr(extension, "cpp_Kruskal"):
        pytest.skip("full native path extension required")
    return lambda graph: graph.cpp()


def _edges(tree):
    return {
        frozenset((u, v)): w
        for u, neighbors in tree.items()
        for v, w in neighbors.items()
    }


def test_spanning_costs_survive_noncontiguous_ids_and_negative_loops(convert):
    graph = eg.Graph()
    graph.add_nodes(["a", "drop", 41, "b", 0])
    graph.add_edge("a", "a", cost=-9)
    graph.add_edge(41, "b", cost=-2)
    graph.add_edge("a", 41, cost=5)
    graph.add_edge("a", 0)
    graph.add_edge("b", 0, cost=2)
    graph.add_edge("a", "b", cost=8)
    graph = convert(graph)
    graph.remove_node("drop")
    expected = {
        frozenset((41, "b")): -2,
        frozenset(("a", 0)): 1,
        frozenset(("b", 0)): 2,
    }
    for algorithm in (eg.Prim, eg.Kruskal):
        result = algorithm(graph, weight="cost")
        assert set(result) == {"a", 41, "b", 0}
        assert _edges(result) == expected
        assert result == algorithm(graph, weight="cost")


def test_spanning_edges_keep_the_legacy_first_component_rule(convert):
    graph = eg.Graph()
    graph.add_nodes(["a", "b", "c", "d", "z"])
    graph.add_edges([("a", "b"), ("c", "d")])
    graph = convert(graph)
    forest = eg.Kruskal(graph)
    assert set(forest) == {"a", "b", "c", "d", "z"}
    assert _edges(forest) == {frozenset("ab"): 1, frozenset("cd"): 1}
    tree = eg.Prim(graph)
    root = next(iter(tree))
    assert set(tree) == set(forest)
    assert _edges(tree) == {k: v for k, v in _edges(forest).items() if root in k}
    for algorithm in (eg.Prim, eg.Kruskal):
        assert algorithm(convert(eg.Graph())) == {}


def test_spanning_equal_cost_order_with_mixed_label_types():
    graph = eg.Graph()
    graph.add_nodes(["r", 2, "x", 0])
    graph.add_edges([("r", "x"), ("r", 2), (2, 0), ("x", 0)])
    prim = eg.Prim(graph)
    assert list(prim["r"]) == [2, "x"]
    assert prim[2] == {0: 1}
    kruskal = eg.Kruskal(graph)
    assert list(kruskal["r"]) == ["x", 2]
    assert kruskal[2] == {0: 1}


def test_spanning_tree_copies_attributes_from_selected_edges(monkeypatch):
    from easygraph.functions.path import mst
    from easygraph.utils import gpu_eggpu_backend as backend

    graph = eg.Graph(name="source")
    graph.add_node(("isolated", 1), tag="node")
    graph.add_edge("a", 3, tag="edge")
    graph.add_edge(3, 4, cost=np.int64(2))
    graph.add_edge(4, "a", cost=2)
    selected = [("a", 3, 1.0), (3, 4, 2.0)]
    numeric = eg.Graph()
    numeric.add_weighted_edges_from(selected, weight="cost")
    monkeypatch.setattr(mst, "gpu_runtime_enabled", lambda: True)
    monkeypatch.setattr(backend, "eggpu_backend_enabled", lambda: True)
    monkeypatch.setattr(
        backend, "minimum_spanning_tree_edges", lambda G, weight: selected
    )
    for result in (numeric, None):
        monkeypatch.setattr(backend, "minimum_spanning_tree", lambda G, weight: result)
        tree = mst.minimum_spanning_tree(graph, weight="cost")
        assert tree.graph == graph.graph and tree.nodes == graph.nodes
        assert list(tree) == list(graph)
        assert tree["a"][3] == {"tag": "edge"}
        assert 4 not in tree["a"]
        assert type(tree[3][4]["cost"]) is np.int64
        tree["a"][3]["tag"] = "edited"
        assert graph["a"][3]["tag"] == "edge"


def test_bfs_preserves_order_through_the_first_target_and_validates_root():
    graph = eg.Graph()
    graph.add_edges([(3, "a"), (3, 2), ("a", 2), ("a", 8), (2, 8), (2, "tail")])
    assert list(eg.single_source_bfs(graph, 3, target=8).items()) == [
        (3, 0),
        ("a", 1),
        (2, 1),
        (8, 2),
    ]
    assert eg.single_source_bfs(graph, 3, target=3) == {3: 0}
    assert dict(eg.single_source_bfs(graph, 3))["tail"] == 2
    with pytest.warns(UserWarning, match="Source node 'absent' is not in the graph"):
        assert eg.single_source_bfs(graph, "absent", target="absent") == {}


def test_callbacks_keep_partial_rows_and_check_hidden_edges(convert):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 2), (0, 2, 10), (1, 2, 3), (2, 0, 4)])
    graph = convert(graph)

    def price(u, v, data):
        return data["weight"] + u

    assert eg.average_shortest_path_length(graph, price) == 6
    if graph.cflag:
        np.testing.assert_equal(
            eg.multi_source_dijkstra(graph, None, price),
            [[0, 2, 6], [10, 0, 4], [6, 8, 0]],
        )
    with pytest.raises(ValueError, match="method"):
        eg.average_shortest_path_length(graph, method="unknown")
    for query in (eg.multi_source_dijkstra, eg.multi_source_bellman_ford):
        with pytest.warns(UserWarning, match="Source node 'x'") as caught:
            rows = query(graph, iter([0, "x", 0, 1]), price, target=1)
        assert len(caught) == 1
        if graph.cflag and query is eg.multi_source_dijkstra:
            first = [0, 2, np.inf]
            np.testing.assert_equal(
                rows, [first, [np.nan] * 3, first, [np.inf, 0, np.inf]]
            )
        else:
            assert list(rows) == [0, "x", 1]
            first = {0: 0, 1: 2} if query is eg.multi_source_dijkstra else {1: 2}
            assert rows == {0: first, "x": {}, 1: {1: 0}}
        with pytest.raises(ValueError, match="finite"):
            query(graph, [0], lambda u, v, d: np.nan if u == 2 else 1, target=1)
    with pytest.raises(ValueError, match="finite nonnegative"):
        eg.single_source_dijkstra(graph, 0, lambda u, v, d: -1 if u == 2 else 1, 1)


def test_reachable_negative_cycles_after_a_large_prefix():
    graph = eg.Graph()
    graph.add_weighted_edges_from([(0, 1, 1e20), (1, 2, -1)])
    graph.add_node("isolated")
    for query in (
        lambda: eg.BellmanFord(graph, 0),
        lambda: eg.single_source_bellman_ford(graph, 0, target=0),
        lambda: eg.multi_source_bellman_ford(graph, ["isolated", 0], target=1),
    ):
        with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
            query()
    assert eg.BellmanFord(graph, "isolated") == {"isolated": 0}
    assert eg.BellmanFord(graph, 0, None) == {0: 0, 1: 1, 2: 2}
    assert eg.BellmanFord(graph, 0, lambda u, v, d: -1 if u < v else 2)[2] == -2

    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 1e20), (1, 2, -2), (2, 1, 2)])
    assert eg.single_source_bellman_ford(graph, 0, target=2) == {2: 1e20}
    graph[2][1]["weight"] = 1
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        eg.BellmanFord(graph, 0)
    graph.remove_edge(2, 1)
    graph.add_edge(1, 1, weight=-1)
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        eg.BellmanFord(graph, 0)

    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, -1), (1, 2, 1e20), (2, 3, -1e20)])
    assert eg.Floyd(graph)[0][3] == eg.BellmanFord(graph, 0)[3] == -1


def test_floyd_rounded_cycle(convert):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 1e20), (1, 2, -1), (2, 0, -1e20)])
    with pytest.raises(ValueError, match="Negative weight cycle"):
        eg.Floyd(convert(graph))
    graph[1][2]["weight"] = 0
    assert all(row[u] == 0 for u, row in eg.Floyd(convert(graph)).items())
    # Each edge of this positive cycle occurs in three of six ordered paths.
    graph[1][2]["weight"] = 1
    for method in ("bellman-ford", "floyd-warshall"):
        assert eg.average_shortest_path_length(convert(graph), "weight", method) == 0.5


@pytest.mark.parametrize("weight", ["weight", lambda u, v, data: data["weight"]])
def test_float_subclass_keeps_small_signed_costs(weight):
    class Cost(float):
        pass

    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, Cost(1e20)), (1, 2, -2), (2, 1, 1)])
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        eg.BellmanFord(graph, 0, weight)
    graph.remove_edge(2, 1)
    graph.add_edge(2, 3, weight=Cost(-1e20))
    assert eg.Floyd(graph, weight)[0][3] == eg.BellmanFord(graph, 0, weight)[3] == -2


def test_bellman_ford_only_rechecks_reachable_signed_paths():
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, float(2**53)), (1, 2, 1), (2, 3, 1)])
    before = eg.BellmanFord(graph, 0)
    graph.add_edge(4, 5, weight=-1)
    assert eg.BellmanFord(graph, 0) == before
    # Once a negative edge is reachable, the earlier low bits matter again.
    graph.add_edge(3, 4, weight=-float(2**53))
    assert eg.BellmanFord(graph, 0)[5] == 1


def test_signed_distances_preserve_user_fractions():
    graph = eg.DiGraph()
    exact = Fraction(2**53 + 1)
    graph.add_weighted_edges_from(
        [(0, 1, exact), (1, 2, 1), (0, 3, -1.0), (3, 4, 1e20)]
    )
    for row in (eg.BellmanFord(graph, 0), eg.Floyd(graph)[0]):
        assert type(row[1]) is Fraction and row[1] == exact
        assert type(row[2]) is Fraction and row[2] == exact + 1
        assert type(row[4]) is float and row[4] == 1e20


def test_floyd_average_keeps_small_terms_across_rows(convert):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from(
        (u, v, 0) for u in range(6) for v in range(6) if u != v
    )
    graph = convert(graph)
    order = list(eg.Floyd(graph))
    for u in order[:3]:
        for v in order[3:]:
            graph[u][v]["weight"] = 2**50
            graph[v][u]["weight"] = 1 - 2**50
    # Each of the nine cross-group round trips costs exactly one.
    assert eg.average_shortest_path_length(graph, "weight", "floyd-warshall") == 9 / 30


def test_finite_average_when_distance_sum_overflows(convert):
    graph = eg.Graph()
    graph.add_weighted_edges_from([(0, 1, 1e308), (1, 2, 1e308), (2, 0, 1e308)])
    graph = convert(graph)
    for method in ("bellman-ford", "floyd-warshall"):
        assert eg.average_shortest_path_length(graph, "weight", method) == 1e308


def test_overflowing_prefix_can_reach_a_negative_edge(convert):
    graph = eg.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 1e308), (1, 2, 1e308), (2, 0, -1e308)])
    graph = convert(graph)
    # Every edge contributes three times, including the two-edge path from 0.
    for method in ("bellman-ford", "floyd-warshall"):
        assert eg.average_shortest_path_length(graph, "weight", method) == 5e307


def test_sparse_cycle_reuses_checks_and_declined_topology(monkeypatch):
    from scipy.sparse import csr_matrix

    from easygraph.classes import _native_graphs
    from easygraph.functions._host_paths import _snapshot
    from easygraph.utils.convert_to_matrix import from_scipy_sparse_matrix

    ids = np.arange(512)
    cycle = csr_matrix((np.full(512, 2, np.float32), (ids, (ids + 1) % 512)))
    graph = from_scipy_sparse_matrix(cycle, create_using=eg.DiGraph)
    probes = []
    backend = SimpleNamespace(
        _graph_path_weight_flags=lambda *a: probes.append("weights"),
        _graph_numbered_rows=lambda *a: probes.append("numbered"),
        _graph_centrality_view=lambda *a: probes.append("indexed"),
    )
    monkeypatch.setattr(_native_graphs, "_cpp", backend)
    assert _snapshot(graph, None, create=False) is None
    sources = [0, 1, 1, 2]
    for step, query in (
        (1, eg.multi_source_bfs),
        (2, eg.multi_source_dijkstra),
        (2, eg.multi_source_bellman_ford),
        (1, eg.multi_source_bfs),
    ):
        rows = query(graph, sources)
        assert list(rows) == [0, 1, 2]
        for s, row in rows.items():
            assert list(row.items()) == [((s + i) % 512, step * i) for i in range(512)]
    assert probes == ["numbered", "indexed", "weights"]
    graph[0][1]["weight"] = np.float32(7)
    assert eg.Dijkstra(graph, 0)[2] == 9
    assert eg.bfs(graph, 0)[2] == 2
    assert probes[3:] == ["weights", "numbered", "indexed"]
    # A declined topology must not mask a subsequently prepared weighted view.
    backend._graph_centrality_view = lambda *a: object()
    saved = _snapshot(graph, "weight")
    assert saved is not None
    assert _snapshot(graph, None, topology_only=True) is saved


def test_batch_checks_only_reuse_tracked_immutable_weights(monkeypatch):
    from easygraph.classes import _native_graphs

    class CustomWeight(np.float32):
        pass

    scans = []
    backend = SimpleNamespace(_graph_path_weight_flags=lambda *a: scans.append(1))
    monkeypatch.setattr(_native_graphs, "_cpp", backend)
    for query in (eg.multi_source_dijkstra, eg.multi_source_bellman_ford):
        graph = eg.DiGraph()
        graph.add_nodes_from(range(1002))
        graph.add_edge(1000, 1001, weight=np.int8(1))
        scans.clear()
        assert query(graph, []) == {} and not scans
        assert query(graph, range(1000)) == {i: {i: 0} for i in range(1000)}
        assert len(scans) == 1
        graph[1000][1001]["weight"] = np.uint64(2**63 + 1)
        assert query(graph, [1000])[1000][1001] == 2**63 + 1
        assert len(scans) == 2
        mutable = np.array(1)
        graph[1000][1001]["weight"] = mutable
        assert query(graph, [1000])[1000][1001] == 1
        mutable[...] = 5
        assert query(graph, [1000])[1000][1001] == 5
        graph[1000][1001]["weight"] = CustomWeight(3)
        assert query(graph, [1000, 1001])[1000][1001] == 3
        assert len(scans) == 6
