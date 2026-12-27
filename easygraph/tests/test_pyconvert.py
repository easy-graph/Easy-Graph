"""Conversion contracts for ordered, weighted graphs."""

import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import easygraph as eg

from easygraph._state_tracking import subscribe


def test_array_constructor_stays_lazy():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
import numpy as np
import easygraph as eg
graph = eg.Graph(np.array([[2, 7], [7, 0]]))
assert graph[1][0]["weight"] == 7 and graph[0][0]["weight"] == 2
assert "easygraph._legacy_exports" not in sys.modules
""",
        ],
        check=True,
    )


def test_induced_matrix_order_and_validation():
    path = sp.csr_matrix([[0, 1, 0], [0, 0, 2], [0, 0, 3]])
    for g in (eg.DiGraph(path), eg.gpu.from_csr(path)):
        for export in (eg.to_numpy_array, eg.to_scipy_sparse_array):
            result = export(g, nodelist=iter([1, 0]))
            if sp.issparse(result):
                result = result.toarray()
            np.testing.assert_array_equal(result, [[0, 0], [1, 0]])
            with pytest.raises(eg.EasyGraphError, match="duplicates"):
                export(g, [0, 0, 2])
            with pytest.raises(eg.EasyGraphError, match="Node 9"):
                export(g, [0, 1, 9])


def test_weight_selection_and_single_coo_loop():
    g = eg.Graph()
    g.add_edge("x", "x", weight=2, cost=7)
    g.add_edge("x", "y", weight=4, cost=6)
    g.add_edge("y", "y", weight=3)
    g["x"]["x"][None] = 100
    for key, expected in (
        ("cost", [[7, 6], [6, 1]]),
        ("weight", [[2, 4], [4, 3]]),
        (None, [[1, 1], [1, 1]]),
    ):
        np.testing.assert_array_equal(eg.to_numpy_array(g, weight=key), expected)
        matrix = eg.to_scipy_sparse_matrix(g, weight=key)
        np.testing.assert_array_equal(matrix.toarray(), expected)
    coo = eg.to_scipy_sparse_array(g, format="coo")
    assert coo.nnz == 4 and eg.Graph(coo)[0][0] == {"weight": 2}
    costs = eg.to_scipy_sparse_array(g, weight="cost")
    for h in (
        eg.from_scipy_sparse_matrix(costs, edge_attribute="cost"),
        eg.from_numpy_array(costs.toarray(), edge_attribute="cost"),
    ):
        assert h[0][0] == {"cost": 7} and h[1][0] == {"cost": 6}


def test_compound_fields_with_reversed_offsets():
    dtype = np.dtype(
        {"names": ["cost", "weight"], "formats": ["i8", "f8"], "offsets": [8, 0]}
    )
    g = eg.Graph(np.array([[(7, 2.5)]], dtype=dtype))
    assert g[0][0] == {"cost": 7, "weight": 2.5}


@pytest.mark.parametrize("kind", [eg.MultiGraph, eg.MultiDiGraph])
def test_keyed_edges_and_integer_counts(kind):
    g = kind()
    for key, w in (("first", 2), ("second", 3)):
        g.add_edge(0, 1, key=key, weight=w)
        g.add_edge(1, 1, key=key, weight=w)
    g.add_node("alone")
    expected = [[0, 5], [0 if g.is_directed() else 5, 5]]
    matrix = eg.to_scipy_sparse_matrix(g, [0, 1])
    np.testing.assert_array_equal(matrix.toarray(), expected)
    np.testing.assert_array_equal(eg.to_numpy_array(g, [0, 1]), expected)
    for reduce, value in ((min, 2), (max, 3)):
        dense = eg.to_numpy_array(g, multigraph_weight=reduce, nonedge=-1)
        assert dense[0, 1] == dense[1, 1] == value and dense[2, 2] == -1
    counts = eg.to_scipy_sparse_array(g, weight=None)
    for convert, values in (
        (eg.from_scipy_sparse_matrix, counts),
        (eg.from_numpy_array, counts.toarray()),
    ):
        h = convert(
            values, parallel_edges=True, create_using=kind, edge_attribute="cost"
        )
        assert h.number_of_edges() == 4 and not h[2]
        assert h[0][1] == h[1][1] == {0: {"weight": 1}, 1: {"weight": 1}}


def test_duplicate_coordinates_keep_order_and_do_not_mutate_input():
    values = np.array([2, 4, 3, -4, 0], dtype=np.int16)
    columns = np.array([2, 1, 2, 1, 0])
    for a in (
        sp.coo_matrix((values, ([0] * 5, columns)), shape=(3, 3)),
        sp.csr_matrix((values, columns, [0, 5, 5, 5]), shape=(3, 3)),
    ):
        g = eg.from_scipy_sparse_matrix(
            a, create_using=eg.DiGraph, edge_attribute="cost"
        )
        assert list(g[0]) == [2, 1, 0]
        assert [g[0][i]["cost"] for i in g[0]] == [5, 0, 0]
        assert type(g[0][2]["cost"]) is np.int16
        assert g.pred[2][0] is g[0][2]
        h = eg.from_scipy_sparse_matrix(
            a, create_using=eg.MultiGraph, edge_attribute="cost"
        )
        assert h[0][2] == {0: {"cost": 2}, 1: {"cost": 3}}
        np.testing.assert_array_equal(a.data, [2, 4, 3, -4, 0])
        np.testing.assert_array_equal(a.tocoo().col, [2, 1, 2, 1, 0])


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_reusing_a_graph_clears_warm_state_in_place(kind):
    for convert, matrix in (
        (eg.from_numpy_array, np.zeros((1, 1))),
        (eg.from_scipy_sparse_matrix, sp.csr_matrix((1, 1))),
    ):
        g = kind(name="old")
        g.add_edge(0, 8, weight=2)
        g.add_edge(8, 8)
        assert g.degree()[8] == 4 and g.node_index[8] == 1
        events = []

        def changed(graph, generation, *_):
            events.append((generation, tuple(graph)))

        before = g._mutation_generation
        unsubscribe = subscribe(g, changed)
        try:
            assert convert(matrix, create_using=g) is g
        finally:
            unsubscribe()
        assert events[-1] == (g._mutation_generation, (0,))
        assert g._mutation_generation > before and g.graph == {}
        assert g.node_index == {0: 0} and g.degree() == {0: 0}
        assert g.adj == {0: {}} and not g.edges
        if g.is_directed():
            assert g.pred == {0: {}}
        else:
            assert not g.extra_selfloop and not g._raw_selfloop_dict


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_csr_across_batches_keeps_live_reverse_edges(kind):
    n = 4100
    weights = np.arange(n, dtype=np.float32)
    columns = np.arange(n)
    columns[-1] = 0
    a = sp.csr_array((weights, columns, [0, n - 1] + [n] * (n - 1)), shape=(n, n))
    g = eg.from_scipy_sparse_matrix(a, create_using=kind, edge_attribute="cost")
    assert list(g[0]) == list(range(n - 1)) and not g[n - 1]
    assert g[0][0] == {"cost": 0} and g[1][0] == {"cost": n - 1}
    assert g[0][1]["cost"] == (1 if g.is_directed() else n - 1)
    edge = g[0][4096]
    assert type(edge["cost"]) is np.float32 and edge["cost"] == 4096
    assert (g.pred if g.is_directed() else g.adj)[4096][0] is edge
    before = g.degree("cost")[0]
    edge["cost"] += 2
    assert g.degree("cost")[0] == before + 2


def test_observed_csr_publishes_each_edge():
    g = eg.DiGraph()
    seen = []

    def observe(graph, *_):
        if 0 in graph:
            seen.append(tuple(graph[0]))

    unsubscribe = subscribe(g, observe)
    try:
        eg.from_scipy_sparse_matrix(sp.csr_matrix([[2, 3], [0, 0]]), create_using=g)
    finally:
        unsubscribe()
    assert (0,) in seen and seen[-1] == (0, 1)


def test_undirected_neighbor_lists_cancel_only_matching_occurrences():
    for left, right, count in ((0, 1, 1), (1, 1, 1), (2, 2, 2), (1, 3, 3)):
        rows = {0: [1] * left, 1: [0] * right + [1, 1], 2: []}
        for data in (rows, dict(reversed(list(rows.items())))):
            g = eg.MultiGraph(data)
            assert list(g) == list(data) and not g[2]
            assert len(g[0][1]) == count and len(g[1][1]) == 2
            assert g[0][1] is g[1][0]
    keyed = eg.MultiGraph({0: {1: {"a": {}}}, 1: {0: {"a": {}, "b": {}}}})
    assert list(keyed[0][1]) == ["a", "b"]


def test_class_conversion_keeps_attributes_and_insertion_hooks():
    class Target(eg.DiGraph):
        def add_node(self, node, **attrs):
            super().add_node(node, inserted=True, **attrs)

    g = eg.Graph(name="example")
    g.add_node("alone", id=42)
    g.add_node("a", id=5, color="red")
    g.add_edge("a", "b", cost=7)
    h = eg.convert_graph_class(g, eg.DiGraph)
    assert h.graph == g.graph and h.nodes == g.nodes and list(h) == list(g)
    assert h.edges == [("a", "b", {"cost": 7})]
    h.nodes["a"]["color"] = "blue"
    h["a"]["b"]["cost"] = 3
    assert g.nodes["a"]["color"] == "red" and g["a"]["b"]["cost"] == 7
    custom = eg.convert_graph_class(g, Target)
    assert custom.nodes["alone"] == {"id": 42, "inserted": True}


def test_degree_ordering_keeps_old_labels_and_parallel_keys():
    g = eg.MultiDiGraph()
    g.add_nodes_from(["xy", 4, "ab", 1])
    g.add_edge(4, "xy", key="a", weight=3)
    g.add_edge(4, "xy", key="b", weight=1)
    g.add_edge(1, 4, weight=4)
    g.add_edge("xy", 4, weight=0)
    for order, labels in (
        ("increasing degree", ["ab", "xy", 1, 4]),
        ("decreasing degree", [4, "xy", 1, "ab"]),
    ):
        h = eg.convert_node_labels_to_integers(g, 8, order, "old")
        assert [h.nodes[i]["old"] for i in range(8, 12)] == labels
        assert h[8 + labels.index(4)][9] == {"a": {"weight": 3}, "b": {"weight": 1}}
        assert [h.nodes[i]["old"] for i in h.pred[8 + labels.index(4)]] == [1, "xy"]
    assert g.nodes["xy"] == {}
