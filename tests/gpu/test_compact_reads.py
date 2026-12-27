"""The compact graph supports ordinary queries without materializing all edges."""

import numpy as np
import pytest

import easygraph as eg


def test_weighted_size_counts_extreme_undirected_weights_once():
    tiny = np.nextafter(0.0, 1.0)
    large = np.finfo(float).max
    loop = eg.gpu.from_csr([0, 1], [0], [tiny], directed=False)
    edge = eg.gpu.from_csr([0, 1, 2], [1, 0], [large, large], directed=False)
    assert loop.size("weight") == tiny
    assert edge.size("weight") == large


@pytest.mark.parametrize("dtype", ["u1", "u8", "f4"])
def test_degrees_with_empty_rows_and_a_hub_larger_than_a_block(monkeypatch, dtype):
    from easygraph.gpu import _csr_metrics

    monkeypatch.setattr(_csr_metrics, "_DEGREE_BLOCK", 3)
    ptr = [0, 0, 5, 5, 5, 5, 5, 7, 7, 8]
    indices = [0, 1, 2, 6, 8, 0, 6, 6]
    values = np.array([0, 255, 254, 1, 2, 3, 7, 8], dtype)
    if dtype == "f4":
        values /= 4
    graph = eg.gpu.from_csr(ptr, indices, values, directed=True)
    for change in (None, 2.5):
        if change is not None:
            graph.update_weights([(1, 2, change)])
            values = values.astype(float)
            values[2] = change
        incoming = np.bincount(indices, weights=values, minlength=len(graph))
        outgoing = [sum(map(float, values[i:j])) for i, j in zip(ptr, ptr[1:])]
        np.testing.assert_equal(graph.degree_values("weight", incoming=False), outgoing)
        np.testing.assert_equal(graph.degree_values("weight", outgoing=False), incoming)
        np.testing.assert_equal(graph.degree_values("weight"), incoming + outgoing)
        assert graph.size("weight") == sum(outgoing)


def _graph(directed, dtype):
    # Two leaves, a triangle, a loop and an isolate, with an explicit zero.
    edges = [(0, 0, 7), (0, 1, 0), (0, 2, 3), (1, 2, 4), (2, 3, 9), (4, 2, 2)]
    ordinary = (eg.DiGraph if directed else eg.Graph)()
    ordinary.add_nodes_from(range(6))
    for u, v, w in edges:
        ordinary.add_edge(u, v, **({"weight": w} if dtype else {}))
    row, col, values = [0], [], []
    for u in ordinary:
        for v, data in sorted(ordinary.adj[u].items()):
            col.append(v)
            values.append(data.get("weight", 1))
        row.append(len(col))
    weights = np.array(values, dtype) if dtype else None
    return ordinary, eg.gpu.from_csr(row, col, weights, directed=directed)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("dtype", [None, "u1", "u8", "f4"])
def test_compact_reads_match_an_ordinary_graph_after_updates(directed, dtype):
    ref, graph = _graph(directed, dtype)
    for cost in (None, 10, 0.5):
        if cost is not None:
            graph.update_weights([(0, 1, cost)])
            ref.add_edge(0, 1, weight=cost)
        for weight in ("weight", None):
            assert graph.degree(weight) == ref.degree(weight)
            assert graph.size(weight) == ref.size(weight)
            assert eg.average_clustering(graph, weight=weight) == pytest.approx(
                eg.average_clustering(ref, weight=weight)
            )
            if directed:
                assert graph.in_degree(weight) == ref.in_degree(weight)
                assert graph.out_degree(weight) == ref.out_degree(weight)
        assert eg.degree_centrality(graph) == eg.degree_centrality(ref)
        assert eg.ego_betweenness(graph, 2) == eg.ego_betweenness(ref, 2)
        if directed:
            assert dict(graph.pred[1][0]) == dict(ref.pred[1][0])
            assert sorted(graph.all_neighbors(2)) == sorted(ref.all_neighbors(2))
            assert eg.in_degree_centrality(graph) == eg.in_degree_centrality(ref)
            assert eg.out_degree_centrality(graph) == eg.out_degree_centrality(ref)
        else:
            assert not eg.is_connected(graph)
            assert eg.number_connected_components(graph) == 2
            assert eg.has_bridges(graph)
            assert set(eg.bridges(graph)) == set(eg.bridges(ref))
        assert (
            graph.number_of_edges() == len(list(graph.edges)) == ref.number_of_edges()
        )


def test_compact_accessors_protect_storage_and_keep_conversions_independent():
    ref, graph = _graph(True, "u1")
    assert graph._reverse is None
    assert graph.in_degree() == ref.in_degree()
    with pytest.warns(UserWarning, match="Node 9") as caught:
        assert list(graph.all_neighbors(9)) == []
    assert len(caught) == 1 and graph._reverse is None
    adj = graph.adj
    assert np.shares_memory(adj.col, graph._col)
    assert np.shares_memory(adj.costs, graph._weight)
    with pytest.raises(TypeError):
        graph[0][1]["weight"] = 4
    for column in (adj.row, adj.col, adj.costs, graph.pred.costs):
        with pytest.raises(ValueError):
            column.setflags(write=True)
    copy = eg.DiGraph(graph)
    assert list(copy) == list(ref) and copy.degree() == ref.degree()
    copy.add_edge(0, 1, weight=17)
    assert graph[0][1]["weight"] == 0


def test_compact_to_networkx_preserves_isolates_and_edge_attributes():
    pytest.importorskip("networkx")
    _, graph = _graph(False, "u1")
    other = eg.to_networkx(graph)
    assert len(other) == 6 and not other[5] and other[0][1]["weight"] == 0
    other[0][1]["weight"] = 6
    assert graph[0][1]["weight"] == 0


@pytest.mark.parametrize("size", [0, 1, 9])
def test_components_include_empty_rows_and_trailing_isolates(size):
    graph = eg.gpu.from_csr([0] * (size + 1), [], directed=False)
    assert eg.number_connected_components(graph) == size
    assert graph.degree() == dict.fromkeys(range(size), 0)
    if size:
        assert eg.is_connected(graph) == (size == 1)
