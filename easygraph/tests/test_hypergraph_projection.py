"""Behavior of graph, HyperGCN and nearest-neighbor projections."""

import pytest

import easygraph as eg


torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "feat", [torch.ones(1, requires_grad=True) * 2, memoryview(b"x")]
)
def test_append_graph_ignores_edge_features(feat):
    graph = eg.Graph()
    graph.add_edge("a", "b", weight=3, feat=feat)
    graph.add_edge("b", "c")
    h = eg.Hypergraph(3)
    h.add_hyperedges_from_graph(graph)
    assert h.e == ([(0, 1), (1, 2)], [3, 1], [{}, {}])


def test_hypergcn_copy_after_attribute_edits(monkeypatch):
    monkeypatch.setattr(torch, "rand", torch.ones)
    h = eg.Hypergraph(2, e_list=[[0, 1]])
    graph = eg.Hypergraph.from_hypergraph_hypergcn(h, torch.tensor([[0.0], [1.0]]))
    graph[0][1][7] = "tag"
    graph[0][1]["edge_attr"] = {"color": "red"}
    copies = graph.copy(), graph.clone()
    graph[0][1]["weight"] = 2.0
    a = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    for copied in copies:
        assert copied[0][1] == {
            "weight": 0.5,
            7: "tag",
            "edge_attr": {"color": "red"},
        }
        torch.testing.assert_close(copied.A.to_dense(), a)
        torch.testing.assert_close(copied.L_GCN.to_dense(), a / 1.5)


def test_hypergcn_first_tied_extrema_and_group_weights(monkeypatch):
    monkeypatch.setattr(torch, "rand", torch.ones)
    h = eg.Hypergraph(4, e_list=[[0, 1, 2, 3], [0, 1]])
    h.add_hyperedges([0, 2], group_name="other")
    x = torch.tensor([[2.0], [2.0], [1.0], [1.0]], dtype=torch.bfloat16)
    graph = eg.Hypergraph.from_hypergraph_hypergcn(h, x)
    assert graph.edges == [(0, 2, {"weight": 0.75})]


@pytest.mark.parametrize("k, expected", [(1, [(0,), (1,)]), (2, [(0, 1)])])
def test_knn_bfloat16(k, expected):
    x = torch.zeros(2, 1, dtype=torch.bfloat16, requires_grad=True)
    h = eg.Hypergraph.from_feature_kNN(x, k)
    h.add_hyperedges_from_feature_kNN(x, k, group_name="added")
    assert h.e_of_group("main")[0] == h.e_of_group("added")[0] == expected


def test_knn_preserves_float64_distances():
    # In float32 these points collapse into two identical pairs.
    x = torch.tensor([[0], [30], [34], [64]], dtype=torch.float64) + 1e9
    assert eg.Hypergraph.from_feature_kNN(x, 2).e[0] == [(0, 1), (1, 2), (2, 3)]
