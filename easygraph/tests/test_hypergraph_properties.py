"""Public hypergraph weights, live attributes and sparse incidence views."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import easygraph as eg


torch = pytest.importorskip("torch")


def test_live_properties_survive_merge_and_clear():
    h = eg.Hypergraph(2, e_list=[[0, 1]], e_weight=2, e_property={"tag": "old"})
    record = h.e_property["main"][0]
    h.add_hyperedges([1, 0], e_weight=3, e_property={"label": "added"})
    assert h.e[1:] == ([5], [{"tag": "old", "label": "added"}])
    assert h.W_e.to_dense().item() == 5

    record["w_e"] = 7
    record["label"] = "edited"
    assert h.e[1:] == ([7], [{"tag": "old", "label": "edited"}])
    assert h.W_e.to_dense().item() == 7
    assert h.W_e_of_group("main").to_dense().item() == 7
    record.clear()
    assert h.e_of_group("main")[1:] == ([1], [{}])
    assert h.W_e.to_dense().item() == 1
    assert h.W_e_of_group("main").to_dense().item() == 1
    h.clear()
    h.add_hyperedges([0, 1], e_weight=2)
    record["w_e"] = 9
    assert h.e[1] == [2]


@pytest.mark.parametrize("weights", [(1, 3, 8), (8, 3, 1)])
def test_parallel_edge_mean(weights):
    graph = eg.MultiGraph()
    for key, weight in enumerate(weights):
        graph.add_edge("a", "b", key=key, weight=weight)
    imported = eg.Hypergraph.from_graph(graph)
    assert imported.e[:2] == ([(0, 1)], [4])
    imported.add_hyperedges([[1, 0], [0, 1]], [0, 2], merge_op="mean")
    assert imported.e[1] == [2]
    h = eg.Hypergraph(2)
    h.add_hyperedges_from_graph(graph)
    assert h.e[1] == [12]


@pytest.mark.parametrize("op, expected", [("mean", 4), ("sum", 12), ("max", 8)])
def test_duplicate_weights_keep_first_position_and_merge_attributes(op, expected):
    h = eg.Hypergraph(
        3,
        e_list=[[2, 0], [1], [0, 2, 0], [0, 2]],
        e_weight=[1, 0, 3, 8],
        e_property=[{"tag": "a"}, {}, {"label": 1}, {"label": 2}],
        merge_op=op,
    )
    assert h.e == ([(0, 2), (1,)], [expected, 0], [{"tag": "a", "label": 2}, {}])


@pytest.mark.parametrize("name", ["H_v2e", "H_e2v", "R_v2e", "R_e2v"])
def test_empty_directional_matrices(name):
    h = eg.Hypergraph(2)
    matrix = getattr(h, name)
    assert matrix.layout == torch.sparse_coo and matrix.device == h.device
    assert matrix.shape == (2, 0)


def test_directional_matrices_use_unit_weights_until_edited():
    h = eg.Hypergraph(3, e_list=[[0, 2], [0]], e_weight=[5, 0])
    h.add_hyperedges([1, 2], group_name="other")
    for matrix in (h.H_v2e, h.H_e2v, h.R_v2e, h.R_e2v):
        torch.testing.assert_close(matrix.to_dense(), h.H.to_dense())

    record = h.e_property["main"][0]
    record.update(w_v2e=[0, 3], w_e2v=[4, 5])
    assert h.R_v2e.to_dense().tolist() == [[0, 1, 0], [0, 0, 1], [3, 0, 1]]
    assert h.R_e2v.to_dense().tolist() == [[4, 1, 0], [0, 0, 1], [5, 0, 1]]
    record["w_v2e"][0] = 6
    assert h.R_v2e.to_dense()[0, 0] == 6
    record.clear()
    torch.testing.assert_close(
        h.R_e2v_of_group("main").to_dense(), h.H_of_group("main").to_dense()
    )


def test_vertex_weights_follow_edits_and_clear():
    h = eg.Hypergraph(2)
    h.v_weight = [2.0, 0.0]
    assert h.W_v.tolist() == [[2.0], [0.0]]
    h.v_weight[0] = 3.0
    assert h.W_v.tolist() == [[3.0], [0.0]]
    h.clear()
    assert h.W_v.tolist() == [[1.0], [1.0]]


def test_vertex_weights_survive_copies_and_legacy_state():
    h = eg.Hypergraph(2, e_list=[[0, 1]])
    h.v_weight = [2.0, 0.0]
    state = h.state_dict
    copies = [h.clone(), h.drop_hyperedges(1), h.drop_hyperedges_of_group("main", 1)]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "weighted"
        h.save(path)
        copies.append(eg.load_structure(path))
    h.v_weight[0] = 9.0
    copies.append(eg.Hypergraph.from_state_dict(state))
    for copy in copies:
        assert copy.v_weight == [2.0, 0.0]
        copy.v_weight[0] = 4.0
    assert h.v_weight == [9.0, 0.0]
    del state["v_weight"]
    assert eg.Hypergraph.from_state_dict(state).v_weight == [1.0, 1.0]
