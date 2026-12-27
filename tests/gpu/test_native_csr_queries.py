"""Bulk loaders expose the same immutable topology to Python and native code."""

import gc
import json
import weakref

import numpy as np
import pytest

import easygraph as eg


@pytest.fixture
def loader():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_graph_from_csr_arrays"):
        pytest.skip("requires the native CSR loader")
    return cpp.cpp_graph_from_csr_arrays


def _data(directed):
    # Unsorted neighbors, an isolate, a self-loop and an explicit zero.
    if directed:
        row, col, cost = [0, 2, 3, 4, 4], [2, 1, 1, 1], [0, 7, 3, 2]
    else:
        row, col, cost = [0, 2, 5, 7, 7], [2, 1, 0, 1, 2, 0, 1], [0, 7, 7, 3, 2, 0, 2]
    return np.array(row, "i4"), np.array(col, "i4"), np.array(cost, "f8")


def test_bulk_direction_check_before_compact_dispatch(loader, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = loader(np.array([0, 1, 2, 2], "i4"), np.array([1, 0], "i4"), directed=False)
    with eg.gpu.use():
        for fn in (eg.weakly_connected_components, eg.strongly_connected_components):
            with pytest.raises(eg.EasyGraphNotImplemented, match="undirected"):
                list(fn(G=graph))


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_snapshot_inputs_own_their_rows(loader, directed, weighted):
    row, col, w = _data(directed)
    g = loader(
        row, col, directed=directed, weights=w if weighted else None, weight_key="cost"
    )
    row[:] = col[:] = w[:] = 0
    assert len(g) == g.number_of_nodes() == 4
    assert list(g) == list(g.nodes) == [0, 1, 2, 3]
    assert list(g.neighbors(0)) == [2, 1]
    assert g.has_node(np.int32(3)) and "3" not in g and -1 not in g
    assert g.number_of_edges() == len(g.edges) == 4
    assert g.has_edge(1, 1) and g.number_of_edges(0, 1) == 1
    assert g.number_of_edges(1, "1") == g.number_of_edges("0", 1) == 0
    assert g[0][2] == ({"cost": 0.0} if weighted else {})
    assert g[0][1] == ({"cost": 7.0} if weighted else {})
    assert g.nonisolated_mask().tolist() == [True, True, True, False]
    assert g.degree_values().tolist() == [2, 4, 2, 0]
    if weighted:
        assert g.degree_values("cost").tolist() == [7, 15, 2, 0]
        assert g.size("cost") == 12
    if directed:
        assert list(g.predecessors(1)) == [0, 1, 2]
        assert dict(g.pred[1][0]) == ({"cost": 7.0} if weighted else {})
        assert g.in_degree()[1] == 3 and g.out_degree()[1] == 1
    with pytest.warns(UserWarning, match="Node '2'"):
        sub = g.nodes_subgraph(iter([0, "2", 2, 3]))
    assert list(sub) == [0, 2, 3] and sub.number_of_edges() == 1
    with pytest.raises(eg.NodeNotFound, match="Node '2'"):
        g.nodes_subgraph([0, "2"], strict=True)
    assert g.ego_subgraph(3).number_of_nodes() == 1
    assert g.to_index_node_graph(5)[0].has_edge(5, 7)
    assert eg.single_source_bfs(g, 0) == {0: 0, 2: 1, 1: 1}
    assert eg.single_source_dijkstra(g, 0, "cost")[1] == (2 if weighted else 1)
    assert list(eg.k_core(g)) == list(eg.k_core(g.py()))
    assert g.run("bfs", source=0).last("bfs") == {0: 0, 2: 1, 1: 1}
    with pytest.warns(UserWarning, match="Source node"):
        assert eg.single_source_bfs(g, "0") == {}
    with pytest.warns(UserWarning):
        assert list(g.neighbors(4)) == []
    with pytest.raises(TypeError, match="immutable"):
        g.add_edge(1, 3)
    # A single row can survive collection of its graph without a dangling buffer.
    ref, pairs = weakref.ref(g), g.adj[0]
    del g
    gc.collect()
    assert ref() is None
    assert list(pairs) == [2, 1]
    assert pairs[1] == ({"cost": 7.0} if weighted else {})
    with pytest.raises(ValueError):
        pairs.ids.obj.setflags(write=True)


@pytest.mark.parametrize("directed", [True, False])
def test_file_queries_cannot_switch_to_a_different_generation(
    loader, tmp_path, directed
):
    row, col, w = _data(directed)
    paths = [tmp_path / name for name in ("row", "dest", "cost")]
    for data, file in zip((row, col, w), paths):
        data.tofile(file)
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            dict(
                format="eggpu-csr-v1",
                node_labels="zero_based_contiguous",
                num_nodes=4,
                num_entries=len(col),
                directed=directed,
                offsets_path="row",
                offset_dtype="int32",
                indices_path="dest",
                index_dtype="int32",
                weights_path="cost",
                weight_key="cost",
                weight_dtype="float64",
            )
        )
    )
    g = eg.read_eggpu_csr(meta)
    for file in paths:
        file.unlink()
    assert g.adj is g.cpp().adj
    assert g.size() == 4 and g.number_of_edges(0, 2) == 1
    assert g.degree_values("cost").tolist() == [7, 15, 2, 0]
    assert g.nonisolated_mask().tolist() == [True, True, True, False]
    assert eg.single_source_bfs(g, 0) == {0: 0, 2: 1, 1: 1}
    assert g.degree_values() is g.cpp().degree_values()


def test_bounds_cannot_be_disabled(loader):
    for offsets, indices, error in [
        ([0, 2, 1], [0], "offsets"),
        ([0, -1, 1], [1], "offsets"),
        ([0, 1, 1], [2], "endpoint"),
        ([0, 1, 1], [-1], "endpoint"),
    ]:
        with pytest.raises(ValueError, match=error):
            loader(np.array(offsets, "i4"), np.array(indices, "i4"), validate=False)
    g = loader(np.array([0], "i4"), np.array([], "i4"), weights=np.array([], "f8"))
    assert len(g) == g.size() == 0
    assert g.degree_values("weight").size == 0


def test_workflows_reuse_the_snapshot_without_inplace_updates(loader):
    row = np.array([0, 2, 3, 3, 3], "i4")
    col = np.array([1, 2, 2], "i4")
    g = loader(row, col, directed=True, weights=np.array([2, 5, 1], "f8"))
    run = g.run("w1", source=0, cycles=1)
    assert run.last("bfs") == {0: 0, 1: 1, 2: 1}
    assert run.last("sssp")[0] == {0: 0, 1: 2, 2: 3}
    assert np.shares_memory(g.adj.col, g._workflow_input._col)
    assert np.shares_memory(g.adj.costs, g._workflow_input._weight)
    with pytest.raises(TypeError, match="immutable"):
        g.run("q3", updates=[[(0, 1, 10)]])
    assert g[0][1] == {"weight": 2}


def test_ambiguous_bulk_rows_fail_before_use(loader):
    with pytest.raises(ValueError, match="unique destinations"):
        loader(np.array([0, 3, 3], "i4"), np.array([1, 0, 1], "i4"), directed=True)
    with pytest.raises(ValueError, match="symmetric"):
        loader(np.array([0, 1, 1], "i4"), np.array([1], "i4"))
    with pytest.raises(ValueError, match="reverse weights"):
        loader(
            np.array([0, 1, 2], "i4"),
            np.array([1, 0], "i4"),
            weights=np.array([0, 1], "f8"),
        )
    g = loader(
        np.array([0, 1, 2], "i4"),
        np.array([1, 0], "i4"),
        weights=np.array([0, 0], "f8"),
    )
    with pytest.raises(TypeError):
        g[0][1]["weight"] = 7
    assert g.run("bfs", source=0).last("bfs") == {0: 0, 1: 1}
    assert g.degree_values("weight").tolist() == [0, 0]
    assert g.number_of_edges() == 1 and g.size("weight") == 0


@pytest.mark.parametrize(
    "name", ["lower_E", "upper_E", "forward_E", "degree", "weights"]
)
def test_projection_bounds_are_checked_even_without_full_validation(loader, name):
    v = np.array([0, 1, 1], "i4")
    e = np.array([1], "i4")
    proposal = dict(
        unique_edge_count=1,
        degree=np.ones(2, "i4"),
        lower_V=np.array([0, 0, 1], "i4"),
        lower_E=np.array([0], "i4"),
        upper_V=v,
        upper_E=e,
        forward_V=v,
        forward_E=e,
    )
    if name == "weights":
        proposal[name] = np.array([np.nan])
    else:
        proposal[name] = np.full_like(proposal[name], 2)
    with pytest.raises(ValueError, match="Projection weights|projection bounds"):
        loader(v, e, directed=True, validate=False, undirected_projection=proposal)


@pytest.mark.parametrize("directed", [False, True])
def test_bulk_node_iterator_skips_missing_labels(loader, directed):
    row, col, _ = _data(directed)
    graph = loader(row, col, directed=directed)
    assert list(graph.nbunch_iter()) == [0, 1, 2, 3]
    assert list(graph.nbunch_iter(iter([2, 5, [], 2, 1]))) == [2, 2, 1]
    with pytest.warns(UserWarning, match="not in the graph"):
        assert list(graph.nbunch_iter(-1)) == []
