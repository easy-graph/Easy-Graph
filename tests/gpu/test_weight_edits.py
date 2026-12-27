"""Ordinary EasyGraph edits keep topology and unrelated columns reusable."""

import easygraph as eg
import numpy as np
import pytest
from easygraph.gpu import _prepared_graph as views
from easygraph.gpu._cooperative_cuda import UnsupportedInput
from easygraph.utils.exception import EasyGraphError


class Recorded(views.DeviceViews):
    def __init__(self):
        super().__init__(0)
        self.changes = []

    def invalidate_weights(self, graph_key, weights, changes, **kwargs):
        self.changes.append((set(weights), changes))
        super().invalidate_weights(graph_key, weights, changes, **kwargs)


def cycle(kind):
    graph = kind()
    graph.add_edges_from(
        [(i, (i + 1) % 40, {"weight": 1, "cost": 2}) for i in range(40)]
    )
    graph.add_edges_from([(5, 5, {"weight": 1, "cost": 2})])
    if graph.is_directed():
        graph.add_edge(8, 7, weight=1, cost=2)
    return graph


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("python", [False, True])
@pytest.mark.parametrize(
    "how", ["item", "single", "weighted", "legacy", "batch", "costs"]
)
def test_weight_only_update(monkeypatch, kind, python, how):
    if python:
        monkeypatch.setattr(views, "_native", lambda: None)
    g = cycle(kind)
    store = Recorded()
    state = views.PreparedGraph(g, store)
    row, col, before = state.csr("weight")
    other = state.csr("cost")[2]
    previous = state.edges("weight")[2]
    rev = state.csr("weight", reverse=True)
    old_degree = g.degree(weight="weight")[7]
    if how == "item":
        g[7][8]["weight"] = 9
    elif how == "single":
        g.add_edge(7, 8, weight=9)
    elif how == "weighted":
        g.add_weighted_edge(7, 8, 9)
    elif how == "legacy":
        g.add_edges([(7, 8), (7, 8)], [{"weight": 5}, {"weight": 9}])
    elif how == "batch":
        g.add_edges_from([(7, 8), (7, 8, {"weight": 9})], weight=5)
    else:
        g.add_weighted_edges_from([(7, 8, 9)], weight="weight")
    g.add_edge(5, 5, weight=4)
    assert g.degree(weight="weight")[7] == old_degree + 8
    state.refresh()
    new_row, new_col, after = state.csr("weight")
    assert new_row is row and new_col is col and state.csr("cost")[2] is other
    assert np.all(previous == 1) and np.all(before == 1)
    assert np.all(rev[2] == 1)
    assert len(store.changes) == 1
    keys, changes = store.changes[0]
    assert keys == {"weight"}
    locations = changes["weight"]
    assert locations.dtype == np.int32
    np.testing.assert_array_equal(np.sort(locations), np.flatnonzero(after != 1))
    assert sorted(after[locations].tolist()) == (
        [4, 9] if g.is_directed() else [4, 9, 9]
    )
    assert g[8][7]["weight"] == (1 if g.is_directed() else 9)
    assert g[5][5]["cost"] == 2
    compare_fresh(g, state)


def compare_fresh(g, state):
    current = views.PreparedGraph(g, views.DeviceViews(0))
    for key in ("weight", "cost", None):
        for reverse, undirected in ((False, False), (True, False), (False, True)):
            got = state.csr(key, reverse, undirected)
            expected = current.csr(key, reverse, undirected)
            for actual, reference in zip(got, expected):
                np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_mixed_batch_error_stream_and_new_edge(kind):
    g = cycle(kind)
    state = views.PreparedGraph(g, Recorded())
    row = state.csr("weight")[0]
    with pytest.raises(EasyGraphError):
        g.add_edges_from([(7, 8, {"weight": 8}), (5,)])
    state.refresh()
    assert g[7][8]["weight"] == 8
    compare_fresh(g, state)
    g.add_edges_from([(7, 8, {"weight": 9}), (9, 55, {"weight": 10})])
    state.refresh()
    assert row is not state.csr("weight")[0] and 55 in state.index
    compare_fresh(g, state)

    def stream():
        yield 7, 8, {"weight": 12}
        state.refresh()
        compare_fresh(g, state)
        assert g[7][8]["weight"] == 12
        yield 55, 56, {"weight": 4}

    g.add_edges_from(stream())
    state.refresh()
    compare_fresh(g, state)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_unrepresentable_edit_and_recovery(kind):
    g = cycle(kind)
    state = views.PreparedGraph(g, Recorded())
    row, cols, previous = state.csr("weight")
    g.add_edge(7, 8, weight=2**62)
    state.refresh()
    with pytest.raises(UnsupportedInput):
        state.csr("weight")
    assert np.all(previous == 1)
    del g[7][8]["weight"]
    state.refresh()
    assert state.csr("weight")[0] is row
    compare_fresh(g, state)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_multiple_columns_full_and_sparse_refresh(kind):
    g = cycle(kind)
    state = views.PreparedGraph(g, Recorded())
    cols = state.csr("weight")[1]
    state.csr("cost")
    g.add_edges_from([(i, i + 1, {"cost": 3 * i}) for i in range(18)], weight=2)
    state.refresh()
    assert state.csr("weight")[1] is cols
    assert state.storage.changes[-1] == ({"weight", "cost"}, {})
    compare_fresh(g, state)
    g.add_weighted_edges_from([(2, 3, 20), (3, 4, 21)], weight="cost", color="teal")
    g.add_edge(3, 4, weight=13)
    state.refresh()
    assert g[3][4]["color"] == "teal"
    assert set(state.storage.changes[-1][1]) == {"weight", "cost"}
    compare_fresh(g, state)
    g.remove_edge(3, 4)
    state.refresh()
    compare_fresh(g, state)
    g.add_weighted_edge(3, 4, 36)
    state.refresh()
    compare_fresh(g, state)


def test_native_index_defends_against_shared_mappings_and_stale_positions():
    cpp = views._native()
    if not hasattr(cpp, "_GraphPositions"):
        pytest.skip("optional host accelerator")
    data = [{}, {}, {}]
    shared = cpp._GraphPositions([data[0], data[0]])
    assert shared.find([id(data[0])]) is None
    pos = cpp._GraphPositions(data)
    assert pos.find([id(data[2]), id(data[0])]) == [2, 0]
    data.pop()
    assert pos.find([id(data[1])]) is None


def test_native_edited_arcs_checks_the_row_and_edge_identity():
    cpp = views._native()
    if not hasattr(cpp, "_graph_edited_arcs"):
        pytest.skip("optional host accelerator")

    def locate(ptr, col, ids):
        arrays = [np.asarray(x, dtype=np.int64) for x in (ptr, col, ids, [0], [1], [0])]
        return cpp._graph_edited_arcs(*arrays, False)

    np.testing.assert_array_equal(locate([0, 1, 1], [1], [0]), [0])
    for ptr, col, ids in [
        ([0, 1], [1], [0]),     # missing endpoint
        ([0, 0, 1], [1], [0]),  # empty row
        ([0, 2, 2], [1], [0]),  # row extends past the column
        ([0, 1, 1], [0], [0]),  # past the last neighbor
        ([0, 1, 1, 1], [2], [0]),  # lower bound points at a different neighbor
        ([0, 1, 1], [1], [1]),  # stale edge ID
    ]:
        assert locate(ptr, col, ids) is None
