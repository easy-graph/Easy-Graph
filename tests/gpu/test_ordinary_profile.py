"""Ordinary graph edits must reach the planner and retained GPU views."""
import pickle

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _planner
from easygraph.gpu import _prepared_graph
from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_ordinary_profile_reuse_mutation_and_observed_distance(kind, monkeypatch):
    g = kind()
    g.add_edges_from([(0, 0), (0, 1), (1, 2), (2, 3)])
    first = eg.gpu.graph_profile(g)
    with monkeypatch.context() as m:

        def no_second_scan(*args):
            pytest.fail("unchanged graph was scanned again")

        m.setattr(_planner, "_degree_summary", no_second_scan)
        assert eg.gpu.graph_profile(g) == first
        g.cache["__eggpu_observed_hops"] = 9
        assert eg.gpu.graph_profile(g).diameter_lower_bound == 9
    assert eg.gpu.graph_profile(g, sample_edges=0).diameter_lower_bound == 0
    assert eg.gpu.graph_profile(g, sample_edges=1).sampled_arcs == 1
    restored = pickle.loads(pickle.dumps(g))
    assert eg.gpu.graph_profile(restored) == first
    restored.remove_edges_from([(0, 0), (1, 2, {"key": "ignored"}), (1, 2)])
    assert eg.gpu.graph_profile(restored).edges == 2
    assert eg.gpu.graph_profile(g).edges == 4
    g[1][2]["weight"] = 4
    assert eg.gpu.graph_profile(g) == first
    g.remove_edges_from([(1, 2), (0, 0)])
    assert eg.gpu.graph_profile(g).edges == 2
    assert 1 not in (g.pred[2] if g.is_directed() else g[2])
    if not g.is_directed():
        assert 0 not in g._raw_selfloop_dict
    g.add_nodes_from(range(5, 8))
    g.remove_nodes(iter([5, 7]))
    assert set(g) == {0, 1, 2, 3, 6}


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_interrupted_node_and_edge_stream_updates_views(kind):
    g = kind()
    g.add_edges_from([(0, 1), (1, 2)])
    state = PreparedGraph(g, DeviceViews(0))

    def check(n, m):
        state.refresh()
        p = eg.gpu.graph_profile(g)
        assert (p.nodes, p.edges) == (n, m)
        assert g.size() == m and state.n == n
        assert tuple(state.labels) == tuple(g)

    def stream(item, n, m):
        yield item
        check(n, m)
        raise RuntimeError("input interrupted")

    check(3, 2)
    for update, value, n, m in (
        (g.add_nodes_from, 4, 4, 2),
        (g.remove_edges_from, (0, 1), 4, 1),
        (g.remove_nodes_from, 2, 3, 0),
    ):
        with pytest.raises(RuntimeError, match="input interrupted"):
            update(stream(value, n, m))
        check(n, m)
    with pytest.raises(ValueError):
        g.add_nodes_from([5, None])
    check(4, 0)
    with pytest.raises(TypeError):
        g.add_edge(6, [])
    check(5, 0)
    g.add_edges([(4, 6), (5, 6), (1, 1)])
    with pytest.raises(KeyError, match="No edge"):
        g.remove_edges([(4, 6), (0, 77)])
    check(5, 2)
    assert 4 not in (g.pred[6] if g.is_directed() else g[6])


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("label", [int, str, np.int32, np.uint64, lambda i: ("k", i)])
def test_sampled_positions_do_not_assume_dense_or_sorted_labels(
    kind, label, monkeypatch
):
    g = kind()
    n = 2081
    keys = [label((17 * i) % n) for i in range(n)]
    g.add_nodes_from(keys)
    g.add_edges_from([(keys[i], keys[-i - 1]) for i in range(n // 2)])
    native = _prepared_graph._native()
    locate = getattr(native, "_graph_sample_positions", None)
    if locate is not None:
        pos = locate(g._node, {keys[5], keys[-1]})
        if type(keys[0]) is tuple:
            assert pos is None
        else:
            assert pos == {keys[5]: 5, keys[-1]: n - 1}
    for budget in (63, 4096):
        p = eg.gpu.graph_profile(g, sample_edges=budget)
        with monkeypatch.context() as m:
            m.setattr(_prepared_graph, "_native", lambda: None)
            g.cache.clear()
            assert eg.gpu.graph_profile(g, sample_edges=budget) == p


def test_custom_order_and_untracked_mutations_do_not_reuse_profile():
    class Reverse(eg.Graph):
        def __iter__(self):
            return reversed(self._node)

    g = Reverse()
    g.add_edges_from([(0, 1), (1, 2)])
    assert eg.gpu.graph_profile(g).edges == 2
    g.adj[0].pop(1)
    g.adj[1].pop(0)
    assert eg.gpu.graph_profile(g).edges == 1


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("with_attrs", [False, True])
def test_separate_edge_columns_preserve_rows_indices_and_owner(
    kind, with_attrs, monkeypatch
):
    from easygraph.classes._native_graphs import _cpp

    g, reference = kind(), kind()
    for h in (g, reference):
        h.add_node("existing")
        h.add_nodes_from([0, 1])
    edges = [(i, i + 1) for i in range(2050)]
    edges.extend([(5, 5), (5, 6), (6, 5), (5, 5), ("existing", 23)])
    weights = [{"weight": i, "tag": [str(i)]} for i in range(len(edges))]
    if with_attrs:
        weights[-4] = {"other": True}
        weights[-2] = {"loop": True}
    data = weights if with_attrs else None
    seen = []
    method = getattr(_cpp, "_graph_build_pairs", None)
    if method is not None:

        def build(*args):
            result = method(*args)
            seen.append(result)
            return result

        monkeypatch.setattr(_cpp, "_graph_build_pairs", build)
    g.add_edges(edges, data)
    if method is not None:
        assert seen == [True]
        monkeypatch.setattr(_cpp, "_graph_build_pairs", None)
    reference.add_edges(edges, data)
    assert list(g) == list(reference)
    assert g._node_index == reference._node_index and g._id == reference._id
    assert g.adj == reference.adj
    assert all(list(g[u]) == list(reference[u]) for u in g)
    if g.is_directed():
        assert g.pred == reference.pred and g.pred[6][5] is g[5][6]
    else:
        assert g._raw_selfloop_dict[5] is g[5][5] and g[5][6] is g[6][5]
    if with_attrs:
        assert g[0][1]["tag"] is weights[0]["tag"]
        assert "weight" in g[5][5] and g[5][5]["loop"] is True
    eg.gpu.graph_profile(g)
    before = g._mutation_generation
    g[0][1]["weight"] = 11
    assert g._mutation_generation == before + 1


def test_invalid_pair_does_not_publish_a_partially_accelerated_batch(capsys):
    g = eg.Graph()
    pairs = [(i, i + 1) for i in range(1024)] + [(0, 23, {"unexpected": True}), (6, 1)]
    g.add_edges(pairs)
    assert "must be 2-tuple" in capsys.readouterr().out
    assert 23 not in g[0] and g[1][6] is g[6][1]
    assert list(g) == list(range(1025)) and g._id == len(g)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("method", ["pairs", "inline", "weights"])
@pytest.mark.parametrize("count", [64, 300, 2048])
def test_batch_mutations_patch_only_the_requested_columns(kind, method, count):
    g = kind()
    edges = [(i, i + 1) for i in range(2048)]
    g.add_edges_from((u, v, {"weight": 2, "remain": 77}) for u, v in edges)
    states = [PreparedGraph(g, DeviceViews(0)) for _ in range(2)]
    before = [(s.csr("weight"), s.csr("remain")[2], s.csr("cost")) for s in states]
    changes = edges[:count] + [edges[0]]
    weights = [i + 3 for i, _ in enumerate(changes)]
    attrs = [{"weight": w, "cost": w + 5} for w in weights]
    if method == "pairs":
        g.add_edges(changes, attrs)
    elif method == "inline":
        g.add_edges_from([(*pair, d) for pair, d in zip(changes, attrs)])
    else:
        g.add_weighted_edges_from([(*pair, w) for pair, w in zip(changes, weights)])
    # Merge a single subsequent edit before either retained view is used.
    g[1][2]["weight"] = 0.5
    assert g[0][1]["weight"] == weights[-1]
    ref = PreparedGraph(g, DeviceViews(0))
    for state, ((ptr, col, old), remain, cost) in zip(states, before):
        state.refresh()
        current = state.csr("weight")
        assert current[0] is ptr and current[1] is col
        assert (old == 2).all() and (cost[2] == 1).all()
        assert state.csr("remain")[2] is remain
        if method == "weights":
            assert state.csr("cost")[2] is cost[2]
        for name in ("weight", "cost", "remain"):
            np.testing.assert_array_equal(state.csr(name)[2], ref.csr(name)[2])


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_external_listeners_keep_individual_attribute_notifications(kind):
    from easygraph._state_tracking import subscribe

    g = kind()
    edges = [(i, i + 1) for i in range(180)]
    g.add_edges_from(edges)
    state = PreparedGraph(g, DeviceViews(0))
    old = state.csr("weight")[2]
    seen = []

    def listener(_, generation, data, keys):
        if data is not None:
            seen.append((generation, id(data), keys))

    unsubscribe = subscribe(g, listener)
    try:
        g.add_edges(edges, [{"weight": 4} for _ in edges])
        assert [p[1] for p in seen] == [id(g[u][v]) for u, v in edges]
        assert all(keys == {"weight"} for _, _, keys in seen)
        assert len({p[0] for p in seen}) == len(edges)
    finally:
        unsubscribe()
    g.add_edges(edges, [{"weight": 5} for _ in edges])
    state.refresh()
    assert (state.csr("weight")[2] == 5).all() and (old == 1).all()


def test_existing_pair_validation_is_atomic_and_preserves_mixed_batches():
    from weakref import ref

    from easygraph.classes.graph import _CacheAwareEdgeAttrDict

    g = eg.Graph()
    edges = [(i, i + 1) for i in range(128)]
    g.add_edges_from(edges)
    state = PreparedGraph(g, DeviceViews(0))
    old = state.csr("weight")[2]
    method = getattr(_prepared_graph._native(), "_graph_edit_pairs", None)
    if method is not None:
        inputs = (g.adj, g.adj)
        flags = (_CacheAwareEdgeAttrDict, ref(g), 127, ())
        data = [{"weight": 9} for _ in edges]
        assert method(*inputs, edges[:-1], data, *flags) is None
        assert method(*inputs, edges[:-1] + [(1, 17)], data, *flags) is None
        assert method(*inputs, edges, data[:-1] + [None], *flags) is None
        assert all("weight" not in g[u][v] for u, v in edges)
    g.add_weighted_edges_from([(u, v, 2) for u, v in edges] + [(9, 10, 4), (1, 17, 7)])
    state.refresh()
    assert g[1][17]["weight"] == 7 and g[9][10]["weight"] == 4
    expected = PreparedGraph(g, DeviceViews(0))
    np.testing.assert_array_equal(state.csr("weight")[2], expected.csr("weight")[2])
    assert (old == 1).all()


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_dense_and_sparse_changes_are_merged_per_column(kind):
    g = kind()
    pairs = [(i, i + 1) for i in range(4096)]
    g.add_edges_from(pairs)
    a = PreparedGraph(g, DeviceViews(0))
    ptr, col, prior = a.csr("weight")
    a.csr("cost")
    b = PreparedGraph(g, DeviceViews(0))
    # One initialized view needs up to 512 unique IDs, even if another
    # view has not yet requested an edge column.
    g.add_weighted_edges_from([(u, v, 4) for u, v in pairs[:512]])
    a.refresh()
    assert a.csr("weight")[0] is ptr and (prior == 1).all()
    assert "weight" in a._weights
    g.add_edges_from([(*e, {"weight": 5}) for e in pairs[:513]])
    g.add_edges([pairs[0]] * 800, [{"cost": i, "weight": 7} for i in range(800)])
    g[2][3]["weight"] = 1.25
    a.refresh()
    assert "weight" not in a._weights
    assert "cost" in a._weights and g[0][1]["cost"] == 799
    assert a.csr("weight")[1] is col and (prior == 1).all()
    b.refresh()
    fresh = PreparedGraph(g, DeviceViews(0))
    for view in (a, b):
        for key in ("weight", "cost"):
            for reverse in (True, False):
                out = view.csr(key, reverse=reverse)
                ref = fresh.csr(key, reverse=reverse)
                for actual, expected in zip(out, ref):
                    np.testing.assert_array_equal(actual, expected)
    # Two small commits may cross the threshold before a pending view refreshes.
    g.add_weighted_edges_from([(u, v, 8) for u, v in pairs[:300]])
    g.add_weighted_edges_from([(u, v, 9) for u, v in pairs[285:600]])
    b.refresh()
    assert "weight" not in b._weights
    expect = PreparedGraph(g, DeviceViews(0))
    np.testing.assert_array_equal(b.csr("weight")[2], expect.csr("weight")[2])


@pytest.mark.parametrize("count", [64, 800])
def test_unsupported_batch_cost_recovers_even_after_a_lazy_refresh(count):
    from easygraph.gpu._cooperative_cuda import UnsupportedInput

    g = eg.Graph()
    rows = [(i, i + 1, 2.0) for i in range(4096)]
    g.add_weighted_edges_from(rows)
    view = PreparedGraph(g, DeviceViews(0))
    p, c, old = view.csr("weight")
    g.add_weighted_edges_from(rows[: count - 1] + [(count - 1, count, 2**61)])
    view.refresh()
    with pytest.raises(UnsupportedInput):
        view.csr("weight")
    g.add_weighted_edges_from(rows[:count])
    view.refresh()
    ptr, col, values = view.csr("weight")
    assert ptr is p and col is c and (old == 2).all() and (values == 2).all()
