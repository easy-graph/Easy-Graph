"""Host graph layout, numeric precision and input contracts."""

import csv
import io
import math

from collections import OrderedDict

import numpy as np
import pytest

import easygraph as eg

from easygraph.functions._host_paths import _snapshot
from easygraph.gpu import _prepared_graph


def test_rank_preserves_each_mirrored_component():
    # Two relays each sum half the leaves, keeping those sums representable
    # and isolating the effect of the hub's outgoing weights.
    d = 8192
    side = d + 3
    n = 2 * side
    u = np.r_[np.zeros(d + 1, "i4"), np.arange(1, side)]
    v = np.r_[np.arange(d + 1), np.repeat([d + 1, d + 2], d // 2), 0, 0]
    w = np.ones(len(u))
    w[1 : d + 1] = 2.0**-54
    g = eg.gpu.from_coo(
        np.r_[u, n - 1 - u[::-1]], np.r_[v, n - 1 - v[::-1]], np.r_[w, w[::-1]]
    )
    scores = eg.pagerank(g, weight="weight", alpha=1, max_iter=128, tol=1e-30)
    # Stationarity gives hub : leaf : relay = (2**54 + d) : 1 : (d / 2).
    unit = 1 / (2 * (2**54 + 3 * d))
    expected = [(2**54 + d) * unit] + [unit] * d + [d * unit / 2] * 2
    for start, step in ((0, 1), (n - 1, -1)):
        part = [scores[start + step * i] for i in range(side)]
        assert abs(math.fsum(part) - 0.5) < 2e-14
        np.testing.assert_allclose(part, expected, rtol=5e-14, atol=0)


def test_short_dijkstra_crosses_blocks_and_stops_at_a_zero_cost_tie():
    g = eg.DiGraph()
    g.add_nodes(list(range(4101)))
    g.add_weighted_edges_from(
        [(i, i + 1, 2) for i in range(240, 367)]
        + [(367, 4100, 3), (367, 4098, 0), (367, 4096, 0), (4098, 4100, 0)]
    )
    expected = [(240 + i, 2 * i) for i in range(128)]
    expected += [(4098, 254), (4096, 254), (4100, 254)]
    assert list(eg.single_source_dijkstra(g, 240).items()) == expected
    assert list(eg.single_source_dijkstra(g, 240, target=4096).items()) == expected[:-1]
    if hasattr(_prepared_graph._native(), "_graph_numbered_rows"):
        saved = _snapshot(g, "weight", create=False)
        dense = np.full(len(g), np.inf)
        for node, value in expected:
            dense[node] = value
        np.testing.assert_array_equal(saved.view.distances(240, True, False), dense)
    g[4098][4100]["weight"] = 5
    assert eg.single_source_dijkstra(g, 240)[4100] == 257


def test_dijkstra_keeps_source_alias_before_and_after_a_full_query():
    g = eg.DiGraph()
    g.add_nodes_from(range(256))
    g.add_weighted_edges_from([(0, 2, 2), (0, 1, 2), (1, 3, 1)])
    source = np.int64(0)
    cold = eg.single_source_dijkstra(g, source, target=1)
    full = eg.single_source_dijkstra(g, 0)
    warm = eg.single_source_dijkstra(g, source, target=1)
    assert list(full.items()) == [(0, 0), (2, 2), (1, 2), (3, 3)]
    for row in (cold, warm):
        assert list(row.items()) == [(0, 0), (2, 2), (1, 2)]
        assert next(iter(row)) is source
        assert [type(v) for v in row] == [np.int64, int, int]


def test_coo_repeated_and_reversed_pairs():
    u = np.zeros(4096, "i4")
    v = np.ones_like(u)
    w = np.arange(len(u))
    for directed in (True, False):
        if not directed:
            u[1::2], v[1::2] = 1, 0
        with pytest.raises(ValueError, match="Duplicate COO"):
            eg.gpu.from_coo(u, v, w, directed=directed)
        g = eg.gpu.from_coo(u, v, w, directed=directed, duplicates="last")
        np.testing.assert_array_equal(g._weight, [4095] * (1 if directed else 2))
    with pytest.raises(ValueError, match="Duplicate COO"):
        eg.gpu.from_coo(u, v)


def test_star_neighborhood_validates_all_ids_and_unrelated_columns():
    d = 1 << 17
    ptr = np.r_[np.int32(0), np.arange(d, 2 * d + 1, dtype="i4")]
    col = np.zeros(2 * d, "i4")
    col[:d] = np.arange(1, d + 1)
    g = eg.gpu.from_csr(ptr, col, directed=False)
    col[-1] = d + 1
    col.flags.writeable = False
    assert g._col[-1] == 0
    build = getattr(_prepared_graph._native(), "_graph_selected_ties", None)
    if build is not None:
        center = np.array([0], "i8")
        assert build(g._row, g._col, None, center, False, d) is None
        full = build(g._row, g._col, None, center, False, d + 1)
        np.testing.assert_array_equal(full[0], ptr)
        np.testing.assert_array_equal(full[1], g._col)
        leaf = build(g._row, g._col, None, center + d, False, 2)
        np.testing.assert_array_equal(leaf[1], [1, 0])
        np.testing.assert_array_equal(leaf[3], [d, 1])
        with pytest.raises(ValueError):
            build(g._row, g._col, None, np.array([0, d + 1], "i8"), False, 2)
        with pytest.raises(ValueError):
            build(g._row, col, None, center, False, 2)


def test_sparse_symmetry_with_isolates_and_exhausted_reverse_rows():
    empty = eg.gpu.from_csr(np.zeros(4097, "i4"), [], directed=False)
    assert empty._summary == (0, 0, -1)
    ptr = np.zeros(4097, "i4")
    ptr[2:4095], ptr[4095:] = 1, 3
    g = eg.gpu.from_csr(ptr, [4094, 1, 4094], [3, 3, 4], directed=False)
    assert g._loops == 1 and g._summary == (3, 10, 1)
    with pytest.raises(ValueError, match="matching reverse weights"):
        eg.gpu.from_csr(ptr, [4094, 1, 4094], [3, 4, 4], directed=False)
    for row, col in (([0, 1, 1], [1]), ([0, 1, 1, 2], [1, 2]), ([0, 2, 2], [0, 1])):
        with pytest.raises(ValueError, match="requires symmetric rows"):
            eg.gpu.from_csr(row, col, directed=False)
    # The first reverse lookup is still pending when the 65th is queued.
    # Row 1 is empty and row 2 starts with a different cost for destination 0.
    row = [0, 65] + list(range(65, 130))
    col = list(range(1, 66)) + [0] * 64
    with pytest.raises(ValueError, match="requires symmetric rows"):
        eg.gpu.from_csr(row, col, [2] + [3] * 128, directed=False)


@pytest.mark.parametrize("token", ["0", "+0"])
def test_csv_field_limit_tracks_the_reader(tmp_path, monkeypatch, token):
    path = tmp_path / "edges.csv"

    def check(source, over):
        if over:
            with pytest.raises(ValueError, match="Invalid delimited"):
                eg.gpu.from_edgelist(source)
        else:
            assert eg.gpu.from_edgelist(source)._col.tolist() == [1]

    old = csv.field_size_limit()
    try:
        for limit in (131072, 4):
            csv.field_size_limit(limit)
            field = " " * 16384 + token.ljust(limit)
            for extra in ("", " "):
                line = field + extra + ",1     \n"
                path.write_text(line, encoding="ascii")
                check(io.StringIO(line), extra)
                check(path, extra)
                with monkeypatch.context() as patch:
                    patch.setattr(_prepared_graph, "_native", lambda: None)
                    check(path, extra)
    finally:
        csv.field_size_limit(old)


@pytest.mark.parametrize("dtype", ["i8", ">u8"])
def test_integer_costs_cannot_round_a_longer_path_into_a_tie(dtype):
    row = np.array([0, 2, 3, 3], "i4")
    col = np.array([1, 2, 2], "i4")
    d = (2**53 // 3 - 1) // 2
    safe = np.array([d, 2 * d + 1, d], dtype)
    large = np.array([2**52, 2**53 + 1, 2**52], dtype)
    g = eg.gpu.from_csr(row, col, safe)
    assert eg.betweenness_centrality(g, weight="weight", normalized=False) == [0, 1, 0]
    with pytest.raises(ValueError, match="exact FP64"):
        eg.gpu.from_csr(row, col, large)
    build = getattr(_prepared_graph._native(), "_graph_centrality_csr", None)
    if build is not None:
        view = build(row, col, safe, True)
        np.testing.assert_array_equal(view.scores(None, True, False, False), [0, 1, 0])
        with pytest.raises(ValueError, match="exact FP64"):
            build(row, col, large, True)
        with pytest.raises(ValueError, match="exact FP64"):
            build(row, col, [2**52, large[1], float(2**52)], True)
        # Both hops are representable on their own. Their sum must fit too.
        chain = np.array([0, 1, 2, 2], "i4")
        costs = np.array([2**52, 2**52], dtype)
        view = build(chain, col[:2], costs, True)
        np.testing.assert_array_equal(
            view.distances(0, True, False), [0, 2**52, 2**53]
        )
        costs[1] = 2**52 + 1
        with pytest.raises(ValueError, match="exact FP64"):
            build(chain, col[:2], costs, True)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integral_float_edits_on_integer_csr_keep_their_distances(dtype):
    g = eg.gpu.from_csr([0, 1, 1], [1], np.array([1], dtype=dtype))
    limit = 2**53 // len(g)
    g.update_weights([(0, 1, dtype(limit))])
    for cost in (dtype(limit + 1), dtype(2**53 + 1)):
        with pytest.raises(ValueError, match="exact FP64"):
            g.update_weights([(0, 1, cost)])
    assert eg.single_source_dijkstra(g, 0)[1] == limit
    for cost in (float(limit), float(limit + 1), float(2**53)):
        g.update_weights([(0, 1, cost)])
        assert eg.closeness_centrality(g, weight="weight", sources=[0]) == [1 / cost]


def test_matrix_chain_keeps_scalar_labels_in_both_directions():
    x = np.arange(8192, dtype=np.int64)
    g = eg.DiGraph()
    g.add_edges_from(np.column_stack((x, x + 1)))
    assert list(g) == list(range(len(x) + 1))
    assert all(type(v) is np.int64 for v in g)
    assert g.adj[100][101] is g.pred[101][100]
    if hasattr(_prepared_graph._native(), "_graph_matrix_prefix"):
        assert next(iter(g.adj[100])) is next(iter(g.pred[102]))


@pytest.mark.parametrize("directed", [False, True])
def test_batch_append_keeps_existing_custom_adjacency(directed):
    g = eg.DiGraph() if directed else eg.Graph()
    g.adjlist_inner_dict_factory = OrderedDict
    g.add_node(4096)
    row = g[4096]
    g.adjlist_inner_dict_factory = dict
    x = np.arange(8192)
    g.add_edges_from(zip(x, x + 1) if directed else np.column_stack((x, x + 1)))
    assert g.number_of_edges() == len(x) and g.has_edge(8191, 8192)
    assert g[4096] is row
    assert list(row) == ([4097] if directed else [4095, 4097])
    reverse = g.pred if directed else g.adj
    assert reverse[4096][4095] is g[4095][4096]
    assert reverse[4097][4096] is row[4097]


@pytest.mark.parametrize("base", [0, 101])
def test_numpy_star_views_preserve_labels_and_invalidate(base):
    d = 512
    g = eg.Graph()
    leaves = base + np.arange(1, d + 1, dtype="i8")
    g.add_weighted_edges_from(
        np.column_stack((np.full(d, base, "i8"), leaves, np.full(d, 2, "i8")))
    )
    center, isolate = np.int64(base), np.int64(base + d + 1)
    g.add_node(isolate)
    hops = eg.single_source_bfs(g, center)
    assert list(hops) == list(range(base, base + d + 1))
    assert all(type(v) is np.int64 for v in hops)
    native = hasattr(_prepared_graph._native(), "_graph_numbered_rows")
    if native:
        assert _snapshot(g, None, create=False) is not None
    args = dict(weight="weight", sources=[isolate, center])
    assert eg.closeness_centrality(g, **args) == [0, d / (2 * (d + 1))]
    if native:
        assert _snapshot(g, "weight", create=False) is not None
    g[base][base + 1]["weight"] = 3
    assert eg.closeness_centrality(g, **args) == [0, d * d / ((2 * d + 1) * (d + 1))]


def test_bfs_keeps_discovered_alias_types():
    g = eg.DiGraph()
    g.add_nodes(list(range(260)))
    g.add_edges_from([(0, np.int64(i)) for i in range(1, 40)])
    assert _snapshot(g, None) is None
    hops = eg.single_source_bfs(g, 0)
    assert list(hops) == list(range(40))
    assert [type(v) for v in hops] == [int] + [np.int64] * 39


def test_bfs_declines_custom_scalar_without_index_conversion():
    class Label(np.int64):
        def __index__(self):
            raise AssertionError("A custom label is not a position")

    labels = list(range(260))
    labels[40] = Label(40)
    g = eg.DiGraph()
    g.add_nodes(labels)
    g.add_edges_from([(0, v) for v in labels[1:41]])
    assert _snapshot(g, None) is None
    hops = eg.single_source_bfs(g, 0)
    # Comparing this NumPy subclass to a Python int can itself call __index__.
    assert list(hops.items()) == [(labels[0], 0)] + [(v, 1) for v in labels[1:41]]
    assert list(hops)[-1] is labels[40]


def test_periodic_reachability_keeps_a_small_ordered_mapping():
    labels = tuple(range(65536))
    index = dict(zip(labels, labels))
    values = np.full(len(labels), np.inf)
    values[::1024] = np.arange(64)
    result = _prepared_graph.result_mapping(labels, values, paths=True, index=index)
    assert list(result.items()) == [(1024 * i, i) for i in range(64)]
    assert result.__sizeof__() < index.__sizeof__() // 4
    values[:] = 1
    full = _prepared_graph.result_mapping(labels, values, paths=True, index=index)
    assert tuple(full) == labels and set(full.values()) == {1.0}
    assert index[1024] == 1024
