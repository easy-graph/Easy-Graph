"""Result ownership, boundary checks and actual CUDA execution of compact metrics."""

import copy
import importlib.util
import pickle
import sys

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _prepared_graph as host
from easygraph.gpu._cooperative_topology import _materialize


@pytest.mark.parametrize("kind", ["Graph", "GraphC"])
@pytest.mark.parametrize("algorithm", ["kruskal", "prim", "boruvka"])
@pytest.mark.parametrize("maximum", [False, True])
def test_spanning_edges_skip_nan_at_any_depth(kind, algorithm, maximum):
    if kind == "GraphC":
        cpp = pytest.importorskip("cpp_easygraph")
        if not hasattr(cpp, "Graph"):
            pytest.skip("requires the native Graph binding")
    graph = getattr(eg, kind)()
    final = ("last", 4)
    graph.add_nodes_from(["remove", "a", 2, "c", final, "alone"])
    graph.add_edge("a", 2, cost=1)
    graph.add_edge(2, "c", cost=np.nan)
    graph.add_edge("c", final, cost=3)
    graph.add_edge("a", final, cost=2)
    graph.add_edge("a", "c", cost=4)
    graph.add_edge("c", "c", cost=99)
    graph.remove_node("remove")
    edges = eg.maximum_spanning_edges if maximum else eg.minimum_spanning_edges
    with pytest.raises(ValueError, match="NaN"):
        list(edges(graph, algorithm, "cost"))
    chosen = list(edges(graph, algorithm, "cost", ignore_nan=True))
    assert sorted(d["cost"] for u, v, d in chosen) == (
        [1, 3, 4] if maximum else [1, 2, 3]
    )
    assert all(u != v for u, v, _ in chosen)
    tree_fn = eg.maximum_spanning_tree if maximum else eg.minimum_spanning_tree
    tree = tree_fn(graph, algorithm=algorithm, weight="cost", ignore_nan=True)
    assert set(tree) == set(graph)
    assert sorted(d["cost"] for _, _, d in tree.edges) == sorted(
        d["cost"] for _, _, d in chosen
    )
    tree["a"][2]["cost"] = 7
    assert graph["a"][2]["cost"] == 1
    graph[2]["c"]["cost"] = 0
    updated = list(edges(graph, algorithm, "cost"))
    assert sorted(d["cost"] for u, v, d in updated) == (
        [1, 3, 4] if maximum else [0, 1, 2]
    )
    assert len(list(edges(graph, algorithm, weight=None, data=False))) == 3


def _native_forest():
    cpp = host._native()
    if not hasattr(cpp, "_graph_unpack_forest"):
        pytest.skip("requires native graph views")
    return cpp


def test_forest_rows_are_owned_reusable_and_editable(monkeypatch):
    cpp = _native_forest()
    names = [i if i % 2 else str(i) for i in range(260)]
    graph = eg.Graph()
    graph.add_nodes_from(names)
    tree = eg.Graph()
    tree.add_nodes_from(names)
    for i in range(1, 257):
        graph.add_edge(names[i], names[i // 2], weight=i)
    state = host.PreparedGraph(graph, host.DeviceViews(0))
    u, v, _ = state.edges("weight")
    order = np.arange(len(u) - 1, -1, -1)
    for e in order:
        a, b = names[u[e]], names[v[e]]
        tree.add_edge(a, b, **graph[a][b])

    def make():
        return _materialize(state, u, v, order)

    assert not _materialize(state, u, v, order[:0]).edges
    result = make()
    restored = pickle.loads(pickle.dumps(make()))
    for actual in (restored, make().copy(), copy.copy(make()), copy.deepcopy(make())):
        assert actual.edges == tree.edges and list(actual) == names
        assert [list(actual[i]) for i in names] == [list(tree[i]) for i in names]

    # A graph returned to the caller must survive cache eviction and
    # disabling subsequent native calls, even before first access.
    monkeypatch.delattr(cpp, "_graph_unpack_forest")
    result.cache.clear()
    edges = result.edges
    assert edges == tree.edges
    a, b, attrs = edges.pop()
    edges.reverse()
    assert result.edges == tree.edges
    old = result._mutation_generation
    attrs["weight"] = -8
    assert result._mutation_generation > old
    assert result[b][a] is attrs is result[a][b]
    assert graph[a][b]["weight"] == restored[a][b]["weight"] != -8
    result.remove_node(b)
    result.add_edge(a, "new", weight=0)
    assert b not in result and result["new"][a]["weight"] == 0
    assert result.node_index["new"] == len(result) - 1


@pytest.mark.parametrize("edges", [False, True])
def test_corrupt_forest_record_never_exposes_a_partial_list(edges):
    unpack = _native_forest()._graph_unpack_forest
    for a, b, position in (
        (-1, 2, 1),
        (0, 3, 1),
        (1, 1, 1),
        (0, 2, 0),
        (1, 2, -1),
        (1, 2, 2),
    ):
        raw = np.array([[0, 1, 0], [a, b, position]], dtype="i8").tobytes()
        with pytest.raises(ValueError):
            unpack(("x", 2, "z"), raw, ({}, {}), edges)
    with pytest.raises(ValueError):
        unpack((0, 1), b"short", ({},), edges)


@pytest.fixture
def cuda_binding(monkeypatch):
    cpp = host._native()
    if not hasattr(getattr(cpp, "_CompactWorkflow", None), "_centrality"):
        pytest.skip("requires the compiled CUDA extension")
    if not cpp._compact_cooperative(0):
        pytest.skip("requires a visible CUDA device with cooperative launch")
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    yield cpp
    assert "cupy" not in sys.modules


@pytest.fixture
def compiled(cuda_binding):
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("public GPU dispatch requires a discoverable CuPy package")
    with eg.gpu.use(devices=(0,)):
        yield cuda_binding


@pytest.mark.gpu
def test_compiled_metrics_keep_fused_outputs_separate(compiled):
    graph = eg.gpu.from_csr([0, 2, 3, 4, 4], [1, 2, 2, 0], directed=True)
    jobs = ["bc", "closeness", "scc", "bellman_ford"]
    for fuse in (True, False):
        run = eg.gpu.run(graph, jobs, source=0, output="array", fuse=fuse)
        assert all(step.solver == "compiled_csr" for step in run.steps)
        assert run.cache.get("shared_traversals", 0) == int(fuse)
        logical = (len(graph) + 1 + 4) * 4
        assert run.cache["new_input_bytes"] == (logical if fuse else 0)
        assert run.cache["reused_input_bytes"] == logical * (2 if fuse else 4)
        if fuse:
            assert run.steps[1].reused_input_bytes == 0
        assert run.steps[1].shared_with == ("bc" if fuse else None)
        np.testing.assert_allclose(run.last("bc"), [1 / 6, 0, 1 / 6, 0])
        run.last("bc")[:] = -1
        np.testing.assert_allclose(run.last("closeness"), [2 / 3, 4 / 9, 4 / 9, 0])
        np.testing.assert_array_equal(run.last("scc"), [0, 0, 0, 3])
        np.testing.assert_array_equal(run.last("bellman_ford"), [[0, 1, 1, np.inf]])
        run.last("closeness")[:] = -2


@pytest.mark.gpu
@pytest.mark.parametrize("d", [128, 129, 255, 256, 512])
def test_clustering_and_ego_order_across_hub_boundary(compiled, d):
    graph = eg.Graph()
    graph.add_nodes_from(range(d + 2))
    graph.add_edges_from([(0, i) for i in range(1, d + 1)] + [(1, 2)])
    fields = ("constraint", "efficiency", "hierarchy", "effective_size")
    jobs = ["lcc", ("ego_metrics", {"metrics": fields})]
    run = eg.gpu.run(graph, jobs, output="array")
    assert all(step.solver == "compiled_csr" for step in run.steps)
    np.testing.assert_allclose(run.last("lcc")[:3], [2 / (d * (d - 1)), 1, 1])
    rows = run.last("ego_metrics")
    np.testing.assert_allclose(
        rows[[0, 1, 3], 0], [(d + 2.5) / d**2, 1 - 2 / d**2, d - 2 / d]
    )
    assert np.isnan(rows[0, -1]) and rows[2, -1] == 0
    assert rows[2, 0] > 0
    graph.remove_edge(1, 2)
    assert eg.effective_size(graph)[0] == d
    np.testing.assert_allclose(rows[3, 0], d - 2 / d)


@pytest.mark.gpu
def test_hubs_above_index_budget_preserve_all_ties(compiled):
    # K(256, 256) plus isolates. At this size 512 bitmaps exceed 8 MiB.
    # There are no triangles, so each alter contributes exactly 1/256².
    n, k = 131073, 256
    row = np.full(n + 1, 2 * k * k, dtype=np.int32)
    row[: 2 * k] = np.arange(2 * k) * k
    side = np.tile(np.arange(k, dtype=np.int32), k)
    g = eg.gpu.from_csr(row, np.r_[side + k, side], directed=False)
    run = g.run(
        [("ego_metrics", {"metrics": ("constraint", "effective_size")})], output="array"
    )
    assert run.steps[0].solver == "compiled_csr"
    constraint, size = run.steps[0].value
    np.testing.assert_allclose(constraint[: 2 * k], 1 / k)
    np.testing.assert_allclose(size[: 2 * k], k)
    assert np.isnan(constraint[2 * k :]).all() and np.isnan(size[2 * k :]).all()


@pytest.mark.gpu
def test_mst_reorders_weights_without_reusing_stale_selection(compiled):
    graph = eg.Graph()
    graph.add_nodes_from(range(300))
    graph.add_weighted_edges_from([(0, 1, 2), (0, 2, 1), (1, 2, 2)])
    for alg in ("prim", "kruskal", "boruvka"):
        tree = eg.minimum_spanning_tree(graph, algorithm=alg)
        assert eg.gpu.last_execution()["solver"] == "compiled_csr"
        assert {e[:2] for e in tree.edges} == {(0, 1), (0, 2)}
        assert list(tree) == list(graph)
    graph[1][2]["weight"] = -1
    changed = eg.minimum_spanning_tree(graph)
    assert {e[:2] for e in changed.edges} == {(0, 2), (1, 2)}
    assert tree[0][1]["weight"] == 2


@pytest.mark.gpu
def test_compiled_metric_binding_rejects_invalid_geometry(cuda_binding):
    layout = cuda_binding._CompactWorkflow(
        0, np.array([0, 1, 2], "i4"), np.array([1, 0], "i4"), None, True
    )
    for slots, rows in ((0, 1), (0x11, 2), (0x31, 2), (1, 2), (0xFFFF, 5)):
        with pytest.raises(ValueError):
            layout._ego(slots, rows)
    for pairs in (
        np.array([[0, 2]], "i4"),
        np.array([[1, -1]], "i4"),
        np.empty((1, 3), "i4"),
        np.empty((1, 2), "f8"),
    ):
        with pytest.raises(ValueError):
            layout._forest(pairs, False)
    for request in (
        (False, False, False, 0, 256, True),
        (True, False, False, 0, 17, False),
        (False, False, True, 3, 256, False),
    ):
        with pytest.raises(ValueError):
            layout._centrality(*request)
    np.testing.assert_array_equal(layout._strong(), [0, 0])


@pytest.mark.gpu
def test_selected_closeness_keeps_labels_and_direction(compiled):
    g = eg.DiGraph()
    end = ("v", 2)
    g.add_nodes_from([end, 1, "a", "alone"])
    g.add_edges_from([("a", 1), (1, end)])
    query = (1, "alone", "a", 1)
    run = eg.gpu.run(g, ["bc", ("closeness", {"sources": iter(query)})])
    assert not run.cache.get("shared_traversals")
    assert [s.solver for s in run.steps] == ["compiled_csr", "compiled_csr"]
    prior = run.last("closeness")
    np.testing.assert_allclose(prior, [1 / 3, 0, 4 / 9, 1 / 3])
    g.add_edge(1, "alone")
    got = eg.closeness_centrality(g, sources=[1, end])
    assert eg.gpu.last_execution()["solver"] == "compiled_csr"
    np.testing.assert_allclose(got, [2 / 3, 0])
    np.testing.assert_allclose(prior, [1 / 3, 0, 4 / 9, 1 / 3])


@pytest.mark.gpu
@pytest.mark.parametrize("width", [5, 32])
def test_selected_closeness_retries_long_paths(compiled, width):
    # Forward jumps of length 1..width. At width 5 the mask traversal
    # exhausts its depth limit. Both kernels must preserve all 65 slots.
    n = 2049
    end = np.minimum(n, np.arange(n) + width + 1)
    row = np.r_[0, (end - np.arange(n) - 1).cumsum()]
    col = [v for u in range(n) for v in range(u + 1, end[u])]
    g = eg.gpu.from_csr(row, col)
    sources = [n - 1, 8, n - 2, 8, 0] * 13
    totals = np.r_[0, ((np.arange(n - 1) // width) + 1).cumsum()]
    expected = [
        r * r / ((n - 1) * totals[r]) if r else 0 for r in (n - 1 - s for s in sources)
    ]
    run = g.run([("closeness", {"sources": sources})], cycles=2)
    assert len(run.steps) == 2
    for step in run.steps:
        assert step.solver == "compiled_csr"
        np.testing.assert_allclose(step.value, expected, rtol=1e-13)


@pytest.mark.gpu
def test_brokers_reuse_hub_layout_beyond_small_graph_limit(compiled):
    n = 32770
    row = np.r_[0, np.arange(n - 1, 2 * n - 1, dtype="i4")]
    col = np.r_[np.arange(1, n, dtype="i4"), np.zeros(n - 1, dtype="i4")]
    g = eg.gpu.from_csr(row, col, directed=False)
    result = eg.gpu.brokers(g, k=32, output="array", profile=True)
    assert result["source"] == 0
    assert [v for v, _ in result["ranked"]] == list(range(32))
    np.testing.assert_allclose(
        [s for _, s in result["ranked"]], [1] + [(n - 1) / (2 * n - 3)] * 31
    )
    np.testing.assert_allclose(result["effective_size"][:2], [n - 1, 1])
    np.testing.assert_allclose(result["constraint"][:2], [1 / (n - 1), 1])
    np.testing.assert_array_equal(result["distances"], np.arange(n) != 0)
    np.testing.assert_array_equal(result["components"], 0)
    cache = eg.gpu.cache_info()
    assert cache["misses"] == cache["views"] == 1 and cache["hits"] == 3
    size = (len(row) + len(col)) * 4
    assert [r["new_input_bytes"] for r in result["profile"]] == [size, 0, 0, 0]
    assert [r["reused_input_bytes"] for r in result["profile"]] == [0] + [size] * 3
    assert {r["solver"] for r in result["profile"]} == {"compiled_csr"}


@pytest.mark.gpu
def test_selected_closeness_binding_guards_sources(cuda_binding):
    layout = cuda_binding._CompactWorkflow(
        0, np.array([0, 1, 2], "i4"), np.array([1, 0], "i4"), None, True
    )
    for bad in (
        np.array([], "i4"),
        np.array([-1], "i4"),
        np.array([2], "i4"),
        np.array([0, 0, 1], "i4"),
        np.array([[0]], "i4"),
        np.array([0], "f4"),
        np.array([0, 1, 0], "i4")[::2],
    ):
        with pytest.raises(ValueError):
            layout._centrality(False, False, False, 0, 256, False, bad)
    valid = np.array([1], "i4")
    with pytest.raises(ValueError):
        layout._centrality(True, False, False, 0, 256, False, valid)
    scores, tail, _ = layout._centrality(False, False, False, 0, 256, False, valid)
    np.testing.assert_array_equal(scores, [1])
    assert not len(tail)
