"""Check all host fallbacks against small independent graph answers."""

import pickle

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _compact


@pytest.fixture
def compiled(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(getattr(cpp, "_CentralityRows", None), "transition"):
        pytest.skip("requires the compact host workflow extension")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return cpp


@pytest.mark.parametrize("fuse", [False, True])
def test_unit_path_reuse_preserves_results_and_retention(monkeypatch, fuse):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.gpu.from_csr([0, 2, 3, 4, 4, 4], [1, 2, 2, 3])
    sequence = ["bfs", "sssp"] * 3
    expected = {"bfs": [0, 1, 1, 2, -1], "sssp": [[0, 1, 1, 2, np.inf]]}
    for keep in ("none", "all"):
        run = graph.run(sequence, source=0, fuse=fuse, keep=keep)
        assert [s.operation for s in run.steps] == sequence
        assert [s.shared_with for s in run.steps] == [None, "bfs" if fuse else None] * 3
        assert run.cache.get("shared_traversals", 0) == (3 if fuse else 0)
        for step in run.steps:
            assert step.backend == "default" and step.devices == ()
            if keep == "none":
                assert step.value is None
            else:
                np.testing.assert_array_equal(step.value, expected[step.operation])


def test_clustering_rejects_malformed_arrays_before_traversal(compiled):
    run = compiled._graph_clustering_csr
    row = np.array([0, 2, 4, 6], dtype=np.int32)
    col = np.array([1, 2, 0, 2, 0, 1], dtype=np.int32)
    denom = np.full(3, 2.0)
    np.testing.assert_array_equal(run(row, col, None, denom), np.ones(3))
    with pytest.raises(ValueError):
        run(row, col + 1, None, denom)
    with pytest.raises(ValueError):
        run(row[[0, 2, 1, 3]], col, None, denom)
    with pytest.raises(ValueError):
        run(row, col, np.zeros(5), denom)
    with pytest.raises(ValueError):
        run(row, col, None, denom[:2])


def test_paths_labels_and_edits_survive_reuse(compiled):
    graph = eg.gpu.from_coo(
        [0, 0, 1, 3, 4, 5],
        [1, 2, 2, 1, 4, 6],
        np.array([255, 40, 0, 3, 0, 2], dtype=np.uint8),
        num_nodes=8,
    )
    jobs = [("sssp", {"sources": [0, 3, 0]}), "wcc", "bfs", "pr"]
    before = graph.run(jobs, source=0)
    np.testing.assert_array_equal(before.last("wcc"), [0, 0, 0, 0, 4, 5, 5, 7])
    np.testing.assert_array_equal(before.last("bfs"), [0, 1, 1, -1, -1, -1, -1, -1])
    inf = np.inf
    np.testing.assert_array_equal(
        before.last("sssp"),
        [[0, 255, 40, inf, inf, inf, inf, inf], [inf, 3, 3, 0, inf, inf, inf, inf]],
    )
    assert graph._cpu("bfs", {"source": 3}, False) == {1: 1, 2: 2, 3: 0}
    assert graph._cpu("dijkstra", {"source": 0, "weight": None}, False) == {
        0: 0.0,
        1: 1.0,
        2: 1.0,
    }
    fork = pickle.loads(pickle.dumps(graph))
    graph.update_weights([(0, 1, 1.25)])
    changed = graph.run(jobs, source=0)
    np.testing.assert_array_equal(changed.last("sssp")[0, :3], [0, 1.25, 1.25])
    np.testing.assert_array_equal(changed.last("pr"), before.last("pr"))
    np.testing.assert_array_equal(
        fork.run(jobs, source=0).last("sssp"), before.last("sssp")
    )


@pytest.mark.parametrize("hub", [True, False])
@pytest.mark.parametrize("cost", [0.0, np.nextafter(0.0, 1.0), 1e308, 1.5])
def test_rank_both_orientations_and_zero_strength(compiled, hub, cost):
    # Each source has two outgoing arcs. The second half of the graph is
    # dangling. Either many rows write to the same pair or each pair is unique.
    n = 48
    u = np.repeat(np.arange(n // 2), 2)
    v = np.arange(n) if not hub else np.tile([n - 2, n - 1], n // 2)
    w = np.full(len(v), cost)
    w[0:3] = 0.0
    graph = eg.gpu.from_coo(u, v, w, num_nodes=n)
    for step in range(2):
        if step:
            graph.update_weights([(0, int(v[0]), 0.25)])
            w[0] = 0.25
        for weighted in (True, True, False, True):
            matrix = np.zeros((n, n))
            matrix[u, v] = w if weighted else 1.0
            scale = matrix.max(axis=1)
            matrix[scale > 0] /= scale[scale > 0, None]
            matrix[scale == 0] = 1.0
            matrix /= matrix.sum(axis=1, keepdims=True)
            expected = np.linalg.solve(
                np.eye(n) - 0.85 * matrix.T, np.full(n, 0.15 / n)
            )
            options = {
                "weight": "weight" if weighted else None,
                "tol": 1e-15,
                "max_iter": 1000,
            }
            scores = graph._cpu("pr", options, True)
            np.testing.assert_allclose(scores, expected, atol=1e-13, rtol=1e-12)
            assert graph._centrality_rows.rank is not None
            scores[:] = -1.0  # Never cache the returned vector.


def test_small_budget_drops_to_sparse_algorithms(compiled, monkeypatch):
    graph = eg.gpu.from_edgelist([(0, 1, 2), (1, 2, 1), (2, 2, 0)])
    before = graph.run("w1", source=0)
    fresh = pickle.loads(pickle.dumps(graph))
    monkeypatch.setattr(_compact, "_HOST_ROWS_LIMIT", 1)
    after = fresh.run("w1", source=0)
    assert not hasattr(fresh, "_centrality_rows")
    for op in ("bfs", "sssp", "pr", "wcc"):
        np.testing.assert_allclose(
            after.last(op), before.last(op), rtol=1e-12, atol=1e-14
        )


@pytest.mark.parametrize("stride", [1, 2])
def test_untrusted_native_columns_are_checked_and_owned(compiled, stride):
    ptr = np.array([0, 1, 2, 2], dtype=np.int32)
    col = np.array([1, 2], dtype=np.int32)
    costs = np.array([9, 7, 5, 3], dtype=np.uint8)[::stride][:2]
    expected = [0.0, 9.0, 9.0 + int(costs[1])]
    view = compiled._graph_centrality_csr(ptr, col, costs, True)
    costs[:] = 0
    np.testing.assert_array_equal(view.distances(0, True, False), expected)
    with pytest.raises(IndexError):
        view.distances(-1, False, True)
    with pytest.raises(IndexError):
        view.distances(3, True, False)
    with pytest.raises(ValueError):
        compiled._graph_centrality_csr(ptr, col, costs[:1], True)
    with pytest.raises(ValueError):
        compiled._graph_centrality_csr(ptr, col, costs.reshape(2, 1), True)


def test_host_rank_keeps_python_iteration_limits(compiled):
    graph = eg.gpu.from_edgelist([(0, 1), (1, 2)])
    # A large upper bound still converges on the first iteration at alpha=0.
    scores = graph._cpu("pr", {"alpha": 0.0, "max_iter": 1 << 35, "tol": 1e-9}, True)
    np.testing.assert_allclose(scores, np.full(3, 1.0 / 3.0))


def test_packed_host_view_updates_layout_and_rank_together(compiled):
    costs = np.array([2, 0, 1], dtype=np.uint8)
    graph = eg.gpu.from_coo([0, 0, 1], [1, 2, 2], costs)
    opts = {"weight": "weight", "max_iter": 50, "tol": 1e-12}
    before = graph._cpu("pr", opts, True)
    first = graph._centrality_rows
    transition = first.rank[1]
    np.testing.assert_array_equal(before, graph._cpu("pr", opts, True))
    assert first.rank[1] is transition
    graph.update_weights([(0, 1, 0), (0, 2, 2)])
    after = graph._cpu("pr", opts, True)
    assert graph._centrality_rows is not first and after[2] > before[2]
    # A live reader of the old transition still sees the original scores.
    np.testing.assert_array_equal(transition.dense(0.85, 50, 1e-12, False), before)


def _slice_case(copies, n=1024):
    """Build repeated destinations, unequal row lengths, zero strengths and sinks."""
    if copies:
        degrees = np.repeat([1, 2, 7, 8, 9, 46, 47, 48, 49, 127, 128, 129], copies)
    else:
        # All rows fit exactly, including the rows with no inbound arcs.
        degrees = np.full(128, 32)
    u = np.concatenate([np.arange(d) for d in degrees])
    v = np.repeat(np.arange(len(degrees)), degrees)
    costs = ((u * 7 + v * 11) % 17).astype(float)
    costs[u == 1] = np.nextafter(0.0, 1.0)
    costs[u == 2] = 1.7e308
    costs[u == 3] = 0.0
    graph = eg.gpu.from_coo(u, v, costs, num_nodes=n)
    return graph, u, v, costs


def _reference_steps(n, u, v, costs, alpha, count, lazy=False):
    # Normalize by peak first so the reference also handles overflowing sums.
    peak = np.zeros(n)
    np.maximum.at(peak, u, costs)
    weights = costs / np.where(peak[u] == 0, 1.0, peak[u])
    total = np.bincount(u, weights, minlength=n)
    probability = weights / np.where(total[u] == 0, 1.0, total[u])
    x = np.full(n, 1.0 / n)
    for _ in range(count):
        sent = np.bincount(v, x[u] * probability, minlength=n)
        y = alpha * sent + (1.0 - alpha + alpha * x[total == 0].sum()) / n
        x = (x + y) * 0.5 if lazy else y
    return x / x.sum()


@pytest.mark.parametrize("copies", [0, 7, 8, 9, 15, 16, 17])
def test_equal_degree_slices_and_scalar_tail(compiled, copies):
    graph, u, v, values = _slice_case(copies)
    for weight in (None, "weight"):
        costs = values if weight else np.ones_like(values)
        for iterations in (1, 20, 21):
            options = dict(weight=weight, max_iter=iterations, tol=0.0, alpha=0.87)
            result = graph._cpu("pr", options, True)
            expected = _reference_steps(len(graph), u, v, costs, 0.87, iterations)
            np.testing.assert_allclose(result, expected, atol=1e-15, rtol=2e-13)
            assert graph._centrality_rows.rank is not None


def test_sliced_reduction_owns_its_workspace(compiled):
    from concurrent.futures import ThreadPoolExecutor

    graph, u, v, values = _slice_case(9, n=1027)
    options = dict(weight="weight", tol=1e-13 / len(graph), max_iter=1000)
    initial = graph._cpu("pr", options, True)
    expected = _reference_steps(len(graph), u, v, values, 0.85, 256)
    np.testing.assert_allclose(initial, expected, atol=1e-14, rtol=3e-13)
    plan = graph._centrality_rows.rank[1]

    def check(i):
        lazy = bool(i % 2)
        alpha = 0.7 + 0.02 * i
        expected = _reference_steps(len(graph), u, v, values, alpha, 19 + i, lazy)
        actual = plan.dense(alpha, 19 + i, 0.0, lazy)
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=2e-13)
        actual[:] = np.nan

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(check, range(12)))
    graph.update_weights([(0, 0, 9.0)])
    values[(u == 0) & (v == 0)] = 9.0
    fresh = graph._cpu("pr", options, True)
    np.testing.assert_allclose(
        fresh,
        _reference_steps(len(graph), u, v, values, 0.85, 256),
        atol=1e-14,
        rtol=3e-13,
    )
    assert not np.array_equal(fresh, initial)
    np.testing.assert_array_equal(
        plan.dense(0.85, 1000, options["tol"], False), initial
    )


def test_unit_traversal_final_vertex_mid_row_and_cycles(compiled):
    # The last three entries in row 3 revisit known vertices after every
    # vertex has already entered the queue.
    graph = eg.gpu.from_coo([0] * 3 + [3] * 5, [3, 4, 5, 1, 2, 3, 4, 5])
    view = graph._workflow_view(None)
    for src, hops in ((0, [0, 2, 2, 1, 1, 1]), (4, [-1, -1, -1, -1, 0, -1])):
        levels = view.distances(src, False, True)
        costs = view.distances(src, False, False)
        assert levels.dtype == np.int32 and costs.dtype == np.float64
        np.testing.assert_array_equal(levels, hops)
        np.testing.assert_array_equal(costs, np.where(levels < 0, np.inf, levels))

    loop = eg.gpu.from_coo([0, 1, 2, 3, 5], [1, 2, 1, 3, 4], num_nodes=7)
    result = loop.run(["bfs", "sssp", "wcc"], source=0, fuse=False)
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 2, -1, -1, -1, -1])
    np.testing.assert_array_equal(result.last("wcc"), [0, 0, 0, 3, 4, 4, 6])
    assert np.isinf(result.last("sssp")[0, 3:]).all()


def test_component_minima_after_forward_and_reverse_arcs(compiled):
    # An early neighbor can seed each tree. The sole link from 7 to 2
    # must still join the two dense components, without touching the third.
    edges = [
        (u, v)
        for start in (0, 4, 8)
        for u in range(start, start + 4)
        for v in range(start, start + 4)
    ]
    for i, extra in enumerate(([], [(7, 2)], [(2, 7), (10, 6)])):
        u, v = zip(*(edges + extra))
        graph = eg.gpu.from_coo(u, v, num_nodes=13)
        labels = graph._workflow_view(None).weak_labels()
        expected = [[0, 4, 8], [0, 0, 8], [0, 0, 0]][i]
        np.testing.assert_array_equal(labels, np.r_[np.repeat(expected, 4), 12])


def test_strong_labels_reuse_rows_and_keep_completed_components_separate(compiled):
    # Visit 4 before 2. Its component must still use 2 as its label.
    # Edges from 5 to completed components cannot merge their labels.
    g = eg.gpu.from_edgelist(
        [(0, 1), (1, 0), (1, 4), (4, 2), (2, 4), (3, 3), (5, 1), (5, 2)], num_nodes=7
    )
    view = g._workflow_view(None)
    labels = view.strong_labels()
    np.testing.assert_array_equal(labels, [0, 0, 2, 3, 2, 5, 6])
    labels[:] = -1
    run = g.run(["wcc", "scc"], output="array")
    np.testing.assert_array_equal(run.last("wcc"), [0, 0, 0, 3, 0, 0, 6])
    np.testing.assert_array_equal(run.last("scc"), [0, 0, 2, 3, 2, 5, 6])
    assert g._workflow_view(None) is view

    src = np.arange(100000, dtype=np.int32)
    chain = eg.gpu.from_coo(src, src + 1, num_nodes=len(src) + 1)
    np.testing.assert_array_equal(
        chain._workflow_view(None).strong_labels(), np.arange(len(chain))
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_sparse_page_rank_columns_and_empty_destinations(compiled, degree):
    n = 2053
    src = np.arange(n - 2, dtype=np.int32)
    dst = (src + 1) % n
    if degree == 2:
        # Both edges are distinct, with one very frequent destination.
        src, dst = np.repeat(src, 2), np.column_stack((np.zeros_like(src), dst)).ravel()
    costs = np.where(np.arange(len(src)) % 17 == 0, 0.0, 2.0)
    costs[3] = np.nextafter(0.0, 1.0)
    g = eg.gpu.from_coo(src, dst, costs, num_nodes=n)
    for weight in ("weight", None):
        chosen = costs if weight else np.ones_like(costs)
        walk = g._workflow_view(weight, rank=True).transition(weight is not None)
        for alpha, lazy in ((0.85, False), (1.0, True)):
            expected = _reference_steps(n, src, dst, chosen, alpha, 17, lazy)
            actual = walk.dense(alpha, 17, 0.0, lazy)
            np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=2e-13)


@pytest.mark.parametrize("dtype", [None, "u1", "f8"])
def test_compact_path_rows_are_ordered_independent_and_reset(compiled, dtype):
    # Include zero costs, decreases of pending labels, an isolated vertex and
    # alternating sources in disconnected components.
    values = [54, 1, 0, 3, 0, 7, 3, 1]
    weights = None if dtype is None else np.array(values, dtype=dtype)
    if dtype == "f8":
        weights[3] = 0.125
    g = eg.gpu.from_coo(
        [0, 0, 1, 2, 2, 3, 4, 5], [1, 2, 2, 1, 3, 0, 5, 4], weights, num_nodes=7
    )
    sources = [3, 0, 6, 2, 4, 3, 5]
    params = dict(sources=sources, weight="weight")
    result = g._cpu("sssp", params, True)
    view = g._workflow_view("weight")
    expected = np.stack(
        [view.distances(i, True, False) for i in dict.fromkeys(sources)]
    )
    np.testing.assert_array_equal(result, expected)
    assert result.flags.c_contiguous and result.flags.owndata
    result.fill(-7)
    np.testing.assert_array_equal(g._cpu("bellman_ford", params, True), expected)
    assert view.distance_rows([], True).shape == (0, 7)
    with pytest.raises(IndexError):
        view.distance_rows([2, 7], False)
    np.testing.assert_array_equal(
        view.distance_rows([4, 1, 4], False),
        np.stack([view.distances(i, False, False) for i in (4, 1, 4)]),
    )


@pytest.mark.parametrize(
    "unit", [1.0, 0.5, 0.125, 2.0**-16, 0.1, np.nextafter(0.5, 1.0)]
)
def test_shortest_path_bucket_wrap_and_fractional_fallback(compiled, unit):
    # Three layers of competing relaxations cross the 256-slot boundary.
    # Reuse a drained frontier across disconnected sources. A fraction just
    # above a half cannot be silently rounded onto the half-integer grid.
    sp = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    n = 1031
    v = np.arange(n - 1, dtype=np.int32)
    src = np.concatenate([v[:-1], v[:-2], v[:-3]])
    dst = np.concatenate([v[1:], v[2:], v[3:]])
    cost = (
        np.concatenate(
            [
                np.full(len(v) - 1, 250.0),
                np.full(len(v) - 2, 255.0),
                np.full(len(v) - 3, 110.0),
            ]
        )
        * unit
    )
    cost[10:30] = 0
    a = sp.csr_matrix((cost, (src, dst)), shape=(n, n))
    view = compiled._graph_centrality_csr(a.indptr, a.indices, a.data, True)
    ids = [0, n - 1, 50, 1, 0, n - 2]
    expected = csgraph.dijkstra(a, directed=True, indices=ids)
    np.testing.assert_array_equal(view.distance_rows(ids, True), expected)
    np.testing.assert_array_equal(view.distances(0, True, False), expected[0])
    np.testing.assert_array_equal(view.distance_rows(ids[::-1], True), expected[::-1])


def test_local_frontier_mixed_widths_and_final_row(compiled):
    sp = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    n = 4129
    v = np.arange(n, dtype=np.int32)
    src = np.concatenate([v, v, v, v, v[::17]])
    dst = np.concatenate([v + 1, v + 7, v + 15, v + 31, v[::17] + 151]) % n
    a = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    view = compiled._graph_centrality_csr(a.indptr, a.indices, None, True)
    ids = [n - 10, 0, n // 2]
    expected = csgraph.dijkstra(a, directed=True, indices=ids, unweighted=True)
    np.testing.assert_array_equal(view.distance_rows(ids, False), expected)
    for source, row in zip(ids, expected):
        np.testing.assert_array_equal(view.distances(source, False, True), row)


@pytest.mark.parametrize("increment", [0.0, 0.1, 1.25, 255, 2.0**1023])
def test_equal_increments_and_stale_zero_cost_entries(compiled, increment):
    # Vertex 1 is first discovered at positive cost, then improved by the
    # zero-cost detour through 2. Vertex 5 points back to the origin.
    row = np.array([0, 2, 3, 5, 6, 7, 8, 8], dtype="i4")
    col = np.array([1, 2, 3, 1, 3, 4, 5, 0], dtype="i4")
    weights = np.array([increment, 0, increment, 0, increment, increment, increment, 0])
    twice = increment + increment
    expected = [0, 0, 0, increment, twice, twice + increment, np.inf]
    for dtype in ["u1", "f8"] if increment in (0, 255) else ["f8"]:
        view = compiled._graph_centrality_csr(row, col, weights.astype(dtype), True)
        result = view.distance_rows([0, 6, 0], True)
        np.testing.assert_array_equal(result[[0, 2]], [expected, expected])
        np.testing.assert_array_equal(result[1], [np.inf] * 6 + [0])
        np.testing.assert_array_equal(view.distances(0, True, False), expected)


def test_dense_sorted_runs_with_a_gap_and_outgoing_tail(compiled):
    n = 512
    # The first range has a hole. Visiting an inner row must still
    # discover the missing vertex, whose last edge leaves its block.
    rows = [np.arange((i // 64) * 64, (i // 64 + 1) * 64, dtype="i4") for i in range(n)]
    rows[0] = np.delete(rows[0], 3)
    rows[3] = np.append(rows[3], np.int32(191))
    rows[191] = np.array([3, 127, 190, 191, 192], dtype="i4")
    offsets = np.r_[0, np.cumsum([len(row) for row in rows])].astype("i4")
    view = compiled._graph_centrality_csr(offsets, np.concatenate(rows), None, True)
    first = view.distances(0, False, True)
    assert tuple(first[[0, 3, 63, 127, 191, 192, 305]]) == (0, 2, 1, 4, 3, 4, -1)
    real = view.distance_rows([0, 320, 0], True)
    expected = np.where(first < 0, np.inf, first)
    np.testing.assert_array_equal(real[0], expected)
    np.testing.assert_array_equal(real[2], expected)
    assert np.isfinite(real[1]).sum() == 64
    assert real[1, 320] == 0


def test_run_components_merge_into_a_prefix_and_reset_on_a_forward_gap(compiled):
    idx = np.arange(13, dtype="i4")
    for target, expected in [
        (2, [0, 0, 0, 0, 4, 4, 4, 0, 0, 0, 0, 0]),
        (11, [0, 0, 0, 0, 4, 4, 4, 7, 7, 7, 7, 7]),
    ]:
        cols = np.array([1, 2, 3, 0, 5, 6, 5, 8, target, 10, 11, 7], dtype="i4")
        view = compiled._graph_centrality_csr(idx, cols, None, True)
        np.testing.assert_array_equal(view.weak_labels(), expected)


@pytest.mark.parametrize("weighted", ["unit", "ticks", "uniform", "decimal"])
def test_parallel_distance_blocks_own_each_output_row(compiled, monkeypatch, weighted):
    n = 8192
    base = np.arange(n, dtype="i4")
    neighbors = np.sort(
        (base[:, None] + np.array([1, 3, 5, 7, 11, 97], dtype="i4")) % n, axis=1
    ).ravel()
    row = np.arange(n + 1, dtype="i4") * 6
    weights = np.random.default_rng(83).integers(0, 129, len(neighbors)).astype("f8")
    if weighted == "unit":
        weights = None
    elif weighted == "uniform":
        weights = np.where(weights < 12, 0.0, 1.25)
    else:
        weights /= 8 if weighted == "ticks" else 100
    view = compiled._graph_centrality_csr(row, neighbors, weights, True)
    sources = [0, n - 1, 0, 758, 1, 54, 51, 76, n - 2, 400, 0, 54, 2, 5, 7, 3, 1]
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "4")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    serial = view.distance_rows(sources, True)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    values = view.distance_rows(sources[::-1], True)
    np.testing.assert_array_equal(values, serial[::-1])
    values[0].fill(-3)
    np.testing.assert_array_equal(values[1:], serial[-2::-1])
    np.testing.assert_array_equal(view.distance_rows(sources, True), serial)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bridge", [False, True])
def test_partial_prefix_needs_outgoing_edges_and_a_late_gap(compiled, bridge, reverse):
    # 0 -> 1 <- 2 -> 3. Only an earlier row, not row 63, can link to 64.
    # One edge goes first in the unsorted copy and last in the sorted one.
    rows = [[1], [0], [1, 3], []] + [[i - 1] for i in range(4, 64)]
    rows.extend([[65], [64], [], [67]])
    if bridge:
        rows[2].append(65)
    if reverse:
        rows[2].reverse()
    offsets = np.r_[0, np.cumsum([len(row) for row in rows])].astype("i4")
    cols = np.array([v for row in rows for v in row], dtype="i4")
    view = compiled._graph_centrality_csr(offsets, cols, None, True)
    if reverse:
        assert view is None  # Compact CSR accepts only sorted, unique rows.
        adj = {i: {v: {} for v in row} for i, row in enumerate(rows)}
        view = compiled._graph_centrality_view(
            adj, {i: i for i in adj}, None, dict, True
        )
    expected = [0] * 64 + [0 if bridge else 64] * 2 + [66, 67]
    np.testing.assert_array_equal(view.weak_labels(), expected)


def test_connected_prefix_and_one_isolated_last_vertex(compiled):
    n = 4096
    v = np.arange(n, dtype="i4")
    for last in (n - 2, n - 1):
        offsets = 2 * np.minimum(v, last)
        offsets = np.r_[offsets, offsets[-1]].astype("i4")
        col = np.stack([v[:last], v[:last] + 1], axis=1)
        view = compiled._graph_centrality_csr(offsets, col.ravel(), None, True)
        expect = np.zeros(n, dtype="i4")
        if last == n - 2:
            expect[-1] = n - 1
        np.testing.assert_array_equal(view.weak_labels(), expect)


@pytest.mark.parametrize("sink", [False, True])
def test_single_weighted_rows_stop_at_sinks_cycles_and_overflow(compiled, sink):
    # A zero-cost cycle is visited once. Overflow leaves the remaining
    # vertices unreachable even when the final arc has cost zero.
    offsets = np.arange(9, dtype="i4")
    dest = np.array([1, 2, 1, 4, 5, 6, 7, 3], dtype="i4")
    huge = np.finfo("f8").max
    weight = np.array([1.25, 0.0, 0.0, huge, huge, 0.0, 0.5, 1.25])
    if sink:
        offsets[3:] -= 1
        dest, weight = np.delete(dest, 2), np.delete(weight, 2)
    view = compiled._graph_centrality_csr(offsets, dest, weight, True)
    inf = np.inf
    expected = [
        [0, 1.25, 1.25, inf, inf, inf, inf, inf],
        [inf, inf if sink else 0, 0, inf, inf, inf, inf, inf],
        [inf, inf, inf, 0, huge, inf, inf, inf],
        [inf, inf, inf, 1.75, huge, 0, 0, 0.5],
    ]
    ids = [0, 2, 3, 5]
    np.testing.assert_array_equal(view.distance_rows(ids, True), expected)
    for i, source in enumerate(ids):
        np.testing.assert_array_equal(view.distances(source, True, False), expected[i])


@pytest.mark.parametrize("width", [126, 127, 128, 129, 513])
def test_wide_heap_decreases_and_following_small_queries(compiled, width):
    sp = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    # Insert a wide row, decrease pending non-integral labels and reuse the
    # same worker for a tiny component, an isolated vertex and another hub.
    n = width + 4
    leaves = np.arange(1, width + 1, dtype="i4")
    src = np.r_[np.zeros(width, dtype="i4"), leaves[:-1], n - 3]
    dst = np.r_[leaves, leaves[1:], n - 2]
    cost = np.r_[0.1, 1 + (leaves[1:] * 43 % 101) / 10, np.full(width - 1, 0.013), 0.3]
    a = sp.csr_matrix((cost, (src, dst)), shape=(n, n))
    view = compiled._graph_centrality_csr(a.indptr, a.indices, a.data, True)
    ids = [n - 3, 0, n - 1, n - 3, 1, 0]
    expected = csgraph.dijkstra(a, directed=True, indices=ids)
    np.testing.assert_array_equal(view.distance_rows(ids, True), expected)
    reachable = np.isfinite(expected)
    total = np.where(reachable, expected, 0.0).sum(axis=1)
    closeness = np.divide(
        (reachable.sum(axis=1) - 1) ** 2,
        (n - 1) * total,
        out=np.zeros_like(total),
        where=total > 0,
    )
    np.testing.assert_allclose(view.scores(ids, False, True, False, -1, 1), closeness)


@pytest.mark.parametrize("threads", [1, 4])
def test_overlapping_bfs_sources_with_repeats_and_partial_words(
    compiled, monkeypatch, threads
):
    sp = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", str(threads))
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    # Permute IDs to separate adjacent vertices. Include long and short
    # paths, self-loops, a disconnected component and an isolated vertex.
    n = 4096
    rng = np.random.default_rng(769)
    ids = rng.permutation(n)
    u = np.repeat(ids[:3600], 4)
    v = rng.choice(ids[:3600], len(u))
    src = np.r_[u, ids[3600:-2], ids[0], ids[1]]
    dst = np.r_[v, ids[3601:-1], ids[1], ids[1]]
    a = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    a = a.maximum(a.T).tocsr()
    a.sort_indices()
    a.data[:] = 1.25
    view = compiled._graph_centrality_csr(a.indptr, a.indices, a.data, False)
    sources = [int(ids[i]) for i in ([0, 0, 1, 3600, -2, -1] + list(range(125)))]
    expected = csgraph.dijkstra(a, directed=True, indices=sources, unweighted=True)
    for count in (8, 12, 23, 24, 31, 32, 33, 64, 65, 131):
        rows = view.distance_rows(sources[:count], False)
        assert rows.flags.owndata and rows.flags.c_contiguous
        np.testing.assert_array_equal(rows, expected[:count])
    np.testing.assert_array_equal(
        view.distance_rows(sources[::-1], True), expected[::-1] * 1.25
    )


@pytest.mark.parametrize("weighted,lazy", [(False, False), (True, True)])
def test_parallel_pagerank_keeps_the_serial_stopping_iteration(
    compiled, monkeypatch, weighted, lazy
):
    sp = pytest.importorskip("scipy.sparse")
    n = 65539
    rng = np.random.default_rng(719082)
    dst = rng.integers(0, n, n * 6, dtype="i4")
    row = np.arange(n + 1, dtype="i4") * 6
    a = sp.csr_matrix((np.ones(dst.size, dtype="u1"), dst, row), shape=(n, n))
    a.sum_duplicates()
    a.sort_indices()
    a.data = rng.integers(0, 49, a.indices.size).astype("f8")
    view = compiled._graph_centrality_csr(a.indptr, a.indices, a.data, True)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "1")
    original = view.transition(weighted)
    alpha = 0.91 if lazy else 0.85
    first = original.dense(alpha, 1, 0.0, lazy)
    # Find adjacent representable tolerances at which serial execution
    # changes from multiple iterations to one. The two answers differ.
    lo, hi = 0.0, 2.0 / n
    while np.nextafter(lo, np.inf) < hi:
        mid = (lo + hi) * 0.5
        if np.array_equal(first, original.dense(alpha, 3, mid, lazy)):
            hi = mid
        else:
            lo = mid
    assert not np.array_equal(first, original.dense(alpha, 3, lo, lazy))
    np.testing.assert_array_equal(first, original.dense(alpha, 3, hi, lazy))
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "4")
    packed = view.transition(weighted)
    for threads in ("1", "3", "4"):
        monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", threads)
        for tol in (lo, hi, 0.0, 1e-19):
            np.testing.assert_array_equal(
                packed.dense(alpha, 5, tol, lazy), original.dense(alpha, 5, tol, lazy)
            )


def test_uniform_pagerank_requires_matching_in_and_out_degree(compiled):
    n = 4097
    ids = np.arange(n, dtype="i4")
    dst = (ids[:, None] + np.array([1, 3, 5, 8, 13], dtype="i4")) % n
    src = np.repeat(ids, dst.shape[1])
    counts = np.arange(n + 1, dtype="i4") * dst.shape[1]
    for changed in (False, True):
        if changed:
            dst[0, 0] = 0  # Out-degrees match. Two in-degrees now differ.
        cols = np.sort(dst, axis=1).ravel()
        rows = compiled._graph_centrality_csr(counts, cols, None, True)
        transition = rows.transition(False)
        for alpha, lazy in ((0.85, False), (1.0, True)):
            score = transition.dense(alpha, 9, 0.0, lazy)
            expected = _reference_steps(
                n, src, cols, np.ones(len(cols)), alpha, 9, lazy
            )
            np.testing.assert_allclose(score, expected, rtol=2e-13, atol=2e-15)
            assert (score.max() > score.min()) == changed


@pytest.mark.parametrize("threads", [1, 4])
def test_directed_unit_distances_resume_after_compact_depths(
    compiled, monkeypatch, threads
):
    sparse = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", str(threads))
    n = 131072
    order = np.random.default_rng(598).permutation(n)
    # Long directed path with back edges, self-loops and disconnected vertices.
    ids = np.arange(n - 3)
    x = np.repeat(order[ids], 3)
    y = order[np.stack([ids, ids + 1, np.maximum(0, ids - 9)], axis=1)].ravel()
    x = np.concatenate((x, np.tile(order[ids[::2]], 6)))
    jumps = (3, 5, 7, 8, 11, 14)
    y = np.concatenate((y, *(order[np.maximum(0, ids[::2] - k)] for k in jumps)))
    a = sparse.csr_matrix((np.ones(len(x)), (x, y)), shape=(n, n))
    a.sum_duplicates()
    a.sort_indices()
    starts = order[[0, 1, 400, -3, -1, 1, 500, 257, 254, 255, 256]]
    view = compiled._graph_centrality_csr(a.indptr, a.indices, None, True)
    expected = csgraph.dijkstra(a, directed=True, indices=starts, unweighted=True)
    assert np.isinf(expected[0, order[-1]])
    assert expected[0, order[254]] == 254 and expected[0, order[255]] == 255
    assert expected[0, order[256]] == 256 and expected[0, order[-3]] == n - 3
    np.testing.assert_array_equal(view.distance_rows(starts.tolist(), False), expected)


def test_undirected_distances_across_a_wide_frontier(compiled):
    sparse = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    n = 131072
    order = np.random.default_rng(7931).permutation(n)
    # A wide second level, back edges, a long narrow tail and isolates.
    ids = np.arange(1, n - 300)
    last = np.arange(n - 300, n - 2)
    u = np.concatenate((ids, ids, last))
    v = np.concatenate((ids % 4, 1 + ids % 7, last - 1))
    a = sparse.csr_matrix((np.ones(len(u)), (order[u], order[v])), shape=(n, n))
    a = a.maximum(a.T).tocsr()
    a.sort_indices()
    starts = order[[0, 2, 8, n - 301, -3, -1]]
    view = compiled._graph_centrality_csr(a.indptr, a.indices, None, False)
    expected = csgraph.dijkstra(a, directed=False, indices=starts, unweighted=True)
    assert expected[3, order[-3]] == 298
    assert np.isinf(expected[3, order[-1]])
    np.testing.assert_array_equal(view.distance_rows(starts.tolist(), False), expected)


def test_mixed_sinks_do_not_change_source_order(compiled, monkeypatch):
    sparse = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "4")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    n = 131072
    order = np.random.default_rng(84652).permutation(n)
    # Alternate sinks and vertices with six outgoing edges in random CSR order.
    u = np.arange(0, n, 2)
    v = (u[:, None] + np.arange(1, 7)) % n
    x, y = np.repeat(order[u], 6), order[v.ravel()]
    a = sparse.csr_matrix((np.ones(len(x)), (x, y)), shape=(n, n))
    starts = order[[1, 51, 0, 55, 1, 12, 8, 551, 12, 100, 101]]
    view = compiled._graph_centrality_csr(a.indptr, a.indices, None, True)
    expected = csgraph.dijkstra(a, directed=True, indices=starts, unweighted=True)
    assert np.isfinite(expected[0]).sum() == 1 and np.isfinite(expected[2]).all()
    np.testing.assert_array_equal(view.distance_rows(starts.tolist(), False), expected)


@pytest.mark.parametrize("directed", [False, True])
def test_switch_to_narrow_distances_preserves_other_components(compiled, directed):
    sparse = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    n = 1 << 19
    size = np.array([32, 255, 256, 257, 2047, 2048, 2049, 4096, 8192])
    starts = np.cumsum(np.r_[0, size])
    ends = np.r_[starts[1:], n]
    u = np.arange(n)
    v = (u + 1) % n
    v[ends - 1] = starts
    order = np.random.default_rng(533).permutation(n)
    a = sparse.csr_matrix((np.ones(n), (order[u], order[v])), shape=(n, n))
    a = a.maximum(a @ a if directed else a.T).tocsr()
    a.sort_indices()
    roots = order[starts]
    assert np.array_equal(np.diff(a.indptr), np.full(n, 2))
    view = compiled._graph_centrality_csr(a.indptr, a.indices, None, directed)
    expected = csgraph.dijkstra(a, directed=directed, indices=roots, unweighted=True)
    assert np.array_equal(np.isfinite(expected).sum(axis=1), ends - starts)
    np.testing.assert_array_equal(view.distance_rows(roots.tolist(), False), expected)


def test_bitmap_to_wide_search_resets_a_later_source(compiled, monkeypatch):
    sparse = pytest.importorskip("scipy.sparse")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    monkeypatch.setenv("EGGPU_HOST_PLAN_THREADS", "1")
    n = 1 << 19
    order = np.random.default_rng(1464).permutation(n)
    u = np.arange(n)
    v = (u + 1) % n
    v[379], v[-1] = 0, 380
    # After a 300-hop path, a hub takes a still small component
    # directly from a visited bitmap to wide distances.
    src = np.r_[u, u, np.full(78, 300)]
    dst = np.r_[u, v, np.arange(302, 380)]
    a = sparse.csr_matrix((np.ones(len(src)), (order[src], order[dst])), shape=(n, n))
    a.sort_indices()
    roots = order[[0, 380, 2, 400, 0]]
    view = compiled._graph_centrality_csr(a.indptr, a.indices, None, True)
    expected = csgraph.dijkstra(a, directed=True, indices=roots, unweighted=True)
    assert np.isfinite(expected[0]).sum() == 380
    np.testing.assert_array_equal(view.distance_rows(roots.tolist(), False), expected)
