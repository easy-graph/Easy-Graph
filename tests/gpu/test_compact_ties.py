"""Directed structural holes on compact CSR, including reciprocal ties."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_metrics as engine
from easygraph.gpu import _prepared_graph
from easygraph.gpu._planner import _memory


def _network(size=319):
    # A hub, partly reciprocal neighbors, a dense core, a disconnected
    # pair, an isolate, and irrelevant weights. Include row tails.
    rng = np.random.default_rng(921)
    adjacency = rng.random((size, size)) < 0.009
    adjacency[:17, :17] = True
    adjacency[-3:, :] = adjacency[:, -3:] = False
    adjacency[-3, -2] = True
    adjacency[0, :-3] = adjacency[1:-3:3, 0] = True
    np.fill_diagonal(adjacency, False)
    return adjacency.astype(np.uint8)


def _csr(data):
    from scipy.sparse import csr_matrix

    matrix = csr_matrix(data)
    matrix.data[:] = np.arange(matrix.nnz) % 23 + 1
    return eg.gpu.from_csr(matrix)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("case", ["empty", "asymmetric", "symmetric", "skew"])
def test_mutual_counts_and_saved_weights(monkeypatch, compiled, case):
    if compiled:
        if not hasattr(_prepared_graph._native(), "_graph_binary_ties"):
            pytest.skip("native CSR unavailable")
    else:
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    a = _network()
    if case == "empty":
        a.fill(0)
    elif case == "asymmetric":
        a = np.triu(a)
    elif case == "symmetric":
        a = np.maximum(a, a.T)
    graph = _csr(a)
    prepared = _prepared_graph.PreparedGraph(graph, None)
    row, col, ties, total, peak = engine._mutual_view(prepared, None)
    assert row.dtype == col.dtype == np.int32 and ties.dtype == np.uint8
    expected = a + a.T
    r, c = np.nonzero(expected)
    np.testing.assert_array_equal(np.diff(row), np.count_nonzero(expected, axis=1))
    np.testing.assert_array_equal(col, c)
    np.testing.assert_array_equal(ties, expected[r, c])
    np.testing.assert_array_equal(total, expected.sum(axis=1))
    np.testing.assert_array_equal(peak, expected.max(axis=1))
    w = engine._mutual_view(prepared, "weight")
    assert w[2].dtype == np.uint16
    np.testing.assert_array_equal(w[1], col)
    weights = np.zeros_like(a, dtype=np.float64)
    weights[a > 0] = graph._weight
    weighted = weights + weights.T
    np.testing.assert_array_equal(w[2], weighted[r, c])
    np.testing.assert_array_equal(w[3], weighted.sum(axis=1))
    np.testing.assert_array_equal(w[4], weighted.max(axis=1))
    if len(ties):
        assert w[2].max() > 2
    if compiled:
        offsets, neighbors = _prepared_graph._native()._graph_weak_csr(
            graph._row, graph._col
        )
        np.testing.assert_array_equal(row, offsets)
        np.testing.assert_array_equal(col, neighbors)


@pytest.mark.parametrize("compiled", [False, True])
def test_structural_loop_uses_reference(monkeypatch, compiled):
    if compiled and not hasattr(_prepared_graph._native(), "_graph_binary_ties"):
        pytest.skip("native CSR unavailable")
    if not compiled:
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    graph = _csr(np.eye(3, dtype=np.uint8))
    prepared = _prepared_graph.PreparedGraph(graph, None)
    with pytest.raises(engine.UnsupportedInput, match="Self-loop"):
        engine._mutual_view(prepared, None)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("directed", [False, True])
def test_reciprocal_max_and_weight_update(monkeypatch, compiled, directed):
    if compiled and not hasattr(_prepared_graph._native(), "_graph_byte_ties"):
        pytest.skip("native byte projection unavailable")
    if not compiled:
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    g = eg.gpu.from_csr(
        [0, 2, 3, 4, 4],
        [1, 2, 0, 0],
        np.array([255, 1, 255, 1], dtype="u1"),
        directed=directed,
    )
    p = _prepared_graph.PreparedGraph(g, None)
    _, _, ties, total, peak = engine._mutual_view(p, "weight")
    factor = 2 if directed else 1
    assert ties.dtype == np.uint16
    np.testing.assert_array_equal(ties, np.array([255, 1, 255, 1]) * factor)
    np.testing.assert_array_equal(total, np.array([256, 255, 1, 0]) * factor)
    np.testing.assert_array_equal(peak, np.array([255, 255, 1, 0]) * factor)
    g.update_weights([(0, 1, 0)])
    with pytest.raises(engine.UnsupportedInput, match="Zero-strength"):
        engine._mutual_view(p, "weight")
    g.update_weights([(0, 1, 254)])
    assert engine._mutual_view(p, "weight")[2].dtype == np.uint16
    g.update_weights([(0, 1, 254.25)])
    wide = engine._mutual_view(p, "weight")
    assert wide[2].dtype == np.float64
    assert wide[4][0] == (509.25 if directed else 254.25)


def test_native_byte_admission():
    build = getattr(_prepared_graph._native(), "_graph_byte_ties", None)
    if build is None:
        pytest.skip("native byte projection unavailable")
    rows, cols = np.array([0, 1, 2], "i4"), np.array([1, 0], "i4")
    for w in (
        np.array([255], "u1"),
        np.array([1, 0], "u1"),
        np.array([1, 2], "u2"),
        np.array([255, 255], "u1")[::-1],
    ):
        with pytest.raises(ValueError):
            build(rows, cols, w)
    assert build(rows, cols, np.array([255, 255], "u1"))[2].tolist() == [510, 510]


def test_no_loops_or_out_of_range_rows():
    build = getattr(_prepared_graph._native(), "_graph_binary_ties", None)
    if build is None:
        pytest.skip("native CSR unavailable")
    for row, col in (
        ([0, 1], [0]),
        ([0, -1, 1], [1]),
        ([0, 1, 1], [2]),
        ([0, 2, 2], [1, 1]),
        ([0, 1, 1], [-1]),
    ):
        with pytest.raises(ValueError):
            build(np.array(row, np.int32), np.array(col, np.int32))


def test_wide_projection_and_budget():
    from dataclasses import replace

    # A large input can produce an int64 projection without needing
    # int64 center IDs. Include empty rows and a partial last warp.
    row = np.cumsum(np.array([0, 137, 2, 32, 33] + [0] * 200, np.int64))
    ptr, centers, work = engine._tile_rows(row)
    assert ptr.dtype == centers.dtype == np.int32
    assert list(centers) == [0] * 5 + [1, 2, 3, 3]
    assert ptr[-1] == len(centers) and work[-1] > 0
    n, m = 41652230, 1468364884
    p = replace(eg.gpu.graph_profile(_csr(_network())), nodes=n, arcs=m, edges=m)
    assert p.compact and 2 * m > 2**31
    need = _memory(p, "ego_metrics", 2, False, n)
    groups = (2 * m + 31 * n) // 32
    bound = 8 * (n + 1) + 10 * m + 16 * n + 4 * (n + 1) + 28 * groups + 32 * n
    assert bound < need < (32 << 30)
    assert need == _memory(p, "ego_metrics", 1, False, n)
    byte = _memory(p, "ego_metrics", 2, True, n)
    assert need < byte < (32 << 30)
    assert byte < _memory(replace(p, weight_bytes=8), "ego_metrics", 2, True, n)


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
def test_unit_hub_index_reuses_only_full_neighborhoods(monkeypatch, width):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < width:
            pytest.skip("not enough devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("driver is not available")

    a = _network()
    a = np.maximum(a, a.T)
    a[1, 2:-3] = a[2:-3, 1] = 1
    row, col = np.nonzero(a)
    offsets = np.r_[0, np.bincount(row, minlength=len(a)).cumsum()]
    g = eg.gpu.from_csr(offsets, col, directed=False)
    p = a / a.sum(axis=1).clip(min=1)[:, None]
    size = ((1 - p @ a.T) * a).sum(axis=1)
    constraint = ((p + p @ p) ** 2 * a).sum(axis=1)
    constraint[~a.any(axis=1)] = size[~a.any(axis=1)] = np.nan
    expected = np.array([size, constraint])
    index = engine._unit_ego_index
    pointers = {}

    def observe(cp, graph, d, data, ptr, kernel):
        result = index(cp, graph, d, data, ptr, kernel)
        pointers.setdefault(d, []).append(tuple(v.data.ptr for v in result))
        return result

    monkeypatch.setattr(engine, "_unit_ego_index", observe)
    choice = [1, 0, len(a) - 1, 17]
    kw = {"metrics": ("effective_size", "constraint")}
    with eg.gpu.use(devices=tuple(range(width))):
        run = g.run(
            [("ego_metrics", kw)] * 2 + [("ego_metrics", dict(kw, nodes=choice))]
        )
    assert set(pointers) == set(range(width))
    assert all(len(v) == 2 and v[0] == v[1] for v in pointers.values())
    for step in run.steps[:2]:
        np.testing.assert_allclose(step.value, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(
        run.steps[2].value, expected[:, choice], rtol=2e-12, atol=2e-12
    )


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_directed_projection_and_sparse_subset(monkeypatch, width, wide, weighted):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < width:
            pytest.skip("not enough devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("driver is not available")
    if wide:
        build = engine._binary_ties

        def project(*args):
            row, *data = build(*args)
            return (row.astype(np.int64), *data)

        monkeypatch.setattr(engine, "_binary_ties", project)
    graph = _csr(_network())
    names = ("hierarchy", "efficiency", "effective_size", "constraint")
    a = _network().astype(np.float64)
    if weighted:
        a[a != 0] = graph._weight
    links = a + a.T
    n = len(a)
    total = links.sum(axis=1)
    peak = links.max(axis=1)
    p = links / np.maximum(total, 1)[:, None]
    normalized = links / np.maximum(peak, 1)[:, None]
    present = links > 0
    # Matrix reference uses no graph utilities and no sparse lists.
    size = ((1 - p @ normalized.T) * present).sum(axis=1)
    size[total == 0] = np.nan
    efficiency = size / np.maximum(total, 1)
    local = (p + p @ p) ** 2 * present
    constraint = local.sum(axis=1)
    constraint[total == 0] = np.nan
    h = np.zeros(n)
    for i in range(n):
        z = local[i, present[i]]
        if len(z) > 1:
            z = z / z.sum()
            h[i] = (z * np.log(len(z) * z)).sum() / np.log(len(z))
    expected = dict(zip(names, (h, efficiency, size, constraint)))
    subset = [n - 1, 3, 75, 0, 2, n - 2, 17]
    requests = ["effective_size", "constraint", "hierarchy", "efficiency"]
    requests += [
        ("ego_metrics", {"metrics": names}),
        ("ego_metrics", {"metrics": names, "nodes": subset}),
    ]
    devices = tuple(range(width))
    with eg.gpu.use(devices=devices):
        if weighted:
            requests = [
                (r, {"weight": "weight"})
                if isinstance(r, str)
                else (r[0], dict(r[1], weight="weight"))
                for r in requests
            ]
        result = eg.gpu.run(graph, requests, output="array")
    assert len(result.steps) == len(requests)
    for i, step in enumerate(result.steps):
        assert step.backend == "cooperative", step.reason
        assert step.devices == devices
        target = (
            expected[step.operation] if i < 4 else np.array(list(expected.values()))
        )
        if i == 5:
            target = target[:, subset]
        np.testing.assert_allclose(
            step.value, target, rtol=2e-12, atol=2e-12, equal_nan=True
        )
