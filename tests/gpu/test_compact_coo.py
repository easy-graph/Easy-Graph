"""Canonical edge columns, isolates, duplicate semantics and cross-backend results."""
import easygraph as eg
import numpy as np
import pytest

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def test_endpoint_columns_take_ownership_and_keep_zero_edges():
    edges = np.array([[2, 0, 0, 1], [3, 1, 2, 2]], dtype=">i8")
    costs = np.array([2, 0, 12, 1], dtype=np.float32)
    graph = eg.gpu.from_coo(edges, weights=costs, num_nodes=np.int32(5))
    edges.fill(0)
    costs.fill(9)
    assert isinstance(graph, eg.gpu.CSRGraph)
    assert graph.is_directed() and graph.number_of_edges() == 4
    assert not graph._row.flags.writeable and not graph._col.flags.writeable
    assert graph._weight.dtype == np.float32
    result = graph.run(["bfs", "sssp"], source=0)
    np.testing.assert_array_equal(result.last("bfs"), [0, 1, 1, 2, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[0, 0, 1, 3, np.inf]])
    graph.update_weights([(0, 1, 2)])
    np.testing.assert_array_equal(
        graph.run(["sssp"], source=0).last("sssp"), [[0, 2, 3, 5, np.inf]]
    )


def test_mirror_once_with_last_in_input_order():
    u, v, w = [0, 1, 1, 2, 1], [1, 0, 2, 2, 0], [7, 5, 2, 4, 6]
    with pytest.raises(ValueError, match="Duplicate"):
        eg.gpu.from_coo(u, v, w, directed=False)
    graph = eg.gpu.from_coo(u, v, w, directed=False, duplicates="last")
    assert not graph.is_directed() and graph.number_of_edges() == 3
    np.testing.assert_array_equal(graph._row, [0, 1, 3, 5])
    np.testing.assert_array_equal(graph._col, [1, 0, 2, 1, 2])
    np.testing.assert_array_equal(graph._weight, [6, 6, 2, 2, 4])
    graph.update_weights([(1, 0, 1)])
    np.testing.assert_array_equal(graph._weight, [1, 1, 2, 2, 4])


def test_square_coo_shape_data_and_overrides():
    m = coo_matrix(([False, True], ([0, 1], [1, 0])), shape=(9, 9))
    graph = eg.gpu.from_coo(m)
    assert len(graph) == 9 and graph.number_of_edges() == 2
    np.testing.assert_array_equal(graph._weight, [0, 1])
    other = eg.gpu.from_coo(m, num_nodes=10, weights=[3, 4])
    assert len(other) == 10
    np.testing.assert_array_equal(other._weight, [3, 4])
    assert len(eg.gpu.from_coo([], [], num_nodes=32)) == 32
    assert len(eg.gpu.from_coo(([], []))) == 0


@pytest.mark.parametrize(
    "args,options",
    [
        (([0], [1, 2]), {}),
        (([0], [1], [1, 2]), {}),
        (([0, 1], [1, 0]), {"num_nodes": True}),
        (([0], [2]), {"num_nodes": 2}),
        (([], []), {"num_nodes": 1 << 31}),
        (([], []), {"num_nodes": -1}),
        (([0], [2**31 - 1]), {}),
        ((np.array([2**63], dtype="u8"), [0]), {}),
        (([0], [1.5]), {}),
        (([-1], [2]), {}),
        (([False, 1], [0, 1]), {}),
        (([1], [2]), {"directed": 1}),
        (([1], [2]), {"duplicates": "sum"}),
        (([0, 0], [1, 1], [-1, 3]), {"duplicates": "last"}),
        (([0, 0], [1, 1], [np.nan, 3]), {"duplicates": "last"}),
        (([0, 0], [1, 1], [1 << 53, 3]), {"duplicates": "last"}),
        (([0], [1], [np.inf]), {}),
        ((np.array([[0, 1], [1, 2], [2, 3]]),), {}),
        ((coo_matrix((3, 2)),), {}),
        ((coo_matrix((3, 3)),), {"num_nodes": 2}),
    ],
)
def test_invalid_columns_never_truncate_or_sum(args, options):
    with pytest.raises((ValueError, TypeError)):
        eg.gpu.from_coo(*args, **options)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("grouped", [True, False])
def test_coo_native_and_numpy_agree_with_last_write(
    directed, weighted, grouped, monkeypatch
):
    from easygraph.gpu import _prepared_graph

    gen = np.random.default_rng(247)
    u, v = gen.integers(0, 1024, (2, 19001), dtype="i4")
    u[-2:], v[-2:] = 0, 1
    if grouped:
        u.sort()
    weight = np.arange(len(u)) % 238 if weighted else None
    kwargs = dict(num_nodes=1155, directed=directed)

    def run():
        with pytest.raises(ValueError, match="Duplicate"):
            eg.gpu.from_coo(u, v, weight, **kwargs)
        return eg.gpu.from_coo(u, v, weight, duplicates="last", **kwargs)

    first = run()
    monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    second = run()
    truth = {}
    for i, (x, y) in enumerate(zip(u, v)):
        val = weight[i] if weighted else None
        truth[x, y] = val
        if not directed:
            truth[y, x] = val
    pairs = sorted(truth)
    counts = np.bincount([x for x, y in pairs], minlength=1155)
    for graph in (first, second):
        np.testing.assert_array_equal(np.diff(graph._row), counts)
        np.testing.assert_array_equal(graph._col, [y for x, y in pairs])
        if weighted:
            np.testing.assert_array_equal(graph._weight, [truth[key] for key in pairs])
        else:
            assert graph._weight is None


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
def test_unsorted_edges_through_cuda_sequence(width):
    devices = [d.id for d in eg.gpu.info().devices if d.supported]
    if len(devices) < width:
        pytest.skip("needs compatible devices")
    n = 67000
    x = np.arange(1, n - 1, dtype="i4")
    gen = np.random.default_rng(122)
    gen.shuffle(x)
    u, v = (x - 1) // 8, x
    w = (x % 7).astype("u1")
    graph = eg.gpu.from_coo(u, v, w, num_nodes=n)
    runs = graph.run("w1", cycles=1, source=0, devices=devices[:width])
    assert all(
        s.backend == "cooperative" and s.devices == tuple(devices[:width])
        for s in runs.steps
    )
    mat = coo_matrix((w, (u, v)), shape=(n, n)).tocsr()
    expected = dijkstra(mat, indices=[0])
    np.testing.assert_array_equal(runs.last("sssp"), expected)
    expected = dijkstra(mat, indices=0, unweighted=True)
    expected[np.isinf(expected)] = -1
    np.testing.assert_array_equal(runs.last("bfs"), expected)
    assert np.all(runs.last("wcc")[:-1] == 0) and runs.last("wcc")[-1] == n - 1
    assert runs.last("pr").sum() == pytest.approx(1)


@pytest.mark.parametrize("dtype", ["u1", "i2", ">u4", "f2", ">f4", "f8"])
def test_unsorted_coo_keeps_weight_bits_and_late_reverse_edges(dtype):
    m = 19_037
    vals = (np.arange(m) % 77).astype(dtype)
    if vals.dtype.kind == "f":
        vals = (vals * 0.125).astype(dtype)
        vals[::11] = -0.0
    rng = np.random.default_rng(11)
    a, b = rng.integers(0, 1111, (2, m), dtype="i4")
    a[-2:], b[-2:] = (2, 4), (4, 2)
    first = eg.gpu.from_coo(a, b, vals, directed=False, duplicates="last")
    other = np.repeat(vals, 2)[::2]
    assert not other.flags.c_contiguous
    second = eg.gpu.from_coo(a, b, other, directed=False, duplicates="last")
    np.testing.assert_array_equal(first._row, second._row)
    np.testing.assert_array_equal(first._col, second._col)
    assert first._weight.tobytes() == second._weight.tobytes()
    assert first._weight[first._position(2, 4)] == vals[-1]
    assert first._weight[first._position(4, 2)] == vals[-1]


@pytest.mark.parametrize("weighted_first", [False, True])
@pytest.mark.parametrize("dtype", ["u1", ">i4", "f2", ">f8"])
def test_directed_incoming_weights_after_edits_copy_and_pickle(dtype, weighted_first):
    import pickle

    from copy import copy

    g = eg.gpu.from_csr(
        [0, 2, 3, 5, 5, 5], [1, 2, 1, 0, 1], np.array([5, 8, 4, 3, 0], dtype=dtype)
    )
    if not weighted_first:
        np.testing.assert_array_equal(g._csr(None, True)[2], np.ones(5))

    def incoming(graph, expected):
        r, c, w = graph._csr("weight", True)
        np.testing.assert_array_equal(r, [0, 1, 4, 5, 5, 5])
        np.testing.assert_array_equal(c, [2, 0, 1, 2, 0])
        np.testing.assert_array_equal(w, expected)
        np.testing.assert_array_equal(graph._csr(None, True)[2], np.ones(5))
        np.testing.assert_array_equal(graph._csr("weight", True)[2], expected)
        return w

    before = [3, 5, 4, 0, 8]
    prior = incoming(g, before)
    copies = [copy(g), pickle.loads(pickle.dumps(g))]
    g.update_weights([(2, 1, 11), (0, 2, 0.25)])
    incoming(g, [3, 5, 4, 11, 0.25])
    np.testing.assert_array_equal(prior, before)
    for clone in copies:
        incoming(clone, before)
        clone.update_weights([(1, 1, 17)])
        incoming(clone, [3, 5, 17, 0, 8])
    incoming(g, [3, 5, 4, 11, 0.25])


def test_undirected_csr_checks_each_pair_and_counts_loops_twice():
    # Rows 1 and 2 contain a lower prefix, a loop and an upper suffix.
    row = np.array([0, 2, 6, 10, 12, 12], dtype=np.int32)
    col = np.array([1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2], dtype=np.int32)
    weights = np.array([1, 2, 1, 0, 3, 4, 2, 3, 0, 5, 4, 5], dtype=np.uint8)
    for dtype in (np.uint8, np.float32, np.float64):
        data = weights.astype(dtype)
        graph = eg.gpu.from_csr(row, col, data, directed=False)
        assert graph.number_of_edges() == 7
        assert graph._summary == (5, 58, 0)
        assert graph._loops == 2
        for index in (0, 2, 4, 7, 9, 11):
            changed = data.copy()
            changed[index] += 1
            with pytest.raises(ValueError, match="matching reverse weights"):
                eg.gpu.from_csr(row, col, changed, directed=False)
    for position in (0, 2, 4, 7, 9, 11):
        offsets = row.copy()
        offsets[offsets > position] -= 1
        with pytest.raises(ValueError, match="symmetric"):
            eg.gpu.from_csr(offsets, np.delete(col, position), directed=False)


@pytest.mark.parametrize("orientation", ["upper", "lower", "mixed"])
@pytest.mark.parametrize("last", [True, False])
def test_ordered_undirected_rows_match_explicit_reverse_arcs(orientation, last):
    # Leave an empty prefix spanning two worker tiles. Include duplicate
    # diagonals, zero costs, holes, and a later occurrence in reverse order.
    u = np.repeat(np.arange(538, 4954, dtype="i4"), 2)
    v = u + np.tile(np.array([0, 7], dtype="i4"), len(u) // 2)
    if orientation == "lower":
        u, v = v.copy(), u.copy()
    elif orientation == "mixed":
        u[1::8], v[1::8] = v[1::8].copy(), u[1::8].copy()
    q = np.lexsort((v, u))
    u, v = u[q], v[q]
    if last:
        u, v = np.repeat(u, 2), np.repeat(v, 2)
        if orientation == "mixed":
            u[-1], v[-1] = v[-1], u[-1]
    costs = (np.arange(len(u)) % 17).astype(">u2")
    count = 5057
    options = dict(num_nodes=count, directed=False)
    if last:
        with pytest.raises(ValueError, match="Duplicate"):
            eg.gpu.from_coo(u, v, costs, **options)
    g = eg.gpu.from_coo(
        u, v, costs, duplicates="last" if last else "error", **options
    )
    # Expand each input in place. Appending all reverse edges at
    # the end would change which weight wins on a repeated pair.
    ref = eg.gpu.from_coo(
        np.column_stack((u, v)).ravel(),
        np.column_stack((v, u)).ravel(),
        np.repeat(costs, 2),
        directed=True,
        num_nodes=count,
        duplicates="last",
    )
    u.fill(0)
    v.fill(0)
    costs.fill(255)
    verified = eg.gpu.from_csr(ref._row, ref._col, ref._weight, directed=False)
    for name in ("_row", "_col", "_weight"):
        np.testing.assert_array_equal(getattr(g, name), getattr(verified, name))
    assert g.number_of_edges() == verified.number_of_edges()
    assert g._summary == verified._summary
    assert eg.gpu.graph_profile(g) == eg.gpu.graph_profile(verified)
