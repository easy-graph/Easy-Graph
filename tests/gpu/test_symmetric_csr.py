"""Check reciprocal validation at row, prefetch and worker boundaries."""

import numpy as np
import pytest


def native():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_symmetric_csr"):
        pytest.skip("The native CSR extension is unavailable")
    return cpp._graph_symmetric_csr


def test_empty_rows_and_missing_reverse_cannot_borrow_next_row():
    check = native()
    no_edges = np.empty(0, dtype=np.int32)
    for n in (0, 1, 71):
        assert check(np.zeros(n + 1, np.int32), no_edges, None) == (0, (0, 0, -1))
    # The entry (2, 0) could look like the missing (1, 0) in flat storage.
    r = np.array([0, 1, 1, 2], np.int32)
    with pytest.raises(ValueError, match="symmetric"):
        check(r, np.array([1, 0], np.int32), None)


@pytest.mark.parametrize("n", [11, 12, 13, 17, 39])
def test_signed_zero_and_delayed_reverse_cost_checks(n):
    check = native()
    row = np.arange(n + 1, dtype=np.int32) * n
    col = np.tile(np.arange(n, dtype=np.int32), n)
    for dtype in (np.uint8, np.float32, np.float64):
        w = np.zeros(n * n, dtype=dtype)
        if dtype != np.uint8:
            w[1] = -0.0
        assert check(row, col, w) == (n, (n + 1, n * (n + 1) ** 2, 0))
        for index in (1, n * n - 2, n, n - 1):
            w[index] = 1
            with pytest.raises(ValueError, match="reverse weights"):
                check(row, col, w)
            w[index] = 0


def test_large_cross_partition_rows_and_invalid_suffixes():
    # A leading and trailing isolate surround a clique with loops. More
    # than 2**22 entries activate parallel validation on OpenMP builds.
    check = native()
    size = 2051
    r = np.empty(size + 3, dtype=np.int32)
    r[1:-1] = np.arange(size + 1, dtype=np.int32) * size
    r[0], r[-1] = 0, size * size
    dst = np.tile(np.arange(1, size + 1, dtype=np.int32), size)
    w = np.ones(dst.size, dtype=np.uint8)
    summary = size, (size + 1, size * (size + 1) ** 2, 1)
    assert check(r, dst, None) == check(r, dst, w) == summary
    for pos in (size - 1, size * (size // 2) - 1, dst.size - 2):
        w[pos] = 2
        with pytest.raises(ValueError, match="reverse weights"):
            check(r, dst, w)
        w[pos] = 1
    for pos, value in (
        (0, -1),
        (size - 2, size),
        (size - 1, 1),
        (size - 1, np.iinfo(np.int32).max),
        (size * (size - 1), 0),
        (dst.size - 1, size - 1),
    ):
        previous = dst[pos]
        dst[pos] = value
        with pytest.raises(ValueError, match="symmetric"):
            check(r, dst, None)
        dst[pos] = previous


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"])
def test_integer_symmetry_preserves_every_bit_and_explicit_zeros(dtype):
    check = native()
    row = np.array([0, 2, 4, 6], np.int32)
    col = np.array([1, 2, 0, 2, 0, 1], np.int32)
    maximum = np.iinfo(dtype).max
    w = np.array([0, maximum, 0, 17, maximum, 17], dtype)
    assert check(row, col, w) == (0, (2, 12, 0))
    w[4] = maximum - 1
    with pytest.raises(ValueError, match="reverse weights"):
        check(row, col, w)
    w[4] = maximum
    w[2] = 1
    with pytest.raises(ValueError, match="reverse weights"):
        check(row, col, w)


def test_large_owned_row_bounds_survive_the_graph_and_cannot_be_reopened():
    import gc

    import easygraph as eg

    check = native()
    n = 512
    row = np.arange(n + 1, dtype="i4") * n
    col = np.tile(np.arange(n, dtype="i4"), n)
    weights = np.ones(col.size, dtype="i2")
    weights[1] = weights[n] = 32767
    g = eg.gpu.from_csr(row, col, weights, directed=False)
    r, c, w = g._row, g._col, g._weight
    summary = g._loops, g._summary
    row.fill(1)
    col.fill(-1)
    weights.fill(0)
    del g
    gc.collect()
    with pytest.raises(ValueError):
        r.flags.writeable = True
    assert w.dtype == np.int16 and w[1] == 32767
    assert check(r, c, w) == summary == (n, (n + 1, (n + 1) ** 2 * n, 0))
    w[n] = 0
    with pytest.raises(ValueError, match="reverse weights"):
        check(r, c, w)
    w[n] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        eg.gpu.from_csr(r, c, w, directed=False)


def test_indexed_costs_decline_unaligned_or_strided_storage():
    check = native()
    r = np.array([0, 1, 2], np.int32)
    c = np.array([1, 0], np.int32)
    assert check(r, c, np.zeros(4, "i4")[::2]) is None
    w = np.frombuffer(bytearray(17), np.uint64, offset=1)
    assert check(r, c, w) is None


def test_tiled_validation_drains_short_batches_and_recycled_slots():
    # Each clique spans the entire graph. The last destination bucket
    # receives exactly one claim, after many full queues in other buckets.
    check = native()
    stride, width = 4096, 64
    n = stride * width
    row = np.empty(n + 2, dtype=np.int32)
    row[:-1] = np.arange(n + 1, dtype=np.int32) * width
    row[1:-1] += 1
    row[-1] = row[-2] + 1
    col = np.empty(row[-1], dtype=np.int32)
    col[:width] = np.arange(0, n, stride, dtype=np.int32)
    col[width], col[-1] = n, 0
    block = col[width + 1 : -1].reshape(n - 1, width)
    block[:] = col[:width]
    block += (np.arange(1, n, dtype=np.int32) % stride)[:, None]
    cost = np.ones(col.size, dtype=np.uint8)
    cost[width] = cost[-1] = 255
    degree = width + 1
    expected = n, (degree + 1, (n - 1) * degree**2 + (degree + 1) ** 2 + 1, 0)
    assert check(row, col, None) == check(row, col, cost) == expected
    for at in (row[stride + 63], row[stride + 64], row[stride + 65], -1):
        cost[at] ^= 1
        with pytest.raises(ValueError, match="reverse weights"):
            check(row, col, cost)
        cost[at] ^= 1
    col[-1] = 1
    with pytest.raises(ValueError, match="symmetric"):
        check(row, col, None)


@pytest.mark.gpu
def test_validation_on_loaded_cuda_precedes_output(monkeypatch):
    """A fresh CSR request may share a verified device copy, never a bad one."""
    import easygraph as eg

    device = next((d.id for d in eg.gpu.info().devices if d.supported), None)
    if device is None:
        pytest.skip("requires a supported CUDA device")
    pytest.importorskip("cupy")
    from easygraph.gpu import _compact
    from easygraph.gpu import _reciprocal

    native()
    n, width = 65536, 128
    rows = np.arange(n + 1, dtype="i4") * width
    blocks = np.arange(n, dtype="i4").reshape(-1, 1, width)
    cols = np.repeat(blocks, width, axis=1).ravel()
    costs = np.ones(len(cols), dtype="u1")
    costs[1] = costs[width] = 0
    seen = []
    verify = _reciprocal.verify

    def observe(*a, **kw):
        done = verify(*a, **kw)
        seen.append(done)
        return done

    monkeypatch.setattr(_reciprocal, "verify", observe)

    def run(*ops, **options):
        return eg.gpu.run_csr(
            rows, cols, list(ops), weights=costs, directed=False, source=0, **options
        )

    with eg.gpu.use(devices=[device]):
        # Building a graph and previewing a request are still host-only.
        graph = eg.gpu.from_csr(rows, cols, costs, directed=False)
        assert graph._loops == n
        run("bfs", dry_run=True)
        assert not seen
        monkeypatch.setattr(
            _compact, "_symmetric", lambda *args: pytest.fail("unexpected host scan")
        )
        # Sorted, in-range target. The corresponding reverse arc is absent.
        cols[width - 1] = width
        with pytest.raises(ValueError, match="symmetric"):
            run("bfs")
        cols[width - 1] = width - 1
        costs[width] = 1
        with pytest.raises(ValueError, match="reverse weights"):
            run("bfs")
        costs[width] = 0
        answer = run("bfs", "sssp", "wcc")
        assert seen == [True]
        assert len(answer.steps) == 3
        assert all(
            s.backend == "cooperative" and s.devices == (device,) for s in answer.steps
        )
    cols.fill(0)
    costs.fill(0)
    expected = np.arange(n, dtype="i4") // width * width
    np.testing.assert_array_equal(answer.last("wcc"), expected)
    bfs = np.full(n, -1, dtype="i4")
    bfs[0], bfs[1:width] = 0, 1
    np.testing.assert_array_equal(answer.last("bfs"), bfs)
    dist = np.full((1, n), np.inf)
    dist[0, :2], dist[0, 2:width] = 0, 1
    np.testing.assert_array_equal(answer.last("sssp"), dist)


@pytest.mark.parametrize("native_path", [False, True])
@pytest.mark.parametrize(
    "dtype,initial",
    [("u1", 0), ("u1", 1), ("u1", 255), ("i2", 1), ("f4", 1), ("f8", 1)],
)
def test_uniform_costs_keep_topology_and_edits(
    monkeypatch, native_path, dtype, initial
):
    import easygraph as eg

    from easygraph.gpu import _prepared_graph

    if native_path:
        native()
    else:
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    # Includes a diagonal, two reciprocal edges and one isolated vertex.
    row = np.array([0, 2, 4, 5, 5], dtype="i4")
    col = np.array([0, 1, 0, 2, 1], dtype="i4")
    costs = np.full(5, initial, dtype=dtype)
    g = eg.gpu.from_csr(row, col, costs, directed=False)
    assert g.number_of_edges() == 3 and g._weight.dtype == costs.dtype
    assert eg.gpu.graph_profile(g).max_degree == 3
    assert eg.gpu.graph_profile(g).unit_weights == (initial == 1)
    costs.fill(2)
    assert np.all(g._weight == initial)
    g.update_weights([(1, 2, 0.5)])
    assert list(g._weight) == [initial, initial, initial, 0.5, 0.5]
    g.update_weights([(2, 1, initial)])
    assert np.all(g._weight == initial)
    assert eg.gpu.graph_profile(g).unit_weights == (initial == 1)
    costs.fill(initial)
    with pytest.raises(ValueError, match="symmetric"):
        eg.gpu.from_csr(row, [0, 1, 0, 2, 3], costs, directed=False)
    costs[-1] = 2
    with pytest.raises(ValueError, match="reverse weights"):
        eg.gpu.from_csr(row, col, costs, directed=False)


@pytest.mark.parametrize("dtype,initial", [("u1", 0), ("u1", 1), ("f8", 1)])
def test_uniform_costs_large_owned_copy(dtype, initial):
    import easygraph as eg

    native()
    n = 1 << 17
    row = np.arange(n + 1, dtype="i4") * 2
    col = np.repeat(np.arange(n, dtype="i4").reshape(-1, 1, 2), 2, axis=1).ravel()
    w = np.full(len(col), initial, dtype=dtype)
    g = eg.gpu.from_csr(row, col, w, directed=False)
    assert g.number_of_edges() == n + n // 2
    assert eg.gpu.graph_profile(g).max_degree == 3
    w[-2] = 2
    with pytest.raises(ValueError, match="reverse weights"):
        eg.gpu.from_csr(row, col, w, directed=False)


@pytest.mark.parametrize("n", [(1 << 16) - 2, 1 << 16, (1 << 16) + 2])
@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (np.uint16, 513),
        (np.int32, 1025),
        (np.uint64, (1 << 54) + 7),
        (np.float32, 2.5),
        (np.float64, 3.25),
    ],
)
def test_constant_column_still_checks_the_last_pair(n, dtype, value):
    check = native()
    # Pair vertices across the midpoint, so the mirror is always distant.
    row = np.arange(n + 1, dtype=np.int32)
    col = (row[:-1] + n // 2) % n
    cost = np.full(n, value, dtype=dtype)
    assert check(row, col, cost) == (0, (1, n, 0))
    col[-1] += 1
    with pytest.raises(ValueError, match="symmetric"):
        check(row, col, cost)
    col[-1] -= 1
    cost[-3] = value + 1
    with pytest.raises(ValueError, match="matching reverse weights"):
        check(row, col, cost)
    cost[n // 2 - 3] = value + 1
    assert check(row, col, cost) == (0, (1, n, 0))


def test_equal_bytes_do_not_skip_nan_or_reject_signed_zero():
    check = native()
    n = 1 << 16
    row = np.arange(n + 1, dtype=np.int32)
    col = row[:-1] ^ 1
    values = np.full(n, np.nan)
    with pytest.raises(ValueError, match="matching reverse weights"):
        check(row, col, values)
    values.fill(-0.0)
    values[n - 3] = 0.0
    assert check(row, col, values) == (0, (1, n, 0))
