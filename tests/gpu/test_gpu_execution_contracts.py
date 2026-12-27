"""Numerical and lifecycle checks for resident CUDA workloads."""

import gc

from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._pipeline import _budget
from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph
from easygraph.gpu._prepared_graph import result_mapping


def _data(address, size):
    return SimpleNamespace(
        data=SimpleNamespace(mem=SimpleNamespace(ptr=address, size=size))
    )


def test_retention_uses_unique_release_and_request_history():
    store = DeviceViews(64)
    store.per_device_limit = 32
    key = object()

    def request(d, name, ptr):
        return store.get(key, None, d, name, lambda: _data(ptr, 16))

    for _ in range(6):
        with store.request():
            a = request(0, "hot", 1)
            store.get(key, "weight", 0, "alias", lambda: a)
    with store.request():
        request(1, "remote", 1)
        request(0, "old", 2)
    with store.request():
        request(0, "new", 3)
        assert store.bytes == 64  # the request still owns its active allocations
    assert store.stats()["device_bytes"] == {0: 32, 1: 16}
    assert store.bytes == 48 and store.evictions == 1
    assert (key, None, 0, "old") not in store.entries
    assert request(0, "hot", 1) is a
    with pytest.raises(RuntimeError):
        with store.request():
            request(0, "failed", 4)
            raise RuntimeError()
    assert not store.active and store.bytes <= store.capacity
    store.discard(key)
    assert store.bytes == 0 and not store.references


def test_scopes_and_state_observers_do_not_accumulate():
    from easygraph.classes import _state_tracking as tracking

    g = eg.Graph()
    g.add_edge(0, 1)
    for i in range(50):
        state = PreparedGraph(g, DeviceViews(0))
        previous = ref(state)
        del state
    gc.collect()
    assert previous() is None
    assert not tracking._observers.get(g)


def test_budget_interpolation_and_empty_inputs():
    a = eg.gpu.from_csr([0], [])
    b = eg.gpu.from_csr([0, 1, 1], [1], np.array([3], dtype=np.uint8))
    low = _budget((a, b), 0, "weight")
    high = _budget((a, b), 1, "weight")
    assert low == 1536 and high == 2048 and _budget((a, b, a), 0.25, "weight") == 1664
    with pytest.raises(ValueError):
        _budget((b,), float("nan"), "weight")


def test_unit_columns_and_updates_use_actual_device_storage():
    from easygraph.gpu._planner import _memory

    row = np.arange(1025, dtype="i4")
    col = np.roll(row[:-1], -1)
    g = eg.gpu.from_csr(row, col)
    p = eg.gpu.graph_profile(g)
    base = _budget((g,), 0, "weight")
    assert p.weight_bytes == 0 and base == _budget((g,), 0, None)
    changes = [g._changes([(0, 1, 2)])]
    assert _budget((g,), 0, "weight", changes) == base + 8 * len(col)
    g.update_weights([(0, 1, 2)])
    updated = eg.gpu.graph_profile(g)
    assert updated.weight_bytes == 8
    assert _memory(updated, "sssp", 1, True) > _memory(p, "sssp", 1, False)
    assert _budget((g,), 0, "weight") == base + 8 * len(col)
    b = eg.gpu.from_csr(row, col, np.ones(col.size, dtype="u1"))
    assert _budget((b,), 0, "weight", changes) == base + len(col)
    assert _budget((b,), 0, "weight", [b._changes([(0, 1, 0.5)])]) == base + 8 * len(
        col
    )


def test_native_projection_preserves_keys_scalar_types_and_nonstandard_labels():
    for labels in [
        tuple(range(512)),
        tuple(str(i) for i in range(512)),
        tuple((i, None) for i in range(512)),
    ]:
        for typ in (np.float32, np.float64):
            distance = np.arange(512, dtype=typ)
            distance[4::5] = np.inf
            actual = result_mapping(labels, distance, paths=True, integral=True)
            assert list(actual) == [k for i, k in enumerate(labels) if i % 5 != 4]
            assert all(type(x) is int for x in actual.values())
            assert result_mapping(labels, distance, paths=True) == actual
            assert all(
                type(x) is float for x in result_mapping(labels, distance).values()
            )


def test_path_projection_preserves_sparse_exceptions_and_owning_results():
    n = 8192
    labels = tuple("a" + str(i) for i in range(n))
    index = dict(zip(labels, range(n)))
    for dtype in (np.float32, np.float64):
        for mod in (None, 2, 5):
            row = (np.arange(n) % 9).astype(dtype)
            row[3] = np.inf  # unsampled unreachable entry
            if mod is not None:
                row[::mod] = np.inf
            row[1], row[5], row[7] = -0.0, 0.5, 65537.0
            expected = {k: float(v) for k, v in zip(labels, row) if np.isfinite(v)}
            first = result_mapping(labels, row, paths=True, index=index)
            assert first == expected and list(first) == list(expected)
            assert np.signbit(first[labels[1]])
            first[labels[1]] = 7
            row[5] = 3.25
            other = result_mapping(labels, row, paths=True, index=index)
            assert other[labels[5]] == 3.25 and np.signbit(other[labels[1]])
            assert first[labels[5]] == 0.5 and index[labels[1]] == 1
            assert all(type(x) is float for x in other.values())


@pytest.fixture(params=[1, 2])
def devices(request):
    cp = pytest.importorskip("cupy")
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    if n < request.param:
        pytest.skip("insufficient visible devices")
    return tuple(range(request.param))


def _supports_cooperative_launch(devices):
    import cupy as cp

    return all(
        cp.cuda.runtime.getDeviceProperties(d).get("cooperativeLaunch", False)
        for d in devices
    )


@pytest.mark.gpu
def test_public_graph_workflows_use_the_selected_devices(devices):
    for i, source in enumerate((0, 2)):
        graph = eg.path_graph(32 + i)
        selected = (devices[i % len(devices)],)
        run = eg.gpu.run(graph, ["bfs", "sssp", "wcc"], source=source, devices=selected)
        distances = {v: abs(v - source) for v in graph}
        assert run.last("bfs") == run.last("sssp")[source] == distances
        assert run.last("wcc") == [set(graph)]
        assert all(
            s.backend == "cooperative" and s.devices == selected for s in run.steps
        )
    pair = eg.gpu.run(graph, ["pr", "bfs"], source=0, devices=devices)
    assert [s.operation for s in pair.steps] == ["pr", "bfs"]
    assert all(s.backend == "cooperative" and s.devices == devices for s in pair.steps)
    assert sum(pair.last("pr").values()) == pytest.approx(1.0)
    assert pair.last("bfs") == {v: v for v in graph}


@pytest.mark.gpu
def test_sparse_weight_updates_change_both_arc_orientations(devices):
    g = eg.Graph()
    g.add_edges_from([(i, (i + 1) % 2048, {"cost": 1.0}) for i in range(2048)])
    with eg.gpu.use(devices=devices):
        for value in [1.0, 3.0, 4.0, 0.5, 0.0, 2.0]:
            g[1][0]["cost"] = value
            result = eg.multi_source_dijkstra(g, [0, 1], weight="cost")
            assert result[1][0] == result[0][1] == value
            assert eg.gpu.last_execution()["devices"] == devices
        if _supports_cooperative_launch(devices):
            assert eg.gpu.cache_info()["weight_patches"] > 0
        g.add_edge(0, 1024, cost=0.0)
        assert eg.single_source_dijkstra(g, 0, weight="cost")[1024] == 0


@pytest.mark.gpu
def test_sparse_positive_and_zero_weight_buckets(devices):
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(77)
    n = 65540
    ids = np.arange(n)
    row = np.repeat(ids, 3)
    col = np.stack([(ids + 1) % n, (ids + 23) % n, (ids + 61) % n], axis=1).ravel()
    a = csr_matrix(
        (rng.integers(0, 17, size=len(row), dtype=np.uint8), (row, col)), shape=(n, n)
    )
    g = eg.gpu.from_csr(a.indptr, a.indices, a.data)
    with eg.gpu.use(devices=devices):
        src = [0, n - 1, 73]
        first = g.run([("sssp", dict(sources=src))])
        assert first.steps[0].backend == "cooperative"
        assert first.steps[0].devices == devices
        np.testing.assert_array_equal(
            first.last("sssp"), csgraph.dijkstra(a, indices=src)
        )
        g.update_weights([(0, 1, 7), (0, 1, 0)])
        g.update_weights([(0, 1, 2)])
        a[0, 1] = 2
        run = g.run("sssp", source=0)
        assert run.steps[0].backend == "cooperative"
        assert run.steps[0].devices == devices
        np.testing.assert_array_equal(
            run.last("sssp")[0], csgraph.dijkstra(a, indices=0)
        )
        if _supports_cooperative_launch(devices):
            assert run.cache["patched_elements"] == len(devices)
            assert run.cache["patch_bytes"] == 5 * len(devices)
        g.update_weights([(0, 1, 0.25)])
        assert g.run("sssp", source=0).last("sssp")[0, 1] == 0.25


@pytest.mark.gpu
def test_high_degree_hubs_and_weighted_reverse_never_alias(devices):
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(599)
    n = 17000
    u = np.r_[np.zeros(n - 1, dtype=int), np.arange(1, n), rng.integers(n, size=7 * n)]
    v = np.r_[np.arange(1, n), np.zeros(n - 1, dtype=int), rng.integers(n, size=7 * n)]
    a = csr_matrix(
        (rng.integers(1, 10, size=u.size, dtype=np.int32), (u, v)), shape=(n, n)
    )
    g = eg.gpu.from_csr(a.indptr, a.indices, a.data)
    with eg.gpu.use(devices=devices):
        for weight in (None, "weight", None):
            operations = [
                "bfs",
                "sssp",
                "wcc",
                ("pr", {"tol": 1.0e-10 / n, "weight": weight}),
            ]
            run = g.run(operations, source=1)
            assert all(step.backend == "cooperative" for step in run.steps)
            np.testing.assert_array_equal(
                run.last("bfs"), csgraph.dijkstra(a, indices=1, unweighted=True)
            )
            np.testing.assert_array_equal(
                run.last("sssp")[0], csgraph.dijkstra(a, indices=1)
            )
            assert np.all(run.last("wcc") == 0)
            m = a.copy().astype(float)
            if weight is None:
                m.data.fill(1.0)
            scores = run.last("pr")
            y = 0.15 / n + 0.85 * (m.T @ (scores / np.asarray(m.sum(axis=1)).ravel()))
            assert np.abs(scores - y).sum() < 1.0e-10 and np.all(scores >= 0.0)
            assert abs(scores.sum() - 1) < 1.0e-12


@pytest.mark.gpu
def test_machine_calibration_and_context_selection(devices):
    inventory = eg.gpu.info()
    if any(
        d.idle is not True and not (d.context_active and d.compute_processes == 1)
        for d in inventory.devices
        if d.id in devices
    ):
        pytest.skip("no confirmed available devices for a calibration run")
    g = eg.DiGraph()
    g.add_edges_from([(i, (i + j) % 500) for i in range(500) for j in [1, 4, 19]])
    plan = eg.gpu.tune(g, "bfs", source=0, counts=[len(devices)], repeats=1, warmup=1)
    assert plan.count == len(devices)
    with eg.gpu.use():
        distances = eg.bfs(g, 0)
        info = eg.gpu.last_execution()
        assert info["backend"] == "cooperative" and info["devices"] == plan.devices
        assert len(distances) == 500 and distances[0] == 0 and distances[38] == 2
    assert any(
        c.measured_ms is not None
        for c in eg.gpu.recommend(g, "bfs", source=0).candidates
    )
    assert all(
        c.measured_ms is None for c in eg.gpu.recommend(g, "bfs", source=1).candidates
    )
    g.add_edge(2, 3, cost=2)
    assert all(
        c.measured_ms is None for c in eg.gpu.recommend(g, "bfs", source=0).candidates
    )


@pytest.mark.gpu
@pytest.mark.parametrize("arc_count", [4096, 4097])
def test_lossless_packed_costs_and_sparse_updates(devices, arc_count):
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    n = 512
    rows = np.arange(arc_count) // 8
    rows[-1] = n - 1
    col = (rows + 1 + np.arange(arc_count) % 8) % n
    if arc_count % 2:
        col[-1] = n - 2
    a = csr_matrix(
        (np.arange(arc_count, dtype=np.int32) % 16 + 1, (rows, col)),
        shape=(n, n),
        dtype=np.uint8,
    )
    assert len(a.data) == arc_count
    g = eg.gpu.from_csr(a.indptr, a.indices, a.data)
    sources = [0, n - 1, 75]
    before = eg.gpu.graph_profile(g)
    with eg.gpu.use(devices=devices, per_device_limit=1 << 20):

        def check(sources):
            result = g.run([("sssp", dict(sources=sources))])
            assert result.steps[0].backend == "cooperative"
            assert result.steps[0].devices == devices
            expected = csgraph.dijkstra(a.astype(np.float64), indices=sources)
            np.testing.assert_array_equal(result.last("sssp"), expected)
            return result.cache

        check(sources)
        # A shared byte, a byte touching the last arc, and repeated updates.
        for i, weight in ((0, 7), (1, 5), (0, 10), (arc_count - 1, 4)):
            u = int(a.indptr.searchsorted(i, side="right")) - 1
            g.update_weights([(u, int(a.indices[i]), weight)])
            a.data[i] = weight
        stats = check(sources)
        if _supports_cooperative_launch(devices):
            assert stats["patched_elements"] == 3 * len(devices)
            assert stats["patch_bytes"] == 10 * len(devices)
            if len(devices) > 1:
                # Only source 0 exposes a stale high nibble for 0 -> 2 on the second GPU.
                check([n - 1, 0, 75])
        assert eg.gpu.graph_profile(g) == before
        # Range widening, then promotion to double must both invalidate
        # the old representation even though the topology has not changed.
        v = int(a.indices[0])
        for value in (40, 0, 0.125):
            if value == 0.125:
                a = a.astype(float)
            a.data[0] = value
            g.update_weights([(0, v, value)])
            check(sources)
        assert eg.gpu.graph_profile(g).weight_bytes == 8


def test_resident_graph_affinity_uses_only_feasible_cards():
    cache = DeviceViews(256)
    cache.per_device_limit = 128
    a, b = object(), object()
    cache.get(a, None, 1, "forward.i32", lambda: _data(71, 100))
    assert cache.prefer_forward(a, [0, 1]) == 1
    assert cache.prefer_forward(a, [0]) == 0
    assert cache.prefer_forward(b, [1, 0]) == 0
    cache.discard(a)
    assert cache.prefer_forward(a, [0, 1]) == 0


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [2, 8])
def test_reciprocal_rank_admission_and_residual(devices, degree):
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _cooperative as engine

    # Alternating hubs make the initial PageRank nonstationary. The second
    # case deliberately damages one reciprocal pair outside the first rows.
    n = 18_037
    v = np.arange(n, dtype="i4")
    links = [(v, (v + i + 1) % n) for i in range(degree // 2)]
    links.append((v[17::5], np.zeros_like(v[17::5])))
    row = np.concatenate([a for a, b in links])
    col = np.concatenate([b for a, b in links])
    matrix = csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix.sort_indices()
    for reciprocal in (True, False):
        if not reciprocal:
            matrix[10003, 10004] = 0
            matrix.eliminate_zeros()
        graph = eg.gpu.from_csr(matrix.indptr, matrix.indices)
        with eg.gpu.use(devices=devices):
            rank = graph.run([("pr", dict(tol=1e-6 / n))]).last("pr")
            assert (
                engine.current().graphs[graph]._host[None, "rank.reciprocal"]
                is reciprocal
            )
            assert np.all(rank >= 0)
            assert abs(rank.sum() - 1.0) < 1.0e-12
            residual = (
                0.15 / n + 0.85 * (matrix.T @ (rank / np.diff(matrix.indptr))) - rank
            )
            assert abs(residual).sum() < 1.0e-6
            # A short explicit iteration budget preserves power iteration.
            initial = np.full(n, 1 / n)
            first = 0.15 / n + 0.85 * (matrix.T @ (initial / np.diff(matrix.indptr)))
            actual = graph.run([("pr", dict(max_iter=1, tol=0.0))]).last("pr")
            np.testing.assert_allclose(actual, first, atol=1e-14, rtol=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [16391, 90001])
def test_symmetry_with_self_loops_and_degree_preserving_rewire(devices, n):
    from easygraph.gpu import _cooperative as engine

    vertices = np.arange(n, dtype="i4")
    row = np.arange(0, 3 * n + 1, 3, dtype="i4")
    columns = np.stack((vertices, (vertices + 1) % n, (vertices - 1) % n), axis=1)
    for symmetric in (True, False):
        if not symmetric:
            # Swap two destinations away from the admission sample. Both
            # in- and out-degree remain three everywhere, but reverses break.
            columns[111, 1], columns[777, 1] = columns[777, 1], columns[111, 1]
        g = eg.gpu.from_csr(row, np.sort(columns, axis=1).ravel())
        with eg.gpu.use(devices=devices):
            result = g.run([("pr", dict(tol=1e-6 / n))])
            assert result.steps[0].backend == "cooperative"
            assert (
                engine.current().graphs[g]._host[None, "rank.reciprocal"] is symmetric
            )
            np.testing.assert_allclose(result.last("pr"), 1 / n, rtol=1e-12)


@pytest.mark.gpu
def test_missing_weight_column_can_be_materialized_later(devices):
    graph = eg.gpu.from_csr([0, 2, 3, 4, 4, 4], [1, 2, 2, 3])
    with eg.gpu.use(devices=devices):
        steps = ["bfs", "dijkstra", "sssp", ("pr", {"weight": "weight"})]
        run = graph.run(steps, source=0)
        assert all(item.backend == "cooperative" for item in run.steps)
        np.testing.assert_array_equal(run.last("bfs"), [0, 1, 1, 2, -1])
        np.testing.assert_array_equal(run.last("sssp")[0], run.last("dijkstra"))
        np.testing.assert_array_equal(run.last("dijkstra"), [0, 1, 1, 2, np.inf])
        assert graph._weight is None
        graph.update_weights([(0, 2, 3.0)])
        other = graph.run(steps, source=0)
        np.testing.assert_array_equal(other.last("sssp")[0], [0, 1, 2, 3, np.inf])
        np.testing.assert_array_equal(other.last("bfs"), run.last("bfs"))
        assert not np.allclose(other.last("pr"), run.last("pr"))


def test_latest_request_weight_applies_to_every_occurrence_and_not_just_last():
    store = DeviceViews(128)
    key = object()
    for op in ["old"] * 6 + ["new"] * 4:
        with store.request((key, op)):
            store.get(key, None, 0, op, lambda: _data(1 if op == "old" else 2, 16))
    # 6 old vs 4*2 recent. The entry with fewer physical accesses wins.
    store.capacity = 16
    store._trim()
    assert (key, None, 0, "new") in store.entries
    assert store.stats()["released_bytes"] == 16
    store.discard(key)
    assert not store.history


def test_prefix_union_counts_shared_demand_once_and_protects_active_holders():
    store = DeviceViews(128)
    key = object()
    for op in ["joint", "other", "other"]:
        with store.request(op):
            if op == "joint":
                store.get(key, None, 0, "a", lambda: _data(10, 8))
                store.get(key, None, 0, "b", lambda: _data(20, 8))
            else:
                store.get(key, None, 0, "c", lambda: _data(30, 20))
    assert {item[-1] for item in store._victims(0, 16)} == {"a", "b"}
    with store.request("use"):
        store.get(key, None, 0, "a", lambda: None)
        assert {item[-1] for item in store._victims(0, 16)} == {"b"}
    store.capacity = 20
    store._trim()
    assert store.bytes <= 20 and store.stats()["released_bytes"] >= 16


@pytest.mark.gpu
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("asymmetric", [True, False])
def test_staged_rank_handles_one_way_and_mixed_traffic(
    monkeypatch, fallback, asymmetric
):
    from contextlib import ExitStack

    from scipy.sparse import csr_matrix

    from easygraph.gpu import _rank_exchange as exchange

    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip("requires two visible GPUs")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    monkeypatch.setattr(exchange, "_ASYNC_MIN_BYTES", 0)
    monkeypatch.setattr(exchange, "can_read_peers", lambda *args: False)
    calls = []
    copy = cp.cuda.runtime.memcpyPeerAsync

    def transfer(*args):
        calls.append((args[3], args[1]))
        if fallback:
            raise cp.cuda.runtime.CUDARuntimeError(801)
        return copy(*args)

    monkeypatch.setattr(cp.cuda.runtime, "memcpyPeerAsync", transfer)
    n = 104_006  # large enough for the separate gather and damping passes
    v = np.arange(n, dtype=np.int32)
    half = n // 2
    rows = [v] * 8
    cols = [(v + k) % half + (v // half) * half for k in range(1, 9)]
    rows.append(v[:half])
    cols.append(v[half:])  # dense, only in one direction
    if not asymmetric:
        rows.append(v[half::17])
        cols.append(v[half::17] - half)  # packed return path
    a, b = np.concatenate(rows), np.concatenate(cols)
    matrix = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    g = eg.gpu.from_csr(matrix.indptr, matrix.indices)
    degree = np.diff(matrix.indptr)
    expected = np.full(n, 1 / n)
    for _ in range(17):
        expected = 0.15 / n + 0.85 * (matrix.T @ (expected / degree))

    with ExitStack() as streams:
        for d in [1, 0]:
            streams.enter_context(cp.cuda.Device(d))
            streams.enter_context(cp.cuda.Stream(non_blocking=True))
        with eg.gpu.use(devices=(1, 0)):
            for _ in range(2):
                result = g.run([("pr", {"tol": 0.0, "max_iter": 17})])
                assert result.steps[0].devices == (1, 0)
                np.testing.assert_allclose(
                    result.last("pr"), expected, atol=1.0e-15, rtol=1.0e-12
                )
    assert set(calls) == ({(1, 0)} if asymmetric else {(1, 0), (0, 1)})


@pytest.mark.gpu
def test_multi_source_staging_crosses_batch_and_tail(devices):
    g = eg.DiGraph()
    g.add_weighted_edges_from((i, (i + 1) % 73, 1 + i % 3) for i in range(73))
    g.add_node(73)
    ids = [(i * 17) % 73 for i in range(39)] + [73, 5, 5]
    expected = eg.multi_source_dijkstra(g, ids)
    with eg.gpu.use(devices=devices):
        paths = eg.multi_source_dijkstra(g, ids)
        assert paths == expected and list(paths) == list(expected)
        assert eg.gpu.last_execution()["backend"] == "cooperative"
        rows = eg.gpu.run(g, [("sssp", dict(sources=ids))], output="array").last("sssp")
        np.testing.assert_array_equal(
            rows,
            [[dist.get(i, np.inf) for i in range(74)] for dist in expected.values()],
        )


@pytest.mark.gpu
def test_direct_dense_rows_keep_order_across_streams_and_a_short_tail(
    devices, monkeypatch
):
    from contextlib import ExitStack

    import cupy as cp

    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    # Multiple sources per card, more than one launch batch, and a tail of
    # one. Each source reaches just two neighbors in its own component.
    n = 24_579
    vertex = np.arange(n, dtype="i4")
    ptr = np.arange(n + 1, dtype="i4")
    col = vertex // 3 * 3 + (vertex + 1) % 3
    data = (vertex % 7).astype("u1")
    graph = eg.gpu.from_csr(ptr, col, data)
    src = list(range(0, 33 * 29, 29))
    mat = csr_matrix((data, col, ptr), shape=(n, n))
    expected = csgraph.dijkstra(mat, indices=src)
    with ExitStack() as stack:
        for device in devices:
            stack.enter_context(cp.cuda.Device(device))
            stack.enter_context(cp.cuda.Stream(non_blocking=True))
        with eg.gpu.use(devices=devices):
            run = graph.run([("sssp", {"sources": src + src[:2]})])
            assert run.steps[0].backend == "cooperative"
            assert (
                run.steps[0].devices == tuple(devices)
                and "Explicit" in run.steps[0].reason
            )
            first = run.last("sssp")
            assert first.flags.c_contiguous and first.dtype == np.float64
            np.testing.assert_array_equal(first, expected)
            # A later call must neither mutate nor alias the retained result.
            second = graph.run([("sssp", {"sources": src[::-1]})]).last("sssp")
            np.testing.assert_array_equal(second, expected[::-1])
            assert not np.shares_memory(first, second)
            np.testing.assert_array_equal(first, expected)

            # If the optional wide allocation fails, bounded row staging
            # still produces the same matrix on these non-default streams.
            from easygraph.gpu import _frontier

            allocate = _frontier.output_array
            failures = []

            def bounded(shape, dtype):
                if tuple(shape) == expected.shape:
                    failures.append(shape)
                    raise cp.cuda.runtime.CUDARuntimeError(2)
                return allocate(shape, dtype)

            monkeypatch.setattr(_frontier, "output_array", bounded)
            reduced = graph.run([("sssp", {"sources": src})])
            if _supports_cooperative_launch(devices):
                assert failures == [expected.shape]
            assert reduced.steps[0].backend == "cooperative"
            assert reduced.steps[0].devices == devices
            np.testing.assert_array_equal(reduced.last("sssp"), expected)


def test_adaptive_retention_keeps_unique_forward_and_respects_both_cards():
    store = DeviceViews(256 << 20)
    store.automatic_limits = {0: 64 << 20, 1: 192 << 20}
    store.policy = "adaptive"
    key = object()
    with store.request():
        first = store.get(key, None, 0, "forward.i32", lambda: _data(101, 48 << 20))
        store.get(key, None, 0, "shared", lambda: first)
        store.get(key, None, 1, "forward.i32", lambda: _data(101, 128 << 20))
    with store.request():
        store.get(object(), None, 0, "transition", lambda: _data(102, 24 << 20))
    assert store.device_bytes == {0: 48 << 20, 1: 128 << 20}
    assert store.borrow_topology(key, 0, "forward.i32") is first
    assert store.fits((0, 1), 16 << 20)
    assert not store.fits((0, 1), (16 << 20) + 1)
    assert store.fits((1,), 64 << 20)
    store.capacity = 192 << 20
    assert not store.fits((0, 1), 9 << 20)
    assert store.released_bytes == 24 << 20
    assert store.stats()["automatic_limits"] == store.automatic_limits
    assert not store.active


def test_compact_cache_scales_with_individual_memory_not_device_count(monkeypatch):
    from types import SimpleNamespace

    from easygraph.gpu import _cooperative

    cards = [
        SimpleNamespace(id=i, supported=True, free_bytes=gb << 30)
        for i, gb in enumerate([16, 48])
    ]
    monkeypatch.setattr(_cooperative, "mygpu", lambda: SimpleNamespace(devices=cards))
    config = _cooperative.Configuration((0, 1), None)
    config.devices = (0, 1)
    config.choose(SimpleNamespace(compact=True), "bfs", {})
    assert config.cache.automatic_limits == {0: 4 << 30, 1: 12 << 30}
    assert config.cache.capacity == 16 << 30
    config = _cooperative.Configuration((0, 1), 1024)
    config.devices = (0, 1)
    config.choose(SimpleNamespace(compact=True), "bfs", {})
    assert config.cache.capacity == 1024 and config.cache.automatic_limits == {}


def test_cached_argument_layout_preserves_binding_and_does_not_retain_graph():
    from inspect import signature

    from easygraph._gpu_operators import call_binder

    sig = signature(eg.single_source_dijkstra)
    bind = call_binder(sig)
    g = eg.Graph()
    weak = ref(g)
    for args, kw in [
        ((g, 3), {}),
        ((g,), {"source": "two", "weight": None}),
        ((), {"G": g, "source": 5}),
    ]:
        expected = sig.bind(*args, **kw)
        expected.apply_defaults()
        graph, params = bind(args, kw)
        assert graph is expected.arguments.pop("G") and params == expected.arguments
        params.clear()
        assert bind(args, kw)[1] == expected.arguments
    for args, kw in [((g,), {}), ((g, 0), {"source": 1}), ((g, 1), {"oops": None})]:
        with pytest.raises(TypeError):
            bind(args, kw)
    del args, kw, graph, g
    gc.collect()
    assert weak() is None


def test_single_column_upload_restores_device_and_declines_once(monkeypatch):
    import sys

    from contextlib import contextmanager

    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu import _prepared_graph

    active = [3]
    visits = []
    response = [object()]

    @contextmanager
    def device(d):
        active.append(d)
        try:
            yield
        finally:
            active.pop()

    def submit(data):
        visits.append(("direct", active[-1]))
        if response[0] is False:
            raise RuntimeError("transfer interrupted")
        return response[0]

    def buffered(columns, target):
        visits.append(("buffered", active[-1]))
        return [{d: source for d in ds} for source, ds in columns]

    host = np.empty(1 << 23, np.int32)
    fake = SimpleNamespace(
        Device=device, runtime=SimpleNamespace(getDevice=lambda: active[-1])
    )
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=fake))
    native = SimpleNamespace(_graph_upload=submit)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    monkeypatch.setattr(cuda, "_buffered_columns", buffered)

    request = ((host, (1,)),)
    assert cuda.stage_columns(request, np.int32) == [{1: response[0]}]
    assert visits == [("direct", 1)] and active == [3]
    visits.clear()
    response[0] = None
    assert cuda.stage_columns(request, np.int32)[0][1] is host
    assert visits == [("direct", 1), ("buffered", 3)]
    visits.clear()
    assert cuda.upload_vector(host) is host
    assert visits == [("direct", 3), ("buffered", 3)]
    visits.clear()
    response[0] = False
    with pytest.raises(RuntimeError, match="transfer interrupted"):
        cuda.stage_columns(request, np.int32)
    assert active == [3] and visits == [("direct", 1)]
    visits.clear()
    cuda.stage_columns(((host, (2, 1)),), np.int32)
    cuda.stage_columns(((host, (2,)), (host, (3,))), np.int32)
    cuda.stage_columns(((host[::2], (1,)),), np.int32)
    cuda.stage_columns(request, np.uint8)
    assert visits == [("buffered", 3)] * 4

    # The first large column completes, the second declines. It should
    # be the only input passed to the buffered path.
    visits.clear()
    token = object()

    def submit_once(data):
        visits.append(("direct", active[-1]))
        return token if data is host else None

    native._graph_upload = submit_once
    second = host.view()
    ready = cuda.stage_columns(((host, (1,)), (second, (1,))), np.int32)
    assert len(ready) == 2 and ready[0][1] is token and ready[1][1] is second
    assert visits == [("direct", 1), ("direct", 1), ("buffered", 3)]
    assert active == [3]


@pytest.mark.gpu
def test_single_column_follows_target_stream_and_keeps_source_private(devices):
    import cupy as cp

    from easygraph.gpu import _cooperative_cuda as cuda

    target = devices[-1]
    original = cp.cuda.runtime.getDevice()
    with cp.cuda.Device(target):
        previous = cp.cuda.get_current_stream()
        stream = cp.cuda.Stream(non_blocking=True)
        stream.use()
    try:
        rows = np.arange((1 << 17) + 3, dtype="i4")
        heads = np.arange((1 << 23) + 19, dtype="i4")
        heads.flags.writeable = False
        both = cuda.stage_columns(((rows, (target,)), (heads, (target,))), np.int32)
        assert cp.cuda.runtime.getDevice() == original
        with cp.cuda.Device(target):
            assert cp.cuda.get_current_stream().ptr == stream.ptr
            assert len(both) == 2
            for data, view in zip((rows, heads), both):
                assert set(view) == {target}
                np.testing.assert_array_equal(view[target].get(), data)
        del both, rows, heads
        for count in ((1 << 17) + 19, (1 << 23) + 3):
            host = np.arange(count, dtype=np.int32)
            views = cuda.stage_columns(((host, (target,)),), np.int32)
            host.fill(-1)
            assert cp.cuda.runtime.getDevice() == original
            assert len(views) == 1 and set(views[0]) == {target}
            result = views[0][target]
            with cp.cuda.Device(target):
                assert cp.cuda.get_current_stream().ptr == stream.ptr
                assert result.device.id == target
                np.testing.assert_array_equal(
                    result.get(), np.arange(count, dtype="i4")
                )
    finally:
        with cp.cuda.Device(target):
            previous.use()


def _host_offset_packer(split=False):
    from easygraph.gpu._prepared_graph import _native

    name = "_graph_pack_split_offsets" if split else "_graph_pack_offsets"
    pack = getattr(_native(), name, None)
    if pack is None:
        pytest.skip("optional host gap encoder unavailable")
    return pack


@pytest.mark.parametrize("split", [False, True])
def test_offset_packet_all_submasks_straddle_blocks(split):
    pack = _host_offset_packer(split)
    # Exercise every eight-lane shuffle at each position, including a final
    # partial batch. Mixed byte patterns distinguish reordering and narrowing.
    group = np.arange(257, dtype=np.uint32)[:, None]
    lane = np.arange(32, dtype=np.uint32)[None, :]
    bits = (group + (lane // 8) * 73) & 255
    used = ((bits >> (lane % 8)) & 1).astype(bool)
    values = 17 + group * 47 + lane * 881
    gaps = np.where(used, values << 16, 0).astype(np.uint32)
    gaps |= values if split else np.where(used, values, 0).astype(np.uint32)
    ids = (np.cumsum(gaps, axis=1, dtype=np.uint32) + lane).ravel()
    masks = (used.astype(np.uint32) << lane).sum(axis=1, dtype=np.uint32)
    counts = used.sum(axis=1, dtype=np.uint32)
    starts = np.cumsum(counts, dtype=np.uint32) - counts
    expected = np.column_stack((masks, starts)).tobytes()
    if split:
        expected += gaps.astype(np.uint16).tobytes()
        expected += (gaps[used] >> 16).astype(np.uint16).tobytes()
    else:
        expected += gaps[used].tobytes()

    target = np.full(len(group) * 136 + 4, 0xD3, np.uint8)
    size = pack(ids.view(np.int32), target[3:-1])
    assert size == len(expected)
    assert target[3 : size + 3].tobytes() == expected
    assert (target[:3] == 0xD3).all() and (target[size + 3 :] == 0xD3).all()


@pytest.mark.parametrize("split", [False, True])
def test_offset_packet_layout_with_wrap_and_invalid_inputs(split):
    pack = _host_offset_packer(split)
    # Include increasing runs, the all-zero mask, decreases and 32-bit wrap.
    host = np.arange(32 * 43, dtype=np.int32)
    host[48:112] = [-(2**31), 2**31 - 1, 0, 0] * 16
    host[192:224] = np.arange(32, dtype=np.int32)
    out = np.full(136 * 43 + 8, 0xD3, dtype=np.uint8)
    size = pack(host, out)
    assert np.all(out[size:] == 0xD3)
    low = out[8 * 43 : 72 * 43].view(np.uint16) if split else None
    payload = (
        out[72 * 43 : size].view(np.uint16)
        if split
        else out[8 * 43 : size].view(np.uint32)
    )
    i = 0
    recovered = []
    for mask, offset in out[: 8 * 43].view(np.uint32).reshape(-1, 2):
        assert offset == i
        prev = -1
        for bit in range(32):
            gap = 0
            if int(mask) & (1 << bit):
                gap = int(payload[i])
                assert gap
                i += 1
            if split:
                gap = (gap << 16) | int(low[len(recovered)])
            prev = (prev + 1 + gap) % (1 << 32)
            recovered.append(prev)
    assert i == len(payload)
    np.testing.assert_array_equal(host.view(np.uint32), recovered)
    for source, target in [
        (host[1:], out),
        (host.astype(np.int64), out),
        (host, out[:-9]),
        (host, out.view(np.int8)),
        (host[:32], host.view(np.uint8)),
        (host[:64:2], out),
    ]:
        with pytest.raises(ValueError):
            pack(source, target)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        pack(host, out)


@pytest.mark.gpu
@pytest.mark.parametrize("split", [False, True])
def test_packed_fanout_mixes_fallback_slots_and_true_tail(devices, monkeypatch, split):
    from contextlib import ExitStack

    import cupy as cp

    from easygraph.gpu import _column_packing as codec
    from easygraph.gpu._cooperative_cuda import stage_columns

    _host_offset_packer(split)
    n = codec.ITEMS
    host = np.arange(18 * n + 517, dtype=np.int32)
    if split:
        # Exercise the real sampler with a short fixture. Most gaps
        # occupy a single halfword, including across signed wrap.
        monkeypatch.setattr(codec, "_SPLIT_MIN", len(host))
        host *= np.int32(29077)
    host[::1009] = -(2**31)
    # A whole slot expands. It must be rewritten as raw int32 values.
    host[4 * n : 5 * n] = np.random.default_rng(413).integers(
        -(2**31), 2**31 - 1, size=n, dtype=np.int32
    )
    host.flags.writeable = False
    ids = tuple(reversed(devices))
    inputs = ((host, ids), (host[::4].astype(np.int64), ids[:1]), (host[:0], ids))
    a, b, c = codec.encoders(inputs)
    assert a and a.split == split and not b and not c
    original = cp.empty
    refused = []
    slot_bytes = codec.SLOT_BYTES // (2 if split else 1)

    def limited(size, dtype, *args, **kwargs):
        if size == slot_bytes and dtype == np.uint8:
            refused.append(size)
            raise cp.cuda.memory.OutOfMemoryError(size, 0, 0)
        return original(size, dtype, *args, **kwargs)

    with ExitStack() as stack:
        for d in ids:
            stack.enter_context(cp.cuda.Device(d))
            stack.enter_context(cp.cuda.Stream(non_blocking=True))
        for fallback in (False, True):
            if fallback:
                monkeypatch.setattr(cp, "empty", limited)
            copies = stage_columns(inputs, np.int32)
            for (src, targets), views in zip(inputs, copies):
                assert set(targets) == set(views)
                for d, arr in views.items():
                    with cp.cuda.Device(d):
                        np.testing.assert_array_equal(arr.get(), src)
            del copies, views, arr
    assert refused == [slot_bytes]


@pytest.mark.gpu
def test_staging_fanout_respects_streams_slot_wrap_and_partial_hits(devices):
    from contextlib import ExitStack

    import cupy as cp

    from easygraph.gpu._cooperative_cuda import replicas
    from easygraph.gpu._cooperative_cuda import stage_columns
    from easygraph.gpu._cooperative_cuda import upload_vector

    # More than four complete slots, plus a non-divisible final chunk.
    # Use a strided array to expose incorrect pointer arithmetic.
    host = np.arange(2 * ((8 << 20) + 197), dtype=np.int32)[::2]
    host.flags.writeable = False
    graph = SimpleNamespace(storage=DeviceViews(128 << 20), key=object())
    ids = tuple(reversed(devices))
    streams = {}
    with ExitStack() as stack:
        for d in ids:
            stack.enter_context(cp.cuda.Device(d))
            streams[d] = stack.enter_context(cp.cuda.Stream(non_blocking=True))
        initial = cp.cuda.runtime.getDevice()
        views = replicas(graph, ids, "stage", host, np.int32)
        if len(ids) == 1:
            assert not views
            views = {initial: upload_vector(host, np.int32)}
        assert cp.cuda.runtime.getDevice() == initial
        assert set(views) == set(ids)
        for d, array in views.items():
            with cp.cuda.Device(d):
                assert cp.cuda.get_current_stream().ptr == streams[d].ptr
                assert array.device.id == d
                assert np.array_equal(array.get(), host)
        # Repeatedly switch a pinned slot from broadcast to one target.
        # Include an empty column and rows whose output dtype changes.
        segments = (
            (host[:0], ids),
            (host, ids),
            (host[::3].astype(np.int64), ids[:1]),
            (host[::-1], ids[-1:]),
        )
        copies = stage_columns(segments, np.int32)
        assert cp.cuda.runtime.getDevice() == initial
        for (source, targets), received in zip(segments, copies):
            assert set(received) == set(targets)
            for d, a in received.items():
                with cp.cuda.Device(d):
                    assert cp.cuda.get_current_stream().ptr == streams[d].ptr
                    np.testing.assert_array_equal(a.get(), source)
        # A hit on one destination must leave its data in place. The other
        # card can take the ordinary single-copy path.
        with graph.storage.request():
            graph.storage.get(graph.key, None, ids[0], "stage", lambda: views[ids[0]])
            assert not replicas(graph, ids, "stage", host, np.int32)
            assert graph.storage.missing(graph.key, None, ids, "stage") == ids[1:]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "stride,merge", [(4, "wcc_merge"), (32, "wcc_unpack"), (131, "wcc_unpack")]
)
def test_multi_gpu_forest_handles_exception_density_and_partial_warps(
    devices, monkeypatch, stride, merge
):
    from easygraph.gpu import _components as metrics

    n = 2**18 + 51
    ptr = np.arange(n + 1, dtype=np.int32)
    col = ptr[:-1] // stride * stride
    # Connect a cluster on the second card to the first component.
    col[(n * 3 // 4) // stride * stride] = 0
    g = eg.gpu.from_csr(ptr, col)
    expected = col[col]
    calls = []
    launch = metrics._run_rows

    def record(kernel, *args):
        calls.append(kernel)
        return launch(kernel, *args)

    monkeypatch.setattr(metrics, "_run_rows", record)
    monkeypatch.setattr(metrics, "can_read_peers", lambda *_: False)
    with eg.gpu.use(devices=devices):
        run = g.run("wcc")
    assert run.steps[0].devices == devices
    np.testing.assert_array_equal(run.last("wcc"), expected)
    if len(devices) > 1:
        assert "wcc_pack" in calls and merge in calls
    else:
        assert not {"wcc_pack", "wcc_merge", "wcc_unpack"}.intersection(calls)


@pytest.mark.gpu
@pytest.mark.parametrize("stride,merge", [(2, "cc_absorb"), (8, "wcc_merge")])
def test_shared_forest_delta_and_dense_fallback(devices, monkeypatch, stride, merge):
    from easygraph.gpu import _components as cc

    # Each disjoint block has 64 vertices. The two sampled neighbors are
    # insufficient to reach all the sinks. Increase the number of sinks until
    # sending sparse parent changes is more expensive than a full forest.
    n = 64 * 4099
    u = np.arange(n, dtype="i4")
    row = np.empty(n + 4, dtype="i4")
    row[0] = 0
    np.cumsum((u % stride == 0) * 64, out=row[1 : n + 1])
    row[n + 1 :] = row[n]
    roots = u // 64 * 64
    col = (roots[::stride, None] + u[None, :64]).ravel()
    graph = eg.gpu.from_csr(row, col)
    expected = np.append(roots, np.arange(n, n + 3))
    launch = cc._run_rows
    calls = []

    def record(name, *args):
        calls.append(name)
        return launch(name, *args)

    monkeypatch.setattr(cc, "can_read_peers", lambda *_: False)
    monkeypatch.setattr(cc, "_run_rows", record)
    with eg.gpu.use(devices=devices):
        for i in range(2):
            result = graph.run("wcc")
            assert result.steps[0].devices == devices
            np.testing.assert_array_equal(result.last("wcc"), expected)
    if len(devices) == 2:
        assert calls.count("wcc_pairs") == 2
        assert calls.count(merge) == 2


@pytest.mark.gpu
@pytest.mark.parametrize("budget", [0, 96 << 20])
def test_cross_partition_component_sample_joins_unsampled_bridge(devices, budget):
    # Four interleaved sets share no zero vertex. Their first two neighbors
    # are local to the first card. Only the last edge of a row on the second
    # card joins sets 1 and 2. Include incomplete warps and isolated rows.
    n = (1 << 20) + 5
    rows = np.arange(n + 1, dtype=np.int32)
    rows = np.clip(rows - 1, 0, n - 4) * 7
    ids = np.arange(n, dtype=np.int32)
    centers = (ids[1:-3] - 1) % 4 + 1
    columns = centers[:, None] + 4 * ids[None, :7]
    columns[-5, -1] = 30
    assert centers[-5] == 1
    expected = ids.copy()
    expected[1:-3] = np.where(centers == 2, 1, centers)
    graph = eg.gpu.from_csr(rows, columns.ravel())
    with eg.gpu.use(devices=devices[::-1], cache_bytes=budget):
        for _ in range(2):
            run = graph.run("wcc")
            assert run.steps[0].devices == devices[::-1]
            assert run.cache["bytes"] <= budget
            labels = run.last("wcc")
            np.testing.assert_array_equal(labels, expected)
            labels[:] = -1


@pytest.mark.gpu
@pytest.mark.parametrize("devices", [2], indirect=True)
@pytest.mark.parametrize("resident", [False, True])
def test_component_shards_rebase_only_owned_rows(devices, monkeypatch, resident):
    import cupy as cp

    from easygraph.gpu import _components
    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu._prepared_graph import RequestGraph
    from easygraph.gpu._transpose import forward

    monkeypatch.setattr(_components, "_STAGE_WORK", 0)
    calls = []
    stage = cuda.stage_columns

    def observe(data, dtype):
        calls.append(tuple(ids for _, ids in data))
        return stage(data, dtype)

    monkeypatch.setattr(cuda, "stage_columns", observe)
    r = np.array([0, 1, 2, 4, 4, 4], np.int32)
    c = np.array([2, 0, 1, 4], np.int32)
    original = eg.gpu.from_csr(r, c)
    storage = DeviceViews(1 << 20)
    req = RequestGraph(PreparedGraph(original, storage), None)
    rows, cols, _ = req.csr()
    plans = [(devices[1], 0, 2), (devices[0], 2, 5)]
    if resident:
        with cp.cuda.Device(0):
            ptr, idx = forward(req, 0)
    for _ in range(2):
        with storage.request():
            parts = _components._shards(req, plans, rows, cols)
            for dev, lo, hi, offsets, ids in parts:
                with cp.cuda.Device(dev):
                    np.testing.assert_array_equal(offsets.get(), r[lo : hi + 1] - r[lo])
                    np.testing.assert_array_equal(ids.get(), c[r[lo] : r[hi]])
    np.testing.assert_array_equal(rows, r)
    if resident:
        assert not calls
        with cp.cuda.Device(0):
            np.testing.assert_array_equal(ptr.get(), r)
            np.testing.assert_array_equal(idx.get(), c)
    else:
        assert calls == [((1,), (1,), (0,), (0,))]


def test_first_neighbor_pairs_check_boundaries_and_never_invent_a_second_arc():
    cpp = pytest.importorskip("cpp_easygraph")
    read = getattr(cpp, "_graph_first_neighbors", None)
    if read is None:
        pytest.skip("requires the optional host sampler")
    row = np.array([0, 3, 4, 6], "i4")
    col = np.array([0, 1, 2, 0, 1, 2], "i4")
    np.testing.assert_array_equal(read(row, col), [0, 1, 0, -1, 1, 2])
    for offsets in ([0], [0, 0, 4, 6], [0, 8, 4, 6], [0, -1, 4, 6], [0, 3, 4, 5]):
        assert read(np.array(offsets, "i4"), col) is None
    for index, value in ((0, 3), (4, -1), (5, -1)):
        invalid = col.copy()
        invalid[index] = value
        assert read(row, invalid) is None
    assert read(row.astype(">i4" if np.little_endian else "<i4"), col) is None
    assert read(row, col[::2]) is None


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape", ["connected", "hidden_bridge", "split", "diffuse", "sink"]
)
@pytest.mark.parametrize("preload", [False, True])
def test_component_sample_requires_a_spanning_forest(
    devices, monkeypatch, shape, preload
):
    import cupy as cp

    from easygraph.gpu import _components as cc

    if not hasattr(cc._native(), "_graph_first_neighbors"):
        pytest.skip("requires the optional host sampler")
    monkeypatch.setattr(cc, "_LARGE", 1 << 13)
    n = (1 << 13) + 9
    groups = np.arange(n, dtype=np.int32) % 2
    col = groups[:, None] + 2 * np.arange(33, dtype=np.int32)[None, :]
    expected = np.zeros_like(groups)
    row = np.arange(n + 1, dtype=np.int32) * 33
    if shape == "connected":
        col[1, 0] = 0
    elif shape == "hidden_bridge":
        # The only arc between the parity classes comes after the sample.
        col[-1, -1] = 65
    elif shape in ("split", "diffuse"):
        if shape == "diffuse":
            # Many distinct first neighbors defeat the cheap CPU screen.
            # Their full sample still consists of two disconnected classes.
            col += (2 * ((np.arange(n) // 2) % 127)).astype("i4")[:, None]
        expected = groups
    else:
        row[-1] = row[-2]
        col = col[:-1]
        expected = groups.copy()
        expected[-1] = n - 1
    graph = eg.gpu.from_csr(row, col.ravel())
    calls = []
    launch = cc._run_rows

    def record(name, *args):
        calls.append(name)
        return launch(name, *args)

    from easygraph.gpu import _cooperative as engine

    monkeypatch.setattr(cc, "_run_rows", record)
    with eg.gpu.use(devices=devices[::-1], cache_bytes=4 << 20):
        cache = engine.current().cache
        sampled = shape in ("connected", "diffuse")
        if preload:
            report = eg.gpu.preload(graph, "wcc")
            assert not calls and report.retained_bytes > 0
            if sampled:
                assert report.views == len(devices)
                assert report.retained_bytes >= 8 * n * len(devices)
                for identity, (view, _) in cache.entries.items():
                    assert identity[3] == cc._FIRST
                    assert view.nbytes == 8 * n
        hits = cache.hits
        labels = graph.run("wcc").last("wcc")
        if preload:
            assert cache.hits >= hits + len(devices)
        assert sum(k[3] == cc._FIRST for k in cache.entries) == (
            len(devices) if shape == "connected" else 0
        )
        np.testing.assert_array_equal(labels, expected)
        labels[:] = -1
        result = graph.run("wcc", output="cupy").last("wcc")
        assert result.device.id == devices[-1]
        with cp.cuda.Device(devices[-1]):
            np.testing.assert_array_equal(result.get(), expected)
    if shape == "connected":
        # Never reuse final labels or an old positive certificate.
        assert calls.count("check_roots") == 2 * len(devices)
        assert "wcc_join" not in calls
    else:
        assert calls.count("wcc_join") == 2 * len(devices)
        if shape == "diffuse":
            assert calls.count("check_roots") == len(devices)
        else:
            assert "check_roots" not in calls


@pytest.mark.gpu
def test_sampled_component_certificate_is_writable_and_independent(devices):
    n = 2**18 + 3
    row = np.arange(n + 1, dtype="i4") * 6
    col = np.tile(np.arange(6, dtype="i4"), n)
    graph = eg.gpu.from_csr(row, col)
    with eg.gpu.use(devices=devices, cache_bytes=0):
        result = graph.run(["wcc", "wcc"])
    first, second = result.steps
    assert first.devices == second.devices == devices
    assert not first.value.any() and not second.value.any()
    first.value[0] = 36
    assert second.value[0] == 0


def test_sparse_component_return_uses_exact_labels_and_writable_storage():
    from easygraph.gpu._components import _sparse_labels

    corrections = np.array([[100003, 100001], [3, 1], [8, 4]], dtype=np.int32)
    result = _sparse_labels(100004, corrections)
    assert result.dtype == np.int32 and result.flags.writeable
    assert np.count_nonzero(result) == 3
    np.testing.assert_array_equal(result[corrections[:, 0]], corrections[:, 1])


@pytest.mark.gpu
def test_grouped_paths_independent_completion_and_weight_promotion(devices):
    """Reachable sets range from one vertex to long paths with many windows."""
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    n = 65_601
    # Interleave isolated sources with a long path and a tail of short paths.
    u = np.r_[np.arange(1500), np.arange(2000, n - 1, 3)]
    costs = ((np.arange(len(u)) * 13) % 251).astype(float)
    matrix = csr_matrix((costs, (u, u + 1)), shape=(n, n))
    graph = eg.gpu.from_csr(matrix.indptr, matrix.indices, matrix.data)
    sources = [n - 1, 1, 2000, 1494, 125, 0, 2500, 1499, 1, 1500, 2003]
    unique = list(dict.fromkeys(sources))
    with eg.gpu.use(devices=devices):
        for cost in (0, 255, 256, 0.375, 1, 12):
            graph.update_weights([(2, 3, cost)])
            matrix.data[2] = cost
            run = graph.run([("sssp", dict(sources=sources))])
            assert run.steps[0].backend == "cooperative"
            expected = csgraph.dijkstra(matrix, indices=unique)
            np.testing.assert_array_equal(run.last("sssp"), expected)
        unweighted = graph.run([("sssp", dict(sources=unique, weight=None))])
        expected = csgraph.dijkstra(matrix, indices=unique, unweighted=True)
        np.testing.assert_array_equal(unweighted.last("sssp"), expected)


@pytest.mark.gpu
def test_ordered_workflow_interleaves_immutable_views_and_honors_manual_pins(
    monkeypatch,
):
    from dataclasses import replace

    from easygraph.gpu import _cooperative
    from easygraph.gpu import _workflow_layout

    inv = eg.gpu.info()
    if len(inv.devices) < 2 or not all(d.supported for d in inv.devices[:2]):
        pytest.skip("requires two CUDA devices")
    pair = tuple(
        replace(
            d,
            compute_processes=0,
            utilization=0,
            memory_utilization=0,
            free_bytes=d.total_bytes,
        )
        for d in inv.devices[:2]
    )
    # Exercise the real transfer path on tiny inputs and equal-speed devices.
    monkeypatch.setattr(_workflow_layout, "_PREFETCH_BYTES", 0)

    def ring(n):
        row = np.arange(n + 1)
        return eg.gpu.from_csr(row, np.roll(row[:-1], -1), np.ones(n, "u1"))

    graphs = [ring(1024), ring(4096), ring(1536)]

    def run(**kw):
        return eg.gpu.run(graphs, "W3", source=0, beta=0, output="array", **kw)

    # Keep this test portable to pairs of different GPU models.
    equal = (pair[0], replace(pair[0], id=1, uuid=pair[1].uuid))
    monkeypatch.setattr(_cooperative, "mygpu", lambda: replace(inv, devices=equal))
    plan = run(dry_run=True)
    result = run()
    ids = result.cache["workflow_devices"]
    assert [s.devices for s in plan.steps] * plan.cycles == [
        s.devices for s in result.steps
    ]
    assert plan.retained_array_bytes == sum(s.value.nbytes for s in result.steps)
    assert ids[0] == ids[2] != ids[1]
    assert result.cache["prefetched_graphs"] == (1, 2)
    if _supports_cooperative_launch(tuple(dict.fromkeys(ids))):
        assert result.cache["evictions"] == 0
    for step in result.steps:
        assert step.backend == "cooperative"
        assert step.devices == (ids[step.graph_index],)
        expected = np.arange(len(graphs[step.graph_index]))
        np.testing.assert_array_equal(step.value.reshape(-1), expected)
    pinned = run(devices=[1])
    assert all(s.devices == (1,) for s in pinned.steps)
    assert "workflow_devices" not in pinned.cache
    assert "workflow_devices" not in run(count=1).cache

    updated = eg.gpu.run(
        graphs[:2],
        "W2",
        source=0,
        output="array",
        beta=0,
        updates=[[(0, 1, 2)], [(0, 1, 0.5)]],
    )
    assert updated.cache["prefetched_graphs"] == (1,)
    for step in updated.steps:
        distance = np.arange(len(graphs[step.graph_index]), dtype=float)
        if step.operation == "sssp":
            distance[1:] += (1, -0.5)[step.cycle]
        np.testing.assert_array_equal(step.value.reshape(-1), distance)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "n,degree,weighted,limit",
    [
        (4_099, 4, False, 27),
        (1_589, 4, True, 28),
        (18_019, 4, False, 27),
        (21_007, 4, True, 28),
        (100_221, 8, False, 28),
    ],
)
def test_rank_replay_retains_live_inputs_and_obeys_iteration_budget(
    n, degree, weighted, limit, monkeypatch
):
    from contextlib import ExitStack

    from scipy.sparse import csr_matrix

    from easygraph.gpu import _rank_replay as replay

    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 2 or not hasattr(
            cp.cuda.Stream, "begin_capture"
        ):
            pytest.skip("requires capture and two visible GPUs")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    # Interleaved dangling nodes and one high-degree destination exercise
    # dynamic mass, split rows, partial sums and both alternating buffers.
    rng = np.random.default_rng(10431)
    rows = np.repeat(np.arange(n, dtype="i4"), degree)
    cols = rng.integers(0, n, len(rows), dtype="i4")
    cols[::degree] = 1
    ok = (rows % 11) != 0
    a = csr_matrix((np.ones(ok.sum()), (rows[ok], cols[ok])), shape=(n, n))
    a.data[:] = rng.integers(0, 13, a.nnz) if weighted else 1.0
    g = eg.gpu.from_csr(a.indptr, a.indices, a.data if weighted else None)
    called = []
    small = n < 16384
    if small:
        from easygraph.gpu import _cooperative_rank

        monkeypatch.setattr(_cooperative_rank, "can_read_peers", lambda *args: False)
    method = "small" if small else "execute"
    execute = getattr(replay, method)

    def observe(*args):
        result = execute(*args)
        # The small replay follows one eager sweep and returns the vector.
        called.append(args[-1] if small and result is not None else result)
        return result

    monkeypatch.setattr(replay, method, observe)
    alpha = 0.89

    def solve():
        kw = dict(
            weight="weight" if weighted else None, alpha=alpha, tol=0.0, max_iter=limit
        )
        run = g.run([("pr", kw)])
        assert run.steps[0].devices == (1, 0)
        return run.last("pr")

    def verify(actual):
        out = np.asarray(a.sum(axis=1)).ravel()
        sink = out == 0
        out[sink] = 1.0
        model = np.full(n, 1.0 / n)
        for _ in range(limit):
            model = (
                alpha * (a.T @ (model / out))
                + (1.0 - alpha + alpha * model[sink].sum()) / n
            )
        np.testing.assert_allclose(actual, model, rtol=5e-12, atol=2.0e-15)

    with ExitStack() as stack:
        for dev in [0, 1]:
            stack.enter_context(cp.cuda.Device(dev))
            stack.enter_context(cp.cuda.Stream(non_blocking=True))
        with eg.gpu.use(devices=[1, 0]):
            first = solve()
            verify(first)
            assert called == [limit - 1]
            if weighted:
                a.data[:3] = [0.5, 0.0, 34.0]
                g.update_weights(
                    [(1, int(v), cost) for v, cost in zip(a.indices[:3], a.data[:3])]
                )
            # Force the same captured work through ordinary DMA on
            # systems with no device-visible host mapping. Include the
            # intervening cost edit and reverse device order.
            from easygraph.gpu import _rank_exchange

            monkeypatch.setattr(_rank_exchange, "_mapped", lambda *a, **kw: None)
            last = solve()
            verify(last)
            assert called == [limit - 1, limit - 1]

            def unsupported(*args):
                raise cp.cuda.runtime.CUDARuntimeError(900)

            monkeypatch.setattr(
                replay, "_receive" if small else "_capture", unsupported
            )
            eager = solve()
            assert called[-1] is None
            np.testing.assert_allclose(last, eager, rtol=2e-13, atol=2.0e-15)


def test_exact_window_cost_range_and_workspace(monkeypatch):
    from easygraph.gpu import _bounded_paths as bounded
    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu._operations import queue_words

    caches = {0: 48 << 20, 1: 96 << 20, 2: 0}
    monkeypatch.setattr(cuda, "l2_capacity", caches.get)
    assert bounded.layout(1 << 25, 1 << 30, (0,)) == (8, True)
    assert bounded.layout(1 << 25, 1 << 30, (0, 1)) == (6, False)
    assert bounded.layout(1 << 25, 1 << 30, (0, 2)) == (6, False)
    assert bounded.layout(1 << 24, 1 << 29, (0,), 1 << 17) == (7, False)
    assert bounded.layout(1 << 22, 72 << 22, (0,), 1 << 18) == (6, False)
    assert bounded.layout(1 << 19, 1 << 30, (0,)) == (8, False)
    assert bounded.layout(1 << 22, 1 << 26, (0,)) == (8, False)
    for n, m in (
        (1 << 19, 50_500_000),
        (1 << 19, 96 << 19),
        (1 << 24, 1 << 29),
        (1 << 19, (1 << 31) - 1),
        (1 << 25, (1 << 31) - 1),
    ):
        assert bounded.admits(n, m, (1, 16))
        for choices in ((0,), (1,), (0, 1)):
            for peak in (0, n - 1):
                layout = bounded.layout(n, m, choices, peak)
                assert bounded.queue_size(n, m, *layout) <= queue_words(n, m)
        for bounds in (None, (0, 16), (1, 17), (-1, 3)):
            assert not bounded.admits(n, m, bounds)
    assert not bounded.admits(1 << 28, (1 << 31) - 1, (1, 16))
    assert not bounded.admits(64000, 200000, (1, 2))


@pytest.mark.gpu
@pytest.mark.parametrize("layout", [(6, False), (7, False), (8, False), (8, True)])
def test_bounded_path_spill_stale_entries_and_repeated_wrap(
    devices, monkeypatch, layout
):
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _bounded_paths as bounded

    cooperative = _supports_cooperative_launch(devices)
    if not cooperative and layout != (6, False):
        pytest.skip("The fallback does not use the bounded kernel layout")

    # A cheap broad layer spills a bin. A segmented high-degree row
    # improves vertices with older tentative costs still in the ring.
    n = 4177
    u = np.r_[
        np.zeros(1700, int),
        np.ones(2200, int),
        np.arange(2, 1701),
        np.arange(3000, n - 2),
    ]
    v = np.r_[
        np.arange(1, 1701),
        np.arange(801, 3001),
        np.arange(1701, 3400),
        np.arange(3001, n - 1),
    ]
    w = np.full(len(u), 16, np.float64)
    w[:849] = 1
    w[1700:3900] = 2
    matrix = csr_matrix((w, (u, v)), shape=(n, n))
    g = eg.gpu.from_csr(matrix.indptr, matrix.indices, matrix.data)
    admits = bounded.admits
    monkeypatch.setattr(
        bounded, "admits", lambda n, m, bounds: admits(1 << 20, 1 << 26, bounds)
    )
    used = []
    build = bounded.kernel

    def observe(packed, *options):
        assert options == layout
        used.append(packed)
        return build(packed, *options)

    monkeypatch.setattr(bounded, "layout", lambda *_: layout)
    monkeypatch.setattr(bounded, "kernel", observe)
    for limit in (None, 1 << 20):
        with eg.gpu.use(devices=devices, per_device_limit=limit):
            for value in (1, 16, 2):
                g.update_weights([(0, 1, value)])
                matrix.data[0] = value
                out = g.run("sssp", source=0)
                assert out.steps[0].backend == "cooperative"
                assert out.steps[0].devices == devices
                np.testing.assert_array_equal(
                    out.last("sssp"), csgraph.dijkstra(matrix, indices=[0])
                )
    if cooperative:
        assert used == [False] * 3 + [True] * 3
    else:
        assert not used


@pytest.mark.gpu
def test_lossless_columns_wraparound_tail_and_large_gaps(devices):
    import cupy as cp

    from easygraph.gpu import _packed_csr

    values = np.array(
        [0, 1, 2, 258, 515, 66051, 131588, 0, 2**31 - 1, 2**31 - 1, 3], np.int32
    )
    for size in (1, 31, 32, 33, 63, 64, 257, 4099):
        x = np.resize(values, size)
        with cp.cuda.Device(devices[-1]), cp.cuda.Stream(non_blocking=True):
            packed = _packed_csr.encode(cp.asarray(x))
            y = _packed_csr.decode(size, packed).get()
        np.testing.assert_array_equal(x, y)


@pytest.mark.gpu
def test_compressed_workflow_is_bounded_and_applies_edits(devices, monkeypatch):
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _workflow_layout

    n = 4099
    rows = np.repeat(np.arange(n), 32)
    cols = (rows + np.tile(np.arange(1, 33), n)) % n
    mat = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    a, b = [
        eg.gpu.from_csr(mat.indptr, mat.indices, mat.data.astype(np.uint8))
        for _ in range(2)
    ]
    monkeypatch.setattr(_workflow_layout, "_MIN_PACK", 1)
    limit = _budget([a, b], 0.25, "weight")
    updates = [[(0, 1, 9), (0, 2, 3)], [(0, 1, 2), (0, 2, 5)]]
    bfs = csgraph.dijkstra(mat, indices=0, unweighted=True)
    expected = []
    for cycle in updates:
        mat.data[:2] = [e[-1] for e in cycle]
        expected.append(csgraph.dijkstra(mat, indices=[0]))
    cooperative = _supports_cooperative_launch(devices)
    with eg.gpu.use(devices=devices, per_device_limit=limit):
        for _ in range(2):
            run = eg.gpu.run([a, b], "w2", updates=updates, source=0, output="array")
            for s in run.steps:
                assert s.backend == "cooperative" and s.devices == devices
                np.testing.assert_array_equal(
                    s.value, bfs if s.operation == "bfs" else expected[s.cycle]
                )
            if cooperative:
                assert run.cache["compressed_views"] == len(devices)
                assert run.cache["evictions"] == 0
            assert max(run.cache["device_bytes"].values()) <= limit
        if cooperative:
            assert run.cache["weight_patches"] >= len(devices)
    # The original input and a new unconstrained route have dense, owned views.
    raw = eg.gpu.run(
        [a, b], "w2", updates=updates, source=0, output="array", devices=devices, beta=1
    )
    assert raw.cache["compressed_views"] == 0
    np.testing.assert_array_equal(raw.last("sssp"), expected[-1])


@pytest.mark.gpu
def test_short_rows_cover_high_indices_and_refresh_weight_edits(devices):
    """Place every edge beyond the capacity of a small resident grid."""
    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    n, span = 350_401, 6009
    start = n - span
    ids = np.arange(start, n)
    # Exercise empty rows, four packed endpoints, and long rows in the
    # same warp. The last vertex has exactly one outgoing arc.
    # Fill the extra space for packed edges, then continue with plain CSR.
    hubs = ids[:-1:8]
    r = np.r_[ids, ids[:-1:2], ids[:-1:3], ids[:-1:4], np.repeat(hubs, 36)]
    c = np.r_[
        np.roll(ids, -1),
        np.roll(ids, -31)[:-1:2],
        np.roll(ids, -29)[:-1:3],
        np.roll(ids, -19)[:-1:4],
        start + ((hubs[:, None] - start + np.arange(100, 136)) % span).ravel(),
    ]
    matrix = csr_matrix((np.ones(len(r), np.float64), (r, c)), shape=(n, n))
    matrix.data[:] = 1 + np.arange(matrix.nnz) % 16
    g = eg.gpu.from_csr(matrix.indptr, matrix.indices, matrix.data.astype(np.uint8))
    with eg.gpu.use(devices=devices):
        for cost in (1, 14, 0, 0.5):
            matrix.data[-1] = cost
            g.update_weights([(n - 1, start, cost)])
            for sources in (
                [start],
                [0, n - 1, start + 1, 17, start, n - 33, start + 17],
            ):
                result = g.run([("sssp", dict(sources=sources))])
                assert result.steps[0].backend == "cooperative"
                np.testing.assert_array_equal(
                    result.last("sssp"), csgraph.dijkstra(matrix, indices=sources)
                )


@pytest.mark.gpu
def test_path_merge_splits_one_large_odd_vector_across_streams(devices, monkeypatch):
    from contextlib import ExitStack

    import cupy as cp

    from easygraph.gpu import _path_merge as merge

    # The left half requires a full promotion. The other side fits
    # except for one distance. Join the halves in original row order.
    n = (1 << 20) + 3
    a = np.arange(n, dtype="f8") % 241
    b = np.arange(n, dtype="f8") % 193
    a[::31] = np.inf
    b[1 : n // 2 : 47] += 0.5
    a[-1], b[-1] = 70003, np.inf
    order = (devices[-1], devices[0])
    monkeypatch.setattr(merge, "can_read_peers", lambda *_: False)
    with ExitStack() as stack:
        parts = []
        for d in sorted(set(order)):
            stack.enter_context(cp.cuda.Device(d))
            stack.enter_context(cp.cuda.Stream(non_blocking=True))
        for d, x in zip(order, (a, b)):
            with cp.cuda.Device(d):
                parts.append((d, cp.asarray(x), cp.empty(2 * n, dtype="i4")))
        actual = merge.collect(parts, "f8", 1)
        np.testing.assert_array_equal(actual, np.minimum(a, b))
        assert actual.dtype == np.float64 and actual.flags.c_contiguous


@pytest.mark.gpu
def test_remote_path_packets_lossless_at_the_sentinel_and_odd_lengths(
    devices, monkeypatch
):
    from contextlib import ExitStack

    import cupy as cp

    from easygraph.gpu import _path_merge as merge

    # A single GPU suffices to exercise both sides of the host transport.
    # A second visible GPU exercises inter-device ownership and streams.
    owner, worker = devices[0], devices[-1]
    monkeypatch.setattr(merge, "can_read_peers", lambda *_: False)
    n = 131_101
    with ExitStack() as stack:
        for d in devices:
            stack.enter_context(cp.cuda.Device(d))
            stack.enter_context(cp.cuda.Stream(non_blocking=True))
        for dtype in ("u4", "f4", "f8"):
            unreachable = 2**32 - 1 if dtype == "u4" else np.inf
            for unit in (1, 2):
                marker = (1 << (unit * 8)) - 1
                for rare in (marker - 1, marker, marker + 1):
                    left = np.resize(
                        np.array([11, unreachable, 5, unreachable], dtype=dtype), n
                    )
                    right = np.resize(
                        np.array([3, 8, unreachable, unreachable], dtype=dtype), n
                    )
                    left[-1], right[-1] = unreachable, rare
                    parts = []
                    for d, v in ((owner, left), (worker, right)):
                        with cp.cuda.Device(d):
                            parts.append(
                                (d, cp.asarray(v), cp.empty(2 * n, dtype="i4"))
                            )
                    with cp.cuda.Device(worker):
                        _, format_used, count = merge._staged(
                            parts[1][1], parts[1][2], dtype, unit
                        )
                        assert format_used == unit
                        assert count == int(rare >= marker)
                    actual = merge.collect(parts, dtype, unit)
                    np.testing.assert_array_equal(actual, np.minimum(left, right))
        with cp.cuda.Device(worker):
            fractional = cp.asarray([np.inf, 13.125, 0.0], dtype="f8")
            full, unit, count = merge._staged(
                fractional, cp.empty(6, dtype="i4"), "f8", 1
            )
            assert (unit, count) == (0, 0)
            np.testing.assert_array_equal(full, fractional.get())


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["u4", "f4", "f8"])
def test_path_packet_exceptions_promote_and_fall_back(devices, monkeypatch, dtype):
    import cupy as cp

    from easygraph.gpu import _path_merge as merge

    monkeypatch.setattr(merge, "can_read_peers", lambda *_: False)
    n = 66 * 1024 + 3
    limit = n // 1024
    absent = 2**32 - 1 if dtype == "u4" else np.inf
    large = 2**32 - (256 if dtype == "f4" else 2)
    # Include an exception for the unaligned last element and more
    # than one warp of exceptions. Some are larger than both markers.
    indices = np.random.default_rng(2943).choice(n - 1, limit + 1, replace=False)
    indices[0] = n - 1
    for members, value, expected, extra in (
        (limit, 255, 1, limit),
        (limit, large, 1, limit),
        (limit + 1, 255, 2, 0),
        (limit + 1, 65535, 0, 0),
        (n, 65534, 2, 0),
    ):
        left = np.full(n, absent, dtype=dtype)
        left[::4] = 201
        right = np.full(n, absent, dtype=dtype)
        right[3::11] = 7
        right[indices[:members] if members < n else slice(None)] = value
        parts = []
        for d, v in ((devices[0], left), (devices[-1], right)):
            with cp.cuda.Device(d):
                parts.append((d, cp.asarray(v), cp.empty(2 * n, dtype="i4")))
        with cp.cuda.Device(devices[-1]):
            _, actual, count = merge._staged(*parts[-1][1:], dtype, 1)
            assert (actual, count) == (expected, extra)
        with cp.cuda.Device(devices[0]):
            result = merge.collect(parts, dtype, 1, on_device=True)
            np.testing.assert_array_equal(result.get(), np.minimum(left, right))
    if dtype != "u4":
        with cp.cuda.Device(devices[-1]):
            for x in (13.5, -3, 2**32, -np.inf, np.nan):
                right[0] = x
                a, unit, count = merge._staged(
                    cp.asarray(right), parts[-1][2], dtype, 1
                )
                assert (unit, count) == (0, 0)
                np.testing.assert_array_equal(a, right)


@pytest.mark.gpu
def test_pipelined_source_order_streams_and_spill_to_one_buffer(devices, monkeypatch):
    from contextlib import ExitStack

    import cupy as cp

    from scipy.sparse import csgraph
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _cooperative
    from easygraph.gpu import _frontier

    n = 8227
    u = np.arange(n - 4)
    v = (u[:, None] + [1, 39, 217, 1001]) % (n - 3)
    rows = u.repeat(4)
    cost = ((rows + v.ravel()) % 26).astype(np.float64)
    matrix = csr_matrix((cost, (rows, v.ravel())), shape=(n, n))
    graph = eg.gpu.from_csr(matrix)
    sources = [n - 2, 0, *np.random.default_rng(1357).permutation(n)[:91].tolist(), 0]
    distinct = list(dict.fromkeys(sources))
    kernel = _frontier._pipelined
    recorded = []

    def wrapper(*args):
        recorded.append(args[-1])
        return kernel(*args)

    monkeypatch.setattr(_frontier, "_pipelined", wrapper)
    cooperative = _supports_cooperative_launch(devices)
    rates = (4.0, 1.0) if len(devices) > 1 else None
    monkeypatch.setattr(_cooperative.Configuration, "rates", lambda *a: rates)
    allocate = cp.empty_like
    failures = []

    def limited(ref, *args, **kw):
        if ref.ndim == 2 and ref.shape[-1] == n and ref.dtype == np.float64:
            failures.append(1)
            raise cp.cuda.memory.OutOfMemoryError(ref.nbytes, ref.nbytes, 0)
        return allocate(ref, *args, **kw)

    with ExitStack() as scope:
        for d in devices:
            scope.enter_context(cp.cuda.Device(d))
            scope.enter_context(cp.cuda.Stream(non_blocking=True))
        scope.enter_context(eg.gpu.use(devices=devices))
        for i, value in enumerate((5.0, 0.125, 0.0, 17.0)):
            k = matrix.indices[0]
            graph.update_weights([(0, int(k), value)])
            matrix.data[0] = value
            if cooperative and i == 2:
                monkeypatch.setattr(cp, "empty_like", limited)
            run = graph.run([("sssp", {"sources": sources})])
            assert run.steps[0].backend == "cooperative"
            assert run.steps[0].devices == devices
            if cooperative:
                assert recorded[-1] == rates
            np.testing.assert_array_equal(
                run.last("sssp"), csgraph.dijkstra(matrix, indices=distinct)
            )
    if cooperative:
        assert len(recorded) == 4 and failures


@pytest.mark.gpu
@pytest.mark.parametrize(
    "op,expected", [("scc", [0, 0, 2, 2, 4]), ("kcore", [2, 2, 2, 2, 0])]
)
def test_two_directions_share_inflight_forward_upload(
    devices, monkeypatch, op, expected
):
    from easygraph.gpu import _transpose

    graph = eg.gpu.from_csr([0, 1, 3, 4, 5, 5], [1, 0, 2, 3, 2])
    calls = []
    upload = _transpose.upload_vector

    def observe(vector, *args, **kwargs):
        calls.append(len(vector))
        return upload(vector, *args, **kwargs)

    monkeypatch.setattr(_transpose, "upload_vector", observe)
    with eg.gpu.use(devices=devices, cache_bytes=0):
        step = graph.run(op).steps[0]
        np.testing.assert_array_equal(step.value, expected)
        assert step.devices == devices
        assert step.backend == "cooperative"
        assert eg.gpu.last_execution()["retained_bytes"] == 0
    # Each device uploads one row pointer and one column vector. The
    # transpose reuses these even under a zero inter-operation cache limit.
    if _supports_cooperative_launch(devices):
        assert sorted(calls) == sorted([5, 6] * len(devices))


@pytest.fixture
def two_path_devices(monkeypatch):
    """Force a reproducible cross-device route while running the real kernels."""
    from easygraph.gpu import _cooperative as engine

    cards = eg.gpu.info().devices
    if len(cards) < 2 or not all(c.supported for c in cards[:2]):
        pytest.skip("requires two CUDA devices")
    graphs = []
    for j, storage in enumerate(["u1", "f4", None]):
        n = 65563 + j
        # Isolates, a fan-out, and one reachable zero-cost edge.
        row = np.zeros(n + 1, dtype=np.int32)
        row[j + 1 :] = n - 4
        col = np.arange(3, n - 1, dtype=np.int32)
        weights = np.arange(len(col)) % 13 if storage else None
        if storage == "f4":
            weights = weights * 0.25
        graphs.append(
            eg.gpu.from_csr(row, col, weights.astype(storage) if storage else None)
        )
    routes = {id(graph): (j % 2,) for j, graph in enumerate(graphs)}

    def select(self, state, op, params):
        return routes[id(state.original)], None

    monkeypatch.setattr(engine.Configuration, "choose", select)
    return graphs


@pytest.mark.gpu
@pytest.mark.parametrize(
    "name,keep", [("w2", "all"), ("w3", "all"), ("w3", "last"), ("w2", "none")]
)
def test_pipelined_paths_preserve_generations_outputs_and_order(
    two_path_devices, name, keep
):
    graphs = two_path_devices[: 2 if name == "w2" else 3]
    updates = [[(0, 3, 127)], [(0, 3, 0.125)]] if name == "w2" else None
    kw = dict(
        graph_sources=range(len(graphs)), output="array", updates=updates, cache_bytes=0
    )
    result = eg.gpu.run(graphs, name, keep=keep, **kw)
    enabled = {d for d in (0, 1) if _supports_cooperative_launch((d,))}
    assert result.cache.get("peak_pending", 0) == len(enabled)
    assert result.cache.get("pipelined_steps", 0) == sum(
        s.devices[0] in enabled for s in result.steps
    )
    assert result.cache["bytes"] == 0
    serial = eg.gpu.run(graphs, name, fuse=False, **kw)
    assert "pipelined_steps" not in serial.cache
    order = (
        [(0, "bfs"), (0, "sssp"), (1, "bfs"), (0, "sssp")]
        if name == "w2"
        else [(g, op) for g in (0, 1, 2, 0, 1, 2) for op in ("bfs", "sssp")]
    )
    assert len(serial.steps) == len(result.steps) == 2 * len(order)
    for i, (step, expected) in enumerate(zip(result.steps, serial.steps)):
        slot, op = order[i % len(order)]
        assert step.operation == expected.operation == op
        assert step.graph_index == expected.graph_index == slot
        assert step.backend == expected.backend == "cooperative"
        assert step.devices == expected.devices == (slot % 2,)
        assert step.cycle == expected.cycle == i // len(order)
        assert step.elapsed_ms >= 0
        if name == "w2" and step.graph_index == 0:
            assert step.generation == step.cycle + int(step.operation == "sssp")
        else:
            assert step.generation == 0
        if keep == "all" or (keep == "last" and i + 1 == len(result.steps)):
            assert (
                step.value.flags.writeable and step.value.dtype == expected.value.dtype
            )
            np.testing.assert_array_equal(step.value, expected.value)
        else:
            assert step.value is None


@pytest.mark.gpu
@pytest.mark.parametrize("failure", ["binding", "mutation"])
def test_pipelined_paths_drain_on_failure(two_path_devices, monkeypatch, failure):
    from easygraph.gpu import _cooperative as engine
    from easygraph.gpu._path_window import PathWindow

    enabled = [d for d in (0, 1) if _supports_cooperative_launch((d,))]
    target = enabled[-1] if enabled else 1
    issued = []

    if enabled:
        bind = PathWindow.bind

        def fail(self, row, *args):
            issued.append(row)
            if len(self.busy) == len(enabled) and failure == "binding":
                raise RuntimeError("binding failed")
            bind(self, row, *args)
            if len(self.busy) == len(enabled) and failure == "mutation":
                row.graph.update_weights([(target, 3, 1.125)])

        monkeypatch.setattr(PathWindow, "bind", fail)
    else:
        # Synchronous paths never bind a ticket. Fail during dispatch instead.
        before = PathWindow.before

        def interrupt(self, graph, selected):
            before(self, graph, selected)
            if graph is two_path_devices[target]:
                if failure == "binding":
                    raise RuntimeError("binding failed")
                graph.update_weights([(target, 3, 1.125)])

        monkeypatch.setattr(PathWindow, "before", interrupt)
    delivered = []
    with pytest.raises(
        RuntimeError,
        match="binding failed" if failure == "binding" else "Graph changed",
    ):
        eg.gpu.run(
            two_path_devices,
            "w3",
            graph_sources=(0, 1, 2),
            output="array",
            on_step=delivered.append,
        )
    assert engine._path_window.get() is None
    if enabled:
        assert {r.device for r in issued} == set(enabled)
    assert all(r.done is None and r._row is None and r._views is None for r in issued)
    assert all(s.graph_index != target for s in delivered)
    graph = two_path_devices[0]
    retry = graph.run(["bfs"], source=0)
    assert retry.steps[0].backend == "cooperative" and retry.steps[0].devices == (0,)
    assert isinstance(retry.last("bfs"), np.ndarray)
    hops = np.ones(len(graph), dtype=np.int32)
    hops[[0, 1, 2, -1]] = [0, -1, -1, -1]
    np.testing.assert_array_equal(retry.last("bfs"), hops)


@pytest.mark.gpu
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("integer", [False, True])
def test_directional_bfs_snapshot_skips_earlier_levels_and_split_source(
    devices, shuffle, integer
):
    """Check unreduced local paths, including the last partial warp and long rows."""
    import cupy as cp

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    from easygraph.gpu import _frontier as f
    from easygraph.gpu._cooperative_cuda import cooperative_grid

    if not _supports_cooperative_launch(devices):
        pytest.skip("the private kernel requires cooperative launch on every device")

    # A split first row. One half must not leak into the other via the
    # prior-level bitmap. Every worker enters the pull route on step one.
    n = 547
    edges = {(0, v) for v in range(1, 257)}
    edges.update((v, 257 + (v - 1) % 128) for v in range(1, 129))
    edges.update((v, 385 + (v - 129) % 128) for v in range(129, 257))
    # A dense second level, a sink with many unreachable predecessors and
    # a long first row after a pull-to-push transition.
    edges.update((v, 513) for v in range(257, 385))
    edges.update((v, 514) for v in range(385, 513))
    edges.update((513, v) for v in range(1, 129))
    edges.update((514, v) for v in range(129, 257))
    edges.update(
        [(513, 520), (520, 522), (522, 546), (514, 530), (530, 531), (531, 532)]
    )
    edges.update((j, 523) for j in range(490, 523))
    edges.update((j, 518) for j in range(1, 257))
    edges.update([(518, 0), (519, 519), (546, 546)])
    a, b = map(np.array, zip(*sorted(edges)))
    matrix = csr_matrix((np.ones(len(edges)), (a, b)), shape=(n, n))
    reverse = matrix.T.tocsr()
    order = np.random.default_rng(1190).permutation(n).astype(np.int32)
    slots = np.argsort(order).astype(np.int32)
    for index, device in enumerate(devices):
        own = matrix.copy()
        first, stop = (256 * index // len(devices), 256 * (index + 1) // len(devices))
        own.data[:first] = 0
        own.data[stop:256] = 0
        own.eliminate_zeros()
        expected = dijkstra(own, indices=0, unweighted=True)
        with cp.cuda.Device(device):
            row, col = cp.asarray(matrix.indptr), cp.asarray(matrix.indices)
            br = cp.asarray(reverse.indptr)
            bc = cp.asarray(slots[reverse.indices] if shuffle else reverse.indices)
            inverse = cp.asarray(order) if shuffle else np.uint64(0)
            words = 2 * (n + (len(edges) >> 6)) + 3 + 2 * ((n + 31) >> 5)
            scratch = cp.empty(words, dtype=cp.int32)
            dist = cp.empty(n, dtype=cp.uint32 if integer else cp.float32)
            kernel = f._kernel(
                False, False, False, integer, False, True, 4, False, 6, True
            )
            blocks = cooperative_grid(kernel, 2, 2)
            for fill in (0, -1):
                scratch.fill(fill)
                kernel(
                    (blocks,),
                    (128,),
                    (
                        row,
                        col,
                        br,
                        bc,
                        inverse,
                        np.uint64(0),
                        dist,
                        scratch,
                        np.int32(n),
                        np.int32(0),
                        np.int32(index),
                        np.int32(len(devices)),
                        np.uint32(0),
                    ),
                )
                got = dist.get().astype(float)
                if integer:
                    got[got == 2**32 - 1] = np.inf
                np.testing.assert_array_equal(got, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("force_fallback", [False, True])
def test_narrow_source_uses_supported_path_layout(devices, monkeypatch, force_fallback):
    """A degree-one source and an isolated vertex both have valid min identities."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    from easygraph.gpu import _cooperative_paths as paths
    from easygraph.gpu import _frontier

    selected = devices[::-1]
    if force_fallback:
        blocks = _frontier.cooperative_blocks

        def limited(pid, device):
            return 0 if device == selected[-1] else blocks(pid, device)

        monkeypatch.setattr(_frontier, "cooperative_blocks", limited)
    cooperative = not force_fallback and _supports_cooperative_launch(selected)
    layouts = paths._layouts
    calls = []

    def observe(cp, graph, ids, weight, *args):
        calls.append((ids, weight))
        return layouts(cp, graph, ids, weight, *args)

    monkeypatch.setattr(paths, "_layouts", observe)
    row = np.array([0, 1, 3, 4, 5, 5, 5], dtype=np.int32)
    col = np.array([1, 2, 3, 3, 4], dtype=np.int32)
    for costs in [np.array([1, 2, 8, 2, 0]), np.array([1.5, 2, 8, 2, 0.5])]:
        graph = eg.gpu.from_csr(row, col, costs)
        with eg.gpu.use(devices=selected):
            for s in [0, 5, 0]:
                calls.clear()
                run = graph.run(["bfs", ("sssp", {"sources": [s]})], source=s)
                assert all(
                    step.devices == selected and step.backend == "cooperative"
                    for step in run.steps
                )
                assert calls == (
                    [] if cooperative else [(selected, None), (selected, "weight")]
                )
                if s == 0:
                    hops = [0, 1, 2, 2, 3, -1]
                    shortest = [
                        0,
                        costs[0],
                        costs[0] + 2,
                        costs[0] + 4,
                        costs[0] + 4 + costs[-1],
                        np.inf,
                    ]
                else:
                    hops = [-1] * 5 + [0]
                    shortest = [np.inf] * 5 + [0]
                np.testing.assert_array_equal(run.last("bfs"), hops)
                np.testing.assert_array_equal(run.last("sssp"), np.array([shortest]))
            graph.update_weights([(1, 3, 1)])
            costs[2] = 1
            matrix = csr_matrix((costs, col, row), shape=(6, 6))
            calls.clear()
            updated = graph.run("sssp", source=0)
            assert updated.steps[0].backend == "cooperative"
            assert updated.steps[0].devices == selected
            assert calls == ([] if cooperative else [(selected, "weight")])
            np.testing.assert_array_equal(
                updated.last("sssp"), dijkstra(matrix, indices=[0])
            )


@pytest.mark.gpu
def test_repeated_wide_bfs_admits_one_reverse_csr_and_respects_a_zero_cache(
    devices, monkeypatch
):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    from easygraph.gpu import _transpose

    n = (1 << 19) + 31
    rows = np.arange(n + 1, dtype=np.int32) * 8
    ids = np.arange(n, dtype=np.int32)
    # The last displacement crosses the median cut for nearly every row.
    columns = (
        ids[:, None]
        + np.array([1, 13, 23, 101, 990, 4001, 17009, n // 2], dtype=np.int32)
    ) % n
    columns.sort(axis=1)
    columns = columns.ravel()
    graph = eg.gpu.from_csr(rows, columns)
    matrix = csr_matrix(
        (np.ones(len(columns), dtype=np.uint8), columns, rows), shape=(n, n)
    )
    sources = [0, n - 5]
    reference = dijkstra(matrix, indices=sources, unweighted=True).astype(np.int32)
    original = _transpose.incoming
    builds = []

    def counted(*args, **kwargs):
        builds.append(args[1:4])
        return original(*args, **kwargs)

    monkeypatch.setattr(_transpose, "incoming", counted)
    jobs = [("bfs", {"source": src}) for src in sources]
    run = graph.run(jobs, cycles=8, devices=devices)
    if len(devices) == 1 and _supports_cooperative_launch(devices):
        assert builds == [(devices[0], 0, n)]
        assert all(s.solver == "direction-optimizing BFS" for s in run.steps)
    else:
        assert not builds
    for i, step in enumerate(run.steps):
        assert step.backend == "cooperative" and step.devices == devices
        np.testing.assert_array_equal(step.value, reference[i % 2])
    builds.clear()
    plain = graph.run(jobs, cycles=8, devices=devices, cache_bytes=0, keep="last")
    assert not builds and plain.cache["bytes"] == 0
    assert all(s.backend == "cooperative" and s.devices == devices for s in plain.steps)
    np.testing.assert_array_equal(plain.last("bfs"), reference[1])


@pytest.mark.gpu
@pytest.mark.parametrize("oriented", [True, False])
@pytest.mark.parametrize("n", [65539, 120007])
def test_byte_rank_zero_strength_tile_boundary_and_updates(devices, n, oriented):
    """Check every iterate against the outgoing, unpermuted transition."""
    import cupy as cp

    from scipy.sparse import csr_matrix

    # Sorted reciprocal adjacency can have asymmetric edge weights. Hub
    # rows are longer than the 2048-arc split threshold in both directions.
    v = np.arange(n - 2, dtype=np.int32)
    jumps = [1, 13, 349, 701] if n > 100000 else [1]
    ends = np.concatenate([(v + j) % (n - 2) for j in jumps] + [np.zeros_like(v[2::7])])
    starts = np.concatenate([v] * len(jumps) + [v[2::7]])
    a = csr_matrix((np.ones(len(ends), dtype=np.uint8), (starts, ends)), shape=(n, n))
    a = a.maximum(a.T).tocsr()
    a.sort_indices()
    row = np.repeat(np.arange(n), np.diff(a.indptr))
    col = a.indices
    w = ((3 * row + (9 if oriented else 3) * col) % 256).astype(np.uint8)
    w[(row == 7) | (col == 7)] = 0
    w[(row == 0) & (col == 1)] = 255
    if not oriented:
        w[(row == 1) & (col == 0)] = 255
    g = eg.gpu.from_csr(a.indptr, col, w, directed=oriented)

    def reference(steps, weighted=True):
        values = w.astype(np.float64) if weighted else np.ones(w.shape)
        mat = csr_matrix((values, col, a.indptr), shape=(n, n))
        strength = np.asarray(mat.sum(axis=1)).ravel()
        missing = strength == 0
        strength[missing] = 1
        x = np.full(n, 1.0 / n)
        for _ in range(steps):
            x = (0.15 + 0.85 * x[missing].sum()) / n + 0.85 * (mat.T @ (x / strength))
        return x / x.sum()

    def calculate(steps, weighted=True, output="array"):
        options = dict(max_iter=steps, tol=0.0, weight="weight" if weighted else None)
        run = g.run([("pr", options)], output=output)
        assert run.steps[0].backend == "cooperative"
        assert tuple(run.steps[0].devices) == devices[::-1]
        actual = run.last("pr")
        if output == "cupy":
            actual = cp.asnumpy(actual)
        np.testing.assert_allclose(
            actual, reference(steps, weighted), rtol=2.0e-12, atol=1.0e-15
        )

    with eg.gpu.use(devices=devices[::-1]):
        calculate(1)
        calculate(4, False)
        calculate(13, output="cupy")
        assert g._reverse is None
        for value in (13, 0):
            g.update_weights([(7, 8, value)])
            w[(row == 7) & (col == 8)] = value
            if not oriented:
                w[(row == 8) & (col == 7)] = value
            calculate(7)
            calculate(2)
            assert g._reverse is None
        if len(jumps) > 1:
            # Several edits before reuse, including two writes to one
            # location, many edges in the same hub and cross-shard edges.
            edits = [(int(i), 0, int(i % 254) + 1) for i in v[2::7][:230]]
            for changes in (edits, [(2, 0, 0), (7, 8, 255), (n - 3, 0, 54)]):
                g.update_weights(changes)
                for a1, b1, f1 in changes:
                    u = a.indptr[a1] + col[
                        a.indptr[a1] : a.indptr[a1 + 1]
                    ].searchsorted(b1)
                    w[u] = f1
                    if not oriented:
                        v1 = a.indptr[b1] + col[
                            a.indptr[b1] : a.indptr[b1 + 1]
                        ].searchsorted(a1)
                        w[v1] = f1
            calculate(5)
            assert eg.gpu.cache_info()["weight_patches"] >= 3 * len(devices)
        g.update_weights([(7, 8, 0.75)])
        w = w.astype(np.float64)
        w[(row == 7) & (col == 8)] = 0.75
        if not oriented:
            w[(row == 8) & (col == 7)] = 0.75
        calculate(3)
        calculate(2, False)


@pytest.mark.gpu
def test_byte_rank_uneven_shards_zero_costs_and_replay(devices):
    from scipy.sparse import csr_matrix

    # Every edge targets the same vertex. One partition has zero edges.
    # Switch from all dangling rows to many positive rows, then reuse.
    n = 65537
    row = np.arange(n + 1, dtype="i4")
    col = np.zeros(n, dtype="i4")
    w = np.zeros(n, dtype="u1")
    graph = eg.gpu.from_csr(row, col, w)
    job = [("pr", {"weight": "weight", "max_iter": 210, "tol": 1e-8 / n})]
    with eg.gpu.use(devices=devices, cache_bytes=0):
        x = graph.run(job)
        assert x.cache["bytes"] == 0
        np.testing.assert_allclose(x.last("pr"), np.full(n, 1 / n), atol=1.0e-15)
        edits = [(i, 0, 255) for i in range(1, n, 11)]
        graph.update_weights(edits)
        w[1::11] = 255
        matrix = csr_matrix(((w != 0).astype(np.float64), col, row), shape=(n, n))
        for _ in range(2):
            x = graph.run(job).last("pr")
            assert abs(x.sum() - 1) < 1.0e-13
            residual = (0.15 + 0.85 * x[w == 0].sum()) / n + 0.85 * (matrix.T @ x) - x
            assert np.abs(residual).sum() <= 1.0e-8
        assert graph._reverse is None


@pytest.mark.gpu
def test_byte_rank_lends_topology_across_cost_edits(monkeypatch):
    """The consuming algorithms must never see costs from a pending update."""
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    from easygraph.gpu import _transpose

    n = (1 << 19) + 11
    u = np.arange(n, dtype="i4")
    jumps = np.array([1, 3, 17, 89, 343, 9811, 65627, n // 2], dtype="i4")
    c = (u[:, None] + jumps) % n
    c.sort(axis=1)
    c = c.ravel()
    ptr = np.arange(n + 1, dtype="i4") * len(jumps)
    w = (np.arange(len(c), dtype=np.uint32) % 31).astype(np.uint8)
    g = eg.gpu.from_csr(ptr, c, w)

    def unexpected(*args, **kwargs):
        pytest.fail("full incoming endpoints are resident")

    with eg.gpu.use(devices=[0], cache_bytes=256 << 20):
        walk = [("pr", {"weight": "weight", "tol": 0.0, "max_iter": 3})]
        g.run(walk)
        g.update_weights([(0, 1, 247)])
        w[0] = 247
        cooperative = _supports_cooperative_launch((0,))
        monkeypatch.setattr(_transpose, "incoming", unexpected)
        visit = g.run(["bfs"], source=0)
        assert visit.steps[0].backend == "cooperative"
        assert visit.steps[0].devices == (0,)
        if cooperative:
            assert visit.steps[0].solver == "direction-optimizing BFS"
        a = csr_matrix((np.ones(len(c)), c, ptr), shape=(n, n))
        np.testing.assert_array_equal(
            visit.last("bfs"), dijkstra(a, indices=0, unweighted=True)
        )
        equal = g.run([("pr", {"weight": None, "tol": 0.0, "max_iter": 3})]).last("pr")
        np.testing.assert_allclose(equal, 1.0 / n, rtol=1e-13)
        result = g.run(walk).last("pr")
        a.data[:] = w
        strength = np.asarray(a.sum(axis=1)).ravel()
        x = np.full(n, 1.0 / n)
        for _ in range(3):
            x = 0.15 / n + 0.85 * (a.T @ (x / strength))
        np.testing.assert_allclose(result, x, rtol=2.0e-12)
        assert eg.gpu.cache_info()["weight_patches"] == 1
        if cooperative:
            assert g._reverse is None


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["fp64", "auto"])
def test_byte_rank_projection_certifies_modified_walk(devices, mode, monkeypatch):
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _rank_projection

    # Force a small optional window on a non-stationary weighted walk with
    # dangling vertices. Residuals are always checked on the original CSR.
    n = (1 << 18) + 17
    rng = np.random.default_rng(31077)
    rows = np.arange(n + 1, dtype=np.int32) * 9
    x = np.arange(n, dtype=np.int32)
    cols = (
        x[:, None]
        + np.array([1, 3, 133, 503, 4091, 7111, 9231, 13127, n // 2], dtype="i4")
    ) % n
    cols.sort(axis=1)
    cols = cols.ravel()
    w = rng.integers(0, 256, size=9 * n, dtype=np.uint8)
    w.reshape(-1, 9)[::89] = 0
    graph = eg.gpu.from_csr(rows, cols, w)
    calls = []
    original = _rank_projection.Window.__init__

    def counted(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_rank_projection, "depth", lambda *a: 6)
    monkeypatch.setattr(_rank_projection.Window, "__init__", counted)

    def check():
        a = csr_matrix((w.astype(np.float64), cols, rows), shape=(n, n))
        strength = np.asarray(a.sum(axis=1)).ravel()
        missing = strength == 0
        strength[missing] = 1.0
        result = graph.run([("pr", dict(weight="weight", tol=1e-9 / n, max_iter=220))])
        assert result.steps[0].backend == "cooperative"
        assert result.steps[0].devices == devices
        rank = result.last("pr")
        expected = (0.15 + 0.85 * rank[missing].sum()) / n + 0.85 * (
            a.T @ (rank / strength)
        )
        assert rank.min() >= 0 and abs(rank.sum() - 1.0) < 1.0e-12
        assert abs(expected - rank).sum() <= 1.00001e-9
        return rank

    with eg.gpu.use(devices=devices, rank_precision=mode):
        # The multi-device window uses staged sweeps. Only local projection
        # needs a cooperative grid.
        windows = len(devices)
        if windows == 1 and not _supports_cooperative_launch(devices):
            windows = 0
        previous = check()
        assert len(calls) == windows
        calls.clear()
        graph.update_weights([(0, 1, 255)])
        w[0] = 255
        new = check()
        assert len(calls) == windows and not np.array_equal(previous, new)
        monkeypatch.setattr(_rank_projection, "depth", lambda *a: 0)
        direct = check()
        assert abs(direct - new).sum() < 2.0e-8


@pytest.mark.gpu
def test_byte_rank_device_l2_policy_and_edit(monkeypatch):
    """The two storage choices agree after making a source dangling."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _cooperative_cuda
    from easygraph.gpu import _rank_costs

    n = (1 << 18) + 7
    cols = (
        np.arange(n, dtype="i4")[:, None] + np.array([1, 5, 101, 799, 8101], dtype="i4")
    ) % n
    cols.sort(axis=1)
    costs = np.random.default_rng(1890).integers(1, 256, cols.shape, dtype="u1")
    offsets = np.arange(n + 1, dtype="i4") * cols.shape[1]
    solution = []
    for capacity in (1 << 20, 96 << 20):
        monkeypatch.setattr(_cooperative_cuda, "l2_capacity", lambda dev: capacity)
        assert _rank_costs.compact(n, cols.size, 0) == (capacity == 1 << 20)
        w = costs.copy()
        graph = eg.gpu.from_csr(offsets, cols.ravel(), w.ravel())
        job = [("pr", {"weight": "weight", "max_iter": 7, "tol": 0.0})]
        with eg.gpu.use(devices=[0]):
            graph.run(job)
            graph.update_weights([(3, int(v), 0) for v in cols[3]])
            w[3] = 0
            got = graph.run(job, output="cupy").last("pr")
            assert got.device.id == 0
            solution.append(cp.asnumpy(got))
    a = csr_matrix((w.astype(np.float64).ravel(), cols.ravel(), offsets), shape=(n, n))
    degree = np.asarray(a.sum(1)).ravel()
    degree[3] = 1.0
    ref = np.full(n, 1.0 / n)
    for _ in range(7):
        ref = (0.15 + 0.85 * ref[3]) / n + 0.85 * (a.T @ (ref / degree))
    for values in solution:
        np.testing.assert_allclose(values, ref, rtol=2e-12, atol=1e-15)


@pytest.mark.parametrize("accept", [True, False])
def test_prepared_component_pairs_need_a_fresh_certificate(monkeypatch, accept):
    """Exercise transport and retention with host arrays standing in for devices."""
    import sys

    from contextlib import nullcontext

    from easygraph.gpu import _components as cc
    from easygraph.gpu import _cooperative_cuda as cuda
    from easygraph.gpu import _preload
    from easygraph.gpu._cooperative_paths import _ranges
    from easygraph.gpu._prepared_graph import RequestGraph

    n = 2051
    row = np.arange(n + 1, dtype="i4") * 32
    col = np.tile(np.arange(32, dtype="i4"), n)
    graph = eg.gpu.from_csr(row, col)
    store = DeviceViews(1 << 20)
    req = RequestGraph(PreparedGraph(graph, store), None)
    parts = _ranges(row, (1, 0))
    seen, uploads, checks = [], [], []
    pairs = np.tile([0, 1], n).astype("i4")

    def first(ptr, ids):
        seen.append(len(ptr))
        np.testing.assert_array_equal(ids, col)
        return pairs

    def stage(columns, dtype):
        ((data, owners),) = columns
        np.testing.assert_array_equal(data, pairs)
        assert dtype == np.int32
        uploads.append(owners)
        return [
            {
                d: SimpleNamespace(_device_allocation=(700 + d, data.nbytes))
                for d in owners
            }
        ]

    def launch(name, size, args):
        checks.append(name)
        if name == "check_roots":
            args[-1][0] = int(not accept)

    monkeypatch.setattr(cc, "_LARGE", 1024)
    monkeypatch.setattr(
        cc, "_native", lambda: SimpleNamespace(_graph_first_neighbors=first)
    )
    monkeypatch.setattr(cuda, "stage_columns", stage)
    monkeypatch.setattr(cc, "_run_rows", launch)
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(
                Device=lambda d: nullcontext(), get_current_stream=lambda: None
            ),
            empty=np.empty,
            int32=np.int32,
            uint32=np.uint32,
        ),
    )
    full = []
    monkeypatch.setattr(cc, "_shards", lambda *args: full.append(True))
    for owners in ((1,), (1, 0), (0, 1)):
        with store.request(record=False):
            _preload._columns(req, owners, "wcc", {})
    assert not full and not checks and not store.history
    assert seen == [n + 1, n + 1] and uploads == [(1,), (0,)]
    assert store.bytes == 2 * pairs.nbytes
    hits = store.hits
    with store.request():
        assert cc._connected_sample(req, parts, row, col) is accept
        assert store.hits == hits + 2
        assert store.bytes == 2 * pairs.nbytes
    assert checks.count("check_roots") == 2
    with store.request(record=False):
        _preload._columns(req, (0, 1), "wcc", {})
    assert not store.active and not store._retiring
    assert store.bytes == (2 * pairs.nbytes if accept else 0)
    assert full == ([] if accept else [True])
    assert uploads == [(1,), (0,)]
    with store.request():
        assert cc._connected_sample(req, parts, row, col) is accept
    assert checks.count("check_roots") == (4 if accept else 2)


def test_retire_only_rejected_topology_after_last_reader():
    store = DeviceViews(1024)
    store.policy = "closure_refault"
    active, unrelated = object(), object()
    key = "wcc.first"
    data = _data(500, 48)
    alias = _data(500, 48)
    with store.request(record=False):
        store.get(active, None, 0, key, lambda: data)
        store.get(active, None, 0, "alias", lambda: alias)
        store.get(active, None, 1, key, lambda: _data(501, 48))
        store.get(active, "weight", 0, key, lambda: _data(502, 48))
        store.get(unrelated, None, 0, key, lambda: _data(503, 48))
    assert store.bytes == 4 * 48
    with store.request():
        assert store.borrow_topology(active, 0, key) is data
        with store.request():
            assert store.borrow_topology(active, 0, key) is data
            store.retire_topology(active, key)
            assert store.borrow_topology(active, 0, key) is None
        assert store.bytes == 3 * 48
        assert (active, None, 0, key) in store.entries
    assert not store.active and not store._retiring
    assert (active, None, 0, key) not in store.entries
    assert store.bytes == 3 * 48
    assert store.borrow_topology(active, 0, "alias") is alias
    assert store.borrow_topology(unrelated, 0, key) is not None
    assert (active, "weight", 0, key) in store.entries
    assert all(not owners for _, owners in store.history)
