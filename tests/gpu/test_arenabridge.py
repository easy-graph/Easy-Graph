"""CPU journal and query tests. Run this file directly for CUDA qualification."""
from collections import Counter
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from easygraph.gpu._bridge import ManagedSession


@pytest.fixture
def host(arena_cupy, monkeypatch):
    def buffer(shape, dtype, memptr):
        data = np.empty(shape, dtype)
        return SimpleNamespace(
            device=SimpleNamespace(id=0),
            nbytes=data.nbytes,
            data=data,
            set=lambda values: np.copyto(data, values),
        )

    cp = arena_cupy
    cp.ndarray = buffer
    cp.cuda = SimpleNamespace(
        runtime=SimpleNamespace(deviceSynchronize=lambda: None),
        memory=SimpleNamespace(
            Memory=lambda size: None, MemoryPointer=lambda *args: None
        ),
        get_elapsed_time=lambda start, end: 0.0,
    )
    from easygraph.gpu._arena import gpu_runtime
    from easygraph.gpu._arena import kernel_sssp_v4
    from easygraph.gpu._arena import session_manager
    from easygraph.gpu._arena import sssp_ieee_session_v3
    from easygraph.gpu._arena.round8_lazy import session as layout

    def download(value, indices):
        if indices is None:
            device = SimpleNamespace(
                shape=value.shape, dtype=value.dtype, get=value.copy
            )
            return gpu_runtime.Executor.download(None, device)
        output = value[indices]
        return output, dict(
            result_d2h_bytes=output.nbytes,
            result_indices_h2d_bytes=indices.nbytes,
            result_gather_launches=1,
        )

    def initialize(engine, graphs, budget, lazy):
        engine.graphs = {graph.name: graph for graph in graphs}
        engine.arena = gpu_runtime.Arena(budget)
        engine.model = session_manager.StateModel(budget)
        engine.lock, engine.policy, engine.selection = RLock(), "repair_lru", "greedy"
        engine.representation, engine.sum_builder = "factorized", "host"
        engine.counters, engine.request_counts = Counter(), Counter()
        engine.events, engine.last, engine.device_versions, engine.semantic = (
            [],
            {},
            {},
            {},
        )
        engine._log_compaction_pending = False
        engine.native_bfs, engine.native_sssp = SimpleNamespace(), SimpleNamespace()
        engine.sources = SimpleNamespace(set=lambda source: None)
        event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
        engine.executor = SimpleNamespace(
            workspace_bytes=0,
            kernel_backend="native_paths",
            download=download,
            events=(event, event),
        )
        engine.code_executor = engine.executor

    monkeypatch.setattr(layout, "initialize_representation", initialize)
    monkeypatch.setattr(kernel_sssp_v4, "SparseCooperativeSSSP", lambda base: base)
    monkeypatch.setattr(
        sssp_ieee_session_v3, "DeviceResidentDeltaSSSP", lambda base: base
    )
    return lambda graph, fmt="coo": ManagedSession(
        {"g": graph}, budget_bytes=4 << 20, input_format=fmt
    )


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_update_preserves_adjacent_large_labels(host, fmt):
    a = 1 << 53
    nodes = np.array([-(1 << 63), 0, a, a + 1, (1 << 63) - 1])
    graph = dict(nodes=nodes, weights=[1.0, 1.0])
    if fmt == "csr":
        graph.update(offsets=[0, 0, 0, 1, 2, 2], indices=[1, 1])
    else:
        graph.update(edges=[(a, 0), (a + 1, 0)])
    session = host(graph, fmt)
    engine = session.backend.session
    session.update("g", {"set": [(a + 1, 0, 0.5)]})
    session.update("g", {"insert": [(nodes[0], a + 1), (a, nodes[-1], 0.25)]})
    state = engine.journal.flush(engine.refs["g"]).new_snapshot.host_state
    arcs = state.outgoing
    matrix = csr_matrix((state.values[arcs.ids], arcs.col, arcs.row), shape=(5, 5))
    np.testing.assert_array_equal(
        dijkstra(matrix, indices=[0, 2, 3])[:, 1], [1.5, 1.0, 0.5]
    )
    assert matrix[2, 4] == 0.25
    old = dict(engine.logical_edges("g"))
    for bad in (0.25, False, np.nan, np.inf, -(1 << 63) - 1, np.uint64(1 << 63)):
        for batch in (
            {"set": [(bad, 0, 2.0)]},
            {"delete": [(a, bad)]},
            {"set": [(a, bad, 3.0)], "insert": [(0, a)]},
        ):
            with pytest.raises(ValueError):
                session.update("g", batch)
    for bad in (
        np.array([[0.25, 0.0, 1.0]]),
        np.array([[float(1 << 63), 0.0, 1.0]]),
        np.array([[1 << 63, 0, 1]], np.uint64),
    ):
        with pytest.raises(ValueError):
            session.update("g", {"set": bad})
    assert session.describe("g").version.logical_revision == 2
    assert dict(engine.logical_edges("g")) == old


@pytest.mark.parametrize("candidate", [True, False])
def test_insert_is_exclusive_and_batch_is_atomic(host, candidate):
    session = host(dict(nodes=[0, 1, 2], edges=[(0, 1), (1, 2)], weights=[2.0, 4.0]))
    session.backend.candidate = candidate
    engine = session.backend.session
    session.update("g", {"set": np.array([[0.0, 1.0, 5.0], [0.0, 1.0, 3.0]])})
    for batch in (
        {"insert": [(0, 1, 7)]},
        {"delete": [(1, 2)], "insert": [(0, 1, 7)]},
        {"insert": [(0, 2), (0, 2, 5)]},
        {"set": [(0, 2, 0.0)], "insert": [(0, 2)]},
        {"set": [(0, 1, 1.0), (1, 2, np.inf)]},
        {"set": [(0, 1, 1.0)], "insert": [(0, 2, np.complex128(1j))]},
        {"set": [(0, 1)]},
    ):
        with pytest.raises(ValueError):
            session.update("g", batch)
        assert session.describe("g").version.logical_revision == 1
        assert dict(engine.logical_edges("g")) == {(0, 1): 3.0, (1, 2): 4.0}
    session.update("g", {"insert": [(0, 2)]})
    session.update(
        "g", {"delete": [(0, 1)], "set": [(1, 2, 0.5)], "insert": [(0, 1, 0.0)]}
    )
    assert dict(engine.logical_edges("g")) == {(0, 1): 0.0, (1, 2): 0.5, (0, 2): 1.0}


@pytest.mark.parametrize("n", [3, 4])  # A dangling isolate disables fusion.
def test_weighted_rank_rejects_overflow_before_launch(host, n):
    edges = [(u, v) for u in range(3) for v in range(3) if u != v]
    session = host(dict(nodes=np.arange(n), edges=edges, weights=[1e308] * len(edges)))
    before = session.snapshot().allocations
    with np.errstate(over="raise"), pytest.raises(
        ValueError, match="outgoing weight sum"
    ):
        session.query("g", "weighted_pr")
    snapshot = session.snapshot()
    assert snapshot.allocations == before
    assert not any(a.pins for a in snapshot.allocations)
    session.update("g", {"set": [(u, v, 1.0) for u, v in edges]})
    engine = session.backend.session
    engine.journal.flush(engine.refs["g"])
    engine._sync_snapshot("g")
    assert engine.executor.base._eligible(
        engine.graphs["g"], "message_count", True
    ) == (n == 3)
    with np.errstate(over="raise"):
        session.update("g", {"set": [(0, 1, 1e308), (0, 2, 1e308)]})
        with pytest.raises(ValueError, match="outgoing weight sum"):
            session.query("g", "weighted_pr")
        graph = engine.graphs["g"]
        assert graph.r2_state.readers == 0
        arrays, _ = engine.prepare(graph, "sssp", "message_count")
        # Check the prepared SSSP inputs independently of any device kernel.
        weights = arrays[graph.key("out_weight", "message_count")].data
        col = arrays[graph.key("out_col")].data
        row = arrays[graph.key("out_row")].data
        np.testing.assert_array_equal(weights[:2], [1e308, 1e308])
        matrix = csr_matrix((weights, col, row), shape=(n, n))
        np.testing.assert_array_equal(
            dijkstra(matrix, indices=0)[:3], [0.0, 1e308, 1e308]
        )


def test_distance_encoding_history_and_transfers(host):
    session = host(
        dict(nodes=[0, 1, 2, 3], edges=[(0, 1), (0, 2)], weights=[1e100, 1e308])
    )
    engine = session.backend.session
    control = dict(expansion_rounds=2, native_execute_seconds=0.0, control_d2h_bytes=8)
    distances = np.array([[0.0, 1e100, 1e308, np.inf]])
    engine.native_sssp.run = lambda *args: distances
    engine.native_sssp.last = dict(
        control, distance_encoding="ieee754_float64_positive_infinity"
    )
    engine.native_bfs.run = lambda *args: np.array([[0.0, 1.0, 1.0, 1e100]])
    engine.native_bfs.last = control
    for _ in range(32):
        actual = session.query("g", "sssp", {"source": 0})
        np.testing.assert_array_equal(actual.values, distances[0])
        assert actual.backend_metrics["kernel_backend"] == "ieee_parallel_delta"
        assert (
            actual.backend_metrics["sssp_public_output_ownership"]["route"]
            == "adopt_arena_download"
        )
        del actual
        np.testing.assert_array_equal(
            session.query("g", "bfs", {"source": 0}).values, [0.0, 1.0, 1.0, np.inf]
        )
    snapshot = session.snapshot()
    assert not snapshot.live_host_outputs and snapshot.consistency["consistent"]
    assert snapshot.allocations and not any(a.pins for a in snapshot.allocations)
    assert len(engine.events) <= 1 and sum(engine.request_counts.values()) == 64
    assert snapshot.counters["result_d2h_bytes"] == 64 * 4 * 8
    assert snapshot.counters["d2h_bytes"] == 64 * (4 * 8 + 8)
    engine.native_sssp.last["selected_kernel"] = "frontier"
    assert engine.query(
        "g", "sssp", "message_count", result="selected", selected=[2, 1]
    ) == {2: 1e308, 1: 1e100}
    assert engine.last["kernel_backend"] == "ieee_frontier"
    assert engine.counters["result_indices_h2d_bytes"] == 8

    def legacy(row, col, weight, sources):
        np.testing.assert_array_equal(weight.data, [1.1e100, 5e99])
        return np.array([[0.0, 1.1e100, 5e99, 1e100]])

    # Replace both weights to exercise the legacy backend after a full upload.
    session.update("g", {"set": [(0, 1, 1.1e100), (0, 2, 5e99)]})
    engine.native_sssp = SimpleNamespace(run=legacy, last=control)
    actual = session.query("g", "sssp", {"source": 0})
    # Only the exact legacy sentinel denotes an unreachable vertex.
    np.testing.assert_array_equal(actual.values, [0.0, 1.1e100, 5e99, np.inf])
    assert actual.backend_metrics["deferred_host_materialization"]
    assert actual.backend_metrics["kernel_backend"] == "original_native_sssp"


@pytest.mark.parametrize("algorithm", ["sssp", "weighted_pr"])
@pytest.mark.parametrize("fault", ["upload", "sync"])
def test_first_prepare_failure_leaves_no_orphan_slots(
    host, monkeypatch, algorithm, fault
):
    from easygraph.gpu._arena.gpu_runtime import cp

    session = host(dict(nodes=[0, 1], edges=[(0, 1), (1, 0)], weights=[2.0, 1.0]))
    engine = session.backend.session
    attr = "message_count"
    function = "pr" if algorithm == "weighted_pr" else algorithm
    parameters = {} if function == "pr" else {"source": 0}
    calls = 0

    def interrupt():
        nonlocal calls
        calls += 1
        if calls == (2 if fault == "upload" else 1):
            raise RuntimeError("injected preparation failure")

    def allocate(*args, original=cp.ndarray, **kwargs):
        array = original(*args, **kwargs)
        upload = array.set

        def put(values):
            upload(values)
            interrupt()

        array.set = put
        return array

    with monkeypatch.context() as m:
        if fault == "upload":
            m.setattr(cp, "ndarray", allocate)
        else:
            m.setattr(cp.cuda.runtime, "deviceSynchronize", interrupt)
        with pytest.raises(RuntimeError, match="injected preparation failure"):
            session.query("g", algorithm, parameters)
    snapshot = session.snapshot()
    assert snapshot.consistency["consistent"]
    assert not snapshot.components and not engine.device_versions
    arrays, _ = engine.prepare(engine.graphs["g"], function, attr)
    kind = "weight" if function == "pr" else "out_weight"
    expected = [1.0, 2.0] if function == "pr" else [2.0, 1.0]
    np.testing.assert_array_equal(arrays["g", kind, attr].data, expected)
    assert session.snapshot().consistency["consistent"]
    session.close()


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_closed_handle_releases_host_graph_but_keeps_result(host, fmt):
    import gc
    import weakref

    graph = dict(nodes=[10, 20], weights=[2.0])
    graph.update(
        dict(edges=[(10, 20)]) if fmt == "coo" else dict(offsets=[0, 1, 1], indices=[1])
    )
    session = host(graph, fmt)
    engine = session.backend.session
    engine.native_sssp.run = lambda *args: np.array([[0.0, 2.0]])
    engine.native_sssp.last = dict(
        expansion_rounds=1, native_execute_seconds=0.0, control_d2h_bytes=0
    )
    result = session.query("g", "sssp", {"source": 10})
    session.update("g", {"set": [(10, 20, 0.5)]})
    ref = engine.refs["g"]
    held = [weakref.ref(a) for a in engine.journal.physical_arrays()]
    held.extend(
        [
            weakref.ref(engine.journal.peek_pending(ref).data),
            weakref.ref(session.nodes["g"]),
            weakref.ref(session.backend.nodes["g"]),
        ]
    )
    session.close()
    session.close()
    gc.collect()
    assert all(item() is None for item in held)
    np.testing.assert_array_equal(result.node_ids, [10, 20])
    np.testing.assert_array_equal(result.values, [0.0, 2.0])


def qualify_cuda():
    """Check the actual sparse kernel and the dense-label mapping after updates."""
    from easygraph.gpu import Session

    fan = range(1, 65)
    arcs = np.array([(0, i) for i in fan] + [(i, 65) for i in fan], dtype=np.int64)
    weights = np.concatenate((np.ones(64), np.arange(1.0, 65.0)))
    matrix = csr_matrix((weights, (arcs[:, 0], arcs[:, 1])), shape=(256, 256))
    expected = dijkstra(matrix, indices=0)
    assert expected[65] == 2.0
    graph = dict(nodes=np.arange(256), edges=arcs, weights=weights)
    samples = []
    with Session.arena({"g": graph}, budget_bytes=4 << 20) as session:
        for _ in range(33):
            result = session.query("g", "sssp", {"source": 0})
            assert result.backend_metrics["kernel_backend"] == "ieee_frontier"
            np.testing.assert_array_equal(result.values, expected)
            samples.append(result.backend_metrics["device_loop_seconds"])
        # SSSP must also work when it is the first query to apply the edit.
        with np.errstate(over="raise"):
            session.update("g", {"set": [(0, 1, 1e308), (0, 2, 1e308)]})
            result = session.query("g", "sssp", {"source": 0})
            expected[1:3], expected[65] = 1e308, 4.0
            np.testing.assert_array_equal(result.values, expected)
            with pytest.raises(ValueError, match="outgoing weight sum"):
                session.query("g", "weighted_pr")

    a = 1 << 53
    for fmt, columns in [
        ("coo", dict(edges=[(a, 0), (a + 1, 0)])),
        ("csr", dict(offsets=[0, 0, 1, 2], indices=[0, 0])),
    ]:
        graph = dict(nodes=[0, a, a + 1], weights=[1.0, 1.0], **columns)
        with Session.arena(
            {"g": graph}, input_format=fmt, budget_bytes=4 << 20
        ) as session:
            session.update("g", {"set": [(a + 1, 0, 0.5)]})
            for source, distance in [(a, 1.0), (a + 1, 0.5)]:
                result = session.query("g", "sssp", {"source": source})
                assert result.backend_metrics["kernel_backend"] == "ieee_parallel_delta"
                assert result.values[0] == distance
            session.update("g", {"set": [(a, 0, 1e100)]})
            np.testing.assert_array_equal(
                session.query("g", "sssp", {"source": a}).values, [1e100, 0.0, np.inf]
            )
    return float(np.median(samples[1:]))


if __name__ == "__main__":
    print("Median frontier device loop (seconds)", qualify_cuda())
