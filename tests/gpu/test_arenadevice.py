"""Host CSR registration tests and an explicit CUDA build qualification."""
import numpy as np
import pytest


def test_strided_byte_weights_and_original_labels(arena_cupy):
    from easygraph.gpu._arena.input_hotpath.csr_session import CSRInput
    from easygraph.gpu._arena.input_hotpath.csr_session import CSRStore
    from easygraph.gpu._arena.input_hotpath.csr_session_v3 import LinearCSRStore
    from easygraph.gpu._arena.input_hotpath.csr_session_v4 import DemandCSRStore
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore

    labels = [-(1 << 63), -4, 0, 5, 1 << 53, (1 << 53) + 1, (1 << 63) - 1]
    for store_type in (CSRStore, LinearCSRStore, DemandCSRStore, OwnedCSRStore):
        store = store_type(4 << 20, 0, "shared")
        nodes = np.array(labels, dtype=">i8")
        row = np.array([0, 0, 2, 2, 2, 3, 5, 5], dtype=np.uint32)
        col = np.array([2, 5, 1, 0, 5], dtype=np.uint16)
        weights = np.array([17, 13, 7, 0, 255], np.uint8)[::-1]
        ref = store.register("g", nodes, CSRInput(row, col), weights)
        nodes[:], row[:], col[:], weights[:] = 0, 0, 0, 0
        state = store.snapshot(ref).host_state
        assert list(state.domain.nodes) == labels
        assert state.domain.node_to_id[labels[5]] == 5
        assert store._records["g"].base_edges[labels[5], labels[0]] == 13
        assert state.values.dtype == np.float64 and state.values.flags.c_contiguous
        assert state.outgoing.row.dtype == state.outgoing.col.dtype == np.int32
        np.testing.assert_array_equal(
            state.values[state.outgoing.ids], [255, 0, 7, 13, 17]
        )
        np.testing.assert_array_equal(state.sums, [0, 255, 0, 0, 7, 30, 0])
        np.testing.assert_array_equal(state.incoming.row, [0, 1, 2, 3, 3, 3, 5, 5])
        np.testing.assert_array_equal(state.incoming.col, [5, 4, 1, 1, 5])
        np.testing.assert_array_equal(state.in_weight, [13, 7, 255, 0, 17])


@pytest.mark.parametrize(
    "field, index, invalid",
    [
        ("indices", 0, 2),
        ("offsets", 1, 2),
        ("indices", 0, (1 << 32) + 1),
        ("offsets", 1, (1 << 32) + 1),
        ("nodes", 0, 1),
    ],
)
def test_csr_rechecks_inputs_at_registration(arena_cupy, field, index, invalid):
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore
    from easygraph.gpu._csr_input import prepare_csr

    graph = dict(
        nodes=np.array([0, 1]),
        offsets=np.array([0, 1, 1], np.int64),
        indices=np.array([1], np.int64),
    )

    graph["weights"] = np.array([1.0])
    prepared, _ = prepare_csr({"g": graph})
    # Prepare validates caller-owned arrays. Registration takes its own copy.
    graph[field][index] = invalid
    store = OwnedCSRStore(4 << 20, 0, "shared")
    with pytest.raises(ValueError):
        store.register("g", **prepared["g"])


def test_csr_materializes_protocol_weights_once(arena_cupy):
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore
    from easygraph.gpu._csr_input import prepare_csr

    class Weights:
        calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            return np.array([self.calls], dtype=dtype)

    weights = Weights()
    graph = dict(nodes=[0, 1], offsets=[0, 1, 1], indices=[1], weights=weights)
    prepared, _ = prepare_csr({"g": graph})
    store = OwnedCSRStore(4 << 20, 0, "shared")
    ref = store.register("g", **prepared["g"])
    np.testing.assert_array_equal(store.snapshot(ref).host_state.values, [1.0])
    assert weights.calls == 1


def test_private_csr_preserves_stable_duplicate_sum_and_zero_arc(arena_cupy):
    from easygraph.gpu._arena.input_hotpath.csr_session import CSRInput
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore

    store = OwnedCSRStore(4 << 20, 0, "shared")
    edges = CSRInput(np.array([0, 4, 4, 4]), np.array([2, 1, 2, 2]))
    ref = store.register("g", np.array([-1, 4, 9]), edges, [2.0**53, 0.0, 1.0, 1.0])
    state = store.snapshot(ref).host_state
    np.testing.assert_array_equal(state.outgoing.row, [0, 2, 2, 2])
    np.testing.assert_array_equal(state.outgoing.col, [1, 2])
    # Each addition of one rounds back to 2**53 in the original order.
    np.testing.assert_array_equal(state.values[state.outgoing.ids], [0.0, 2.0**53])


def test_owned_coo_transfers_once_without_aliasing_caller(arena_cupy):
    from easygraph.gpu._arena.input_hotpath.fused_producer_v8 import prepare_owned
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore

    data = dict(
        nodes=np.array([-9, 4, 12]),
        edges=np.array([[12, -9], [-9, 4]]),
        weights=np.array([7, 3], dtype=np.uint8),
    )
    item = prepare_owned({"g": data})[0]["g"]
    private = item["edges"]._arrays
    store = OwnedCSRStore(4 << 20, 0, "shared")
    ref = store.register("g", **item)
    for array in data.values():
        array[:] = 0
    state = store.snapshot(ref).host_state
    for array, original in zip(
        (state.nodes, state.outgoing.row, state.outgoing.col, state.values), private
    ):
        assert array is original and not array.flags.writeable
    np.testing.assert_array_equal(state.nodes, [-9, 4, 12])
    np.testing.assert_array_equal(state.values, [3.0, 7.0])
    with pytest.raises(RuntimeError, match="already been transferred"):
        store.register("again", **item)


def qualify_cuda(device):
    """Run separately on a CUDA build with both arena libraries installed."""
    import cupy as cp

    from easygraph.gpu import Session
    from easygraph.gpu._arena.gpu_runtime import Arena
    from easygraph.gpu._arena.native_bridge import NativeBFS
    from easygraph.gpu._arena.native_bridge import NativeSSSP

    # The prepared ABI keeps the finite sentinel and source-major ordering.
    with cp.cuda.Device(device):
        arena = Arena(1 << 20)
        try:
            bfs, sssp = NativeBFS(arena, 34, 2), NativeSSSP(arena, 4, 2)
            row = cp.asarray([0, 2, 3, 3, 3], dtype=cp.int32)
            col = cp.asarray([1, 2, 2], dtype=cp.int32)
            weight = cp.asarray([2.0, 8.0, 1.0], dtype=cp.float64)
            sources = cp.asarray([3, 0], dtype=cp.int32)
            isolated = [1e100, 1e100, 1e100, 0.0]
            for scan_mode in (0, 1):
                result = bfs.run(row, col, sources, scan_mode=scan_mode)
                np.testing.assert_array_equal(
                    result.get(), [isolated, [0.0, 1.0, 1.0, 1e100]]
                )
            result = sssp.run(row, col, weight, sources, warp_size=32)
            np.testing.assert_array_equal(
                result.get(), [isolated, [0.0, 2.0, 3.0, 1e100]]
            )

            # In the default scan, different warps visit 0 and 32 in the same round.
            row = cp.asarray([0] + [1] * 32 + [2, 2], dtype=cp.int32)
            col = cp.asarray([32, 33], dtype=cp.int32)
            sources = cp.asarray([0], dtype=cp.int32)
            frontier = bfs.run(row, col, sources, scan_mode=0).get()
            scan = bfs.run(row, col, sources).get()
            np.testing.assert_array_equal(scan, [[0.0] + [1e100] * 31 + [1.0, 2.0]])
            np.testing.assert_array_equal(scan, frontier)
        finally:
            arena.close()

    n = 20001  # Frontier BFS and high-degree parallel delta.
    star = dict(
        nodes=np.arange(n),
        offsets=np.full(n + 1, 129, np.int32),
        indices=np.arange(1, 130, dtype=np.int32),
        weights=np.full(129, 7, np.uint8),
    )
    star["offsets"][0] = 0
    cycle = dict(
        nodes=np.array([-8, -1, 0, 3, 7, 11]),
        offsets=np.array([0, 1, 3, 4, 5, 5, 5]),
        indices=np.array([1, 0, 2, 3, 4]),
        weights=np.array([0.0, 0.0, 1e100, 1e308, 1e308]),
    )
    with Session.arena(
        {"star": star, "cycle": cycle},
        input_format="csr",
        budget_bytes=64 << 20,
        device=device,
    ) as session:
        for algorithm, cost in (("bfs", 1.0), ("sssp", 7.0)):
            result = session.query("star", algorithm, {"source": 0})
            expected = np.full(n, np.inf)
            expected[0], expected[1:130] = 0.0, cost
            np.testing.assert_array_equal(result.values, expected)
            if algorithm == "sssp":
                assert result.backend_metrics["kernel_backend"] == "ieee_parallel_delta"
                assert result.backend_metrics["iterations"] == 1
        bfs = session.query("cycle", "bfs", {"source": -8})
        sssp = session.query("cycle", "sssp", {"source": -8})
        np.testing.assert_array_equal(bfs.values, [0.0, 1.0, 2.0, 3.0, 4.0, np.inf])
        np.testing.assert_array_equal(sssp.node_ids, cycle["nodes"])
        np.testing.assert_array_equal(
            sssp.values, [0.0, 0.0, 1e100, 1e308, np.inf, np.inf]
        )
