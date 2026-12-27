"""Dirty scopes must be bounded even when no subsequent query succeeds."""
import sys

from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


@pytest.fixture
def engine(arena_cupy):
    """Exercise the journal, ledger and transfers on host-backed arena slots."""
    cp = arena_cupy

    class Array(np.ndarray):
        def set(self, values):
            self[:] = values

    def array(shape, dtype, memptr):
        buf, offset = memptr
        return np.ndarray(shape, dtype, buffer=buf, offset=offset).view(Array)

    cp.ndarray = array
    cp.RawModule = Mock()
    cp.cuda = SimpleNamespace(
        memory=SimpleNamespace(
            Memory=bytearray, MemoryPointer=lambda buf, off: (buf, off)
        ),
        runtime=SimpleNamespace(deviceSynchronize=lambda: None),
        Event=Mock,
        get_elapsed_time=lambda start, end: 0.0,
    )

    from easygraph.gpu._arena.bulk_assign import assignment_session
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRSession

    data = dict(name="g", nodes=np.arange(3), edges=np.array([[0, 1]]))
    with patch("ctypes.CDLL") as library:
        library.return_value.eggpu_native_bfs_workspace_bytes.return_value = 256
        library.return_value.eggpu_native_sssp_workspace_bytes.return_value = 256
        session = assignment_session(OwnedCSRSession)(
            [data], 1 << 20, 1 << 20, "ordinary", None
        )
    try:
        yield session
    finally:
        session.close()


def test_pressure_publication_without_queries(engine):
    engine.journal.journal_budget_bytes = sys.getsizeof({})
    for i in range(32):
        receipt = engine.mutate_set_edges("g", np.array([[0, 1]]), 2.0 - i % 2)
        assert receipt["auto_flushed"] == ["g"]
    assert not engine.journal.peek_pending(engine.refs["g"])
    assert engine.model.versions["g:attr:message_count"] == 32
    assert not any(engine.model.update_scopes.values())
    assert engine.counters["model_update_log_entries_removed"] == 32


def test_rejected_rank_after_resident_updates(engine):
    engine.executor.run = lambda graph, arrays, *a, **kw: (
        arrays,
        dict(
            d2h_bytes=0,
            result_d2h_bytes=0,
            result_indices_h2d_bytes=0,
            result_gather_launches=0,
        ),
    )
    engine.mutate_set_edges("g", np.array([[0, 2]]), 1.0)
    engine.query("g", "pr", "message_count")
    before = engine.counters["model_update_log_entries_removed"]

    def launch(name, count, positions, values, output):
        assert name == "patch_double"
        output[positions] = values

    engine.transfer_kernels.launch = launch
    edges = np.array([[0, 1], [0, 2]])
    for i in range(32):
        engine.mutate_set_edges("g", edges, [1e308, 9e307 if i % 2 else 1e308])
        with np.errstate(over="raise"), pytest.raises(
            ValueError, match="outgoing weight sum"
        ):
            engine.query("g", "pr", "message_count")
        assert not any(engine.model.update_scopes.values())
    assert engine.counters["model_update_log_entries_removed"] - before == 32
    assert engine.counters["maintenance_packet_h2d_bytes"] > 0
    engine.mutate_set_edges("g", edges, [2.0, 3.0])
    arrays = engine.query("g", "pr", "message_count")
    np.testing.assert_array_equal(
        arrays["g", "source_sum", "message_count"], [5.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(arrays["g", "weight", "message_count"], [2.0, 3.0])


def test_old_weights_survive_bfs_until_sssp_reload(engine):
    from easygraph.gpu._arena.round4_switch.journal import Mutation

    def distances(row, col, *args):
        weights = args[0] if len(args) == 2 else np.ones(len(col))
        graph = csr_matrix((weights, col, row), shape=(3, 3))
        return dijkstra(graph, indices=[0])

    for native in (engine.native_bfs, engine.native_sssp):
        native.run = distances
        native.last = dict(
            expansion_rounds=1, native_execute_seconds=0.0, control_d2h_bytes=0
        )
    engine.executor.download = lambda value, _indices: (
        value.copy(),
        dict(
            result_d2h_bytes=value.nbytes,
            result_indices_h2d_bytes=0,
            result_gather_launches=0,
        ),
    )
    np.testing.assert_array_equal(
        engine.query("g", "sssp", "message_count"), [0.0, 1.0, np.inf]
    )
    for i in range(32):
        engine.mutate(
            "g",
            [
                Mutation("delete", 0, 1 + i % 2),
                Mutation("insert", 0, 2 - i % 2, i + 2.0),
            ],
        )
        expected = [0.0, 1.0, np.inf] if i % 2 else [0.0, np.inf, 1.0]
        np.testing.assert_array_equal(engine.query("g", "bfs"), expected)
    assert engine.model.update_scopes == {
        "g:topology": [(32, None)],
        "g:attr:message_count": [(32, None)],
    }
    np.testing.assert_array_equal(
        engine.query("g", "sssp", "message_count"), [0.0, 33.0, np.inf]
    )
    assert not any(engine.model.update_scopes.values())
    assert engine.counters["model_update_log_entries_removed"] == 64
