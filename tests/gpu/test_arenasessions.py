"""CPU checks for the arena ledger, journal and transfer packets."""
import os
import subprocess
import sys

from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.csgraph import dijkstra


@pytest.mark.parametrize(
    "case", ["admission", "weights", "sparse", "inserts", "recovery"]
)
def test_arena_transitions(case, tmp_path):
    # Keep the import-time CuPy double out of other tests and real GPU runs.
    path = Path(__file__).resolve()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([str(path.parents[2]), *sys.path]),
    )
    subprocess.run(
        [sys.executable, "-B", str(path), case],
        check=True,
        cwd=tmp_path,
        env=env,
        timeout=30,
    )


class Array(np.ndarray):
    def set(self, data):
        self[:] = data

    @property
    def data(self):
        return self.pointer


class Transfers:
    """Execute just the transfer primitives on byte-addressed host slots."""

    def __init__(self, **kwargs):
        pass

    def get_function(self, name):
        def launch(grid, block, args):
            n, *values = args
            if name in ("move_int", "move_double"):
                start, k, before, stage, out = values
                ix = start + np.arange(n)
                out[ix + np.searchsorted(before, ix, side="right")] = stage[:n]
            elif name == "insert_int":
                before, cols, out = values
                out[before + np.arange(n)] = cols
            elif name == "advance_row":
                k, rows, out = values
                out += np.searchsorted(rows, np.arange(n))
            elif name == "patch_double":
                positions, weights, out = values
                out[positions] = weights
            else:
                raise AssertionError(name)

        return launch


def host_device():
    cp = ModuleType("cupy")
    memory = bytearray(1 << 20)

    def array(shape, dtype, memptr):
        result = np.ndarray(shape, dtype, buffer=memory, offset=memptr.ptr).view(Array)
        result.pointer = memptr
        return result

    def copy(dst, src, size, kind, stream):
        memory[dst : dst + size] = memory[src : src + size]

    cp.ndarray = array
    cp.RawModule = Transfers
    cp.cuda = SimpleNamespace(
        memory=SimpleNamespace(
            Memory=lambda n: SimpleNamespace(ptr=0),
            MemoryPointer=lambda mem, off: SimpleNamespace(ptr=off),
        ),
        runtime=SimpleNamespace(deviceSynchronize=lambda: None, memcpyAsync=copy),
        get_current_stream=lambda: SimpleNamespace(ptr=0),
        Event=object,
    )
    sys.modules["cupy"] = cp


def session(n, pairs, extra=1 << 16, strategy="ordinary", *, cls=None, **options):
    from easygraph.gpu._arena.bulk_assign import assignment_session
    from easygraph.gpu._arena.connectivity import connectivity_session
    from easygraph.gpu._arena.input_hotpath.csr_session import CSRInput
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRSession
    from easygraph.gpu._arena.session_manager import workspace_bytes

    if cls is None:
        cls = assignment_session(connectivity_session(OwnedCSRSession))
        matrix = csr_matrix((np.ones(len(pairs)), tuple(pairs.T)), shape=(n, n))
        pairs = CSRInput(matrix.indptr, matrix.indices)
    item = dict(name="g", nodes=np.arange(n), edges=pairs)
    bfs, sssp = Mock(return_value=256), Mock(return_value=256)
    lib = SimpleNamespace(
        eggpu_native_bfs_workspace_bytes=bfs,
        eggpu_native_sssp_workspace_bytes=sssp,
        eggpu_native_bfs_prepared=lambda: None,
        eggpu_native_sssp_prepared=lambda: None,
    )
    with patch("ctypes.CDLL", return_value=lib):
        budget = workspace_bytes(n, "native_paths") + extra
        bfs.reset_mock()
        sssp.reset_mock()
        engine = cls([item], budget, 1 << 20, strategy, None, **options)
        # At most one layout probe plus each native holder's own check.
        assert bfs.call_count <= 2 and sssp.call_count <= 2
    # Stop at the kernel input boundary. Inspect the actual prepared arrays.
    metrics = dict(
        d2h_bytes=0,
        result_d2h_bytes=0,
        result_indices_h2d_bytes=0,
        result_gather_launches=0,
    )
    engine.executor.run = lambda g, arrays, *a, **kw: (
        {k[1]: np.asarray(v) for k, v in arrays.items()},
        metrics,
    )
    return engine


def sssp_distances(s):
    graph = s.graphs["g"]
    arrays, _ = s.prepare(graph, "sssp", "message_count")
    w, c, r = (
        np.asarray(arrays["g", k, attr])
        for k, attr in [
            ("out_weight", "message_count"),
            ("out_col", None),
            ("out_row", None),
        ]
    )
    return dijkstra(csr_matrix((w, c, r), shape=(graph.n, graph.n)), indices=0)


def admission():
    pairs = np.array([(i, j) for i in range(8) for j in range(4)])
    with pytest.raises(MemoryError):
        session(16, pairs, 768)
    s = session(16, pairs, 1024)
    s.query("g", "wcc")
    s.mutate_set_edges("g", np.array([[15, 0]]), [2.0])
    views = s.query("g", "wcc")
    graph = csr_matrix(
        (np.ones(33), views["out_col"], views["out_row"]), shape=(16, 16)
    )
    np.testing.assert_array_equal(
        connected_components(graph, directed=False)[1],
        [0] * 8 + list(range(1, 8)) + [0],
    )
    assert s.graphs["g"].generation == s.graphs["g"].versions["message_count"] == 1
    with pytest.raises(MemoryError):
        s.query("g", "pr", "message_count")
    assert s.query("g", "pr")["source_sum"][15] == 1
    with patch.object(s.journal, "stats", wraps=s.journal.stats) as calls:
        stats = s.stats()
        assert calls.call_count == 1
    for field in (
        "host_index",
        "host_certificate",
        "cold_preparation",
        "prepared_changes",
        "prepared_host_union",
    ):
        assert stats[field] == stats["journal"][field]
    assert (
        stats["bounded_input"]["active"]
        and s.arena.live == s.model.live_bytes <= s.arena.budget
    )
    s.close()


def weights():
    pairs = np.array([[0, 2], [1, 2], [2, 3], [3, 4], [4, 5], [6, 0]])
    for producer in ("shared", "cached"):
        s = session(8, pairs, host_producer=producer)
        # The new edge has the highest stable ID but the first outgoing offset.
        s.mutate_set_edges("g", np.array([[0, 1]]), [4.0])
        s.query("g", "wcc")
        s.prepare(s.graphs["g"], "sssp", "message_count")
        start = s.counters["h2d_bytes"]
        s.mutate_set_edges("g", np.array([[0, 1], [0, 1]]), [7.0, 0.25])
        s.query("g", "wcc")
        assert s.journal.snapshot(s.refs["g"]).version == 1
        detail = s._adopt(s.journal.flush(s.refs["g"]), True)
        np.testing.assert_array_equal(
            sssp_distances(s), [0, 0.25, 1, 2, 3, 4, np.inf, np.inf]
        )
        assert s.counters["h2d_bytes"] - start == detail["packet_bytes"] == 16
        assert s.journal.snapshot(s.refs["g"]).version == 2
        start = s.counters["h2d_bytes"]
        s.mutate_set_edges("g", pairs, 3.0)
        s._adopt(s.journal.flush(s.refs["g"]), True)
        arrays, _ = s.prepare(s.graphs["g"], "sssp", "message_count")
        np.testing.assert_array_equal(
            arrays["g", "out_weight", "message_count"], [0.25] + [3] * 6
        )
        assert s.counters["h2d_bytes"] - start == 7 * 8
        s.close()

    # Only 256 bytes remain free. Rebuild if the packet needs two blocks.
    pairs = np.array([(i, j) for i in range(12) for j in range(4)])
    s = session(16, pairs, 1280)
    s.prepare(s.graphs["g"], "sssp", "message_count")
    start = s.counters["h2d_bytes"]
    s.mutate_set_edges("g", pairs[:23], 0.0)
    detail = s._adopt(s.journal.flush(s.refs["g"]), True)
    assert detail["path"] == "capacity_refresh"
    arrays, _ = s.prepare(s.graphs["g"], "sssp", "message_count")
    np.testing.assert_array_equal(
        arrays["g", "out_weight", "message_count"], [0] * 23 + [1] * 25
    )
    assert s.counters["h2d_bytes"] - start == 8 * len(pairs)
    s.close()


def sparse():
    pairs = np.array([(i, j) for i in range(256) for j in range(16)])
    for k, budget in [(63, 0), (64, 0), (64, 16 * len(pairs))]:
        s = session(256, pairs, 1 << 17, host_index_budget_bytes=budget)
        old = s.graphs["g"].r2_state
        s.query("g", "pr", "message_count")
        s.prepare(s.graphs["g"], "sssp", "message_count")
        start = s.counters["h2d_bytes"]
        changes = pairs[: k * 17 : 17]
        values = 0.5 + np.arange(k)
        s.mutate_set_edges("g", changes, values)
        views = s.query("g", "pr", "message_count")
        expected = np.ones((256, 16))
        expected[tuple(changes.T)] = values
        np.testing.assert_array_equal(views["weight"], expected.T.ravel())
        np.testing.assert_array_equal(views["source_sum"], expected.sum(axis=1))
        arrays, _ = s.prepare(s.graphs["g"], "sssp", "message_count")
        np.testing.assert_array_equal(
            arrays["g", "out_weight", "message_count"], expected.ravel()
        )
        assert s.counters["h2d_bytes"] - start < 32 * k
        np.testing.assert_array_equal(old.values, np.ones(4096))
        stats = s.stats()["host_index"]
        assert stats.get("uncached_builds", 0) == 0
        # A certificate already identifies both positions. A nonzero index
        # budget should not force building the index.
        assert (
            s.last["journal_maintenance"]["delta_preparation"]["path"] == "certificate"
        )
        assert (
            stats["retained_payload_bytes"]
            == stats["explicit_index_build_temporary_peak_bytes"]
            == 0
        )
        s.close()
        assert (
            not s.journal.certificates
            and not s.journal.index.live
            and s.transfer_kernels is None
        )

    # One block remains. Sixteen edits in one row need 272 bytes jointly,
    # while thirteen edits in three rows fit both directions exactly.
    for changes, packet, reload_bytes in [
        (pairs[:16], 208, 8 * len(pairs)),
        (pairs[:39:3], 256, 0),
    ]:
        s = session(256, pairs, 103168)
        s.query("g", "pr", "message_count")
        s.prepare(s.graphs["g"], "sssp", "message_count")
        start = s.counters["h2d_bytes"]
        values = 0.5 + np.arange(len(changes)) / 32
        expected = np.ones((256, 16))
        expected[tuple(changes.T)] = values
        s.mutate_set_edges("g", changes, values)
        views = s.query("g", "pr", "message_count")
        np.testing.assert_array_equal(views["weight"], expected.T.ravel())
        np.testing.assert_array_equal(views["source_sum"], expected.sum(axis=1))
        detail = s.last["journal_maintenance"]
        uploaded = s.counters["h2d_bytes"] - start
        assert uploaded == detail["packet_bytes"] == packet, (uploaded, detail["path"])
        np.testing.assert_array_equal(
            sssp_distances(s), np.r_[0, expected[0, 1:], np.full(240, np.inf)]
        )
        assert s.counters["h2d_bytes"] - start == packet + reload_bytes
        s.close()


def inserts():
    pairs = np.array([(i, j) for i in range(1, 9) for j in range(1, 5)])
    for u, v, moved in [
        (9, 5, 0),
        (0, 5, 8),
        (9, 0, 24),
        (0, 0, 32),
        (4, 5, 4),
        (9, 3, 6),
    ]:
        s = session(16, pairs)
        s.query("g", "pr", "message_count")
        s.query("g", "wcc")
        s.mutate_set_edges("g", np.array([[u, v], [2, 3]]), [2.0, 0.5])
        outgoing = s.query("g", "wcc")
        detail = s.last["journal_maintenance"]
        assert detail["migration_d2d_bytes"] == moved * 32
        assert detail["growth_d2d_bytes"] == 1024
        incoming = s.query("g", "pr", "message_count")
        expected = np.zeros((16, 16))
        expected[tuple(pairs.T)] = 1.0
        expected[u, v], expected[2, 3] = 2.0, 0.5
        forward, reverse = csr_matrix(expected), csr_matrix(expected.T)
        np.testing.assert_array_equal(outgoing["out_row"], forward.indptr)
        np.testing.assert_array_equal(outgoing["out_col"], forward.indices)
        np.testing.assert_array_equal(incoming["row"], reverse.indptr)
        np.testing.assert_array_equal(incoming["col"], reverse.indices)
        np.testing.assert_array_equal(incoming["weight"], reverse.data)
        np.testing.assert_array_equal(incoming["source_sum"], expected.sum(axis=1))
        s.close()


def recovery():
    import cupy as cp

    from easygraph.gpu._arena.round4_switch.journal import Mutation
    from easygraph.gpu._arena.round8_startup.session import StartupSession

    pairs = np.array([(i, j) for i in range(1, 9) for j in range(1, 5)])
    s = session(16, pairs, 1024)
    s.query("g", "pr", "message_count")
    # A cache hit synchronizes only after the query has pinned its inputs.
    with patch.object(
        cp.cuda.runtime, "deviceSynchronize", side_effect=RuntimeError("sync failed")
    ):
        with pytest.raises(RuntimeError, match="sync failed"):
            s.query("g", "pr", "message_count")
    assert all(not slot.pins for slot in s.model.allocations.values())
    # Both WCC columns require space released by the failed request.
    np.testing.assert_array_equal(s.query("g", "wcc")["out_col"], pairs[:, 1])
    s.close()

    s = session(16, pairs, strategy="all_advance", cls=StartupSession)
    s.query("g", "pr", "message_count")
    s.mutate("g", [Mutation("insert", 9, 5, 2.0)])
    views = s.query("g", "pr", "message_count")
    assert views["source_sum"][9] == views["weight"][-1] == 2.0
    (plan,) = s.recovery_plans
    assert (
        plan["advance_d2d_bytes"]
        == s.last["journal_maintenance"]["migration_d2d_bytes"]
        == 0
    )
    s.close()

    s = session(16, pairs, strategy="all_advance")
    s.query("g", "pr", "message_count")
    s.prepare(s.graphs["g"], "sssp", "message_count")
    s.mutate_set_edges("g", np.array([[0, 8], [2, 3]]), [2.0, 0.5])
    with patch.object(
        cp.cuda.runtime, "memcpyAsync", wraps=cp.cuda.runtime.memcpyAsync
    ) as copies:
        views = s.query("g", "pr", "message_count")
    assert views["source_sum"][:3].tolist() == [2.0, 4.0, 3.5]
    (plan,) = s.recovery_plans
    detail = s.last["journal_maintenance"]
    # The outgoing column shifts 32 int32 entries. Incoming is append-only.
    assert plan["advance_d2d_bytes"] == detail["migration_d2d_bytes"] == 2 * 32 * 4
    assert plan["growth_d2d_bytes"] == detail["growth_d2d_bytes"] > 0
    # Each migration stages one memcpy and one kernel write. Growth uses two copies.
    assert (
        sum(c.args[2] for c in copies.call_args_list)
        == plan["growth_d2d_bytes"] + 32 * 4
    )
    s.close()

    # Dropping the outgoing weights leaves two separated 256-byte holes.
    # A 336-byte packet forces compaction, even though the graph did not grow.
    s = session(16, pairs, 2048, strategy="all_advance", capture=True)
    s.prepare(s.graphs["g"], "sssp", "message_count")
    s.query("g", "pr", "message_count")
    s.mutate_set_edges("g", pairs[:22], 3.0)
    with patch.object(
        cp.cuda.runtime, "memcpyAsync", wraps=cp.cuda.runtime.memcpyAsync
    ) as copies:
        views = s.query("g", "pr", "message_count")
    assert views["source_sum"][:9].tolist() == [0.0] + [12.0] * 5 + [8.0, 4.0, 4.0]
    (plan,) = s.recovery_plans
    detail = s.last["journal_maintenance"]
    assert plan["packet_payload_bytes"] == detail["packet_bytes"] == 336
    assert plan["d2d_bytes"] == detail["compaction_d2d_bytes"] == 2048
    assert sum(c.args[2] for c in copies.call_args_list) == plan["d2d_bytes"]
    s.close()


if __name__ == "__main__":
    host_device()
    dict(
        admission=admission,
        weights=weights,
        sparse=sparse,
        inserts=inserts,
        recovery=recovery,
    )[sys.argv[1]]()
