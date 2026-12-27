"""CPU checks for host publication, arena ownership and transfer scheduling."""
import sys

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scipy.sparse import csr_matrix


@pytest.fixture
def api(arena_cupy):
    from easygraph.gpu._arena import bulk_assign
    from easygraph.gpu._arena import gpu_runtime
    from easygraph.gpu._arena.input_hotpath.csr_session import CSRInput
    from easygraph.gpu._arena.input_hotpath.csr_session_v4 import DemandGraphAdapter
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore
    from easygraph.gpu._arena.round2_topology.state import State
    from easygraph.gpu._arena.round3_transfer import arena_growth
    from easygraph.gpu._arena.round3_transfer import kernels
    from easygraph.gpu._arena.round4_switch.journal import Mutation
    from easygraph.gpu._arena.round6_recovery.session_v2 import RecoverySession
    from easygraph.gpu._arena.round8_columns.session import Session
    from easygraph.gpu._arena.state_model import StateModel

    return SimpleNamespace(
        Store=OwnedCSRStore,
        CSR=CSRInput,
        Graph=DemandGraphAdapter,
        State=State,
        Mutation=Mutation,
        assign=bulk_assign.commit_set_edges,
        Session=Session,
        Model=StateModel,
        Arena=gpu_runtime.Arena,
        Kernels=kernels.TransferKernels,
        grow=arena_growth.grow_many,
        recovery_problem=RecoverySession._problem,
        cp=arena_cupy,
    )


@pytest.mark.parametrize("insert", [False, True])
def test_large_row_preserves_other_queries_and_repaired_rank(api, insert):
    store = api.Store(1 << 20)
    row, col = ([0, 1, 2, 3], [1, 0, 0]) if insert else ([0, 2, 3, 4], [1, 2, 0, 0])
    ref = store.register(
        "star",
        np.array([-7, 10, 100]),
        api.CSR(np.array(row), np.array(col)),
        np.ones(len(col)),
    )
    old = store.snapshot(ref)
    edges = np.array([[-7, 10], [-7, 100]])
    api.assign(store, ref, edges, 1e308)
    with np.errstate(over="raise"):
        graph = api.Graph(store.flush(ref).new_snapshot.host_state)
        np.testing.assert_array_equal(graph.get(graph.key("out_col"))[:2], [1, 2])
        np.testing.assert_array_equal(
            graph.get(graph.key("out_weight", "message_count"))[:2], 1e308
        )
        np.testing.assert_array_equal(
            graph.get(graph.key("source_sum", None)), [2.0, 1.0, 1.0]
        )
    np.testing.assert_array_equal(old.host_state.values[: len(col)], 1.0)

    # A uniform rescaling leaves PageRank unchanged even if the update is lost.
    api.assign(store, ref, edges, [2.0, 3.0])
    snapshot = store.flush(ref).new_snapshot
    assert snapshot.version == 2 and not store.peek_pending(ref)
    state = snapshot.host_state
    # Solve the stationary equations from the actual incoming CSR and sums.
    sources = state.incoming.col
    assert state.sums[0] == 5
    np.testing.assert_array_equal(state.in_weight[sources == 0], [2.0, 3.0])
    p = csr_matrix(
        (state.in_weight / state.sums[sources], sources, state.incoming.row),
        shape=(3, 3),
    ).toarray()
    scores = np.linalg.solve(np.eye(3) - 0.85 * p, np.full(3, 0.05))
    center = (1 + 2 * 0.85) / (3 * (1 + 0.85))
    leaves = 0.05 + 0.85 * center * np.array([0.4, 0.6])
    np.testing.assert_allclose(scores, [center, *leaves], rtol=1e-14)
    assert abs(scores.sum() - 1) < 1e-14


@pytest.mark.parametrize("control", ["global_rebuild", "joint_order"])
def test_single_edge_overflow_before_layout_publication(api, control):
    nodes = np.arange(3)
    edges = np.array([[0, 1], [0, 2]])
    state = api.State(nodes, edges[:1], [1e308])
    original = state.fingerprint()
    with np.errstate(over="raise"), pytest.raises(
        ValueError, match="Updated weight overflow"
    ):
        state.transition(edges, values=[1e308, 1.0], control=control)
    assert state.fingerprint() == original


def test_delete_before_first_sum_under_journal_pressure(api):
    store = api.Store(sys.getsizeof({}))
    nodes = np.arange(3)
    csr = api.CSR(np.array([0, 2, 2, 2]), np.array([1, 2]))
    ref = store.register("star", nodes, csr, [1e308] * 2)
    with np.errstate(over="raise"):
        store.commit(ref, [api.Mutation("delete", 0, 2)])
        np.testing.assert_array_equal(
            store.snapshot(ref).host_state.sums, [1e308, 0.0, 0.0]
        )
    receipt = api.assign(store, ref, np.array([[0, 2]]), 1e307)
    assert len(receipt.auto_flushed) == 1
    np.testing.assert_array_equal(
        store.snapshot(ref).host_state.sums, [1.1e308, 0.0, 0.0]
    )


def test_noop_delete_does_not_expand_csr(api):
    store = api.Store(1 << 20)
    a, b, isolated = -(1 << 62), 15, (1 << 62) + 1
    ref = store.register(
        "G",
        np.array([a, b, isolated]),
        api.CSR(np.array([0, 1, 1, 1]), np.array([1])),
        [3.0],
    )
    base = store._records["G"].base_edges
    size = store.stats()["host_authority_state_union_payload_bytes"]
    op = api.Mutation
    for batch in (
        [op("delete", isolated, b)],
        [op("delete", a, b), op("insert", a, b, 3.0)],
    ):
        receipt = store.commit(ref, batch)
        assert receipt.version == 0 and not store.peek_pending(ref)
        assert store.stats()["host_authority_state_union_payload_bytes"] == size
        assert base._expanded_pairs is None and base._expanded_keys is None
    store.commit(ref, [op("delete", a, b)])
    assert store.version(ref) == 1 and base._expanded_pairs is None
    assert store.flush(ref).new_snapshot.host_state.m == 0


def test_batched_delete_uses_csr_membership_and_keeps_order(api):
    nodes = np.arange(-20, 0, 2)
    row = np.array([0, 0, 3, 3, 4, 4, 4, 6, 6, 6, 6])
    col = np.array([0, 5, 9, 3, 2, 7])
    store = api.Store(1 << 20)
    ref = store.register(
        "G", nodes, api.CSR(row, col), np.arange(len(col), dtype=float)
    )
    base = store._records["G"].base_edges
    deletions = [api.Mutation("delete", u, v) for u in nodes for v in nodes]
    with pytest.raises(ValueError, match="Endpoint outside"):
        store.commit(ref, deletions + [api.Mutation("delete", 1, -1)])
    assert store.version(ref) == 0
    receipt = store.commit(
        ref, deletions + [api.Mutation("insert", nodes[1], nodes[0], 0.0)]
    )
    assert receipt.changed_edges == len(col) - 1 and base._expanded_pairs is None
    assert dict(store.edges(ref)) == {(nodes[1], nodes[0]): 0.0}


def test_recovery_compaction_keeps_each_owners_repair_scope():
    from easygraph.gpu._arena.round6_recovery.epoch_model import EpochModel
    from easygraph.gpu._arena.state_model import ComponentSpec

    model = EpochModel(1024)
    model.epoch_owner = lambda: None
    model.commit(model.plan([ComponentSpec("old", 256, ("weight",))]))
    for _ in range(10):
        model.update("weight")
    model.commit(model.plan([ComponentSpec("recent", 256, ("weight",))]))
    model.update("weight", affected_scope=[5, 7])
    model.compact_update_log()
    assert model.repair_scope("old") == {"weight": None}
    assert model.repair_scope("recent") == {"weight": {5, 7}}
    assert len(model.update_scopes["weight"]) == 2
    assert model.components["old"].updates_observed == 11


@pytest.fixture
def device(api):
    """Use byte offsets as pointers so overlapping slots really alias."""
    memory = bytearray(4096)
    copies = []

    class Array(np.ndarray):
        @property
        def data(self):
            return self.pointer

        def set(self, values):
            self[:] = values

    def view(shape, dtype, memptr):
        array = np.ndarray(shape, dtype, buffer=memory, offset=memptr.ptr).view(Array)
        array.pointer = memptr
        return array

    def copy(dst, src, count, kind, stream):
        copies.append(count)
        memory[dst : dst + count] = memory[src : src + count]

    runtime = SimpleNamespace(memcpyAsync=copy, deviceSynchronize=lambda: None)
    allocator = SimpleNamespace(
        Memory=lambda n: SimpleNamespace(ptr=0),
        MemoryPointer=lambda base, offset: SimpleNamespace(ptr=offset),
    )
    cp = api.cp
    cp.ndarray = view
    cp.cuda = SimpleNamespace(
        runtime=runtime,
        memory=allocator,
        get_current_stream=lambda: SimpleNamespace(ptr=0),
    )

    def launch(name, count, *args):
        if name in ("move_int", "move_double"):
            start, n, before, stage, array = args
            old = np.arange(start, start + count)
            array[old + np.searchsorted(before[:n], old, side="right")] = stage[:count]
        elif name == "insert_int":
            before, values, array = args
            array[before + np.arange(count)] = values
        elif name == "advance_row":
            n, rows, array = args
            array += np.searchsorted(rows[:n], np.arange(count))
        elif name == "patch_double":
            positions, values, array = args
            array[positions] = values
        else:
            pytest.fail(name)

    transfer = api.Kernels.__new__(api.Kernels)
    transfer.launch = launch
    arena = api.Arena(len(memory))
    arena.allocate("@native_bfs_output", (16,), np.float64)
    return SimpleNamespace(
        arena=arena, memory=memory, cp=cp, copies=copies, transfer=transfer
    )


@pytest.mark.parametrize("dtype", [np.int32, np.float64])
@pytest.mark.parametrize("ranks", [[9, 9, 76, 160], [160, 160]])
def test_transfer_moves_only_changed_suffix(device, dtype, ranks):
    old = np.arange(160, dtype=dtype)
    before = np.array(ranks, np.int32)
    values = np.arange(500, 500 + len(before), dtype=dtype)
    array = device.arena.allocate("column", (len(old) + len(before),), dtype)
    array[: len(old)] = old
    desc = dict(first=ranks[0], before=before, values=values)
    moved = device.transfer.insert(array, len(old), desc, device.arena)
    if dtype == np.float64:
        device.transfer.patch(array, before + np.arange(len(before)), values)
    np.testing.assert_array_equal(np.asarray(array), np.insert(old, before, values))
    assert sum(device.copies) == (len(old) - ranks[0]) * old.itemsize
    assert moved == 2 * sum(device.copies)


def test_fragmented_growth_with_overlapping_chunks(api, device):
    arena = device.arena
    arena.allocate("A", (64,), np.int32)
    arena.allocate("hole", (64,), np.int32)
    expected = np.arange(180, dtype=np.int32)
    arena.allocate("B", expected.shape, expected.dtype).set(expected)
    arena.release("hole")
    # Pack left one page, then shift right two pages through one page of scratch.
    report = api.grow(arena, {"A": ((129,), np.int32)})
    np.testing.assert_array_equal(np.asarray(arena.slots["B"].array), expected)
    assert report["growth_capacity_bytes"] == 512
    assert (
        report["compaction_d2d_bytes"] == report["packed_growth_d2d_bytes"] == 2 * 768
    )
    assert sum(device.copies) == 4 * 768


@pytest.mark.parametrize("fault", ["view", "copy", "interrupt", "sync", None])
def test_shared_growth_recovery(api, device, fault):
    arena = device.arena
    session = api.Session.__new__(api.Session)
    session.arena, session.model = arena, api.Model(
        arena.budget, "shared_component_LRU"
    )
    session.model.workspace_capacity = arena.live
    session.executor = SimpleNamespace(workspace_bytes=arena.live)
    session.policy, session.native_bfs = "repair_lru", object()
    session.counters, session.logical_tick = Counter(), 0
    session.semantic, session.device_versions, session.residence = {}, {}, {}
    session.transfer_kernels, session.packet_engine, session.strategy = (
        device.transfer,
        "vector",
        "ordinary",
    )
    session.journal, session.refs, session.graphs = api.Store(1 << 20), {}, {}
    graphs = {
        "A": (np.r_[np.arange(0, 65, 8), 64, 64], np.tile(np.arange(8), 8)),
        "B": (np.r_[np.arange(10), 9], np.arange(1, 10)),
    }
    for name, (row, col) in graphs.items():
        ref = session.journal.register(
            name, np.arange(10), api.CSR(row, col), np.ones(len(col))
        )
        session.refs[name] = ref
        session.graphs[name] = api.Graph(
            session.journal.snapshot(ref).host_state, name=name
        )
        session.prepare(session.graphs[name], "bfs", None)

    ref = session.refs["A"]
    session.journal.commit(ref, [api.Mutation("insert", 8, 9, 1.0)])
    flush = session.journal.flush(ref)
    cp, runtime = device.cp, device.cp.cuda.runtime
    if fault:
        if fault == "view":
            # The new B row starts where the old B column lives.
            def fail_view(shape, dtype, memptr, view=cp.ndarray):
                if memptr.ptr == 1024:
                    raise RuntimeError("injected view failure")
                return view(shape, dtype, memptr)

            injection = patch.object(cp, "ndarray", fail_view)
        elif fault in ("copy", "interrupt"):

            def fail_copy(*args, copy=runtime.memcpyAsync):
                copy(*args)
                if len(device.copies) == 4:
                    raise (KeyboardInterrupt if fault == "interrupt" else RuntimeError)(
                        "injected copy failure"
                    )

            injection = patch.object(runtime, "memcpyAsync", fail_copy)
        else:
            injection = patch.object(
                runtime,
                "deviceSynchronize",
                side_effect=[None, RuntimeError("injected sync failure"), None],
            )
        with injection, pytest.raises(
            KeyboardInterrupt if fault == "interrupt" else RuntimeError,
            match="injected",
        ):
            session._adopt_columns(flush, True)
        assert not session._graph_components("A")
        if fault == "view":
            assert not device.copies and len(session._graph_components("B")) == 2
        else:
            assert not session._graph_components("B")
    else:
        session.profile, session.strategy = None, "all_advance"
        session.batch_requests, session.batch_index = [("A", "bfs", None, 0)], 0
        problem = api.recovery_problem(
            session, replace(flush, changes=flush.changes.legacy())
        )
        assert len(problem.eligible_names) == 2
        assert sum(c.advance_d2d_bytes for c in problem.components) == 0
        detail = session._adopt_columns(flush, True)
        assert detail["migration_d2d_bytes"] == 0
        assert detail["growth_d2d_bytes"] == sum(device.copies) == 1024

    assert session.model.live_bytes == arena.live
    intervals = [
        (slot.offset, slot.capacity) for slot in arena.slots.values()
    ] + arena.free
    cursor = 0
    for start, size in sorted(intervals):
        assert start == cursor
        cursor += size
    assert cursor == arena.budget
    for start, size in arena.free:
        device.memory[start : start + size] = b"\xff" * size
    graphs["A"] = np.r_[np.arange(0, 65, 8), 65, 65], np.r_[graphs["A"][1], 9]
    for name, (row, col) in graphs.items():
        graph = session.graphs[name]
        arrays, _ = session.prepare(graph, "bfs", None)
        np.testing.assert_array_equal(np.asarray(arrays[graph.key("out_row")]), row)
        np.testing.assert_array_equal(np.asarray(arrays[graph.key("out_col")]), col)
