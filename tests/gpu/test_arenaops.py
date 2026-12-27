"""CPU checks of the owned CSR, arena preparation and native launch arguments."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import Mock

import numpy as np
import pytest

from easygraph.gpu._csr_input import prepare_csr
from easygraph.gpu.contracts import managed_inventory


class Memory(bytearray):
    ptr = 0


class Array:
    device = SimpleNamespace(id=0)

    def __init__(self, shape, dtype, memptr):
        memory, offset = memptr
        self.values = np.ndarray(shape, dtype=dtype, buffer=memory, offset=offset)
        self.shape, self.dtype, self.data = shape, dtype, SimpleNamespace(ptr=offset)
        self.nbytes = self.values.nbytes

    def set(self, values):
        self.values[...] = values


@pytest.fixture
def host(arena_cupy):
    cp = arena_cupy
    cp.ndarray, cp.int32, cp.float64 = Array, np.int32, np.float64
    cp.cuda = SimpleNamespace(
        memory=SimpleNamespace(
            Memory=Memory, MemoryPointer=lambda buf, off: (buf, off)
        ),
        runtime=SimpleNamespace(deviceSynchronize=lambda: None, getDevice=lambda: 0),
        get_current_stream=lambda: SimpleNamespace(ptr=0),
    )
    from easygraph.gpu._arena import bulk_assign
    from easygraph.gpu._arena import device_delta_ieee_v3
    from easygraph.gpu._arena import gpu_runtime
    from easygraph.gpu._arena.input_hotpath import owned_csr_v6 as owned
    from easygraph.gpu._arena.input_hotpath.csr_session_v4 import DemandGraphAdapter
    from easygraph.gpu._arena.state_model import StateModel

    def register(weights, nodes=(0, 1, 2)):
        arcs = len(weights)
        payload = dict(
            nodes=np.array(nodes, np.int64),
            offsets=[0, 2, min(3, arcs), arcs],
            indices=[1, 2, 0, 0][:arcs],
            weights=weights,
        )
        data, _ = prepare_csr({"g": payload})
        journal = owned.OwnedCSRStore(4 << 20, 0, "shared")
        ref = journal.register("g", **data["g"])
        graph = DemandGraphAdapter(journal.snapshot(ref).host_state, name="g")
        # Four graph slots. Weighted PR must evict any outgoing CSR first.
        engine = owned.OwnedCSRSession.__new__(owned.OwnedCSRSession)
        engine.arena = gpu_runtime.Arena(5 * 256)
        engine.arena.allocate("@patch_v", (1,), np.float64)
        engine.model = StateModel(engine.arena.budget, "shared_component_LRU")
        engine.model.workspace_capacity = engine.arena.live
        engine.executor = SimpleNamespace(workspace_bytes=engine.arena.live)
        engine.representation, engine.sum_builder = "factorized", "host"
        engine.strategy, engine.packet_engine = "ordinary", "vector"
        engine.selection, engine.policy, engine.native_bfs = (
            "greedy",
            "repair_lru",
            object(),
        )
        engine.graphs, engine.journal, engine.refs = {"g": graph}, journal, {"g": ref}
        engine.counters, engine.residence, engine.logical_tick = Counter(), {}, 0
        engine.semantic, engine.device_versions = {}, {}
        return engine

    return SimpleNamespace(
        register=register,
        assign=bulk_assign.commit_set_edges,
        delta=device_delta_ieee_v3.IEEEDeltaCore,
        cp=cp,
    )


@pytest.mark.parametrize("preloaded", [False, True])
def test_host_imports_restore_runtime_and_transfer_factory(arena_imports, preloaded):
    def load():
        from easygraph.gpu._arena import gpu_runtime
        from easygraph.gpu._arena.round8_startup import session

        return gpu_runtime, session.StartupTransferKernels

    with arena_imports() as original:
        original.RawModule = Mock()
        before = load() if preloaded else None
        with arena_imports() as stub:
            assert load()[0].cp is stub
        import cupy

        runtime, kernels = load()
        assert runtime.cp is cupy is original
        if preloaded:
            assert (runtime, kernels) == before
        kernel = kernels(resolution="demand").functions["move_int"]
        assert kernel is original.RawModule.return_value.get_function.return_value


@pytest.mark.parametrize("nodes", [(0, 1, 2), (-(1 << 63), 7, (1 << 63) - 1)])
def test_small_assignments_keep_csr_lazy_and_last_write_wins(host, nodes):
    engine = host.register([0.0, 2.0], nodes)
    journal, ref = engine.journal, engine.refs["g"]
    base = journal._records["g"].base_edges
    a, b, c = nodes
    pairs = np.array([[a, c], [a, b], [a, c]], np.int64)
    same = host.assign(journal, ref, pairs, [9.0, 0.0, 2.0])
    assert same.version == same.changed_edges == 0
    assert not journal.peek_pending(ref)
    changed = host.assign(journal, ref, pairs, [7.0, 0.0, 3.0])
    assert changed.version == changed.changed_edges == 1
    repeat = host.assign(journal, ref, pairs, [9.0, 0.0, 3.0])
    assert repeat.version == 1 and repeat.changed_edges == 0
    added = host.assign(journal, ref, np.array([[c, a]], np.int64), 0.0)
    assert added.version == 2 and added.changed_edges == 1
    assert base._expanded_pairs is base._expanded_keys is None
    assert "incoming" not in engine.graphs["g"].r2_state.__dict__
    assert journal.edges(ref) == {(a, b): 0.0, (a, c): 3.0, (c, a): 0.0}


@pytest.mark.parametrize("back", [[], [1.0, 1.0]])
def test_weighted_pr_rejects_overflow_even_after_resident_update(host, back):
    engine = host.register([1e308, 1e308] + back)
    graph = engine.graphs["g"]
    with np.errstate(over="raise"), pytest.raises(ValueError, match="weight sum"):
        engine.prepare(graph, "pr", "message_count")
    assert not engine.model.components
    journal, ref = engine.journal, engine.refs["g"]
    pairs = np.array([[0, 1], [0, 2]])
    host.assign(journal, ref, pairs, [1e308, 5e307])
    with np.errstate(over="raise"):
        engine._adopt_columns(journal.flush(ref), False)
    graph = engine.graphs["g"]
    arrays, names = engine.prepare(graph, "pr", "message_count")
    np.testing.assert_array_equal(
        arrays[graph.key("source_sum", "message_count")].values,
        [1.5e308] + (back or [0.0, 0.0]),
    )
    host.assign(journal, ref, pairs, 1e308)
    # Simulate the maintenance packet advancing both resident weight views.
    engine._advance = lambda gid, old, new, changes, resident: (resident, {})
    with np.errstate(over="raise"):
        engine._adopt_columns(journal.flush(ref), True)
        assert all(engine.model.valid(name) for name in names.values())
        with pytest.raises(ValueError, match="weight sum"):
            engine.prepare(engine.graphs["g"], "pr", "message_count")
    assert managed_inventory(engine, "test")[2]["consistent"]


@pytest.mark.parametrize("failure", ["transpose", "upload"])
def test_failed_preparation_preserves_inventory_and_retries(host, monkeypatch, failure):
    from scipy.sparse import csr_matrix

    engine = host.register([4.0, 3.0])
    graph = engine.graphs["g"]
    engine.prepare(graph, "bfs", None)
    before = managed_inventory(engine, "test")
    assert "incoming" not in graph.r2_state.__dict__
    with monkeypatch.context() as patch:
        if failure == "transpose":
            patch.setattr(
                csr_matrix, "tocsc", Mock(side_effect=MemoryError("transpose"))
            )
        else:
            original = Array.set

            def upload(array, values):
                if values.dtype == np.float64:
                    raise MemoryError("upload")
                original(array, values)

            patch.setattr(Array, "set", upload)
        with pytest.raises(MemoryError, match=failure):
            engine.prepare(graph, "pr", "message_count")
    after = managed_inventory(engine, "test")
    assert after[2]["consistent"]
    if failure == "transpose":
        assert before == after
    assert engine.device_versions.keys() == engine.model.components.keys()
    arrays, _ = engine.prepare(graph, "pr", "message_count")
    np.testing.assert_array_equal(arrays[graph.key("row")].values, [0, 0, 1, 2])
    np.testing.assert_array_equal(
        arrays[graph.key("weight", "message_count")].values, [4.0, 3.0]
    )
    assert managed_inventory(engine, "test")[2]["consistent"]


def test_failed_view_creation_does_not_consume_free_extent(host, monkeypatch):
    arena = host.register([1.0, 1.0]).arena
    with monkeypatch.context() as patch:
        patch.setattr(host.cp, "ndarray", Mock(side_effect=MemoryError))
        with pytest.raises(MemoryError):
            arena.allocate("failed", (128,), np.float64)
    arena.allocate("retry", (128,), np.float64)
    assert arena.live == arena.budget


@pytest.mark.parametrize("during_prepare", [True, False])
def test_interrupted_compaction_rebuilds_uncertain_views(
    host, monkeypatch, during_prepare
):
    engine = host.register([4.0, 3.0])
    graph = engine.graphs["g"]
    arrays, names = engine.prepare(graph, "pr", "message_count")
    engine._drop(names[graph.key("row")])

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(host.cp, "ndarray", Array)
        raise MemoryError("force compaction")

    def interrupted(*args):
        arrays[graph.key("col")].values.fill(-1)
        raise RuntimeError("interrupted move")

    host.cp.cuda.runtime.memcpyAsync = interrupted
    with pytest.raises(RuntimeError, match="interrupted move"):
        if during_prepare:
            monkeypatch.setattr(host.cp, "ndarray", fail_once)
            engine.prepare(graph, "pr", "message_count")
        else:
            engine.arena.compact()
    _, components, consistency = managed_inventory(engine, "test")
    assert consistency["consistent"]
    assert not any(c.valid and c.semantic == graph.key("col") for c in components)
    rebuilt, _ = engine.prepare(graph, "pr", "message_count")
    np.testing.assert_array_equal(rebuilt[graph.key("col")].values, [0, 0])
    assert any(
        c.valid and c.semantic == graph.key("col")
        for c in managed_inventory(engine, "test")[1]
    )
    assert engine.arena.live == engine.arena.budget


def test_delta_launch_respects_last_lane_and_step_at_int32_limit(host):
    def column(size, dtype):
        return SimpleNamespace(
            size=size,
            dtype=dtype,
            ndim=1,
            flags=SimpleNamespace(c_contiguous=True),
            device=Array.device,
            data=SimpleNamespace(ptr=1),
        )

    core = host.delta.__new__(host.delta)
    core.base = SimpleNamespace(
        nmax=65536,
        source_capacity=1,
        workspace_bytes=1,
        workspace=Mock(nbytes=1),
        output=MagicMock(),
    )
    core.width, core.checkpoint_iterations, core.launch_cap = 32, 16, 8
    launch = Mock(return_value=0)
    core._delta_lib = SimpleNamespace(eggpu_device_delta_ieee_v3=launch)
    for m in (2**31 - 32, 2**31 - 31, 2**31 - 1):
        core.run(
            column(65537, np.int32),
            column(m, np.int32),
            column(m, np.float64),
            column(1, np.int32),
        )
        width = launch.call_args[0][7]
        assert width == core.last["warp_size"] == (32 if m == 2**31 - 32 else 1)
        assert m + width - 1 <= np.iinfo(np.int32).max
