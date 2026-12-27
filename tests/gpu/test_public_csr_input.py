"""Public CSR admission and owned labels across host and arena sessions."""
import os
import subprocess
import sys
import weakref

from contextlib import nullcontext
from pathlib import Path
from threading import RLock
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import Session
from easygraph.gpu import plan_session
from easygraph.gpu._bridge import ManagedSession
from easygraph.gpu._csr_input import prepare_csr


def _run_host_admission():
    # Arena imports capture CuPy in module globals and constructor defaults.
    source = Path(__file__).resolve()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONOPTIMIZE="0",
        PYTHONPATH=os.pathsep.join(map(str, sys.path)),
    )
    result = subprocess.run(
        [sys.executable, "-B", str(source), eg.__file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_host_csr_admission():
    imports = (
        "cupy",
        "easygraph.gpu._arena.round8_lazy.session",
        "easygraph.gpu._arena.round8_startup.session",
    )
    before = tuple(map(sys.modules.get, imports))
    _run_host_admission()
    assert tuple(map(sys.modules.get, imports)) == before


def test_compact_weights_match_copied_indices():
    def build(values):
        indices = np.array([1], dtype=np.int64)

        class Weights:
            def __array__(self, dtype=None, copy=None):
                indices.dtype = np.int32
                return np.array(values, dtype=dtype)

        return eg.gpu.from_csr([0, 1, 1], indices, Weights())

    with pytest.raises(ValueError, match="weight per stored arc"):
        build([2.0, 7.0])
    graph = build([2.0])
    assert graph.size("weight") == 2.0
    assert list(graph.edges) == [(0, 1, {"weight": 2.0})]


def test_array_weight_conversion_cannot_rewrite_the_copied_topology():
    indices = np.array([1])

    class Weights(np.ndarray):
        @property
        def _mask(self):
            indices[0] = 0
            return np.ma.nomask

    graph = eg.gpu.from_csr([0, 1, 1], indices, np.array([3.0]).view(Weights))
    assert list(graph.edges) == [(0, 1, {"weight": 3.0})]


def test_compact_checks_actual_weight_count():
    m = 1 << 18

    class Weights(np.ndarray):
        @property
        def shape(self):
            return (m,)

    offsets = np.arange(m + 1, dtype=np.int32)
    weights = np.ones(m + 1, dtype=np.uint8).view(Weights)
    with pytest.raises(ValueError, match="weight per stored arc"):
        eg.gpu.from_csr(offsets, offsets[:-1], weights)


def test_compact_rejects_short_native_weight_copy(monkeypatch):
    from easygraph.gpu import _prepared_graph

    def truncate(weights, n):
        return weights[:-1], None, 0

    native = SimpleNamespace(_graph_counted_costs=truncate)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    offsets = np.arange((1 << 18) + 1, dtype=np.int32)
    with pytest.raises(ValueError, match="weight per stored arc"):
        eg.gpu.from_csr(offsets, offsets[:-1], np.ones(len(offsets) - 1))


@pytest.mark.parametrize("field", ["offsets", "indices", "weights"])
@pytest.mark.parametrize("source", ["direct", "proxy", "forward", "protocol"])
def test_compact_rejects_missing_csr_fields(field, source):
    columns = dict(offsets=[0, 1, 1], indices=[1], weights=[3.0])
    values = np.ma.array(columns[field], mask=False)

    class Column:
        def __array__(self, dtype=None, copy=None):
            return values

    class Forward:
        def __getattr__(self, name):
            return getattr(values, name)

    columns[field] = {
        "direct": values,
        "proxy": weakref.proxy(values),
        "forward": Forward(),
        "protocol": Column(),
    }[source]
    assert eg.gpu.from_csr(**columns).size("weight") == 3.0
    values.mask[-1] = True
    with pytest.raises(ValueError, match="Missing CSR"):
        eg.gpu.from_csr(**columns)


def _host_modules(monkeypatch):
    cp = ModuleType("cupy")

    def forbidden(*args, **kwargs):
        raise AssertionError("GPU execution is forbidden in CPU CSR tests")

    cp.RawModule = cp.RawKernel = forbidden
    cp.cuda = SimpleNamespace(Device=lambda device: nullcontext())
    monkeypatch.setitem(sys.modules, "cupy", cp)
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore
    from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import _ProducedCSR
    from easygraph.gpu._arena.round4_switch.journal import Mutation

    return OwnedCSRStore, _ProducedCSR, Mutation


def fixture():
    return dict(
        nodes=np.array([-9, 4, 10, 11, 13, 99], dtype=np.int64),
        offsets=np.array([0, 1, 2, 4, 4, 5, 5], dtype=np.int32),
        indices=np.array([1, 2, 0, 3, 5], dtype=np.int32),
        weights=np.array([1.25, 2.5, 4.75, 0.0, 3.125]),
    )


def register(Store, payload):
    prepared, profiles = prepare_csr({"g": payload})
    store = Store(4 << 20, 0, "shared")
    item = prepared["g"]
    ref = store.register("g", item["nodes"], item["edges"], item["weights"])
    return store, ref, profiles


def edges_of(state):
    outgoing = state.outgoing
    return {
        (int(state.nodes[u]), int(state.nodes[outgoing.col[pos]])): float(
            state.values[outgoing.ids[pos]]
        )
        for u in range(len(state.nodes))
        for pos in range(int(outgoing.row[u]), int(outgoing.row[u + 1]))
    }


def test_explicit_format_plan_keeps_one_resource_semantic_route():
    plan = plan_session(input_format="csr", state_model="journal")
    assert plan.backend == "arena" and plan.input_kind == "owned_csr"
    assert plan.policy == "capability_v2"
    assert plan_session().input_kind == "owned_coo"
    assert plan_session(devices=(0, 1)).input_kind == "partition_manifest"
    with pytest.raises(ValueError):
        plan_session(devices=(0, 1), input_format="csr")
    with pytest.raises(ValueError):
        plan_session(input_format="auto_fastest")


def test_factory_forwards_explicit_csr_without_retry(monkeypatch):
    calls = []

    def arena(cls, inputs, **options):
        calls.append(options)
        return SimpleNamespace(dispatch_plan=None)

    monkeypatch.setattr(Session, "arena", classmethod(arena))
    session = Session.create({"g": fixture()}, input_format="csr", budget_bytes=4096)
    assert session.dispatch_plan.input_kind == "owned_csr"
    assert calls == [dict(budget_bytes=4096, device=0, input_format="csr")]

    def fail(*args, **kwargs):
        raise MemoryError("admission failure")

    monkeypatch.setattr(Session, "arena", classmethod(fail))
    with pytest.raises(MemoryError):
        Session.create({"g": fixture()}, input_format="csr", budget_bytes=4096)


def _check_owned_arrays(host_modules):
    Store, PrivateCapability, _ = host_modules
    raw = fixture()
    original = {key: value.copy() for key, value in raw.items()}
    prepared, _ = prepare_csr({"g": raw})
    assert not isinstance(prepared["g"]["edges"], PrivateCapability)
    store, ref, profiles = register(Store, raw)
    state = store.snapshot(ref).host_state
    base = store._records["g"].base_edges
    assert base._expanded_pairs is None and base._expanded_keys is None
    assert profiles["g"]["dense_endpoint_temporary_bytes"] == 0
    assert profiles["g"]["canonical_dense_endpoint_bytes_avoided"] == 16 * len(
        raw["indices"]
    )
    for owned, caller in [
        (state.nodes, raw["nodes"]),
        (state.outgoing.row, raw["offsets"]),
        (state.outgoing.col, raw["indices"]),
        (state.values, raw["weights"]),
    ]:
        assert not np.shares_memory(owned, caller)
        assert not owned.flags.writeable and caller.flags.writeable
    raw["nodes"][:] = 777
    raw["offsets"][:] = 0
    raw["indices"][:] = 0
    raw["weights"][:] = 99
    np.testing.assert_array_equal(state.nodes, original["nodes"])
    np.testing.assert_array_equal(state.outgoing.row, original["offsets"])
    np.testing.assert_array_equal(state.outgoing.col, original["indices"])
    np.testing.assert_array_equal(state.values, original["weights"])
    assert len(state.nodes) == 6 and state.outgoing.row[-1] == 5
    assert base[(-9, 4)] == 1.25
    with pytest.raises(KeyError):
        base[(4, -9)]  # Admission never symmetrizes directed adjacency.


def _check_isolates(host_modules):
    Store, _, _ = host_modules
    for row, col in [([0, 1, 2, 2, 2], [1, 0]), ([0, 0, 0, 0, 0], [])]:
        payload = dict(
            nodes=np.arange(4),
            offsets=np.array(row, np.int32),
            indices=np.array(col, np.int32),
        )
        store, ref, _ = register(Store, payload)
        state = store.snapshot(ref).host_state
        assert len(state.nodes) == 4 and state.m == len(col)
        np.testing.assert_array_equal(state.values, np.ones(len(col)))
        assert store._records["g"].base_edges._expanded_pairs is None


_INVALID = [
    lambda g: g.update(nodes=np.array([5, 4, 10, 11, 13, 99])),
    lambda g: g.update(nodes=np.array([0, 1, 2, 3, 4, 1 << 63], np.uint64)),
    lambda g: g.update(offsets=np.array([0, 1, 2, 4, 4, 6, 5])),
    lambda g: g.update(offsets=np.array([0, 1, 2, 4, 4, 5])),
    lambda g: g.update(indices=np.array([1, 2, 0, 9, 5])),
    lambda g: g.update(indices=np.array([1.0, 2.0, 0.0, 3.0, 5.0])),
    lambda g: g.update(indices=np.array([1, 2, 3, 0, 5])),
    lambda g: g.update(indices=np.array([1, 2, 0, 0, 5])),
    lambda g: g.update(weights=np.array([1.0, 2.0, np.nan, 0.0, 3.0])),
    lambda g: g.update(weights=np.array([1.0, 2.0, -1.0, 0.0, 3.0])),
    lambda g: g.update(weights=np.ones(4)),
    lambda g: g.update(weights=np.ones(5, np.complex128)),
    lambda g: g.update(directed=False),
    lambda g: g.update(edges=np.array([[0, 1]])),
]


def _check_invalid_inputs():
    class MaskedWeights:
        def __array__(self, dtype=None, copy=None):
            return np.ma.array(np.ones(5, dtype=dtype), mask=[0, 1, 0, 0, 0])

    with pytest.raises(ValueError, match="Missing CSR"):
        prepare_csr({"g": dict(fixture(), weights=MaskedWeights())})
    nodes = np.ma.array(fixture()["nodes"], mask=True)
    with pytest.raises(ValueError, match="Missing CSR"):
        prepare_csr({"g": dict(fixture(), nodes=weakref.proxy(nodes))})
    for change in _INVALID:
        raw = fixture()
        change(raw)
        try:
            prepare_csr({"g": raw})
        except ValueError:
            continue
        pytest.fail(f"Accepted invalid CSR input {raw!r}")


def _check_byte_order_and_sparse_labels(host_modules):
    Store, _, _ = host_modules
    raw = fixture()
    raw["nodes"] = np.array([-900000000000, 4, 10, 11, 13, 900000000000], dtype=">i8")
    raw["offsets"] = raw["offsets"].astype(">i4")
    raw["indices"] = raw["indices"].astype(">i4")
    raw["weights"] = raw["weights"].astype(">f8")
    store, ref, _ = register(Store, raw)
    state = store.snapshot(ref).host_state
    assert state.nodes.dtype == np.int64 and state.outgoing.row.dtype == np.int32
    assert state.values.dtype == np.float64
    np.testing.assert_array_equal(state.nodes, raw["nodes"])
    assert edges_of(state)[(-900000000000, 4)] == 1.25


def _check_chunk_boundaries_and_internal_duplicates(monkeypatch):
    import easygraph.gpu._csr_input as module

    monkeypatch.setattr(module, "_CHUNK", 2)
    prepare_csr({"g": fixture()})
    raw = fixture()
    raw["indices"][3] = raw["indices"][2]
    with pytest.raises(ValueError, match="sorted unique destination"):
        prepare_csr({"g": raw})


def _check_journal_snapshots(host_modules):
    Store, _, Mutation = host_modules
    store, ref, _ = register(Store, fixture())
    old = store.snapshot(ref)
    before = edges_of(old.host_state)
    receipt = store.commit(
        ref,
        [
            Mutation("set", -9, 4, 5.5),
            Mutation("insert", 99, -9, 2.0),
            Mutation("delete", 10, 11, None),
        ],
    )
    assert receipt.version > old.version
    store.flush(ref)
    current = store.snapshot(ref)
    expected = dict(before)
    expected[-9, 4] = 5.5
    expected[99, -9] = 2.0
    del expected[10, 11]
    assert edges_of(current.host_state) == expected
    assert edges_of(old.host_state) == before
    assert len(current.host_state.nodes) == 6


def _check_owned_source_labels(host_modules, monkeypatch):
    Store, _, _ = host_modules
    import easygraph.gpu._arena.input_hotpath.confirm_candidate_v1 as module

    class HostOnlyAdapter:
        def __init__(self, data, *, budget_bytes):
            journal = Store(4 << 20, 0, "shared")
            refs = {}
            self.nodes = {name: value["nodes"] for name, value in data.items()}
            for name, value in data.items():
                refs[name] = journal.register(
                    name, value["nodes"], value["edges"], value["weights"]
                )
            self.session = SimpleNamespace(journal=journal, refs=refs, lock=RLock())

    monkeypatch.setattr(module, "ConfirmCandidateAdapter", HostOnlyAdapter)
    raw = fixture()
    managed = ManagedSession({"g": raw}, budget_bytes=4096, input_format="csr")
    raw["nodes"][:] = 777
    np.testing.assert_array_equal(managed.nodes["g"], [-9, 4, 10, 11, 13, 99])
    assert managed.backend.nodes is managed.nodes
    assert not managed.nodes["g"].flags.writeable
    assert managed.producer_profiles["g"]["caller_arrays_adopted"] is False
    with pytest.raises(ValueError, match="Source absent"):
        managed.query("g", "bfs", {"source": 777})


@pytest.mark.gpu
def test_arena_queries_before_and_after_host_admission():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("requires a visible CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    from easygraph.gpu._arena.native_bridge import DEFAULT_BUILD

    for library in ("libeggpu_native_bfs.so", "libdevice_delta_ieee_v3.so"):
        if not (DEFAULT_BUILD / library).is_file():
            pytest.skip(f"requires the CUDA arena library {library}")

    def query():
        raw = fixture()
        with Session.create(
            {"g": raw}, devices=(0,), input_format="csr", budget_bytes=256 << 20
        ) as session:
            raw["nodes"][:] = 777
            result = session.query("g", "bfs", {"source": -9})
            assert result.graph.graph_id == "g" and result.contract.source_label == -9
            assert result.graph.node_domain.order == "sorted_original_label"
            np.testing.assert_array_equal(result.node_ids, [-9, 4, 10, 11, 13, 99])
            np.testing.assert_array_equal(result.values, [0, 1, 2, 3, np.inf, np.inf])
            assert (
                not result.node_ids.flags.writeable
                and not result.values.flags.writeable
            )

    query()
    _run_host_admission()
    query()


if __name__ == "__main__":
    assert os.path.samefile(eg.__file__, sys.argv[1]), (eg.__file__, sys.argv[1])
    with pytest.MonkeyPatch.context() as patch:
        modules = _host_modules(patch)
        _check_owned_arrays(modules)
        _check_isolates(modules)
        _check_invalid_inputs()
        _check_byte_order_and_sparse_labels(modules)
        with patch.context() as chunk_patch:
            _check_chunk_boundaries_and_internal_duplicates(chunk_patch)
        _check_journal_snapshots(modules)
        _check_owned_source_labels(modules, patch)
