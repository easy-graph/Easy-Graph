"""CPU qualification of dispatch, complete WCC output, and source validation."""
import json
import os
import subprocess
import sys

from contextlib import nullcontext
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from threading import RLock
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from easygraph.gpu import Session
from easygraph.gpu import StaleRequestError
from easygraph.gpu import plan_session
from easygraph.gpu._arena.trace_backends import EGGPUAdapter
from easygraph.gpu._bridge import ManagedSession
from easygraph.gpu._core import CoreManagedSession
from easygraph.gpu._core import canonical_wcc
from easygraph.gpu.contracts import GraphDescriptor
from easygraph.gpu.contracts import GraphVersion
from easygraph.gpu.contracts import NodeDomain


@pytest.mark.parametrize(
    "devices,state_model,expected",
    [
        ((0,), "static", "arena"),
        ((3,), "journal", "arena"),
        ((0,), "snapshots", "native"),
        ((0, 1), "static", "native"),
        ((2, 5, 6, 7), "snapshots", "native"),
    ],
)
def test_plan_uses_resources_and_state_contract(devices, state_model, expected):
    plan = plan_session(devices=devices, state_model=state_model)
    assert plan.backend == expected
    assert plan.devices == devices
    assert plan.to_dict() == asdict(plan)
    assert plan.input_kind == (
        "owned_coo" if expected == "arena" else "partition_manifest"
    )


@pytest.mark.parametrize(
    "devices", [(), (0, 0), (-1,), (True,), (1.5,), (np.bool_(True),)]
)
def test_invalid_devices_rejected_without_gpu(devices):
    with pytest.raises(ValueError):
        plan_session(devices=devices)


def test_unsupported_requirement_never_silently_changes_semantics():
    with pytest.raises(NotImplementedError):
        plan_session(devices=(0, 1), state_model="journal")
    with pytest.raises(NotImplementedError):
        plan_session(algorithms=("sssp", "ppr"))
    with pytest.raises(ValueError):
        plan_session(state_model="automatic")
    with pytest.raises(ValueError):
        plan_session(algorithms="bfs")


def test_factory_records_plan_and_does_not_retry_another_backend(monkeypatch):
    calls = []

    def arena(cls, inputs, **options):
        calls.append(("arena", inputs, options))
        return SimpleNamespace(dispatch_plan=None)

    def native(cls, inputs, **options):
        calls.append(("native", inputs, options))
        return SimpleNamespace(dispatch_plan=None)

    monkeypatch.setattr(Session, "arena", classmethod(arena))
    monkeypatch.setattr(Session, "native", classmethod(native))
    first = Session.create(
        {"graph-with-arbitrary-name": "coo"}, devices=(4,), budget_bytes=4096
    )
    assert first.dispatch_plan.backend == "arena"
    second = Session.create(
        {"g": "manifest"}, devices=(0,), state_model="snapshots", budgets={0: 4096}
    )
    assert second.dispatch_plan.backend == "native"
    assert calls[0][2] == dict(budget_bytes=4096, device=4)
    assert calls[1][2] == dict(devices=(0,), budgets={0: 4096})

    def fail(*args, **kwargs):
        raise MemoryError("admission failure")

    monkeypatch.setattr(Session, "arena", classmethod(fail))
    with pytest.raises(MemoryError, match="admission failure"):
        Session.create({"g": "coo"}, budget_bytes=4096)
    assert len(calls) == 2


def test_budget_meanings_are_not_silently_converted():
    with pytest.raises(ValueError, match="explicit budget_bytes"):
        Session.create({})
    with pytest.raises(ValueError, match="per-device budgets"):
        Session.create({}, devices=(0, 1), budget_bytes=4096)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ([0, 0, 2, 2, 4], [0, 0, 2, 2, 4]),
        ([3, 3, 4, 3, 4], [0, 0, 2, 0, 2]),
        ([1, 0], [0, 1]),
        ([], []),
    ],
)
def test_wcc_certificate_preserves_general_canonicalization(raw, expected):
    values = np.asarray(raw, dtype=np.float64)
    certified = canonical_wcc(values, len(values), certify_minimum=True)
    ordinary = canonical_wcc(values, len(values), certify_minimum=False)
    np.testing.assert_array_equal(certified, expected)
    np.testing.assert_array_equal(certified, ordinary)
    assert certified.flags.owndata
    assert not np.shares_memory(certified, values)


def test_canonical_roots_and_fallback_preserve_minima_without_global_sorting(
    monkeypatch,
):
    def unexpected_unique(*args, **kwargs):
        raise AssertionError("Dense-index labels do not need global re-encoding")

    monkeypatch.setattr(np, "unique", unexpected_unique)
    np.testing.assert_array_equal(
        canonical_wcc(np.array([0.0, 0.0, 2.0, 2.0]), 4, certify_minimum=True),
        [0.0, 0.0, 2.0, 2.0],
    )
    np.testing.assert_array_equal(
        canonical_wcc(np.array([1.0, 1.0, 3.0, 3.0]), 4, certify_minimum=True),
        [0.0, 0.0, 2.0, 2.0],
    )


@pytest.mark.parametrize("labels", [[0.0, np.nan], [0.0, -1.0], [0.0, 2.0], [0.0, 0.5]])
def test_invalid_wcc_output_is_not_certified(labels):
    with pytest.raises(ValueError):
        canonical_wcc(np.array(labels), 2, certify_minimum=True)


def _fake_managed(cls, nodes, adapter):
    backend = cls.__new__(cls)
    backend.closed = False
    backend.nodes = {"g": np.asarray(nodes, dtype=np.int64)}
    backend._lock = RLock()
    backend.pr_tolerance_l1, backend.pr_max_iter = 1e-6, 2000
    backend._initialize_bridge("managed")
    backend._test_version = 0
    backend.backend = adapter
    backend.describe = lambda name: GraphDescriptor(
        name,
        "test/g",
        "managed",
        GraphVersion(0, backend._test_version, 0, 0, "cpu-test"),
        NodeDomain.from_nodes(backend.nodes[name]),
        True,
        True,
        {},
    )
    return backend


def test_wcc_public_output_remains_independent_across_queries_and_updates():
    raw = np.array([0.0, 0.0, 2.0, 2.0])
    adapter = SimpleNamespace(last={}, query=lambda *args: raw)
    backend = _fake_managed(CoreManagedSession, [10, 20, 30, 40], adapter)
    backend.capability_descriptor = lambda: SimpleNamespace(
        algorithms=("bfs", "sssp", "pr", "wcc")
    )
    session = Session(backend, kind="cpu-test")
    request = session.request("g", "wcc")
    first, second = session.execute(request), session.execute(request)
    assert first.values.flags.owndata and not first.values.flags.writeable
    assert not np.shares_memory(first.values, second.values)
    assert not np.shares_memory(first.values, raw)
    raw[:] = 0
    np.testing.assert_array_equal(first.values, [0, 0, 2, 2])
    backend._test_version += 1
    with pytest.raises(StaleRequestError):
        session.execute(request)
    assert first.backend_metrics["wcc_public_output"]["bridge_copy_bytes"] == 0


@pytest.mark.parametrize("algorithm", ["bfs", "sssp"])
@pytest.mark.parametrize(
    "source,position",
    [
        (-5, 0),
        (7, 1),
        (np.int64(10), 2),
        (50, 3),
        (-6, None),
        (51, None),
        (8, None),
        (1 << 80, None),
        (-(1 << 80), None),
    ],
)
def test_source_lookup_preserves_original_sparse_labels(algorithm, source, position):
    nodes = [-5, 7, 10, 50]
    adapter = EGGPUAdapter.__new__(EGGPUAdapter)
    backend = _fake_managed(ManagedSession, nodes, adapter)
    adapter.nodes = backend.nodes
    calls = []

    def query(graph, function, attribute, start):
        calls.append((graph, function, attribute, start))
        # Directed chain with costs 1.25, 2.5, 0.
        prefix = np.array([0.0, 1.25, 3.75, 3.75]) if attribute else np.arange(4.0)
        distances = prefix - prefix[start]
        distances[:start] = np.inf
        return distances

    adapter.session = SimpleNamespace(
        query=query,
        executor=SimpleNamespace(),
        last={},
        arena=SimpleNamespace(slots={}),
    )
    session = Session(backend, kind="cpu-test")
    if position is None:
        with pytest.raises(ValueError, match="Source absent"):
            session.query("g", algorithm, {"source": source})
        assert not calls
        return
    result = session.query("g", algorithm, {"source": source})
    attr = "message_count" if algorithm == "sssp" else None
    assert calls == [("g", algorithm, attr, position)]
    assert result.contract.source_label == source
    np.testing.assert_array_equal(result.node_ids, nodes)
    costs = [1.25, 2.5, 0.0] if attr else [1.0, 1.0, 1.0]
    expected = [np.inf] * position + [0.0] + list(np.cumsum(costs[position:]))
    np.testing.assert_array_equal(result.values, expected)


def test_public_arena_factory_exposes_core_implementation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")  # Match the simulated runtime.
    calls = []
    cp = ModuleType("cupy")
    cp.cuda = SimpleNamespace(Device=lambda d: nullcontext())
    monkeypatch.setitem(sys.modules, "cupy", cp)

    def backend(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(session_id="cpu-test")

    monkeypatch.setattr("easygraph.gpu._core.CoreManagedSession", backend)
    session = Session.arena({}, budget_bytes=4096, device=2)
    assert session.kind == "arena" and session._device == 2
    assert len(calls) == 1


def test_reference_distances_from_nonfirst_label(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from qualify_capability_route import references

    nodes = [-9, 4, 10, 11, 13, 99]
    edges = [(-9, 4), (4, 10), (10, -9), (10, 11), (13, 99)]
    weights = [1.25, 2.5, 4.75, 0.0, 3.125]
    expected = references(nodes, edges, weights, 10)
    np.testing.assert_array_equal(expected["bfs"], [1, 2, 0, 1, np.inf, np.inf])
    np.testing.assert_array_equal(expected["sssp"], [4.75, 6, 0, 0, np.inf, np.inf])
    with pytest.raises(ValueError, match="Source absent"):
        references(nodes, edges, weights, 9)


@pytest.mark.parametrize(
    "script",
    [
        "qualify_capability_route",
        "qualify_public_csr",
        "qualify_arena_output_ownership",
    ],
)
def test_wrong_package_and_existing_receipt_stop_before_session(
    script, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    entry = import_module(script)
    path = tmp_path / "qualification.json"
    args = [script, "--execute-gpu", "--output", str(path)]
    calls = []
    monkeypatch.setattr(Session, "create", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", args + ["--expected-package", str(tmp_path)])
    with pytest.raises(RuntimeError, match="Loaded easygraph"):
        entry.main()
    assert json.loads(path.read_text())["status"] == "FAILED"
    original = path.read_bytes()
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 2 and path.read_bytes() == original
    assert not calls


def _inject_qualification_failure():
    """Exercise the real session, bridge and receipt checks in a CPU subprocess."""
    from easygraph.gpu import _bridge
    from easygraph.gpu._arena_output import _register_download

    entry = import_module(sys.argv.pop(1))
    fault = sys.argv.pop(1)

    def arena(cls, inputs, **options):
        def query(*args):
            values = np.array([0.0, 1.0, 2.0, 3.0, np.inf, np.inf])
            _register_download(values)
            return values

        record = SimpleNamespace(base_edges=SimpleNamespace(_expanded_pairs=None))
        adapter = SimpleNamespace(query=query, last={}, close=lambda: None)
        adapter.session = SimpleNamespace(
            journal=SimpleNamespace(_records={"g": record}),
            arena=SimpleNamespace(slots={}),
        )
        # The base managed session lacks WCC for the capability mismatch.
        backend = _fake_managed(ManagedSession, inputs["g"]["nodes"].copy(), adapter)
        backend.producer_profiles = {
            "g": dict(
                dense_endpoint_temporary_bytes=48 if fault == "allocation" else 0,
                canonical_dense_endpoint_bytes_avoided=80,
            )
        }
        return cls(backend, kind="cpu-test")

    Session.arena = classmethod(arena)
    if fault == "copy":
        _bridge._consume_download = lambda *a: False
    entry.main()


@pytest.mark.parametrize(
    "script,fault,optimize,message",
    [
        ("qualify_arena_output_ownership", "copy", False, "copy_to_public_numpy"),
        ("qualify_arena_output_ownership", "copy", True, "copy_to_public_numpy"),
        ("qualify_public_csr", "allocation", True, "CSR endpoint allocation"),
        ("qualify_capability_route", "capabilities", True, "arena capabilities"),
    ],
)
def test_qualification_rejects_failed_checks(
    tmp_path, script, fault, optimize, message
):
    import easygraph

    package = Path(easygraph.__file__).resolve().parent
    scripts = Path(__file__).resolve().parent
    path = tmp_path / "qualification.json"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join((str(scripts), str(package.parent))),
    )
    env.pop("PYTHONOPTIMIZE", None)
    code = (
        "from test_capability_dispatch import _inject_qualification_failure as probe;"
        " probe()"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            *(["-O"] if optimize else []),
            "-c",
            code,
            script,
            fault,
            "--execute-gpu",
            "--output",
            str(path),
            "--expected-package",
            str(package),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0 and path.is_file(), result.stdout + result.stderr
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "FAILED" and message in receipt["error"]
