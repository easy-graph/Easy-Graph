"""CPU checks of the scaling CLI and its CUDA evidence requirements."""

import json
import sys

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts.gpu import gpu_scaling as scaling


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "0")
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "0")
    monkeypatch.setenv("EASYGRAPH_GPU_ADAPTIVE_HOST", "1")

    def invoke(backend, *args):
        path = Path(folder) / "measurement.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "gpu_scaling",
                "--backend",
                backend,
                "--output",
                str(path),
                *args,
            ],
        )
        scaling.main()
        return json.loads(path.read_text())

    with TemporaryDirectory() as folder:
        yield invoke


@pytest.mark.parametrize("nodes, op", [("1", "BFS"), ("2", "BFS"), ("1", "Efficiency")])
def test_small_circulant_single_operator(run, nodes, op):
    report = run("cpu", "--graph", "circulant", "--nodes", nodes, "--only", op)
    (row,) = report["rows"]
    assert row["function"] == op and row["correct"]
    assert not report["kernel_activity_verified"]


@pytest.fixture
def activity(monkeypatch):
    # Deliver a completed kernel on each specified device during a capture.
    events = MagicMock(enabled=False)
    events.activity_register_callbacks = lambda start, done: setattr(
        events, "done", done
    )
    events.activity_enable = lambda kind: setattr(events, "enabled", True)
    events.activity_disable = lambda kind: setattr(events, "enabled", False)
    events.ActivityKind.CONCURRENT_KERNEL = 1
    monkeypatch.setitem(sys.modules, "cupti", SimpleNamespace(cupti=events))
    monkeypatch.setitem(sys.modules, "cupy", MagicMock())

    def emit(*devices):
        if events.enabled:
            events.done(
                [SimpleNamespace(kind=1, device_id=d, start=1, end=2) for d in devices]
            )

    return emit


def test_replay_rejects_another_solver_on_same_device(monkeypatch, activity):
    decision = dict(
        backend="cooperative", operation="bfs", devices=(0,), solver="compiled_csr"
    )
    row = dict(function="BFS", decision=decision, correct=False)
    monkeypatch.setattr(
        scaling.eg.gpu, "last_execution", lambda: dict(decision, solver="bfs")
    )

    def replay():
        activity(0)
        return {0: 0}

    with pytest.raises(RuntimeError, match="solver"):
        scaling.profile_devices([(replay, row, dict, {0: 0})], 1)
    assert not row["correct"] and "kernel_counts" not in row


def test_auto_pins_the_chosen_devices_through_replay(run, monkeypatch, activity):
    requested = None
    available = (2, 0)
    calls = []
    monkeypatch.setitem(sys.modules, "cupy", None)  # Replaying must not import CuPy.

    @contextmanager
    def use(devices=None, *, count=None):
        nonlocal requested
        requested = available[:count] if count else devices
        yield
        requested = None

    def bfs():
        devices = requested or (available[:1] if len(calls) < 3 else available)
        calls.append(devices)
        activity(*devices)
        return {0: 0}

    def receipt():
        return dict(
            backend="cooperative",
            operation="bfs",
            devices=calls[-1],
            solver="compiled_csr",
        )

    monkeypatch.setattr(scaling.eg.gpu, "use", use)
    monkeypatch.setattr(scaling.eg.gpu, "last_execution", receipt)
    monkeypatch.setattr(
        scaling, "public_cases", lambda *a: [("BFS", bfs, lambda: {0: 0}, dict)]
    )
    report = run("auto", "--profile")
    (row,) = report["rows"]
    assert report["count"] is None and report["kernel_activity_verified"]
    assert len(row["wall_ms"]) == 6 and set(calls) == {(2,)}
    assert row["decision"]["devices"] == [2] and row["kernel_counts"] == {"2": 1}
    calls.clear()
    pair = run("auto", "--count", "2", "--profile")
    assert pair["count"] == 2 and pair["rows"][0]["decision"]["devices"] == [2, 0]
    available = (2,)
    with pytest.raises(SystemExit, match="1"):
        run("auto", "--count", "2")


def test_legacy_host_policy_and_unverified_timing(run, monkeypatch, activity):
    from easygraph import _gpu_context
    from easygraph.utils import gpu_adaptive_policy

    topology = dict(runtime_available=True, devices=[dict(device_id=i) for i in (0, 1)])
    monkeypatch.setitem(
        sys.modules,
        "cpp_easygraph",
        SimpleNamespace(
            cpp_egmgpu_probe_topology=lambda: topology,
        ),
    )
    monkeypatch.setattr(_gpu_context, "require_cuda_visibility", lambda: None)
    monkeypatch.setenv("EASYGRAPH_GPU_ADAPTIVE_POLICY", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_SCC_HOST_ENABLE", "1")
    monkeypatch.setenv("EASYGRAPH_GPU_SCC_HOST_MAX_EDGE_SLOTS", "99999")
    assert gpu_adaptive_policy.prefer_scc_host({})

    kernels = iter(())

    def scc():
        assert not gpu_adaptive_policy.prefer_scc_host({})
        if next(kernels, False):
            activity(0)
        return [{0}]

    monkeypatch.setattr(
        scaling,
        "public_cases",
        lambda *a: [("SCC", scc, lambda: [[0]], scaling.groups)],
    )
    report = run("legacy")
    (row,) = report["rows"]
    assert row["correct"] and not report["kernel_activity_verified"]
    assert report["count"] is None and not row["gpu_verified"]
    with pytest.raises(SystemExit, match="2"):
        run("legacy", "--count", "2")
    # Missing work in the middle must not be hidden by a successful replay.
    kernels = iter([True, False, True])
    with pytest.raises(SystemExit, match="1"):
        run("legacy", "--profile", "--repeats", "2")
    kernels = iter([True, True, True])
    report = run("legacy", "--profile", "--repeats", "2")
    assert report["count"] == 1 and report["kernel_activity_verified"]
    (row,) = report["rows"]
    assert row["gpu_verified"] and row["sample_kernel_counts"] == [{"0": 1}] * 3
