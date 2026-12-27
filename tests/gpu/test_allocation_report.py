"""Graph allocations are measured separately from whole-board telemetry."""

import json
import os
import subprocess
import sys

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu._allocation_report import _native
from easygraph.gpu._retained_views import DeviceViews


def _block(address, size):
    return SimpleNamespace(_device_allocation=(address, size))


def _inventory():
    def alloc(name, size, ids):
        catalog = "C" in ids
        refs = len(ids) - 1 if catalog else 0
        return dict(
            bytes=size,
            owners=list(ids),
            allocation_id=name,
            catalog_retained=catalog,
            catalog_external_references=refs,
            inventoried_shared_references=refs,
            untracked_shared_references=0,
            catalog_only_idle=(ids == "C"),
        )

    owners = [
        dict(
            owner_id=key,
            kind=kind,
            graph_id="do-not-include",
            device_id=3,
            active_leases=int(key == "Y"),
            parent_owner_id="X" if key == "Z" else "",
        )
        for key, kind in zip("XYZC", ("view", "view", "workspace", "catalog"))
    ]
    rows = [
        alloc("ptr1", 11, "X"),
        alloc("ptr2", 13, "CZ"),
        alloc("ptr3", 17, "C"),
        alloc("ptr4", 19, "XY"),
        alloc("ptr5", 23, "XYZC"),
    ]
    return dict(
        managed_resident_bytes=83,
        per_device=[
            dict(
                device_id=3, owners=owners, allocations=rows, managed_resident_bytes=83
            )
        ],
    )


def test_native_shared_owners_and_idle_catalog_accounting():
    snapshot = _inventory()
    backend = SimpleNamespace(
        resource_inventory=lambda: snapshot, session_id="private", close=lambda: None
    )
    with eg.gpu.Session(backend, kind="native") as session:
        report = eg.gpu.memory_report(session)
    assert report.bytes == 83 and not report.at_completion
    (d,) = report.devices
    assert d == eg.gpu.DeviceMemory(3, 83, 5, 24, 42, 17, 65, 42)
    assert "do-not-include" not in json.dumps(report.to_dict())
    assert "ptr" not in str(report)
    assert "42 B" in str(report)
    with pytest.raises(FrozenInstanceError):
        d.bytes = 0
    with pytest.raises(RuntimeError):
        eg.gpu.memory_report(session)
    snapshot["per_device"][0]["allocations"][0]["untracked_shared_references"] = 1
    with pytest.raises(RuntimeError):
        _native(snapshot)


def test_cooperative_snapshot_survives_release_and_deduplicates_per_device(monkeypatch):
    cache = DeviceViews(4096)
    graph = object()
    monkeypatch.setattr(_cooperative, "current", lambda: SimpleNamespace(cache=cache))
    with cache.request(("secret", 1)):
        cache.get(graph, None, 5, "a", lambda: (_block(913117, 31), _block(8, 43)))
        cache.get(graph, None, 5, "b", lambda: (_block(913117, 31), _block(913117, 31)))
        cache.get(graph, None, 2, "a", lambda: _block(913117, 53))
        report = eg.gpu.memory_report()
        assert report.bytes == 127
        assert report.devices == (
            eg.gpu.DeviceMemory(2, 53, 1, 53, 0, 0, 0, 53),
            eg.gpu.DeviceMemory(5, 74, 2, 43, 31, 0, 31, 74),
        )
        assert "allocation_summary" not in eg.gpu.cache_info()
    summary = _cooperative.cache_info(allocations=True)
    run = eg.gpu.Run((), 0.0, summary)
    result = eg.gpu.memory_report(run)
    assert result.at_completion and result.bytes == 127
    assert not any(r.active_bytes for r in result.devices)
    cache.discard(graph)
    now = eg.gpu.memory_report()
    assert now.bytes == 0 and len(now.devices) == 2
    assert all(row.shared_bytes == 0 for row in now.devices)
    assert report.bytes == 127
    assert result == eg.gpu.memory_report(run)
    assert "secret" not in json.dumps(summary)
    assert "913117" not in json.dumps(summary)
    assert "at workflow completion" in str(result)
    summary["device_bytes"][2] += 1
    with pytest.raises(ValueError):
        eg.gpu.memory_report(run)


def test_repeated_snapshots_track_aliases_and_busy_readers(monkeypatch):
    cache = DeviceViews(4096)
    monkeypatch.setattr(_cooperative, "current", lambda: SimpleNamespace(cache=cache))

    def snapshot():
        return _cooperative.cache_info(allocations=True)["allocation_summary"][
            "devices"
        ][0]

    first, second = object(), object()
    cache.get(first, None, 0, "a", lambda: _block(15, 64))
    row = snapshot()
    row["bytes"] = 0
    assert snapshot()["bytes"] == 64
    with cache.request():
        cache.get(first, None, 0, "a", lambda: pytest.fail("unexpected reload"))
        assert snapshot()["active_bytes"] == 64
    assert snapshot()["active_bytes"] == 0
    cache.get(second, None, 0, "b", lambda: _block(15, 64))
    assert snapshot()["shared_bytes"] == 64
    cache.discard(first)
    assert snapshot()["exclusive_bytes"] == 64


def test_totals_only_memory_never_reads_live_cache(monkeypatch):
    def unexpected():
        pytest.fail("read a current cache to reconstruct an earlier run")

    monkeypatch.setattr(_cooperative, "current", unexpected)
    run = eg.gpu.Run((), 1.0, {"bytes": 144, "device_bytes": {1: 144}})
    report = eg.gpu.memory_report(run)
    assert report.bytes == 144 and report.devices[0].shared_bytes is None
    assert report.to_dict()["devices"][0]["active_bytes"] is None
    assert "shared" not in str(report)
    absent = eg.gpu.memory_report(eg.gpu.Run((), 1.0, {}))
    assert not absent.devices and absent.bytes is None
    assert "No managed GPU allocation snapshot" in str(absent)
    run.cache["workflow_devices"] = (1,)
    assert eg.gpu.memory_report(run).backend == "cooperative"
    run.cache["sssp_encoding"] = None
    assert eg.gpu.memory_report(run).backend == "native"
    run.cache["bytes"] += 1
    with pytest.raises(ValueError):
        eg.gpu.memory_report(run)
    with pytest.raises(TypeError):
        eg.gpu.memory_report(object())


def test_live_scope_and_completed_snapshot_are_independent(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.gpu.from_csr([0, 1, 2, 2], [1, 2])
    with eg.gpu.use(cache_bytes=1024):
        cache = _cooperative.current().cache
        assert eg.gpu.memory_report().bytes == 0
        owner = object()
        cache.get(owner, None, 0, "a", lambda: _block(9181372712349127, 64))
        cache.get(owner, None, 0, "b", lambda: _block(9181372712349127, 64))
        run = graph.run("bfs", source=0)
        np.testing.assert_array_equal(run.last("bfs"), [0, 1, 2])
        assert eg.gpu.memory_report().bytes == 64
        cache.discard(owner)
        assert eg.gpu.memory_report().bytes == 0
    report = eg.gpu.memory_report(run)
    assert report.at_completion
    assert report.devices == (eg.gpu.DeviceMemory(0, 64, 1, 0, 64, 0, 64, 0),)
    assert "9181372712349127" not in json.dumps(run.cache)
    assert "9181372712349127" not in str(report)


@pytest.mark.gpu
@pytest.mark.parametrize("devices", [(0,), (1, 0)])
def test_native_workflow_inventory_before_session_close(devices):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_runtime_start"):
        pytest.skip("CUDA extension required")
    if not set(devices).issubset(d.id for d in eg.gpu.info().devices):
        pytest.skip("CUDA devices required")
    graph = eg.gpu.from_csr([0, 2, 3, 4, 4], [1, 2, 2, 3], [2, 1, 1, 1])
    run = graph.run(
        "q3",
        source=0,
        backend="native",
        devices=devices,
        rank_start="resident",
        updates=[[(0, 2, 4)], [(0, 2, 1)]],
    )
    assert [s.operation for s in run.steps] == ["bfs", "sssp", "wcc", "pr"] * 2
    assert all(s.backend == "native" and s.devices == devices for s in run.steps)
    np.testing.assert_array_equal(run.steps[1].value, [[0, 2, 3, 4]])
    np.testing.assert_array_equal(run.steps[5].value, [[0, 2, 1, 2]])
    report = eg.gpu.memory_report(run)
    assert report.backend == "native" and report.at_completion
    assert {d.device for d in report.devices} == set(devices)
    assert sum(d.bytes for d in report.devices) == run.cache["bytes"]
    assert all(d.allocations is not None for d in report.devices)


def test_parallel_w1_accounting_preserves_device_ids_and_empty_branch(monkeypatch):
    from easygraph.gpu._parallel_w1 import _account

    def arm(device, size):
        scope = DeviceViews(2048)
        monkeypatch.setattr(
            _cooperative, "current", lambda: SimpleNamespace(cache=scope)
        )
        if size:
            scope.get(object(), None, device, "view", lambda: _block(21317, size))
        return _cooperative.cache_info(allocations=True)

    left, right = arm(3, 51), arm(1, 109)
    combined = _account(left, right)
    report = eg.gpu.memory_report(eg.gpu.Run((), 0.0, combined))
    assert report.bytes == 160 and report.at_completion
    assert [d.device for d in report.devices] == [1, 3]
    assert [d.exclusive_bytes for d in report.devices] == [109, 51]
    empty = _account(arm(3, 0), right)
    assert eg.gpu.memory_report(eg.gpu.Run((), 0.0, empty)).bytes == 109


def test_native_execution_captures_one_terminal_inventory(monkeypatch):
    from easygraph.gpu import _native_run

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.gpu.from_csr([0, 1, 2, 2], [1, 2])
    base = SimpleNamespace(nodes=range(3), index=int)
    monkeypatch.setattr(
        _native_run, "_prepare", lambda *a: ({"g": base}, {0: base}, {0: {"bfs": "g"}})
    )
    events = []
    managed = dict(
        after_retention={"managed_resident_bytes": 83},
        actions=[],
        new_input_bytes=83,
        reused_input_bytes=0,
    )

    def query(handle, method, args):
        assert (handle, method, args) == ("g", "bfs", {"source": 0})
        events.append("query")
        return SimpleNamespace(
            values=np.arange(3, dtype=float),
            backend_metrics={"resource_management": managed},
        )

    def inventory():
        events.append("inventory")
        return _inventory()

    @contextmanager
    def session(*args, **kwargs):
        try:
            yield SimpleNamespace(query=query, inventory=inventory)
        finally:
            events.append("exit")

    monkeypatch.setattr(eg.gpu.Session, "native", session)
    run = graph.run("bfs", source=0, backend="native", devices=(3,))
    assert events == ["query", "inventory", "exit"]
    np.testing.assert_array_equal(run.last("bfs"), [0, 1, 2])
    report = eg.gpu.memory_report(run)
    assert report.at_completion and report.backend == "native"
    assert report.bytes == run.cache["bytes"] == 83
    assert report.devices == (eg.gpu.DeviceMemory(3, 83, 5, 24, 42, 17, 65, 42),)
    assert events == ["query", "inventory", "exit"]


def test_idle_inspection_needs_no_array_or_gpu_package(tmp_path):
    script = """
import sys
from easygraph import gpu
snapshot = gpu.memory_report()
assert snapshot.bytes is None and not snapshot.devices and not snapshot.at_completion
assert "No managed GPU" in str(snapshot)
try:
    gpu.memory_report("unknown")
except TypeError:
    pass
else:
    raise AssertionError("invalid source accepted")
for key in ("numpy", "cupy", "torch", "scipy", "cpp_easygraph",
            "easygraph.gpu._pipeline", "easygraph.gpu._cooperative"):
    assert key not in sys.modules, key
"""
    env = dict(os.environ, PYTHONPATH=str(Path(eg.__file__).resolve().parent.parent))
    subprocess.run(
        [sys.executable, "-SB", "-c", script], cwd=tmp_path, env=env, check=True
    )


def test_graph_collection_during_reporting_does_not_publish_stale_ownership(
    monkeypatch,
):
    from easygraph.gpu import _allocation_report as memory

    with eg.gpu.use(cache_bytes=4096):
        context = _cooperative.current()
        cache = context.cache
        graphs = [eg.Graph()]
        cache.get(context.state(graphs[0]).key, None, 0, "a", lambda: _block(15, 64))
        cache.get(object(), None, 0, "b", lambda: _block(15, 64))
        read = memory._cooperative

        def collect(*args, **kwargs):
            report = read(*args, **kwargs)
            graphs.clear()  # Run the graph's weakref finalizer inside the read.
            return report

        monkeypatch.setattr(memory, "_cooperative", collect)
        before = _cooperative.cache_info(allocations=True)
        assert before["allocation_summary"]["devices"][0]["shared_bytes"] == 64
        after = _cooperative.cache_info(allocations=True)
        assert after["views"] == 1
        assert after["allocation_summary"]["devices"][0]["shared_bytes"] == 0
