"""Checks for public one-shot inputs, including normal dispatcher fallbacks."""

import sys

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _prepared_graph


def columns():
    return (
        np.array([0, 2, 3, 3, 3], dtype=np.int32),
        np.array([1, 2, 2], dtype=np.int32),
        np.array([1, 8, 0], dtype=np.uint8),
    )


def test_one_shot_does_not_depend_on_a_cuda_installation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    row, col, weights = columns()
    for cost in (weights, weights.astype(np.float64) / 2):
        tasks = (name for name in ("bfs", "sssp", "wcc", "pr"))
        run = eg.gpu.run_csr(row, col, tasks, weights=cost, source=0)
        expected = eg.gpu.from_csr(row, col, cost).run(
            ["bfs", "sssp", "wcc", "pr"], source=0
        )
        assert [item.operation for item in run.steps] == ["bfs", "sssp", "wcc", "pr"]
        for left, right in zip(run.steps, expected.steps):
            np.testing.assert_array_equal(left.value, right.value)
    result = eg.gpu.run_csr(
        row, col, ["bfs", "sssp"], source=0, weights=weights, keep="last"
    )
    assert result.steps[0].value is None
    np.testing.assert_array_equal(result.last("sssp"), [[0, 1, 1, np.inf]])
    with pytest.raises(ValueError, match="symmetric"):
        eg.gpu.run_csr(row, col, "bfs", source=0, directed=False)
    with pytest.raises(ValueError):
        eg.gpu.run_csr(row, col.astype(np.int64) + (1 << 32), "bfs", source=0)


def test_device_snapshot_is_private_and_used_only_once(monkeypatch):
    row, col, weights = columns()
    calls = []

    class Layout:
        _device_allocation = (362496, 4096)

        def __init__(self, d, r, c, w, incoming, directed):
            assert d == 1 and not incoming and directed
            assert r is row and c is col and w is weights
            self.cost = int(w[0])
            calls.append(d)

        def query(self, op, **params):
            assert params["source"] == 0
            if op == "bfs":
                return np.array([0, 1, 1, -1], dtype=np.int32), 0
            assert op == "sssp" and params["weighted"]
            return np.array([0.0, self.cost, self.cost, np.inf]), 0

    native = SimpleNamespace(
        _compact_snapshot=Layout, _compact_cooperative=lambda d: True
    )
    card = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: SimpleNamespace(devices=[card]))
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    with eg.gpu.use(devices=[1]):
        run = eg.gpu.run_csr(
            row, col, ["bfs", "sssp"], weights=weights, cycles=3, source=0
        )
        assert len(run.steps) == 6 and calls == [1]
        assert all(step.solver == "verified_device_csr" for step in run.steps)
        assert run.cache["transient_csr_bytes"] == 4096 and not run.cache["bytes"]
        weights[0] = 5
        other = eg.gpu.run_csr(
            row, col, "sssp", weights=weights, source=0, output="python"
        )
        assert calls == [1, 1]
        assert other.last("sssp")[0][2] == 5
        assert run.last("sssp")[0, 2] == 1
        assert not eg.gpu.cache_info()["bytes"]


def test_direct_snapshot_respects_validation_and_budget_before_upload(monkeypatch):
    row, col, cost = columns()
    invalid = col.copy()
    invalid[2] = -1
    bad_backend = lambda: pytest.fail("unexpected CUDA query")
    monkeypatch.setattr(_cooperative, "mygpu", bad_backend)
    for options in ({"dry_run": True}, {"cache_bytes": 0}, {"devices": [0, 1]}):
        with pytest.raises(ValueError):
            eg.gpu.run_csr(row, invalid, "bfs", source=0, weights=cost, **options)
    with pytest.raises(ValueError):
        eg.gpu.run_csr(row, col, "sssp", source=42, weights=cost, devices=[0])


@pytest.mark.parametrize("options", [{}, {"count": 1}])
def test_automatic_snapshot_skips_busy_devices(monkeypatch, tmp_path, options):
    from dataclasses import replace

    row, col, weights = columns()
    path = tmp_path / "costs"
    weights.tofile(path)
    weights = np.memmap(path, dtype="u1", mode="r")
    card = eg.gpu.Device(
        0,
        "A100",
        "id-0",
        "bus-0",
        (8, 0),
        108,
        40 << 30,
        supported=True,
        free_bytes=39 << 30,
        utilization=0,
        compute_processes=0,
    )
    devices = (
        replace(card, utilization=94, compute_processes=1),
        replace(card, id=1, uuid="id-1"),
    )
    snapshot = eg.gpu.Inventory(devices, (), 2, "test", "fixture", True)
    calls = []

    class Snapshot:
        _device_allocation = (2048, 4096)

        def __init__(self, device, rows, cols, values, incoming, directed):
            assert device == 1 and not incoming and directed
            assert rows is row and cols is col and values is None
            calls.append(device)

        def query(self, op, **params):
            assert op == "bfs" and params["source"] == 0
            return np.array([0, 1, 1, -1], dtype="i4"), 0

    native = SimpleNamespace(
        _compact_snapshot=Snapshot,
        _compact_cooperative=lambda d: True,
        _graph_row_summary=lambda r: (2, 5, 0),
    )
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: snapshot)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    plain = eg.gpu.run_csr(row, col, "bfs", source=0, dry_run=True, **options)
    plan = eg.gpu.run_csr(
        row, col, "bfs", weights=weights, source=0, dry_run=True, **options
    )
    assert plan.steps[0].memory_per_device == plain.steps[0].memory_per_device
    result = eg.gpu.run_csr(row, col, "bfs", weights=weights, source=0, **options)
    step = result.steps[0]
    assert step.devices == (1,) and calls == [1]
    assert step.new_input_bytes == row.nbytes + col.nbytes
    assert step.solver == "verified_device_csr"
    np.testing.assert_array_equal(step.value, [0, 1, 1, -1])
    with pytest.raises(ValueError, match="offsets"):
        eg.gpu.run_csr(row + 1, col, "bfs", source=0, **options)
    assert calls == [1]


def test_compiled_cache_recovers_after_failed_byte_patch(monkeypatch):
    # Consecutive changes refer to positions in an owned CSR. Topology-only
    # requests can still run before the next weighted reader changes devices.
    n = (1 << 18) + 1
    row = np.full(n + 1, 64, dtype=np.int32)
    row[0] = 0
    col = np.arange(1, 65, dtype=np.int32)
    weights = np.ones(len(col), dtype=np.uint8)
    graph = eg.gpu.from_csr(row, col, weights)
    uploads = []
    patches = []

    class Layout:
        _device_allocation = (5000, 4096)
        _update_shape = (n, len(col))

        def __init__(self, dev, row, col, costs, incoming, directed):
            assert dev == 0 and directed and not incoming
            self.weights = costs.copy()
            uploads.append(True)

        def query(self, op, **params):
            if op == "sssp":
                result = np.full(n, np.inf)
                result[col] = self.weights
            else:
                assert op == "bfs"
                result = np.full(n, -1, dtype=np.int32)
                result[col] = 1
            result[0] = 0
            return result, 0

        def _update_costs(self, pos, costs):
            patches.append(None if pos is None else pos.tolist())
            if pos is None:
                self.weights[:] = costs
            else:
                self.weights[pos] = costs
            if len(patches) == 3:
                raise RuntimeError("patch failure")

    native = SimpleNamespace(
        _CompactWorkflow=Layout,
        _compact_snapshot=Layout,
        _compact_cooperative=lambda device: True,
    )
    card = SimpleNamespace(id=0, supported=True, free_bytes=4 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: SimpleNamespace(devices=[card]))
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    with eg.gpu.use(devices=[0]):
        original = graph.run("sssp", source=0)
        graph.update_weights([(0, 1, 7)])
        graph.update_weights([(0, 1, 5), (0, 3, 0)])
        topology = graph.run("bfs", source=0)
        assert topology.last("bfs")[1] == 1
        assert not patches
        second = graph.run("sssp", source=0)
        assert patches == [[0, 2]] and second.cache["patch_bytes"] == 10
        assert second.last("sssp")[0, 3] == 0
        graph.update_weights((0, i, 9) for i in range(1, 30))
        graph.update_weights([(0, 1, 2)])
        third = graph.run("sssp", source=0)
        assert patches[-1] is None and third.cache["patch_bytes"] == 74
        graph.update_weights([(0, 1, 6)])
        with pytest.raises(RuntimeError, match="patch failure"):
            graph.run("sssp", source=0)
        assert eg.gpu.cache_info()["views"] == 0
        fresh = graph.run("sssp", source=0)
    assert len(uploads) == 2
    base = row.nbytes + col.nbytes
    full = base + weights.nbytes
    for request, new, reused in (
        (original, full, 0),
        (topology, 0, base),
        (second, 0, full),
        (third, 0, full),
        (fresh, full, 0),
    ):
        assert (
            request.steps[0].new_input_bytes == request.cache["new_input_bytes"] == new
        )
        assert (
            request.steps[0].reused_input_bytes
            == request.cache["reused_input_bytes"]
            == reused
        )
        assert "transient_csr_bytes" not in request.cache
    assert [x.last("sssp")[0, 1] for x in (original, second, third, fresh)] == [
        1,
        5,
        2,
        6,
    ]


@pytest.mark.parametrize("fail", [False, True])
def test_traced_run_does_not_retain_arrays(monkeypatch, fail):
    import gc
    import weakref

    from easygraph.gpu import _pipeline

    frames = []

    def traced(request, sequence, **options):
        frames.append(sys._getframe(1))
        if fail:
            raise RuntimeError("traced failure")
        return len(request)

    monkeypatch.setattr(_pipeline, "run", traced)
    row, col, w = columns()
    refs = [weakref.ref(x) for x in (row, col, w)]
    if fail:
        with pytest.raises(RuntimeError, match="traced failure"):
            eg.gpu.run_csr(row, col, "bfs", source=0, weights=w)
    else:
        assert eg.gpu.run_csr(row, col, "bfs", source=0, weights=w) == 4
    del row, col, w
    gc.collect()
    assert frames and all(ref() is None for ref in refs)


def test_retained_input_counts_survive_a_later_fallback(monkeypatch):
    n = (1 << 18) + 1
    row = np.ones(n + 1, dtype=np.int32)
    row[0] = 0
    col = np.array([1], dtype=np.int32)
    graph = eg.gpu.from_csr(row, col)
    out = np.full(n, -1, dtype="i4")
    out[:2] = (0, 1)

    class Layout:
        _device_allocation = (9000, 4096)

        def __init__(self, *args):
            self.calls = 0

        def query(self, op, **options):
            self.calls += 1
            return (out.copy() if self.calls < 3 else None), 0

    native = SimpleNamespace(
        _CompactWorkflow=Layout,
        _compact_snapshot=Layout,
        _compact_cooperative=lambda d: d == 0,
    )
    card = SimpleNamespace(id=0, supported=True, free_bytes=4 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: SimpleNamespace(devices=[card]))
    monkeypatch.setattr(_cooperative, "dispatch", lambda *a, **kw: out.copy())
    with eg.gpu.use(devices=[0]):
        result = graph.run("bfs", source=0, cycles=3)
    size = row.nbytes + col.nbytes
    assert [x.new_input_bytes for x in result.steps] == [size, 0, None]
    assert [x.reused_input_bytes for x in result.steps] == [0, size, None]
    assert result.cache["new_input_bytes"] == result.cache["reused_input_bytes"] == size
    for step in result.steps:
        np.testing.assert_array_equal(step.value, out)
