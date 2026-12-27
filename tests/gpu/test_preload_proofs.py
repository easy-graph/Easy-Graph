"""CPU checks for the inputs and evidence used by CUDA verification scripts."""

import sys

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gpu import verify_bucket_queue
from scripts.gpu import verify_compact_workflow
from scripts.gpu import verify_csr_preload

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _prepared_graph


@pytest.mark.parametrize("cost, hits", [(None, 5), (1, 5), (0, 7)])
def test_compact_w1_layout_reads(monkeypatch, cost, hits):
    # Only stub the compiled reader and device discovery. The pipeline decides
    # which of the eight requests reach the reader and accounts for the layout.
    class FakeReader:
        _device_allocation = (1024, 512)

        def query(self, op, **kwargs):
            if op == "pr":
                return np.array([1.0]), 1
            return np.zeros(1, dtype="f8" if op == "sssp" else "i4"), 0

    native = SimpleNamespace(
        _CompactWorkflow=lambda *args: FakeReader(),
        _compact_cooperative=lambda d: d == 1,
    )
    card = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    monkeypatch.setattr(_cooperative, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: SimpleNamespace(devices=[card]))
    sample = verify_compact_workflow.generated(0)
    if cost is not None:
        sample = ([0, 1], [0], np.array([cost], dtype="u1"), 0)
    assert verify_compact_workflow.public(1, sample)["hits"] == hits


def test_dropping_last_accepted_tile_changes_distances(monkeypatch):
    monkeypatch.setitem(sys.modules, "verify_bucket_queue", verify_bucket_queue)
    from scripts.gpu import verify_local_sssp

    rows, graph = verify_local_sssp.custom("tiles")
    expected = verify_bucket_queue.dijkstra(rows, 0)
    # Let the hubs reserve in order and drop just the last accepted tile.
    last = (len(graph) - 128) // 2 - 1
    row, tile = divmod(last, (len(graph) + 255) // 256)
    for target in range(tile * 256, (tile + 1) * 256):
        del rows[row + 1][target]
    damaged = verify_bucket_queue.dijkstra(rows, 0)
    assert np.any(damaged > expected)


@pytest.mark.parametrize("fault", ["missing", 0, 1, None])
def test_bfs_requires_both_preloaded_columns_on_each_device(monkeypatch, fault):
    devices = (2, 0)
    graph = eg.gpu.from_csr([0, 1, 1], [1])
    with eg.gpu.use(devices=devices):
        active = _cooperative.current()
        key = active.state(graph).key

        def columns():
            return tuple(
                SimpleNamespace(_device_allocation=(p, 8), data=SimpleNamespace(ptr=p))
                for p in (100, 200)
            )

        # The reverse-edge check already staged the first device.
        active.cache.get(key, None, devices[0], "forward.i32", columns)
        for d in devices[:1] if fault == "missing" else devices:
            active.cache.get(key, None, d, "forward.i32", columns)

        def query(*args, **kwargs):
            if fault == "missing":
                pytest.fail("BFS started with an incomplete preload")
            pair = active.cache.borrow_topology(key, devices[1], "forward.i32")
            if fault is not None:
                pair[fault].data.ptr += 1
            return SimpleNamespace(
                steps=[SimpleNamespace(backend="cooperative", devices=devices)],
                last=lambda op: [0, 1],
                cache=eg.gpu.cache_info(),
            )

        monkeypatch.setattr(graph, "run", query)
        if fault is None:
            verify_csr_preload.check_bfs(graph, devices, [0, 1])
        else:
            with pytest.raises(AssertionError, match="device 0"):
                verify_csr_preload.check_bfs(graph, devices, [0, 1])
