"""Offline checks for retained inputs, host fallback and score transfers."""

import sys

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative as engine
from easygraph.gpu import _score_output


class _Buffer(np.ndarray):
    """Host storage with the allocation and copy interface used by the bridge."""

    @property
    def _device_allocation(self):
        return self.ctypes.data, self.nbytes

    def get(self, *, out, **kwargs):
        np.copyto(out, self)

    def set(self, values, *, stream):
        np.copyto(self, values)


@pytest.mark.parametrize("failure", ["merge", "transfer"])
def test_failed_weight_update_reloads_only_the_dirty_view(monkeypatch, failure):
    graph = eg.gpu.from_csr(
        np.arange(17), np.arange(1, 17) % 16, np.full(16, 2, dtype="u1")
    )

    def fail(*args):
        raise MemoryError(failure)

    def patch(target, positions):
        target[positions] = graph._weight[positions]

    with eg.gpu.use(devices=[0], cache_bytes=1 << 20):
        state = engine.current().state(graph)
        cache = state.storage

        def read(update=patch):
            with state.lock, cache.request():
                state.refresh()
                return cache.get(
                    state.key,
                    "weight",
                    0,
                    ("forward.weights", "u1", None),
                    lambda: graph._weight.copy().view(_Buffer),
                    update,
                )

        rows = cache.get(
            state.key, None, 0, "rows", lambda: graph._row.copy().view(_Buffer)
        )
        before = read()
        graph.update_weights([(0, 1, 3)])
        with monkeypatch.context() as m, pytest.raises(MemoryError, match=failure):
            if failure == "merge":
                m.setattr(np, "unique", fail)
                read()
            else:
                read(fail)
        assert not cache.active and not cache.pending and cache.bytes == rows.nbytes
        assert cache.get(state.key, None, 0, "rows", lambda: None) is rows
        after = read()
        np.testing.assert_array_equal(before, 2)
        np.testing.assert_array_equal(after, [3] + [2] * 15)
        graph.update_weights([(0, 1, 4)])
        graph.update_weights([(0, 1, 5)])
        assert read() is after and after[0] == 5
        assert eg.gpu.cache_info()["patched_elements"] == 1


def test_device_only_workers_rejected_before_cpu(monkeypatch):
    graph = eg.gpu.from_csr([0, 1, 2, 2, 2], [1, 2])
    jobs = [("closeness", dict(n_workers=2, sources=[1, 0, 3, 1]))]
    monkeypatch.setattr(engine.Configuration, "probe", lambda self: (0,))
    with monkeypatch.context() as m:
        m.setattr(graph, "_cpu", lambda *args: pytest.fail("unexpected CPU execution"))
        with pytest.raises(RuntimeError, match="cupy.*closeness.*worker.*array"):
            graph.run(jobs, output="cupy")
    run = graph.run(jobs, output="array", cache_bytes=0)
    assert run.steps[0].backend == "default"
    np.testing.assert_allclose(run.last("closeness"), [1 / 3, 4 / 9, 0, 1 / 3])


def test_device_only_unsupported_costs_do_not_replay_on_cpu(monkeypatch):
    graph = eg.gpu.from_csr([0, 1, 1], [1], [0])
    monkeypatch.setattr(
        graph, "_cpu", lambda *args: pytest.fail("unexpected CPU execution")
    )
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    with eg.gpu.use(devices=[0], cache_bytes=0):
        config = engine.current()
        config.devices = (0,)
        monkeypatch.setattr(config, "probe", lambda: config.devices)
        monkeypatch.setattr(config, "compatible", lambda devices: True)
        with pytest.raises(
            RuntimeError, match="cupy.*positive finite distances.*array"
        ):
            graph.run([("closeness", dict(weight="weight"))], output="cupy")


@pytest.mark.parametrize("options", [dict(devices=[0]), dict(count=1)])
def test_mutable_native_graph_cannot_ignore_placement(options):
    graph = eg.Graph()
    graph.add_edge(0, 1)
    graph.cflag = True
    with eg.gpu.use(**options):
        with pytest.raises(RuntimeError, match="GraphC.*devices.*count"):
            eg.bfs(graph, 0)


@pytest.mark.parametrize("mode", ["hidden", "infeasible", "incompatible"])
def test_other_graph_can_finish_during_cpu_fallback(monkeypatch, mode):
    first = eg.gpu.from_csr([0, 1, 1], [1])
    other = eg.gpu.from_csr([0, 1, 1, 1], [2])
    entered, resume = Event(), Event()
    cpu = first._cpu

    def hold(*args):
        entered.set()
        assert resume.wait(10)
        return cpu(*args)

    def probe(config):
        config.devices = () if mode == "hidden" else (0,)
        return config.devices

    def choose(config, *args):
        return (() if mode == "infeasible" else config.devices), None

    def reject(config, devices):
        config.devices = ()
        return False

    monkeypatch.setattr(first, "_cpu", hold)
    monkeypatch.setattr(engine.Configuration, "probe", probe)
    monkeypatch.setattr(engine.Configuration, "choose", choose)
    monkeypatch.setattr(engine.Configuration, "compatible", reject)
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(first.run, "bfs", source=0, cache_bytes=0)
        try:
            assert entered.wait(5)
            two = pool.submit(other.run, "bfs", source=0, cache_bytes=0)
            np.testing.assert_array_equal(two.result(5).last("bfs"), [0, -1, 1])
        finally:
            resume.set()
        np.testing.assert_array_equal(one.result(5).last("bfs"), [0, 1])
    monkeypatch.setattr(
        other, "_cpu", lambda *args: pytest.fail("unexpected CPU execution")
    )
    with pytest.raises(RuntimeError, match="cupy"):
        other.run("bfs", source=0, output="cupy")


@pytest.mark.parametrize("count,fail", [(8192, False), (8193, False), (8193, True)])
def test_no_peer_score_staging(monkeypatch, count, fail):
    from easygraph.gpu import _cooperative_cuda
    from easygraph.gpu import _source_reduction

    n = (1 << 20) + 1
    root = np.arange(n + 1, dtype=np.float64).view(_Buffer)
    peer = np.zeros(n + 2).view(_Buffer)
    peer[:n:128][:count] = 2.0
    root[n:], peer[n:] = [7], [8, 9]
    pinned, scratch = [], []

    def allocate(shape, dtype):
        out = np.empty(shape, dtype)
        pinned.append(out.nbytes)
        return out

    def temporary(size):
        scratch.append(size)
        if fail and len(scratch) == 2:
            raise MemoryError("second shard")
        return np.empty(size).view(_Buffer)

    def finalize(grid, block, args):
        vector, _, factor, capacity, report = args
        if not capacity:
            vector *= factor
            return
        ids = np.flatnonzero(vector)
        report.view("u4")[0] = len(ids)
        if len(ids) <= capacity:
            report[1 : 1 + len(ids)] = vector[ids] * factor
            report[1 + capacity :].view("i4")[: len(ids)] = ids

    stream = SimpleNamespace(synchronize=lambda: None)
    cuda = SimpleNamespace(
        Device=lambda d: nullcontext(),
        get_current_stream=lambda: stream,
        runtime=SimpleNamespace(CUDARuntimeError=RuntimeError),
    )
    cp = SimpleNamespace(
        cuda=cuda,
        float64=np.float64,
        empty=temporary,
        zeros=lambda *a, **kw: np.zeros(*a, **kw).view(_Buffer),
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(_score_output, "_finalize", lambda: finalize)
    monkeypatch.setattr(_score_output, "pinned_array", allocate)
    monkeypatch.setattr(_cooperative_cuda, "pinned_array", np.empty)
    companion = []
    result = _source_reduction._scores(
        [(0, root), (1, peer)], True, False, False, n, False, True, companion
    )
    expected = np.arange(n) * 0.5
    expected[:n:128][:count] += 1.0
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(companion, [[7, 8, 9]])
    if count == 8192:
        assert not scratch and sum(pinned) < 128 << 10
    else:
        assert sum(scratch) == n and sum(pinned) <= 8 * n + (128 << 10)
    if fail:
        np.testing.assert_array_equal(root[:n], np.arange(n))
        np.testing.assert_array_equal(peer[:n], 2 * expected - np.arange(n))


@pytest.mark.parametrize("failure", ["transfer", "sync"])
def test_no_peer_score_failure_drains_before_view_release(monkeypatch, failure):
    from easygraph.gpu import _source_reduction

    n = 1 << 18
    cache = engine.DeviceViews(64)
    current = None
    drained = {}

    class CUDARuntimeError(RuntimeError):
        status = 700

    @contextmanager
    def device(d):
        nonlocal current
        previous, current = current, d
        try:
            yield
        finally:
            current = previous

    class Stream:
        def __init__(self, d):
            self.device = d

        def synchronize(self):
            assert current == self.device
            drained[current] = bool(cache.active)
            if current == 1 and failure == "sync":
                raise CUDARuntimeError("peer sync")

    class Report(_Buffer):
        def get(self, *, out, blocking):
            assert current == 1 and not blocking
            if failure == "transfer":
                raise CUDARuntimeError("peer transfer")
            super().get(out=out)

    streams = (Stream(0), Stream(1))
    cuda = SimpleNamespace(
        Device=device,
        get_current_stream=lambda: streams[current],
        runtime=SimpleNamespace(CUDARuntimeError=CUDARuntimeError),
    )
    cp = SimpleNamespace(
        cuda=cuda,
        float64=np.float64,
        zeros=lambda *a, **kw: np.zeros(*a, **kw).view(Report),
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(_score_output, "_finalize", lambda: lambda *args: None)
    monkeypatch.setattr(_score_output, "pinned_array", np.empty)
    monkeypatch.setattr(_score_output, "output_array", np.empty)
    pending = [(d, np.zeros(n).view(_Buffer)) for d in (0, 1)]
    with pytest.raises(CUDARuntimeError, match=f"peer {failure}"), cache.request():
        cache.get(
            object(),
            "weight",
            0,
            ("forward.weights", "u1", None),
            lambda: np.ones(16, dtype="u1").view(_Buffer),
        )
        _source_reduction._scores(pending, True, False, False, n, False, True)
    assert drained == {0: True, 1: True}
    assert not cache.active
