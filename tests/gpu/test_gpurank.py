"""Ordering and finite-iteration contracts for distributed PageRank."""

import sys

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative_rank as rank
from easygraph.gpu import _rank_delta as delta
from easygraph.gpu import _rank_exchange as exchange
from easygraph.gpu import _rank_replay as replay


class _Event:
    def __init__(self, disable_timing=False):
        self.wait = None

    def record(self, stream):
        self.wait = partial(stream.run, len(stream.jobs))


class _Stream:
    """Run the consumer first. Only a recorded dependency advances another stream."""

    def __init__(self):
        self.jobs = []
        self.position = 0

    def record(self):
        event = _Event()
        event.record(self)
        return event

    def wait_event(self, event):
        self.jobs.append(event.wait)

    def run(self, stop=None):
        while self.position < (len(self.jobs) if stop is None else stop):
            job = self.jobs[self.position]
            self.position += 1
            job()


@pytest.fixture
def streams(monkeypatch):
    def card(device):
        context = nullcontext()
        context.id = device
        return context

    cuda = SimpleNamespace(Device=card, Event=_Event, runtime=SimpleNamespace())
    cp = SimpleNamespace(cuda=cuda, empty=np.empty, float64=np.float64)
    monkeypatch.setitem(sys.modules, "cupy", cp)
    for module in (exchange, rank, replay):
        monkeypatch.setattr(module, "pinned_array", np.empty)
    return cuda


@pytest.mark.parametrize("peer,restart", [(True, True), (False, True), (False, False)])
def test_late_export_replaces_the_old_parity_slot(streams, monkeypatch, peer, restart):
    producer, consumer = _Stream(), _Stream()
    values = np.array([23.0])
    channel = exchange._Channel(None, 1, 0, 0, 1, (None, values), None, None, peer, ())
    if peer:
        source = values
    else:
        source = channel.host[1]
        source.fill(23.0)

        def send(data, host, stream):
            stream.jobs.append(partial(np.copyto, host, data))

        monkeypatch.setattr(exchange, "_send", send)

    producer.jobs.append(partial(values.fill, 25.0))
    exchange.publish(
        [(0, consumer), (1, producer)],
        {0: [], 1: [] if peer else [channel]},
        {0: [channel], 1: []},
        1,
        restart=restart,
    )
    received = np.empty_like(values)
    consumer.jobs.append(partial(np.copyto, received, source))
    consumer.run()
    assert received[0] == 25


def test_first_full_copy_waits_for_the_last_dense_decode(streams):
    compute, copy = _Stream(), _Stream()
    previous, current = np.array([0.25]), np.zeros(1)
    channel = exchange._Channel(None, 1, 0, 0, 1, (), None, None, False, ())
    channel.transfer = SimpleNamespace(copy=copy, done=copy.record())

    def decode(path, x, parity, stream):
        stream.jobs.append(partial(np.add, previous, 0.125, out=x))

    channel.delta = SimpleNamespace(packed=[True, True], enabled=True, decode=decode)
    assert not delta.precision([channel], 2, 1e-8, 1e-7, 100)
    channel.load(current, 1, compute)
    copy.jobs.append(partial(previous.fill, 0.5))
    copy.run()
    compute.run()
    assert current[0] == 0.375
    assert previous[0] == 0.5


def test_first_replay_write_waits_for_stream_ordered_allocation(streams, monkeypatch):
    previous = _Stream()
    previous.synchronize = previous.run
    streams.Stream = MagicMock()

    def allocate(size, dtype):
        slot = np.empty(size, dtype)
        slot.setflags(write=False)
        previous.jobs.append(partial(slot.setflags, write=True))
        return slot

    def record(slot, param, stream):
        stream.end_capture.return_value.launch.side_effect = lambda stream: np.copyto(
            slot, param
        )

    monkeypatch.setattr(sys.modules["cupy"], "empty", allocate)
    monkeypatch.setattr(replay, "_receive", record)
    monkeypatch.setattr(exchange, "_mapped", lambda *a, **kw: np.uint64(1))
    part = (0, 0, 1, 1, (), (), None, np.zeros((1, 2)), (), previous)
    assert (
        replay.execute(
            [part], {0: []}, {0: []}, MagicMock(), (), MagicMock(), 0.5, 1e-8, 24
        )
        == 0
    )


@pytest.mark.parametrize("mode", ["shards", "replay", "small"])
@pytest.mark.parametrize("fail_launch", [True, False])
def test_failure_drains_both_cards(streams, monkeypatch, mode, fail_launch):
    lanes = [MagicMock(), MagicMock()]
    shards = [MagicMock(device=d, stream=lane) for d, lane in enumerate(lanes)]
    lanes[0].synchronize.side_effect = RuntimeError("wait failed")
    graphs = [lane.end_capture.return_value for lane in lanes]
    if fail_launch:
        graphs[1].launch.side_effect = RuntimeError("launch failed")
        shards[1].step.side_effect = RuntimeError("launch failed")
    if mode == "shards":
        monkeypatch.setattr(rank, "_Shard", lambda g, p, *args: shards[p[0]])
        monkeypatch.setattr(rank, "can_read_peers", lambda *args: False)
        transition = (None, None, None, np.zeros(2, dtype=bool))
        with pytest.raises(RuntimeError):
            rank.distributed_ranks(
                SimpleNamespace(n=2),
                (0, 1),
                transition,
                None,
                1.0,
                0.01,
                100,
                lazy=True,
            )
    elif mode == "replay":
        captured = [
            (streams.Device(d), lane, [graphs[d]], None, None)
            for d, lane in enumerate(lanes)
        ]
        monkeypatch.setattr(replay, "_capture", lambda *args: captured)
        with pytest.raises(RuntimeError):
            replay.execute([], {}, {}, None, (), None, 0.0, 1e-8, 2)
    else:
        streams.Stream = MagicMock(side_effect=lanes)
        monkeypatch.setattr(replay, "_receive", MagicMock())
        monkeypatch.setattr(exchange, "_mapped", lambda host: np.uint64(1))
        for d, shard in enumerate(shards):
            shard.lo, shard.hi, shard.stream = d, d + 1, MagicMock()
        with pytest.raises(RuntimeError):
            replay.small(
                shards, MagicMock(), 0.85, np.ones(2), np.empty(2), [], 0.0, 1e-8, 2
            )
    for d, lane in enumerate(lanes):
        launch = shards[d].step if mode == "shards" else graphs[d].launch
        launch.assert_called_once()
        lane.synchronize.assert_called()


def _devices(count):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < count:
            pytest.skip("requires the requested CUDA devices")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    return tuple(range(count))


@pytest.mark.parametrize("split", [False, True], ids=["single", "split"])
@pytest.mark.parametrize(
    "width",
    [
        pytest.param(None, id="python"),
        pytest.param(0, id="cpu"),
        pytest.param(1, marks=pytest.mark.gpu),
        pytest.param(2, marks=pytest.mark.gpu),
    ],
)
def test_lazy_transient_vertex(monkeypatch, width, split):
    from easygraph.classes import _native_graphs
    from easygraph.gpu import _prepared_graph

    monkeypatch.delenv("EASYGRAPH_CPU_PR_MAX_ITER", raising=False)
    if not width:
        monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    if width is None:
        monkeypatch.setattr(_native_graphs, "_cpp", None)
        monkeypatch.setattr(_prepared_graph, "_native", lambda: None)
    graph = eg.DiGraph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 1)])
    # After k >= 1 averages, x[0] = 1 / (3 * 2**k) and P.T @ x = (0, .5, .5).
    # The ordinary L1 residual 2*x[0] falls from 1/24 to 1/48 across .03.
    # The sixth average halves the remaining 1/96 at vertex 0.
    if split:
        graph.add_edge(0, 2)
        compact = eg.gpu.from_csr([0, 2, 3, 4], [1, 2, 2, 1])
        averaged = [1 / 192, 191 / 384, 191 / 384]
    else:
        compact = eg.gpu.from_csr([0, 1, 2, 3], [1, 2, 1])
        averaged = [1 / 192, 0.5, 95 / 192]

    # Only the legacy Python DiGraph stops before the final average.
    legacy = not width and not hasattr(_native_graphs._cpp, "_graph_rank_view")
    with eg.gpu.use(devices=_devices(width)) if width else nullcontext():
        for g in (graph, compact):
            scores = eg.pagerank(g, alpha=1.0, tol=0.01)
            if width:
                assert eg.gpu.last_execution()["backend"] == "cooperative"
            assert list(scores) == [0, 1, 2]
            expected = [0, 0.5, 0.5] if legacy and g is graph else averaged
            np.testing.assert_allclose(
                list(scores.values()), expected, rtol=0, atol=1e-15
            )


@pytest.mark.gpu
def test_preloaded_ring_reuses_indices_without_route_scans(monkeypatch):
    devices = _devices(2)
    # Both CSR columns qualify for the shared upload on a cold cache.
    n = 1 << 23
    ptr = np.arange(n + 1, dtype=np.int32)
    col = ptr[1:].copy()
    col[-1] = 0
    graph = eg.gpu.from_csr(ptr, col)
    job = [("pr", dict(max_iter=1, tol=0))]
    monkeypatch.setattr(
        exchange, "_crosses", lambda *a: pytest.fail("unused route scan")
    )
    with eg.gpu.use(devices=devices, cache_bytes=512 << 20):
        prepared = eg.gpu.preload(graph, job)
        before = eg.gpu.cache_info()
        step = graph.run(job).steps[0]
        after = eg.gpu.cache_info()
    assert step.backend == "cooperative" and step.devices == devices
    assert after["hits"] - before["hits"] == prepared.views > 0
    assert step.rank_sweeps == 1 and step.rank_staged_bytes == 0
    assert step.value.min() == step.value.max() == 1 / n


@pytest.mark.gpu
@pytest.mark.parametrize("n,tolerance", [(1 << 16, 3.2e-6), (1 << 19, 1e-13)])
def test_staged_path_budgets_and_certification(monkeypatch, n, tolerance):
    from easygraph.gpu import _rank_output

    devices = _devices(2)
    import cupy as cp

    can_capture = hasattr(cp.cuda.Stream, "begin_capture")
    monkeypatch.setattr(exchange, "can_read_peers", lambda *args: False)
    # Disjoint a-b-c-d paths with a,c on the first card and b,d on the second.
    a, c, b, d = np.arange(n, dtype=np.int32).reshape(4, -1)
    ptr = np.r_[0, np.repeat([1, 2, 2, 1], n // 4)].cumsum(dtype=np.int32)
    col = np.r_[b, np.column_stack((b, d)).ravel(), np.column_stack((a, c)).ravel(), c]
    graph = eg.gpu.from_csr(ptr, col, directed=False)
    matrix = np.array([[0, 0, 0.5, 0], [0, 0, 0.5, 1], [1, 0.5, 0, 0], [0, 0.5, 0, 0]])

    def walk(**kw):
        step = graph.run([("pr", kw)]).steps[0]
        assert step.backend == "cooperative" and step.devices == devices
        return step

    def check(step):
        ranks = step.value.reshape(4, -1)
        assert ranks.min() >= 0 and abs(ranks.sum() - 1) < 1e-12
        residual = np.abs(0.85 * (matrix @ ranks) + 0.15 / n - ranks).sum()
        assert residual < tolerance
        return residual

    with eg.gpu.use(devices=devices, rank_precision="auto"):
        x = np.full(4, 1.0 / n)
        for sweeps in (1, 2):
            x = 0.85 * (matrix @ x) + 0.15 / n
            step = walk(max_iter=sweeps, tol=0)
            assert step.rank_sweeps == sweeps
            assert step.rank_staged_bytes == (sweeps - 1) * 8 * n
            np.testing.assert_allclose(
                step.value, np.repeat(x, n // 4), rtol=1e-14, atol=0
            )
        if n == 1 << 16 and can_capture:
            for _ in range(2, 24):
                x = 0.85 * (matrix @ x) + 0.15 / n
            played = walk(max_iter=24, tol=0)
            assert played.rank_sweeps == 24
            assert played.rank_staged_bytes == (1 + 24) * 8 * n
            np.testing.assert_allclose(
                played.value, np.repeat(x, n // 4), rtol=1e-14, atol=0
            )
            # Fail after recording the first export but before any launch.
            # Only the first card's initial slice and 23 eager sends ran.
            with monkeypatch.context() as fault:
                fault.setattr(exchange, "_mapped", lambda *a, **kw: None)
                fail = MagicMock(side_effect=cp.cuda.runtime.CUDARuntimeError(901))
                fault.setattr(replay, "_send", fail)
                eager = walk(max_iter=24, tol=0)
                fail.assert_called_once()
                assert eager.rank_sweeps == 24
                assert eager.rank_staged_bytes == (n // 2 + 23 * n) * 8
                np.testing.assert_allclose(
                    eager.value, played.value, rtol=1e-14, atol=0
                )
        certify = MagicMock(wraps=_rank_output.safe_norm)
        monkeypatch.setattr(_rank_output, "safe_norm", certify)
        step = walk(max_iter=250, tol=tolerance / n)
        assert step.solver == "Chebyshev"
        residual = check(step)
        if n == 1 << 19:
            assert 0 < step.rank_delta_steps < step.rank_sweeps
        else:
            # A stale x23 import also passes the threshold on sweep 26,
            # but its measured error disagrees with the residual of x25.
            assert step.rank_sweeps == 26
            assert certify.call_args.args[2] == pytest.approx(residual, abs=1e-14)
            reject = MagicMock(return_value=False)
            monkeypatch.setattr(_rank_output, "safe_norm", reject)
            fallback = walk(max_iter=100, tol=tolerance / n)
            assert reject.called and fallback.solver == "power"
            # Ordinary L1 changes are 0.425**k. Replay sends the seed too.
            assert fallback.rank_sweeps == 100 + 15
            assert fallback.rank_staged_bytes == (99 + int(can_capture) + 15) * n * 8
            check(fallback)
