"""Check independent readers, device selection and the observable order of W1."""

import sys

from contextlib import nullcontext
from dataclasses import replace
from threading import Barrier
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative as engine
from easygraph.gpu import _pipeline as api
from easygraph.gpu._inventory import Device
from easygraph.gpu._inventory import Inventory
from easygraph.gpu._inventory import Link
from easygraph.gpu._parallel_w1 import _default_context
from easygraph.gpu._parallel_w1 import _pair
from easygraph.gpu._parallel_w1 import _sparse_paths
from easygraph.gpu._planner import GraphProfile


def ready():
    first = Device(
        0,
        "Board",
        "left",
        "0",
        (8, 9),
        128,
        24 << 30,
        free_bytes=23 << 30,
        supported=True,
        utilization=0,
        compute_processes=0,
    )
    second = replace(first, id=1, uuid="right", pci_bus="1")
    return Inventory(
        (first, second), (Link(0, 1, False, "SYS"),), 2, "nvml", "test", True
    )


def test_reject_busy_unknown_or_peer_pair():
    pool = ready()
    assert _pair(pool, 1 << 30) == (0, 1)
    a, b = pool.devices
    for change in (
        dict(free_bytes=None),
        dict(free_bytes=(1 << 30) - 1, context_active=True, compute_processes=1),
        dict(supported=False),
        dict(compute_processes=1),
        dict(compute_processes=2, context_active=True),
        dict(compute_processes=None),
        dict(uuid=a.uuid),
        dict(name="other"),
        dict(sm_count=64),
        dict(utilization=100),
    ):
        busy = replace(pool, devices=(a, replace(b, **change)))
        assert _pair(busy, 1 << 30) is None
    for link in (
        Link(0, 1, True, "NVLINK", 1),
        Link(0, 1, None, "UNKNOWN"),
        Link(0, 1, False, "SYS", 0, None, 4),
    ):
        assert _pair(replace(pool, links=(link,)), 1 << 30) is None


def _cupy():
    pool = SimpleNamespace(malloc=object())
    cuda = SimpleNamespace(
        Device=nullcontext,
        get_allocator=lambda: pool.malloc,
        get_current_stream=lambda device_id: SimpleNamespace(ptr=0),
    )
    return SimpleNamespace(cuda=cuda, get_default_memory_pool=lambda: pool)


def test_keep_thread_local_gpu_state(monkeypatch):
    cp = _cupy()
    monkeypatch.setitem(sys.modules, "cupy", cp)
    assert _default_context((1, 0))
    with monkeypatch.context() as scope:
        scope.setattr(cp.cuda, "get_allocator", lambda: object())
        assert not _default_context((1, 0))
    cp.cuda.get_current_stream = lambda device_id: SimpleNamespace(ptr=2 * device_id)
    assert _default_context((0,))
    assert not _default_context((0, 1))


def test_order_and_accounting(monkeypatch):
    # Avoid allocating a large grid in the CPU-only planning test.
    from easygraph.gpu import _planner
    from easygraph.gpu import _preview

    n = 1 << 24
    profile = GraphProfile(
        n, 3 * n // 2, 3 * n, False, 3.0, 4, 0.25, 4 / (n - 1), 20, 4096
    )
    assert _sparse_paths(profile)
    assert not _sparse_paths(replace(profile, nodes=n - 1))
    assert not _sparse_paths(replace(profile, degree_cv=0.0))
    assert not _sparse_paths(replace(profile, diameter_lower_bound=0))
    assert not _sparse_paths(replace(profile, max_degree=257))
    g = eg.gpu.from_csr(
        np.array([0, 1, 2], np.int32),
        np.array([1, 0], np.int32),
        np.array([2, 2], np.uint8),
        directed=False,
    )
    monkeypatch.setattr(g, "nodes", range(n))
    # The eager preview module holds a reference from import time. Patch both
    # lookups even if an earlier test has already requested a dry run.
    for module in (_planner, _preview):
        monkeypatch.setattr(module, "graph_profile", lambda _, **kwargs: profile)
    monkeypatch.setattr(engine, "mygpu", ready)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "is_gpu_suspended", lambda: False)
    monkeypatch.setattr(engine, "_config", None)
    monkeypatch.setattr(
        engine, "_last", type(engine._last)("isolated_last", default=None)
    )
    monkeypatch.setitem(sys.modules, "cupy", _cupy())
    options = dict(source=0, output="array", cycles=2)
    plan = api.run(g, "w1", dry_run=True, **options)
    assert plan.retained_array_bytes == 48 * n
    assert [s.devices for s in plan.steps] == [(0,), (1,), (1,), (1,)]
    # An offline snapshot can have a different set of compatible logical IDs.
    pool = ready()
    a, b = pool.devices
    snapshot = replace(
        pool,
        devices=(
            replace(a, supported=False),
            b,
            replace(a, id=2, uuid="third", pci_bus="2"),
        ),
        links=(Link(1, 2, False, "SYS"),),
        physical_count=3,
    )
    with monkeypatch.context() as scope:
        scope.setattr(engine, "mygpu", lambda: pytest.fail("unexpected live probe"))
        offline = g.run("w1", dry_run=True, snapshot=snapshot, **options)
    assert offline.offline and offline.retained_array_bytes == plan.retained_array_bytes
    assert [s.devices for s in offline.steps] == [(1,), (2,), (2,), (2,)]
    with pytest.raises(ValueError, match="rank_precision"):
        api.run(g, "w1", dry_run=True, rank_precision="unknown", **options)
    for override in (
        dict(count=1),
        dict(devices=(1,)),
        dict(cache_bytes=1024),
        dict(retention="closure"),
        dict(cycles=1),
        dict(fuse=False),
        dict(keep="last"),
    ):
        other = api.run(g, "w1", dry_run=True, **{**options, **override})
        assert all("Independent PageRank" not in s.reason for s in other.steps)

    # A tuned BFS on this exact graph and source already prefers card 0.
    # A second, untuned source must still be eligible for both queues.
    from weakref import WeakKeyDictionary

    from easygraph.gpu import _tuning

    with monkeypatch.context() as scope:
        scope.setattr(_tuning, "_profiles", WeakKeyDictionary())
        key = _tuning._key(g, "bfs", {"source": 0}, True)
        assert key is not None
        _tuning._remember(g, key, ready(), g._mutation_generation, {(0,): 0.3})
        measured = api.run(g, "w1", dry_run=True, **options)
        assert measured.steps[2].devices == (0,)
        assert "measured median" in measured.steps[2].reason
        other = api.run(g, "w1", dry_run=True, **{**options, "source": 1})
        assert [s.devices for s in other.steps] == [(0,), (1,), (1,), (1,)]

    run = api.run
    rendezvous = Barrier(2, timeout=5)
    threads = set()

    def reader(graph, terms, **kw):
        assert graph is g
        card = kw["devices"][0]
        threads.add(get_ident())
        rendezvous.wait()
        steps = []
        for cycle in range(kw["cycles"]):
            for op, params in terms:
                if op == "pr":
                    assert params["max_iter"] == 200 and params["tol"] == 1e-6 / n
                if op == "bfs":
                    assert params["source"] == 0
                if op == "sssp":
                    assert params["sources"] == (0,)
                steps.append(
                    api.StepResult(
                        op,
                        cycle,
                        0,
                        (cycle, op),
                        1.0,
                        "cooperative",
                        (card,),
                        0,
                        placement="explicit",
                    )
                )
        engine._last.set(dict(operation=steps[-1].operation, backend="cooperative"))
        cache = dict(
            bytes=4,
            hits=2,
            device_bytes={card: 4},
            automatic_limits={card: 8},
            per_device_limit=None,
            retention="demand",
        )
        if card:
            cache["pipelined_steps"] = 3
        return api.Run(tuple(steps), 100, cache)

    monkeypatch.setattr(api, "run", reader)
    result = run(g, "w1", **options)
    assert len(threads) == 2
    assert [s.value for s in result.steps] == [
        (cycle, op) for cycle in range(2) for op in ("pr", "wcc", "bfs", "sssp")
    ]
    assert all(s.placement == "automatic" for s in result.steps)
    assert result.cache["bytes"] == 8 and result.cache["hits"] == 4
    assert result.cache["device_bytes"] == {0: 4, 1: 4}
    assert result.cache["pipelined_steps"] == 3
    assert engine.last_execution()["operation"] == "sssp"
    assert engine.last_execution()["placement"] == "automatic"


@pytest.mark.parametrize("fail", (False, True))
def test_workflow_order_and_cleanup_when_rank_finishes_last(monkeypatch, fail):
    from threading import Event

    from easygraph.gpu import _parallel_w1

    g = eg.gpu.from_csr([0, 1, 2], [1, 0], [2, 2], directed=False)
    monkeypatch.setattr(_parallel_w1, "_MIN_VERTICES", 1)
    monkeypatch.setattr(_parallel_w1, "_sparse_paths", lambda _: True)
    monkeypatch.setattr(engine, "mygpu", ready)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "is_gpu_suspended", lambda: False)
    monkeypatch.setattr(engine, "_config", None)
    monkeypatch.setattr(
        engine, "_last", type(engine._last)("isolated_last", default=None)
    )
    monkeypatch.setitem(sys.modules, "cupy", _cupy())
    monkeypatch.setattr(engine.Configuration, "compatible", lambda self, devices: True)

    def probe(config):
        config.devices = config.requested or (0, 1)
        return config.devices

    monkeypatch.setattr(engine.Configuration, "probe", probe)
    met = Barrier(2, timeout=4)
    complete = Event()
    outputs = {
        "pr": np.array([0.5, 0.5]),
        "wcc": np.array([0, 0], dtype="i4"),
        "bfs": np.array([0, 1], dtype="i4"),
        "sssp": np.array([[0.0, 2.0]]),
    }
    calls = {op: 0 for op in outputs}

    def execute(op, graph, devices, **kw):
        assert graph.original is g
        assert devices == ((0,) if op == "pr" else (1,))
        calls[op] += 1
        if calls[op] == 1 and op in ("pr", "wcc"):
            met.wait()
            if op == "pr":
                assert complete.wait(4)
                if fail:
                    raise RuntimeError("rank reader stopped")
        if op == "sssp" and calls[op] == 2:
            complete.set()
        return outputs[op].copy()

    monkeypatch.setattr(engine, "_executor", lambda group: SimpleNamespace(run=execute))
    expected = g.run("w1", dry_run=True, source=0)
    assert [s.devices for s in expected.steps] == [(0,), (1,), (1,), (1,)]
    assert not any(calls.values())
    if fail:
        with pytest.raises(RuntimeError, match="rank reader stopped"):
            g.run("w1", source=0)
        assert calls == {"pr": 1, "wcc": 2, "bfs": 2, "sssp": 2}
    else:
        actual = g.run("w1", source=0)
        assert actual.cache["independent_queues"] == (0, 1)
        assert calls == dict.fromkeys(outputs, 2)
        assert [s.operation for s in actual.steps] == ["pr", "wcc", "bfs", "sssp"] * 2
        assert [s.cycle for s in actual.steps] == [0] * 4 + [1] * 4
        for step, plan in zip(actual.steps, expected.steps * 2):
            assert step.backend == "cooperative" and step.placement == "automatic"
            assert step.devices == plan.devices and step.reason == plan.reason
            np.testing.assert_array_equal(step.value, outputs[step.operation])
        last = eg.gpu.last_execution()
        assert last["operation"] == "sssp" and last["devices"] == (1,)
        assert last["placement"] == "automatic"
        assert last["reason"] == actual.steps[-1].reason
    assert engine.current() is None
