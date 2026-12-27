"""Reentrant callbacks and failed reader registration in the device cache."""

import gc

from collections import Counter
from types import SimpleNamespace
from weakref import ref

import pytest

import easygraph as eg

from easygraph.gpu import _allocation_report
from easygraph.gpu import _cooperative
from easygraph.gpu._retained_views import DeviceViews


def _block(ptr):
    return SimpleNamespace(_device_allocation=(ptr, 64))


def test_report_rejects_queries_before_refresh_and_keeps_its_snapshot(monkeypatch):
    graph, other = eg.Graph(), eg.Graph()
    graph.add_edge(0, 1)
    other.add_edge(2, 3)

    def run(op, prepared, devices, **params):
        def build():
            block = _block(id(prepared.key))
            block.nodes = tuple(prepared.labels)
            return block

        view = prepared.storage.get(prepared.key, None, 0, "nodes", build)
        return [set(view.nodes)]  # Both fixtures are connected.

    with eg.gpu.use(devices=(0,), cache_bytes=256):
        config = _cooperative.current()
        config.devices = (0,)
        monkeypatch.setattr(config, "probe", lambda: config.devices)
        monkeypatch.setattr(config, "compatible", lambda devices: True)
        executor = SimpleNamespace(run=run)
        monkeypatch.setattr(_cooperative, "_executor", lambda group: executor)
        assert list(eg.connected_components(graph)) == [{0, 1}]
        state = config.state(graph)
        graph.add_edge(1, 2)
        read = _allocation_report._cooperative

        def nested(*args, **kwargs):
            report = read(*args, **kwargs)
            for target in (graph, other):
                with pytest.raises(RuntimeError, match="re-enter"):
                    list(eg.connected_components(target))
            with pytest.raises(RuntimeError, match="re-enter"):
                config.cache.get(object(), None, 0, "new", lambda: _block(3))
            assert state.generation != graph._mutation_generation
            return report

        with monkeypatch.context() as patch:
            patch.setattr(_allocation_report, "_cooperative", nested)
            assert eg.gpu.memory_report().bytes == 64
            run_info = _cooperative.cache_info(allocations=True)
        assert list(eg.connected_components(graph)) == [{0, 1, 2}]
        assert list(eg.connected_components(other)) == [{2, 3}]
        assert eg.gpu.memory_report(eg.gpu.Run((), 0.0, run_info)).bytes == 64
        after = _cooperative.cache_info(allocations=True)
        assert after["bytes"] == after["allocation_summary"]["bytes"] == 128


@pytest.mark.parametrize(
    "policy", ["lru", "demand", "adaptive", "planned", "closure", "closure_refault"]
)
def test_collection_after_victim_selection_preserves_budget_and_error(
    monkeypatch, policy
):
    with eg.gpu.use(cache_bytes=128, retention=policy):
        config = _cooperative.current()
        cache = config.cache
        graphs = [eg.Graph()]
        graphs[0].cycle = graphs[0]
        dead = ref(graphs[0])
        key = config.state(graphs[0]).key
        choose = cache._victims

        def collect(*args):
            victims = choose(*args)
            if graphs:
                assert any(v[0] is key for v in victims)
                graphs.clear()
                gc.collect()
                assert dead() is None
            return victims

        monkeypatch.setattr(cache, "_victims", collect)
        with pytest.raises(MemoryError, match="executor"), cache.request():
            cache.get(key, None, 0, "a", lambda: _block(0))
            for i in range(1, 4):
                cache.get(object(), None, 0, "b", lambda ptr=i: _block(ptr))
            raise MemoryError("executor")
        assert not graphs and not cache.active
        assert cache.bytes == cache.device_bytes[0] == 128
        assert cache.released_bytes == 128 and len(cache.references) == 2
        assert not any(k[0] is key for k in cache.entries)


def test_failed_registration_does_not_release_another_reader():
    class Readers(Counter):
        fail = False

        def __setitem__(self, key, count):
            if self.fail:
                self.fail = False
                raise MemoryError("register")
            super().__setitem__(key, count)

    cache = DeviceViews(64)
    cache.active = Readers()
    ident = (object(), None, 0, "a")
    for outer in (False, True):
        cache.per_device_limit = 64
        with cache.request():
            if outer:
                for _ in range(37):
                    cache.get(*ident, lambda: _block(1))
            cache.active.fail = True
            with pytest.raises(MemoryError, match="register"), cache.request():
                cache.get(*ident, lambda: _block(1))
            assert dict(cache.active) == ({ident: 1} if outer else {})
            cache.per_device_limit = 0
        assert not cache.active and not cache.bytes and not cache.references


@pytest.mark.parametrize("fail_once", [False, True])
def test_dead_graph_counts_towards_remaining_deficit(monkeypatch, fail_once):
    cache = DeviceViews(192)
    cache.policy = "lru"
    keys = [object() for _ in range(5)]
    choose = cache._victims
    discard = cache._discard
    attempts = []

    def select(*args):
        victims = choose(*args)
        if not attempts:
            cache.release(keys[-1])
        return victims

    def retry(key, weights):
        attempts.append(key)
        if fail_once and len(attempts) == 1:
            raise MemoryError("cleanup")
        return discard(key, weights)

    monkeypatch.setattr(cache, "_victims", select)
    monkeypatch.setattr(cache, "_discard", retry)
    with pytest.raises(MemoryError, match="executor"), cache.request():
        for i, key in enumerate(keys):
            cache.get(key, None, 0, "a", lambda i=i: _block(i))
        raise MemoryError("executor")
    assert attempts == [keys[-1]] * (2 if fail_once else 1)
    assert not cache._deferred
    assert all(ident[0] is not keys[-1] for ident in cache.entries)
    assert cache.bytes <= 192
    if not fail_once:
        assert cache.bytes == 192 and cache.evictions == 1


def test_retired_forward_is_only_available_to_existing_readers():
    cache = DeviceViews(512)
    graph = object()
    key = graph, None, 0, "forward.i32"
    old = (_block(1), _block(2))
    new = (_block(3), _block(4))
    with cache.request():
        assert cache.get(*key, lambda: old) is old
        assert cache.borrow_forward(graph, 0)[:2] == old
        cache.retire_topology(graph, "forward.i32")
        with cache.request():
            assert cache.missing(graph, None, [0], "forward.i32") == (0,)
            assert cache.borrow_forward(graph, 0) is None
            assert cache.borrow_topology(graph, 0, "forward.i32") is None
            assert cache.get(*key, lambda: new) is new
        assert cache.bytes == 128
    assert not cache.bytes and not cache.active
    with cache.request():
        assert cache.get(*key, lambda: new) is new
        assert cache.borrow_forward(graph, 0)[:2] == new


def test_compiled_layout_cannot_be_reborrowed_after_retirement():
    cache = DeviceViews(512)
    graph = object()
    key = ("compiled.csr", False)
    with cache.request():
        view = cache.get(graph, None, 0, key, lambda: _block(1))
        assert cache.borrow_compiled(graph, 0, reverse=False, weighted=False) is view
        cache.retire_topology(graph, key)
        assert cache.borrow_compiled(graph, 0, reverse=False, weighted=False) is None
    assert not cache.bytes
