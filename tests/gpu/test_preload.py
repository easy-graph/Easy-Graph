"""Preload protects retained views and never manufactures query outcomes."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

import easygraph as eg

from easygraph.gpu import _compact_workflow
from easygraph.gpu import _cooperative as engine


def small():
    g = eg.DiGraph()
    g.add_edge("a", "b", weight=4)
    g.add_edge("b", "c", weight=9)
    return g


def test_preload_checks_inputs_before_cuda(monkeypatch):
    monkeypatch.setattr(
        engine, "cuda_devices_hidden", lambda: pytest.fail("device probe")
    )
    g = small()
    with pytest.raises(ValueError, match="nonempty"):
        eg.gpu.preload(eg.Graph())
    with pytest.raises(ValueError, match="read-only"):
        eg.gpu.preload(g, "q3")
    with pytest.raises(ValueError, match="Preload expects"):
        eg.gpu.preload(g, ["wcc", "kcore"])
    with pytest.raises(ValueError, match="sources"):
        eg.gpu.preload(g, "bfs", source="unknown")
    with pytest.raises(ValueError, match="array or python"):
        eg.gpu.preload(g, output="cupy")
    with pytest.raises(TypeError, match="simple"):
        eg.gpu.preload([g])
    assert g["a"]["b"]["weight"] == 4


def test_scope_and_visibility_are_preserved(monkeypatch):
    monkeypatch.setattr(engine, "_config", None)
    g = small()
    with pytest.raises(RuntimeError, match="gpu.use"):
        eg.gpu.preload(g)
    with eg.gpu.use(devices=(1,)):
        monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: True)
        with pytest.raises(RuntimeError, match="No active"):
            eg.gpu.preload(g)
        assert not eg.gpu.cache_info()["bytes"]
    assert engine.current() is None


@pytest.mark.parametrize("size,retained", [(1, 0), (48, 48)])
def test_same_allocation_counted_once_without_query_history(
    monkeypatch, size, retained
):
    g = small()
    sentinel = object()
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    item = SimpleNamespace(_device_allocation=(733, 48))

    def select(executor, active, graph, jobs, dense):
        state = active.state(graph)

        def prepare():
            for key in ("A", "B"):
                active.cache.get(state.key, None, 1, key, lambda: item)

        return SimpleNamespace(devices=(1,), _obtain_layout=prepare)

    monkeypatch.setattr(_compact_workflow, "select", select)
    with eg.gpu.use(devices=(1,), cache_bytes=size):
        active = engine.current()
        token = engine._last.set(sentinel)
        try:
            for _ in range(2):
                report = eg.gpu.preload(g, [eg.bfs, eg.pagerank], source="a")
                assert report.devices == ((1,), (1,))
                assert report.operations == ("bfs", "pr")
                assert report.retained_bytes == retained == eg.gpu.cache_info()["bytes"]
                assert report.views == (2 if retained else 0)
                assert not active.cache.history and not active.cache.active
                assert engine._last.get() is sentinel
                with pytest.raises(FrozenInstanceError):
                    report.views = 0
            assert eg.gpu.cache_info()["hits"] == (2 if retained else 0)
            g.add_edge("a", "new")
            eg.gpu.preload(g)
            assert eg.gpu.cache_info()["hits"] == (2 if retained else 0)
        finally:
            engine._last.reset(token)


def test_failed_preload_unwinds_state_and_output_mode(monkeypatch):
    g = small()
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)

    def fail(engine_, active, graph, jobs, dense):
        def start():
            state = active.state(graph)
            active.cache.get(
                state.key,
                None,
                0,
                "A",
                lambda: SimpleNamespace(_device_allocation=(733, 48)),
            )
            raise RuntimeError("no more room")

        return SimpleNamespace(devices=(0,), _obtain_layout=start)

    monkeypatch.setattr(_compact_workflow, "select", fail)
    previous = engine._array_output.get()
    with eg.gpu.use(devices=(0,)):
        with pytest.raises(RuntimeError, match="no more room"):
            eg.gpu.preload(g, eg.pagerank, output="array")
        cache = engine.current().cache
        assert not cache.history and not cache.active
        assert engine._array_output.get() is previous


def test_csr_construction_only_preloads_on_request(monkeypatch):
    import numpy as np

    r = [0, 2, 3]
    c = [0, 1, 0]
    w = np.array([0, 4, 4], dtype=np.uint8)
    monkeypatch.setattr(engine, "_config", None)
    with monkeypatch.context() as checks:
        checks.setattr(engine, "cuda_devices_hidden", lambda: pytest.fail("probe"))
        for value in (False, None):
            graph = eg.gpu.from_csr(r, c, w, directed=False, preload=value)
            assert graph._summary == (3, 10, 0) and graph._loops == 1
    with pytest.raises(RuntimeError, match="gpu.use"):
        eg.gpu.from_csr(r, c, w, directed=False, preload="bfs")

    observed = []
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)

    def select(executor, active, graph, jobs, dense):
        assert not graph.is_directed() and graph._loops == 1
        observed.append(tuple(job[2] for job in jobs))
        return SimpleNamespace(devices=(0,), _obtain_layout=lambda: None)

    monkeypatch.setattr(_compact_workflow, "select", select)
    with eg.gpu.use(devices=(0,)):
        with pytest.raises(ValueError, match="reverse weights"):
            eg.gpu.from_csr(r, c, [0, 4, 3], directed=False, preload=True)
        g = eg.gpu.from_csr(r, c, w, directed=False, preload=True)
        eg.gpu.from_csr(r, c, w, directed=False, preload="bfs")
        w[1] = 9
        assert g._weight[1] == 4 and not engine.current().cache.history
    assert observed == [("pr", "wcc", "bfs", "sssp"), ("bfs",)]
