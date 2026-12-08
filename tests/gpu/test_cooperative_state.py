import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg
from easygraph.gpu._prepared_graph import DeviceViews, PreparedGraph, RequestGraph
from easygraph.utils.gpu_runtime import call_without_gpu, gpu_runtime_enabled


def test_topology_and_unrelated_attributes_survive_a_weight_edit():
    graph = eg.Graph()
    graph.add_edge("a", "b", weight=3.0, cost=11.0)
    state = PreparedGraph(graph, DeviceViews(32))
    request = RequestGraph(state, "weight")
    rp, cols, old = state.csr("weight")
    _, _, other = state.csr("cost")
    static = request.host_cache("layout", object, dependency=None)
    derived = request.host_cache("weighted", object)
    graph["a"]["b"]["weight"] = 7.0
    state.refresh()
    new_rp, new_cols, new = state.csr("weight")
    assert rp is new_rp and cols is new_cols
    np.testing.assert_array_equal(old, [3.0, 3.0])
    np.testing.assert_array_equal(new, [7.0, 7.0])
    assert state.csr("cost")[2] is other
    assert request.host_cache("layout", object, dependency=None) is static
    assert request.host_cache("weighted", object) is not derived
    graph.add_edge("b", "c")
    state.refresh()
    assert state.labels == ("a", "b", "c")
    assert state.csr("weight")[0] is not rp


def test_budget_counts_physical_aliases_on_each_device():
    def view(ptr):
        return SimpleNamespace(
            data=SimpleNamespace(mem=SimpleNamespace(ptr=ptr, size=16))
        )

    store = DeviceViews(32)
    graph_key = object()
    a = store.get(graph_key, None, 0, "a", lambda: view(1))
    store.get(graph_key, "weight", 0, "b", lambda: a)
    store.get(graph_key, None, 1, "a", lambda: view(1))
    assert store.bytes == 32
    store.discard(graph_key, {"weight"})
    assert store.bytes == 32
    store.get(graph_key, None, 0, "c", lambda: view(2))
    assert store.bytes == 32
    store.discard(graph_key)
    assert store.bytes == 0 and not store.entries


def test_disable_legacy_gpu_is_local_to_the_calling_thread(monkeypatch):
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")
    entered, done = Event(), Event()

    def callback():
        entered.set()
        assert done.wait(5)
        return gpu_runtime_enabled()

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(call_without_gpu, callback)
        assert entered.wait(5) and gpu_runtime_enabled()
        done.set()
        assert not future.result()
    assert gpu_runtime_enabled()


def test_cpu_install_accepts_automatic_enable_without_a_gpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    graph = eg.Graph()
    graph.add_edge("left", "right")
    try:
        eg.gpu.enable()
        assert eg.bfs(graph, "left") == {"left": 0, "right": 1}
        assert eg.gpu.last_execution()["backend"] == "default"
        eg.gpu.enable(devices=[0])
        with pytest.raises(RuntimeError, match="CuPy"):
            eg.bfs(graph, "left")
    finally:
        eg.gpu.disable()


def test_automatic_placement_uses_faster_hot_queries_and_clears_on_edit():
    from easygraph.gpu._placement import PlacementHistory

    history = PlacementHistory()
    graph = SimpleNamespace(n=10_000)
    devices = (0, 1, 2)
    used = []
    for _ in range(12):
        chosen, row = history.choose("bc", graph, {}, devices)
        used.append(len(chosen))
        history.observe(row, len(chosen), {1: 0.012, 2: 0.007, 3: 0.009}[len(chosen)])
    assert used == [1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2]
    assert history.choose("bfs", SimpleNamespace(n=3), {}, devices)[0] == (0,)


def test_preserve_integer_weights_on_cpu_before_and_after_edits(monkeypatch):
    from easygraph.gpu import _cooperative as backend

    g = eg.Graph()
    g.add_edge("a", "b", weight=1)
    state = PreparedGraph(g, DeviceViews(64))
    state.edges("weight")
    exact = 2**54 + 1
    g["a"]["b"]["weight"] = exact
    state.refresh()
    with pytest.raises(backend.UnsupportedInput):
        state.edges("weight")
    monkeypatch.setattr(
        backend.Configuration,
        "probe",
        lambda cfg: setattr(cfg, "devices", (0,)) or cfg.devices,
    )
    monkeypatch.setattr(backend.Configuration, "compatible", lambda _, devices: True)
    try:
        eg.gpu.enable()
        assert eg.single_source_dijkstra(g, "a")["b"] == exact
        assert eg.gpu.last_execution()["backend"] == "default"
    finally:
        eg.gpu.disable()


def test_automatic_probe_skips_only_the_incompatible_device(monkeypatch):
    from easygraph.gpu import _cooperative as backend

    runtime = SimpleNamespace(
        getDeviceCount=lambda: 2,
        getDeviceProperties=lambda i: {"major": (5, 8)[i]},
        CUDARuntimeError=RuntimeError,
    )
    from contextlib import nullcontext

    cp = SimpleNamespace(
        cuda=SimpleNamespace(runtime=runtime, Device=lambda _: nullcontext()),
        int32=np.int32,
        arange=lambda *a, **k: SimpleNamespace(get=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    cfg = backend.Configuration(None, 128)
    assert cfg.probe() == (0, 1)
    assert not cfg.compatible((0,)) and cfg.devices == (1,)
    assert cfg.compatible((1,))


def test_cuda_compiler_probe_falls_back_only_for_automatic_placement(monkeypatch):
    from easygraph.gpu import _cooperative as backend
    from contextlib import nullcontext

    class CompileError(Exception):
        pass

    def fail(*args, **kwargs):
        raise CompileError("unusable NVRTC")

    runtime = SimpleNamespace(
        getDeviceCount=lambda: 1,
        getDeviceProperties=lambda i: {"major": 8},
        CUDARuntimeError=RuntimeError,
    )
    cp = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=runtime,
            Device=lambda _: nullcontext(),
            compiler=SimpleNamespace(CompileException=CompileError),
        ),
        int32=np.int32,
        arange=fail,
    )
    monkeypatch.setitem(sys.modules, "cupy", cp)
    for requested in (None, (0,)):
        cfg = backend.Configuration(requested, 128)
        devices = cfg.probe()
        if requested is None:
            assert not cfg.compatible(devices)
        else:
            with pytest.raises(RuntimeError, match="cannot run kernels"):
                cfg.compatible(devices)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_snapshot_preserves_public_order_loops_and_readonly_unit_weights(kind):
    graph = kind()
    a, b, c = ("left", 4), 3, "right"
    graph.add_edges_from([(b, a), (a, c), (a, a), (a, b)])
    expected = [(u, v) for u, v, _ in graph.edges]
    graph.cache.clear()
    state = PreparedGraph(graph, DeviceViews(0))
    u, v, unit = state.edges()
    assert [(state.labels[i], state.labels[j]) for i, j in zip(u, v)] == expected
    assert "edge" not in graph.cache
    assert unit.strides == state.csr()[2].strides == (0,)
    graph[a][b][None] = 12
    state.refresh()
    np.testing.assert_array_equal(state.edges()[2], np.ones(len(expected)))
    assert state._positions is None


def test_snapshot_respects_graph_subclass_and_explicit_edge_order():
    class ReverseGraph(eg.Graph):
        @property
        def edges(self):
            return list(reversed(super().edges))

    for graph in (eg.Graph(), ReverseGraph()):
        graph.add_edges_from([(3, 1), (3, 2), (2, 1)])
        if type(graph) is eg.Graph:
            graph.cache["edges"] = list(reversed(graph.edges))
        expected = [(u, v) for u, v, _ in graph.edges]
        state = PreparedGraph(graph, DeviceViews(0))
        u, v, _ = state.edges()
        assert [(state.labels[i], state.labels[j]) for i, j in zip(u, v)] == expected


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("loop", [True, False])
def test_clustering_reuses_equivalent_cached_adjacency(kind, loop):
    from easygraph.gpu._cooperative_topology import _clustering_view

    graph = kind()
    graph.add_edges_from([(0, 1), (1, 2), (0, 2), (1, 0)])
    if loop:
        graph.add_edge(2, 2)
    state = PreparedGraph(graph, DeviceViews(0))
    cold = _clustering_view(state, None)
    assert state.cached_adjacency() is None
    ptr, col, _ = state.csr("weight")
    hot = _clustering_view(state, None)
    for before, after in zip(cold, hot):
        np.testing.assert_array_equal(before, after)
    if not loop and not graph.is_directed():
        assert hot[0] is ptr and hot[1] is col


def test_shared_attribute_mapping_refreshes_every_matching_edge():
    graph = eg.Graph()
    attrs = {}
    graph.edge_attr_dict_factory = lambda: attrs
    graph.add_edge(0, 1, weight=1, cost=3)
    graph.add_edge(1, 2, weight=1, cost=3)
    assert graph[0][1] is graph[1][2]
    state = PreparedGraph(graph, DeviceViews(0))
    ptr, cols, before = state.csr("weight")
    other = state.csr("cost")[2]
    graph[0][1]["weight"] = 7
    state.refresh()
    after_ptr, after_cols, after = state.csr("weight")
    assert after_ptr is ptr and after_cols is cols
    np.testing.assert_array_equal(before, [1, 1, 1, 1])
    np.testing.assert_array_equal(after, [7, 7, 7, 7])
    assert state.csr("cost")[2] is other
