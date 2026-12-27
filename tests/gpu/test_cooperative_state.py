import sys

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph
from easygraph.gpu._prepared_graph import RequestGraph
from easygraph.utils.gpu_runtime import call_without_gpu
from easygraph.utils.gpu_runtime import gpu_runtime_enabled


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
    from easygraph.gpu import _cooperative as backend

    # Exercise a missing CuPy installation even on a runner with CUDA masked.
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(backend, "cuda_devices_hidden", lambda: False)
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


def test_automatic_placement_uses_faster_hot_queries():
    from easygraph.gpu._placement import PlacementHistory

    history = PlacementHistory()
    graph = SimpleNamespace(n=10_000)
    devices = (0, 1, 2)
    used = []
    for _ in range(12):
        chosen, row = history.choose("bc", graph, {}, devices)
        used.append(len(chosen))
        history.observe(row, chosen, {1: 0.012, 2: 0.007, 3: 0.009}[len(chosen)])
    assert used == [1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2]
    assert history.choose("bc", graph, {}, devices, count=3)[0] == devices
    assert history.choose("bfs", SimpleNamespace(n=3), {}, devices)[0] == (0,)


def test_weight_edit_restarts_automatic_placement_trials(monkeypatch):
    from easygraph.gpu import _cooperative as backend
    from easygraph.gpu import _planner

    graph = eg.Graph()
    graph.add_edge("a", "b", weight=3)
    config = backend.Configuration(None, 64)
    config.devices = (0, 1)
    state = config.state(graph)
    inventory = SimpleNamespace(devices=[SimpleNamespace(id=d) for d in config.devices])
    monkeypatch.setattr(backend, "mygpu", lambda: inventory)

    def rank(profile, op, params, inventory, **options):
        candidates = (
            _planner.Candidate((0,), 1.0, "local", 64),
            _planner.Candidate((0, 1), 1.2, "host staging", 64),
        )
        return _planner.Recommendation(op, (0,), "model", profile, candidates)

    monkeypatch.setattr(_planner, "_rank", rank)
    params = dict(source="a", weight="weight")
    for _ in range(3):
        chosen, times = config.choose(state, "dijkstra", params)
        assert chosen == (0,)
        state.placement.observe(times, chosen, 0.012)
    assert config.choose(state, "dijkstra", params)[0] == (0, 1)
    graph["a"]["b"]["weight"] = 7
    state.refresh()
    assert not state.placement.records
    chosen, fresh = config.choose(state, "dijkstra", params)
    assert chosen == (0,) and fresh == {}
    state.placement.observe(fresh, chosen, 0.003)
    assert config.choose(state, "dijkstra", params)[1] == {(0,): [0.003]}


def test_preserve_integer_weights_on_cpu_before_and_after_edits(monkeypatch):
    from easygraph.gpu import _cooperative as backend

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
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
    monkeypatch.setattr(backend, "mygpu", lambda: SimpleNamespace(devices=()))
    try:
        eg.gpu.enable()
        assert eg.single_source_dijkstra(g, "a")["b"] == exact
        execution = eg.gpu.last_execution()
        assert execution["backend"] == "default"
        assert "FP64" in execution["reason"]
    finally:
        eg.gpu.disable()


def _mock_probe_runtime(monkeypatch, cp):
    from easygraph.gpu import _bundled_paths

    # Exercise arange without reusing a cached kernel or caching a mock miss.
    monkeypatch.setattr(_bundled_paths, "_load", lambda *_: None)
    monkeypatch.setitem(sys.modules, "cupy", cp)


def test_automatic_probe_skips_only_the_incompatible_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")  # Match the simulated runtime.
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
    _mock_probe_runtime(monkeypatch, cp)
    cfg = backend.Configuration(None, 128)
    assert cfg.probe() == (0, 1)
    assert not cfg.compatible((0,)) and cfg.devices == (1,)
    assert cfg.compatible((1,))
    one = backend.Configuration(None, 128, count=1)
    assert one.probe() == (0, 1)
    assert not one.compatible((0,)) and one.devices == (1,)
    assert one.compatible((1,))
    for fixed in (
        backend.Configuration(None, 128, count=2),
        backend.Configuration((0,), 128),
    ):
        with pytest.raises(RuntimeError, match="cannot run kernels"):
            fixed.compatible(fixed.probe())


def test_static_properties_reused_but_new_config_checks_cuda_again(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")  # Match the simulated runtime.
    from contextlib import nullcontext

    from easygraph.gpu import _cooperative as backend

    props, kernels = [], []

    def query(i):
        props.append(i)
        return {"major": 8, "minor": 9}

    runtime = SimpleNamespace(
        getDeviceCount=lambda: 2,
        getDeviceProperties=query,
        CUDARuntimeError=RuntimeError,
    )
    cp = SimpleNamespace(
        cuda=SimpleNamespace(runtime=runtime, Device=lambda _: nullcontext()),
        int32=np.int32,
        arange=lambda *a, **k: SimpleNamespace(get=lambda: kernels.append(True)),
    )
    _mock_probe_runtime(monkeypatch, cp)
    for devices in ((0,), (0, 1)):
        cfg = backend.Configuration(devices, 128)
        assert cfg.compatible(cfg.probe())
    assert props == [0, 1] and len(kernels) == 3
    backend.device_properties(cfg.pid + 1, 0, query)
    assert props == [0, 1, 0]

    def fail():
        raise RuntimeError("driver no longer usable")

    cp.arange = lambda *a, **k: SimpleNamespace(get=fail)
    cfg = backend.Configuration(None, 128)
    assert not cfg.compatible(cfg.probe()) and cfg.devices == (1,)
    runtime.getDeviceProperties = lambda i: {"major": 5}
    cp.arange = lambda *a, **k: pytest.fail("unsupported device")
    assert not cfg.compatible((1,)) and cfg.devices == ()


def test_cuda_compiler_probe_falls_back_only_for_automatic_placement(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # Match the simulated runtime.
    from contextlib import nullcontext

    from easygraph.gpu import _cooperative as backend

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
    _mock_probe_runtime(monkeypatch, cp)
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


@pytest.mark.parametrize("directed", [False, True])
def test_clustering_projection_counts_zero_weight_arcs_and_repeated_edits(
    directed, monkeypatch
):
    from scipy.sparse import csr_matrix

    from easygraph.gpu import _csr_metrics
    from easygraph.gpu._cooperative_topology import _clustering_view

    # Reciprocal arcs, triangles with two different centers, an isolate and
    # a self-loop whose cost defines the normalization, but not the degree.
    cost = np.array(
        [
            [64, 8, 1, 1, 0],
            [1, 0, 1, 0, 0],
            [0, 1, 0, 8, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    if not directed:
        cost = np.maximum(cost, cost.T)
    graph = eg.gpu.from_csr(csr_matrix(cost), directed=directed)
    state = PreparedGraph(graph, DeviceViews(0))
    topology = (cost != 0).astype(float)
    np.fill_diagonal(topology, 0)
    degree = topology.sum(1)
    if directed:
        degree += topology.sum(0)
        reciprocal = (topology * topology.T).sum(0)
        denom = 2 * (degree * (degree - 1) - 2 * reciprocal)
    else:
        denom = degree * (degree - 1)
    for value in [8, 0, 27]:
        graph.update_weights([(0, 1, value)])
        cost[0, 1] = value
        if not directed:
            cost[1, 0] = value
        expected = np.cbrt(cost / 64)
        np.fill_diagonal(expected, 0)
        if directed:
            expected = expected + expected.T
        ptr, col, data, scale = _clustering_view(state, "weight")
        view = csr_matrix((data, col, ptr), shape=cost.shape)
        assert view.has_canonical_format
        support = topology + topology.T if directed else topology
        assert view.nnz == np.count_nonzero(support)
        np.testing.assert_allclose(view.toarray(), expected)
        np.testing.assert_array_equal(scale, denom)
        mass = np.diag(expected @ expected @ expected)
        scores = np.divide(mass, denom, where=denom > 0, out=np.zeros(5))
        params = dict(weight="weight")
        with monkeypatch.context() as patch:
            for native in [True, False]:
                if not native:
                    patch.setattr(_csr_metrics, "_native", lambda: None)
                result = graph._cpu("lcc", params, False)
                np.testing.assert_allclose(list(result.values()), scores)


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


def test_output_budget_tracks_live_slices_and_recovers_after_allocation_failures(
    monkeypatch,
):
    import gc

    from easygraph.gpu import _cooperative_cuda as transfers

    def make_array(shape, dtype):
        return np.frombuffer(bytearray(128), dtype=dtype).reshape(shape)

    monkeypatch.setattr(transfers, "pinned_array", make_array)
    start = transfers._output_bytes
    monkeypatch.setattr(transfers, "_OUTPUT_BUDGET", start + 128)
    owner = transfers.output_array((4, 4), np.float64)
    view = owner[1:, 1::2]
    del owner
    gc.collect()
    with pytest.raises(MemoryError):
        transfers.output_array((1,), np.int32)
    del view
    gc.collect()
    assert transfers._output_bytes == start
    with pytest.raises(ValueError):
        transfers.output_array((4,), np.int32)
    assert transfers._output_bytes == start


@pytest.mark.gpu
def test_disjoint_downloads_keep_streams_and_fall_back_on_tight_budget(monkeypatch):
    from contextlib import ExitStack

    from easygraph.gpu import _cooperative_cuda as transfers

    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        count = 0
    if count < 2:
        pytest.skip("requires two visible CUDA devices")
    with ExitStack() as stack:
        shards = []
        expected = []
        streams = []
        for device in (1, 0):
            stack.enter_context(cp.cuda.Device(device))
            streams.append(stack.enter_context(cp.cuda.Stream(non_blocking=True)))
            size = 65538 + device
            shards.append((device, cp.arange(size, dtype=cp.int32) + 3 * device))
            expected.append(np.arange(size, dtype=np.int32) + 3 * device)
        for budget in (8 << 20, 280000, 0):
            monkeypatch.setattr(transfers, "_OUTPUT_BUDGET", budget)
            combined = transfers.gather_rows(shards)
            np.testing.assert_array_equal(combined, np.concatenate(expected))
            del combined
            parts = transfers.host_parts(shards)
            for i, (device, _) in enumerate(shards):
                np.testing.assert_array_equal(parts[i], expected[i])
                with cp.cuda.Device(device):
                    assert cp.cuda.get_current_stream().ptr == streams[i].ptr
            del parts
