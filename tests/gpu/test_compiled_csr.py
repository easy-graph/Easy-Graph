"""Private compiled workflow admission, ownership and public result contracts."""

import sys

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _compact_workflow as compact
from easygraph.gpu import _cooperative as engine
from easygraph.gpu import _prepared_graph


def sample():
    return eg.gpu.from_csr(
        [0, 2, 3, 4, 4, 4],
        [1, 2, 2, 3],
        np.array([2, 5, 0, 255], dtype="u1"),
    )


def request(name, **kw):
    return (0, None, name, None, kw)


@pytest.fixture
def discoverable_cupy(monkeypatch):
    import importlib.util

    lookups = []
    original = importlib.util.find_spec

    def find(name, package=None):
        if name == "cupy":
            lookups.append(name)
            return object()
        return original(name, package)

    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", find)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    return lookups


def test_admit_only_matching_algorithms_and_numeric_domains():
    g = sample()
    jobs = [
        request("sssp", sources=(2,), weight="weight"),
        request("dijkstra", source=1, weight=None),
        request("pr", alpha=0.9, max_iter=7, tol=0.0001),
    ]
    args = compact._arguments(g, jobs)
    assert args == [
        ("sssp", {"source": 2, "weighted": True}),
        ("dijkstra", {"source": 1, "weighted": False}),
        ("pr", {"alpha": 0.9, "threshold": 0.0005, "limit": 7}),
    ]
    for blocked in (
        None,
        request("sssp", sources=(0, 1), weight="weight"),
        request("bfs", source=0, target=3),
        request("pr", weight="weight"),
        request("pr", alpha=0.9999999),
        request("pr", max_iter=50000),
        request("bc"),
    ):
        assert compact._arguments(g, jobs + [blocked]) is None
    g.update_weights([(0, 1, 0.125)])
    assert compact._arguments(g, jobs) is None
    assert compact._arguments(g, jobs[1:]) == args[1:]


def test_fresh_pipeline_retains_one_private_view(monkeypatch):
    g = sample()
    prepared = []

    class Fake:
        def __init__(self, device, row, col, weight, reverse):
            assert device == 1 and weight is g._weight and reverse
            prepared.append(device)
            self._device_allocation = (16384, 1024)

        def query(self, name, **kw):
            if name == "sssp":
                assert kw == {"source": 0, "weighted": True}
            value = np.zeros(len(g), dtype="i4" if name in ("bfs", "wcc") else "f8")
            return value, 7 if name == "pr" else 0

    native = SimpleNamespace(
        _CompactWorkflow=Fake, _compact_cooperative=lambda d: d == 1
    )
    device = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "mygpu", lambda: SimpleNamespace(devices=[device]))
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    actual = g.run("w1", devices=[1], source=0)
    assert (
        prepared == [1] and actual.cache["bytes"] == 1024 and actual.cache["hits"] == 7
    )
    assert all(s.solver == "compiled_csr" and s.devices == (1,) for s in actual.steps)
    assert [s.rank_sweeps for s in actual.steps if s.operation == "pr"] == [7, 7]
    assert actual.last("sssp").shape == (1, len(g))
    assert actual.last("bfs").shape == (len(g),)
    assert actual.steps[0].value is not actual.steps[4].value
    chosen = engine.Configuration((1,), None)
    jobs = [request("bfs", source=0)]
    execution = compact.select(engine, chosen, g, jobs)
    assert execution is not None
    g.update_weights([(0, 1, 9)])
    with pytest.raises(RuntimeError, match="changed"):
        execution.execute(0, 0)
    chosen.pool = (1,)
    assert compact.select(engine, chosen, g, jobs) is None
    chosen.pool = None
    device.free_bytes = 48 << 20
    assert compact.select(engine, chosen, g, jobs) is None
    device.free_bytes = 1 << 30
    native._compact_cooperative = lambda d: False
    assert compact.select(engine, chosen, g, jobs) is None
    assert prepared == [1]


@pytest.mark.parametrize(
    "devices,count,budget",
    [((0, 1, 2), None, None), (None, 2, None), ((0,), None, 0), (None, None, 1 << 30)],
)
def test_do_not_override_user_placement_and_limits(monkeypatch, devices, count, budget):
    graph = sample()
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(
        _prepared_graph, "_native", lambda: pytest.fail("unexpected backend")
    )
    monkeypatch.setattr(engine, "mygpu", lambda: pytest.fail("should not probe"))
    config = engine.Configuration(devices, budget, count)
    assert compact.select(engine, config, graph, [request("bfs", source=0)]) is None


@pytest.mark.parametrize("devices", [(0, 1), (1, 0)])
def test_retained_pair_requires_memory_and_per_device_accounting(
    monkeypatch, discoverable_cupy, devices
):
    from easygraph.gpu._upload import _snapshot_floor

    class Pair:
        _device_allocations = ((1024, 256), (2048, 256))

    graph = sample()
    jobs = [request("bfs", source=0)]
    floor = _snapshot_floor(graph, None, compact._arguments(graph, jobs))
    free = floor
    calls = []

    def probe(first, second, parallel=True):
        calls.append((first, second))
        return free

    def inventory():
        calls.append("inventory")
        return SimpleNamespace(
            devices=[
                SimpleNamespace(id=i, supported=True, free_bytes=(1 << 30) << i)
                for i in (0, 1)
            ]
        )

    native = SimpleNamespace(
        _CompactWorkflow=object,
        _compact_snapshot=object,
        _CompactPair=object,
        _compact_pair_bytes=probe,
    )
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    monkeypatch.setattr(engine, "mygpu", inventory)
    config = engine.Configuration(devices, None)

    # Older pairs cannot charge each replica to its device.
    assert compact.select(engine, config, graph, jobs) is None
    assert not calls
    native._CompactPair = Pair
    free = floor - 1
    assert compact.select(engine, config, graph, jobs) is None
    assert calls == [devices]
    assert discoverable_cupy == ["cupy"]
    free = floor
    execution = compact.select(engine, config, graph, jobs)
    assert execution.devices == devices and not execution.single_use
    assert calls == [devices, devices, "inventory"]
    assert config.cache.automatic_limits == {0: 1 << 28, 1: 1 << 29}

    # A sized cache does not certify that the next request still fits.
    free = floor - 1
    assert compact.select(engine, config, graph, jobs) is None
    assert calls == [devices, devices, "inventory", devices]


def test_compiled_column_binding_checks_geometry():
    native = _prepared_graph._native()
    if not hasattr(native, "_CompactWorkflow"):
        pytest.skip("Requires CUDA extension")
    ctor = native._CompactWorkflow
    row = np.array([0, 1, 2], "i4")
    col = np.array([1, 0], "i4")
    for bad_row, bad_col, weight in (
        (row.astype("i8"), col, None),
        (row, col[::-1], None),
        (np.array([0, 3, 2], "i4"), col, None),
        (np.array([0, 2, 2], "i4"), col, None),
        (row, np.array([1, -1], "i4"), None),
        (row, col, np.array([0], "u1")),
        (row, col, np.array([3.0, 4.0])),
    ):
        with pytest.raises(ValueError):
            ctor(0, bad_row, bad_col, weight, True)
    assert not native._compact_cooperative(-1)


def test_cached_host_topology_is_immutable_and_excluded_from_graph_copies(monkeypatch):
    import pickle

    from copy import copy

    memory = []

    class Topology:
        def __init__(self, row, col, incoming):
            self.incoming = incoming
            self.row, self.col = row.copy(), col.copy()

    class Reader:
        def __init__(self, device, topology, weight):
            self._device_allocation = (1024, 1024)
            memory.append((topology, None if weight is None else weight.copy()))

        def query(self, op, **kw):
            return np.zeros(5), 1

    device = SimpleNamespace(id=0, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "mygpu", lambda: SimpleNamespace(devices=[device]))
    monkeypatch.setattr(
        _prepared_graph,
        "_native",
        lambda: SimpleNamespace(
            _CompactTopology=Topology,
            _CompactWorkflow=Reader,
            _compact_cooperative=lambda device: True,
        ),
    )
    g = sample()
    g.run(["sssp"], source=1, devices=[0])
    g.update_weights([(0, 1, 7)])
    g.run(["sssp"], source=1, devices=[0])
    assert memory[0][0] is memory[1][0]
    assert memory[0][1][0] == 2 and memory[1][1][0] == 7
    g.run(["pr"], devices=[0])
    assert memory[2][0] is not memory[1][0] and memory[2][0].incoming
    g.run(["sssp"], source=1, devices=[0])
    assert memory[3][0] is memory[2][0]
    for restored in (copy(g), pickle.loads(pickle.dumps(g))):
        assert getattr(restored, "_compiled_topology", None) is None
        restored.update_weights([(0, 1, 1)])
        assert g._weight[0] == 7 and not restored._row.flags.writeable


def test_mutable_graph_selection_keeps_exact_weights_and_labels():
    g = eg.DiGraph()
    g.add_nodes_from(["source", ("nested", 3), 19, "isolated"])
    g.add_edge("source", ("nested", 3), weight=0)
    g.add_edge(("nested", 3), 19)
    g.add_edge(19, "source", weight=255)
    items = [request("sssp", sources=(("nested", 3),), weight="weight")]
    for cost in (255, 0.5, 256, -1):
        g[19]["source"]["weight"] = cost
        state = engine.Configuration((0,), None).state(g)
        params = compact._arguments(g, items, state.index)
        assert params == [("sssp", {"source": 1, "weighted": True})]
        columns = compact._columns(state, params)
        if cost == 255:
            offsets, targets, weights = columns
            np.testing.assert_array_equal(offsets, [0, 1, 2, 3, 3])
            np.testing.assert_array_equal(targets, [1, 2, 0])
            np.testing.assert_array_equal(weights, [0, 1, 255])
            assert weights.dtype == np.uint8
        else:
            assert columns is None
    assert (
        compact._arguments(g, [request("bfs", source="source", target=19)], state.index)
        is None
    )
    assert compact._arguments(g, [request("pr", n_workers=2)], state.index) is None


def test_shared_scope_columns_revalidate_weights_and_structure(monkeypatch):
    g = eg.DiGraph()
    g.add_nodes_from(["s", ("t", 9), 30])
    g.add_edge("s", ("t", 9), weight=7)
    g.add_edge(("t", 9), 30, weight=0)
    config = engine.Configuration((1,), None)
    state = config.state(g)
    requests = [request("sssp", sources=("s",), weight="weight")]
    topo = [request("bfs", source="s")]

    def cols(jobs):
        state.refresh()
        return compact._columns(state, compact._arguments(g, jobs, state.index))

    first = cols(requests)
    unweighted = cols(topo)
    with monkeypatch.context() as ctx:
        ctx.setattr(state, "csr", lambda *_: pytest.fail("already certified"))
        assert cols(requests) is first and cols(topo) is unweighted
        g["s"][("t", 9)]["other"] = 3
        assert cols(requests) is first
    g["s"][("t", 9)]["weight"] = 1.5
    assert cols(requests) is None and cols(topo) is unweighted
    g["s"][("t", 9)]["weight"] = 2
    updated = cols(requests)
    np.testing.assert_array_equal(first[2], [7, 0])
    np.testing.assert_array_equal(updated[2], [2, 0])
    g.add_edge(30, "s")
    assert cols(topo) is not unweighted
    np.testing.assert_array_equal(cols(requests)[2], [2, 0, 1])
    g.remove_edge(30, "s")
    g.remove_edge("s", ("t", 9))
    g.remove_edge(("t", 9), 30)
    for _ in range(2):
        state.refresh()
        params = compact._arguments(g, requests, state.index)
        assert compact._columns(state, params)[2] is None
        assert params[0][1]["weighted"] is False


def test_public_calls_and_run_reuse_the_same_scoped_layout_after_edit(monkeypatch):
    native = _prepared_graph._native()
    if native is None:
        pytest.skip("CPU snapshot extension required")
    uploads = []
    queries = []

    class Fake:
        def __init__(self, device, row, col, cost, reverse):
            assert device == 1 and not reverse
            self.weight = int(cost[0])
            uploads.append(self.weight)
            self._device_allocation = (16384 + len(uploads) * 4096, 1024)

        def query(self, op, **params):
            assert params["source"] == 1
            if op == "bfs":
                return np.array([1, 0, -1], dtype="i4"), 0
            assert op == "sssp" and params["weighted"]
            queries.append(self.weight)
            return np.array([self.weight, 0.0, np.inf]), 0

    card = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(engine, "mygpu", lambda: SimpleNamespace(devices=[card]))
    monkeypatch.setattr(native, "_CompactWorkflow", Fake, raising=False)
    monkeypatch.setattr(native, "_compact_cooperative", lambda d: d == 1, raising=False)
    monkeypatch.delattr(native, "_compact_free_bytes", raising=False)
    g, other = eg.DiGraph(), eg.DiGraph()
    for graph, cost in ((g, 5), (other, 11)):
        graph.add_nodes_from([(7, "end"), "start", 91])
        graph.add_edge("start", (7, "end"), weight=cost)
    with eg.gpu.use(devices=[1]):
        old = eg.single_source_dijkstra(g, "start")
        result = eg.gpu.run(g, "bfs", source="start", output="array")
        np.testing.assert_array_equal(result.last("bfs"), [1, 0, -1])
        assert result.steps[0].solver == "compiled_csr"
        source = np.str_("start")
        hops = eg.bfs(g, source)
        assert next(iter(hops)) is source
        assert list(hops.items()) == [("start", 0), ((7, "end"), 1)]
        assert list(old) == list(hops)
        assert uploads == [5]
        assert eg.single_source_dijkstra(other, "start")[(7, "end")] == 11
        assert eg.single_source_dijkstra(g, "start")[(7, "end")] == 5
        assert uploads == [5, 11]
        g["start"][(7, "end")]["weight"] = 2
        new = eg.multi_source_dijkstra(g, ["start"])["start"]
        assert eg.single_source_dijkstra(other, "start")[(7, "end")] == 11
        assert uploads == [5, 11, 2]
        assert queries == [5, 11, 5, 2, 11]
        assert old[(7, "end")] == 5 and new[(7, "end")] == 2


def test_owned_transition_matches_cpu_reference_after_mixed_cost_edits():
    # Empty rows, a zero-strength row and a hub larger than the edge window.
    row = np.array([0, 0, 3, 3, (1 << 20) + 11, (1 << 20) + 12], dtype=np.int32)
    data = (np.arange(row[-1]) % 256).astype(np.uint8)
    data[:3] = 0
    native = _prepared_graph._native()
    build = getattr(native, "_graph_byte_probabilities", None)
    if build is not None:
        coef, dangling = build(row, data)
        expected = data.astype(float)
        expected[3:-1] /= expected[3:-1].sum()
        expected[-1] = 1.0
        np.testing.assert_array_equal(coef, expected)
        np.testing.assert_array_equal(dangling, [True, True, True, False, False])
        data.fill(11)
        row.fill(0)
        np.testing.assert_array_equal(coef, expected)
        for bad in ([0, 2, 1], [0, -1, 1], [0, 0], [1, 1]):
            with pytest.raises(ValueError):
                build(np.array(bad, dtype="i4"), data[:1])
    g = sample()
    params = dict(weight="weight", max_iter=8, tol=0.0)
    # The general path preserves finite probabilities for tiny and huge costs.
    upper = np.finfo(float).max
    lower = np.nextafter(0.0, 1.0)
    for a, b, goal in [(upper, upper, (0.5, 0.5)), (lower, 0.0, (1.0, 0.0))]:
        g.update_weights([(0, 1, a), (0, 2, b)])
        coef, mask = g._probabilities(g._weight)
        np.testing.assert_array_equal(coef, [*goal, 0.0, 1.0])
        np.testing.assert_array_equal(mask, [False, True, False, True, True])
        result = g._cpu("pr", params, dense=True)
        assert np.isfinite(result).all() and abs(result.sum() - 1) < 1e-12


@pytest.mark.parametrize("raw", [False, True])
def test_current_device_shortcut_and_fallback(monkeypatch, discoverable_cupy, raw):
    import importlib.util

    from easygraph.gpu._upload import _Upload

    calls = []
    available = [1 << 30]
    native = SimpleNamespace(
        _CompactWorkflow=object,
        _compact_snapshot=object,
        _compact_cooperative=lambda d: d == 1,
        _compact_free_bytes=lambda d: (calls.append(d), available[0])[1],
    )
    device = SimpleNamespace(id=1, supported=True, free_bytes=1 << 30)
    inventory = SimpleNamespace(devices=[device])
    monkeypatch.setattr(
        engine, "mygpu", lambda: (calls.append("inventory"), inventory)[1]
    )
    monkeypatch.setattr(_prepared_graph, "_native", lambda: native)
    lookups = discoverable_cupy
    now = [1.0]
    monkeypatch.setattr(compact, "perf_counter", lambda: now[0])
    # The inventory and the package lookup have independent expiry clocks.
    monkeypatch.setattr(engine, "perf_counter", lambda: now[0] + 100)
    g = sample()
    graph = _Upload(g._row, g._col, g._weight, True) if raw else g
    jobs = [request("bfs", source=0)]

    def select(active):
        if raw:
            return graph.execution(engine, active, jobs, True, 1)
        return compact.select(engine, active, graph, jobs)

    active = engine.Configuration((1,), None)
    assert select(active).devices == (1,)
    assert active.inventory is None
    available[0] = 1 << 20
    assert select(active) is None
    assert lookups == ["cupy"]
    now[0] += 3.1
    # Zero means unavailable, e.g. an explicit device other than current.
    available[0] = 0
    assert select(active).devices == (1,)
    assert calls == [1, 1, 1, "inventory"]
    assert lookups == ["cupy"] * 2
    available[0] = 1 << 30
    assert select(active).devices == (1,)
    assert calls == [1, 1, 1, "inventory"]
    now[0] += 2.99
    assert not active.inventory_due()
    now[0] += 0.02
    assert active.inventory_due()
    # This single-device extension cannot serve a pair or override pool or budget limits.
    active.pool = (0, 1)
    assert select(active) is None
    assert select(engine.Configuration((0, 1), None)) is None
    assert select(engine.Configuration((1,), 1 << 20)) is None
    assert calls == [1, 1, 1, "inventory"]
    monkeypatch.setattr(importlib.util, "find_spec", lambda k: None)
    assert select(engine.Configuration((1,), None)).devices == (1,)
    assert calls[-1] == "inventory" and len(calls) == 5


def test_compact_placement_reuses_the_profile_until_the_topology_changes(monkeypatch):
    from easygraph.gpu import _planner

    g = eg.Graph()
    g.add_edge("a", "b", weight=2)
    active = engine.Configuration(None, None)
    state = active.state(g)
    active.inventory = 0
    seen = []

    def choose(profile, op, params, inventory, **kw):
        seen.append(profile)
        return SimpleNamespace(count=1, devices=(inventory,), reason=op)

    monkeypatch.setattr(_planner, "_rank", choose)
    jobs = [request("bfs", source="a")]

    def suggest():
        state.refresh()
        return compact._recommend(g, jobs, active, False, state, state.generation)[0]

    assert suggest() == (0,)
    active.inventory = 1
    assert suggest() == (1,)
    assert seen[0] is seen[1]
    g.add_edge("a", "c")
    with pytest.raises(RuntimeError, match="changed"):
        compact._recommend(g, jobs, active, False, state, state.generation)
    assert suggest() == (1,)
    assert seen[2].nodes == 3 and seen[2].edges == 2
    assert seen[0].nodes == 2 and seen[0].edges == 1


def test_compact_core_requires_the_current_native_method(monkeypatch):
    g = sample()
    jobs = [request("kcore")]
    active = engine.Configuration((0,), None)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(engine, "cuda_devices_hidden", lambda: False)
    monkeypatch.setattr(
        _prepared_graph, "_native", lambda: SimpleNamespace(_CompactWorkflow=object)
    )
    assert compact.select(engine, active, g, jobs) is None
    assert compact._arguments(g, jobs) == [("kcore", {"directed": True})]
    assert compact._arguments(g, [request("kcore", weighted=True)]) is None
