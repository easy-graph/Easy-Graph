"""Target projections, signed edges and exact negative-cycle semantics."""

import pytest


def branching_graph(eg):
    g = eg.DiGraph()
    g.add_nodes_from(("s", "a", "b", "c", "d", "alone"))
    for u, v in (("s", "a"), ("s", "b"), ("a", "c"), ("c", "b"), ("b", "d")):
        g.add_edge(u, v, cost=1)
    return g


def test_cpu_bfs_stops_at_first_target(monkeypatch):
    import easygraph as eg

    from easygraph import gpu

    gpu.disable()
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = branching_graph(eg)
    assert eg.bfs(g, "s", target="a") == {"s": 0, "a": 1}
    assert eg.bfs(g, "s") == {"s": 0, "a": 1, "b": 1, "c": 2, "d": 2}


def test_full_rows_keep_source_and_discovery_order(monkeypatch):
    import numpy as np

    import easygraph as eg

    from easygraph.gpu import _cooperative as engine
    from easygraph.gpu import _cooperative_paths as paths

    graph = eg.DiGraph()
    graph.add_nodes_from(["leaf", "a", "b", 0, "alone"])
    graph.add_edges_from([(0, "b"), (0, "a"), ("a", "leaf"), ("b", "leaf")])
    source = np.int64(0)
    calls = []

    def probe(config):
        config.devices = (0,)
        return config.devices

    def completed(state, devices, weight, sources, *args, **kwargs):
        calls.append(sources)
        yield np.array([2, 1, 1, 0, np.inf], dtype="f4")

    monkeypatch.setattr(engine.Configuration, "probe", probe)
    monkeypatch.setattr(engine.Configuration, "compatible", lambda *args: True)
    monkeypatch.setattr(paths, "_distances", completed)
    with eg.gpu.use(devices=[0], cache_bytes=0):
        hops = eg.single_source_bfs(graph, source)
        costs = eg.multi_source_dijkstra(graph, [source, 0])[source]
    for row in (hops, costs):
        assert next(iter(row)) is source
        assert list(row.items()) == [(0, 0), ("b", 1), ("a", 1), ("leaf", 2)]
    assert type(hops["leaf"]) is int
    assert calls == [[3], [3]]


def test_reentrant_edit_cannot_publish_an_old_settlement_order():
    import numpy as np

    import easygraph as eg

    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph
    from easygraph.gpu._prepared_graph import _native
    from easygraph.utils.gpu_eggpu_backend import _ordered_path_mapping

    if not hasattr(getattr(_native(), "_CentralityRows", None), "path_order"):
        pytest.skip("requires native settlement order")
    graph = eg.DiGraph()
    graph.add_nodes_from(range(3))
    for u, v, w in [(0, 2, 5), (0, 1, 2), (1, 2, 2)]:
        graph.add_edge(u, v, cost=w)
    state = PreparedGraph(graph, None)
    state.csr("cost")

    class Source(int):
        def __hash__(self):
            graph[0][2]["cost"] = 2
            state.refresh()
            return 0

    request = RequestGraph(state, "cost")
    with pytest.raises(RuntimeError, match="Graph changed"):
        _ordered_path_mapping(request, Source(0), np.array([0, 2, 4]), "cost", start=0)
    assert not state._path_orders
    state.csr("cost")
    assert list(_ordered_path_mapping(state, 0, np.array([0, 2, 2]), "cost")) == [
        0,
        2,
        1,
    ]


def test_settlement_order_tracks_new_distances_aliases_and_graph_edits():
    import numpy as np

    import easygraph as eg

    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph
    from easygraph.utils.gpu_eggpu_backend import _ordered_path_mapping

    graph = eg.DiGraph()
    graph.add_nodes_from(range(5))
    for u, v, w in [(0, 2, 1), (0, 1, 1), (2, 3, 0), (1, 3, 0)]:
        graph.add_edge(u, v, cost=w)
    state = PreparedGraph(graph, None)

    def project(source, distances, key="cost"):
        state.refresh()
        state.csr(key)
        request = RequestGraph(state, key)
        return _ordered_path_mapping(
            request, source, np.array(distances, "f4"), key, integral=key is None
        )

    first = project(0, [0, 1, 1, 1, np.inf])
    expected = [(0, 0), (2, 1), (1, 1), (3, 1)]
    assert list(first.items()) == expected
    first.clear()
    alias = np.int64(0)
    again = project(alias, [0, 1, 1, 1, np.inf])
    assert next(iter(again)) is alias and list(again.items()) == expected
    assert type(again[3]) is float
    graph[0][2]["cost"] = 3
    after = project(0, [0, 1, 3, 1, np.inf])
    assert list(after.items()) == [(0, 0), (1, 1), (3, 1), (2, 3)]
    hops = project(0, [0, 1, 1, 2, np.inf], None)
    assert type(hops[3]) is int and list(hops) == [0, 2, 1, 3]
    graph.remove_edge(0, 2)
    graph.add_edge(0, 4, cost=0)
    assert list(project(0, [0, 1, np.inf, 1, 0])) == [0, 4, 1, 3]
    assert list(again.items()) == expected


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("neighbors", [(2, 1, 3), (1, 2, 3)])
def test_bulk_target_uses_loaded_snapshot(monkeypatch, weighted, neighbors):
    import json

    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np

    import easygraph as eg

    from easygraph.gpu import _cooperative_paths as paths
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_graph_from_csr_files"):
        pytest.skip("requires the native CSR file loader")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        np.array([0, 3, 3, 3, 3], "i4").tofile(root / "rows")
        np.array(neighbors, "i4").tofile(root / "cols")
        meta = dict(
            format="eggpu-csr-v1",
            node_labels="zero_based_contiguous",
            num_nodes=4,
            num_entries=3,
            directed=True,
            offsets_path="rows",
            indices_path="cols",
            offset_dtype="int32",
            index_dtype="int32",
        )
        if weighted:
            costs = {1: 2.5, 2: 9.0, 3: 0.0}
            np.array([costs[v] for v in neighbors]).tofile(root / "costs")
            meta.update(weights_path="costs", weight_key="cost", weight_dtype="float64")
        manifest = root / "graph.json"
        manifest.write_text(json.dumps(meta))
        graph = eg.read_eggpu_csr(manifest)

    def no_edge_list(graph):
        pytest.fail("A bulk path query materialized the public edge list")

    # Every destination is a leaf. The first CSR row gives the exact distances.
    def completed(state, devices, weight, *args, **kwargs):
        ptr, ids, values = state.csr(weight)
        assert ids.tolist() == [1, 2, 3]
        dist = np.full(state.n, np.inf)
        dist[0] = 0
        dist[ids[: ptr[1]]] = values[: ptr[1]]
        yield dist

    monkeypatch.setattr(type(graph), "edges", property(no_edge_list))
    monkeypatch.setattr(paths, "_distances", completed)
    state = PreparedGraph(graph, None)
    expected = [(0, 0), (2, 1), (1, 1)] if neighbors[0] == 2 else [(0, 0), (1, 1)]
    for op, key in (("bfs", None), ("dijkstra", "weight")):
        row = paths.run(op, RequestGraph(state, key), (0,), source=0, target=1)
        assert list(row.items()) == expected
    if weighted:
        rows = paths.run(
            "sssp",
            RequestGraph(state, "cost"),
            (0,),
            sources=[0],
            weight="cost",
            target=1,
        )
        assert list(rows[0].items()) == [(0, 0), (3, 0), (1, 2.5)]
        hops = paths.run("bfs", RequestGraph(state, None), (0,), source=0, target=1)
        assert list(hops.items()) == expected
        assert tuple(graph.adj[0]) == neighbors


@pytest.mark.parametrize(
    "neighbors, key", [((1, 2), None), ((2, 1), "weight"), ((1, 2), "cost")]
)
def test_bulk_dijkstra_reuses_matching_tuning(monkeypatch, neighbors, key, tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from easygraph import gpu
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _pipeline
    from easygraph.gpu import _planner
    from easygraph.gpu import _tuning
    from tests.gpu.test_gpuprofile import inventory

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_graph_from_csr_arrays"):
        pytest.skip("requires the native CSR loader")
    graph = cpp.cpp_graph_from_csr_arrays(
        np.array([0, 2, 2, 2], "i4"),
        np.array(neighbors, "i4"),
        directed=True,
    )
    clock = 0.0

    def timed(*args, **kwargs):
        nonlocal clock
        clock += 0.009 if _cooperative.current().requested == (0,) else 0.002
        return SimpleNamespace(steps=[SimpleNamespace(backend="cooperative")])

    for module in (_cooperative, _planner, _tuning):
        monkeypatch.setattr(module, "mygpu", inventory)
    options = {} if key is None else {"weight": np.str_(key)}
    settings = dict(source=0, counts=[1], search="all", warmup=1, repeats=1)
    with monkeypatch.context() as patch:
        patch.setattr(_tuning, "perf_counter", lambda: clock)
        patch.setattr(_pipeline, "run", timed)
        if key == "cost":
            gpu.tune(graph, "dijkstra", weight=None, **settings)
            separate = gpu.recommend(graph, "dijkstra", source=0, **options)
            assert all(c.measured_ms is None for c in separate.candidates)
        tuned = gpu.tune(
            graph, "dijkstra", save=tmp_path / "timing", **settings, **options
        )
    plan = gpu.recommend(graph, "dijkstra", source=0, **options)
    assert tuned.devices == plan.devices == (1,)
    assert (
        graph.run("dijkstra", source=0, dry_run=True, **options).devices == plan.devices
    )
    assert {c.devices: c.measured_ms for c in plan.candidates} == pytest.approx(
        {(0,): 9, (1,): 2}
    )
    duplicate = cpp.cpp_graph_from_csr_arrays(
        np.array([0, 2, 2, 2], "i4"),
        np.array(neighbors, "i4"),
        directed=True,
    )
    assert gpu.load_tuning(duplicate, tmp_path / "timing") == 2
    assert (
        gpu.recommend(duplicate, "dijkstra", source=0, **options).devices
        == plan.devices
    )


@pytest.mark.parametrize("numpy_key", [False, True])
def test_bulk_missing_weight_fits_unweighted_budget(monkeypatch, numpy_key):
    import numpy as np

    import easygraph as eg

    from easygraph.gpu import _cooperative as engine
    from easygraph.gpu import _cooperative_paths as paths

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_graph_from_csr_arrays"):
        pytest.skip("requires the native CSR loader")
    graph = cpp.cpp_graph_from_csr_arrays(
        np.array([0, 2, 2, 2], "i4"),
        np.array([2, 1], "i4"),
        weights=np.array([7.0, 2.0]),
        weight_key="cost",
        directed=True,
    )

    def inventory(size):
        card = eg.gpu.Device(
            0,
            "test",
            "",
            "",
            (8, 0),
            1,
            size,
            free_bytes=size,
            compute_processes=0,
            utilization=0,
            supported=True,
        )
        return eg.gpu.Inventory((card,), (), 1, "test", None, True)

    unit = eg.gpu.recommend(graph, "dijkstra", weight=None, snapshot=inventory(1 << 30))
    budget = inventory(unit.candidates[0].memory_per_device)
    missing = {"weight": np.str_("weight")} if numpy_key else {}
    cost = np.str_("cost") if numpy_key else "cost"
    assert eg.gpu.recommend(graph, "dijkstra", snapshot=budget, **missing).devices == (
        0,
    )
    assert not eg.gpu.recommend(graph, "dijkstra", weight=cost, snapshot=budget).devices

    calls = []

    def completed(state, devices, weight, *args, **kwargs):
        calls.append((devices, weight))
        yield np.array([0.0, 1.0, 1.0])

    with eg.gpu.use(count=1, cache_bytes=0):
        config = engine.current()
        config.devices = (0,)
        config.record_inventory(budget)
        monkeypatch.setattr(config, "probe", lambda: (0,))
        monkeypatch.setattr(config, "compatible", lambda devices: True)
        monkeypatch.setattr(paths, "_distances", completed)
        row = eg.single_source_dijkstra(graph, 0, target=1, **missing)
        assert calls == [((0,), None)]
        assert list(row.items()) == [(0, 0), (2, 1), (1, 1)]


def test_bulk_signed_paths_keep_incoming_costs(monkeypatch):
    import numpy as np

    from easygraph.gpu import _cooperative_paths as paths
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_graph_from_csr_arrays"):
        pytest.skip("requires the native CSR loader")
    graph = cpp.cpp_graph_from_csr_arrays(
        np.array([0, 2, 2, 3, 3], "i4"),
        np.array([2, 1, 1], "i4"),
        weights=np.array([3.0, 6.0, -4.0]),
        directed=True,
    )

    def completed(state, devices, weight, sources, detect_cycle, **kwargs):
        assert detect_cycle
        ptr, ids, costs = state.csr(weight, reverse=True)
        assert ptr.tolist() == [0, 0, 2, 3, 3]
        assert list(zip(ids, costs)) == [(0, 6), (2, -4), (0, 3)]
        yield np.array([0.0, -1.0, 3.0, np.inf])

    monkeypatch.setattr(paths, "_distances", completed)
    state = PreparedGraph(graph, None)
    ptr, ids, unit = state.csr(None, reverse=True)
    assert ptr.tolist() == [0, 0, 2, 3, 3] and ids.tolist() == [0, 2, 0]
    assert unit.tolist() == [1, 1, 1] and unit.strides == (0,)
    assert state.csr("missing", reverse=True)[1] is ids
    assert PreparedGraph(graph, None).csr(None, reverse=True)[1] is ids
    assert "transpose" not in vars(graph.adj)

    request = RequestGraph(state, "weight")
    with pytest.raises(ValueError, match="nonnegative"):
        paths.run("dijkstra", request, (0,), source=0, target=1)
    assert paths.run("bellman_ford", request, (0,), sources=[0], target=1) == {
        0: {1: -1}
    }
    assert graph.pred[1][2]["weight"] == -4
    assert state.csr(None, reverse=True)[1] is graph.pred.col


def test_weight_edit_reorders_ties_without_changing_distances():
    import numpy as np

    import easygraph as eg

    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.utils.gpu_eggpu_backend import _ordered_path_mapping

    graph = eg.DiGraph()
    graph.add_nodes_from(["tail", "late", "tie", 0, "early", "zero", "alone"])
    graph.add_weighted_edges_from(
        [
            (0, "late", 6),
            (0, "early", 1),
            (0, "tie", 2),
            ("early", "late", 1),
            ("tie", "tail", 0),
            ("late", "zero", 0),
        ]
    )
    state = PreparedGraph(graph, None)
    state.edges("weight")
    source = np.int64(0)
    values = np.array([2, 2, 2, 0, 1, 2, np.inf], dtype="f4")
    first = _ordered_path_mapping(state, source, values, "weight")
    graph[0]["late"]["weight"] = 2
    state.refresh()
    second = _ordered_path_mapping(state, source, values, "weight")
    assert first == second and list(first) == [
        0,
        "early",
        "tie",
        "late",
        "tail",
        "zero",
    ]
    assert list(second) == [0, "early", "late", "tie", "zero", "tail"]
    assert next(iter(second)) is source and type(second["zero"]) is float
    assert values.flags.writeable
    hops = np.array([2, 1, 1, 0, 1, 2, np.inf])
    result = _ordered_path_mapping(state, source, hops, None, integral=True)
    assert list(result) == [0, "late", "early", "tie", "zero", "tail"]
    assert type(result["zero"]) is int


@pytest.fixture(params=(1, 2))
def gpu_count(request):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < request.param:
            pytest.skip("CUDA device count too low")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable")
    return request.param


@pytest.mark.gpu
def test_gpu_paths_keep_frontier_order_and_target_scope(gpu_count):
    import easygraph as eg

    from easygraph import gpu

    g = branching_graph(eg)
    gpu.enable(devices=range(gpu_count))
    try:
        assert eg.bfs(g, "s", target="a") == {"s": 0, "a": 1}
        assert eg.bfs(g, "s") == {"s": 0, "a": 1, "b": 1, "c": 2, "d": 2}
        g["s"]["a"]["cost"] = 0.0
        g["a"]["c"]["cost"] = 0.0
        assert eg.single_source_dijkstra(g, "s", weight="cost", target="c") == {
            "s": 0,
            "a": 0,
            "c": 0,
        }
        assert eg.multi_source_bellman_ford(
            g, ["s", "alone"], weight="cost", target="a"
        ) == {"s": {"a": 0}, "alone": {"alone": 0}}
        g.add_edge("b", "s", cost=-2)
        assert eg.multi_source_bellman_ford(g, ["alone"], weight="cost") == {
            "alone": {"alone": 0}
        }
        from easygraph.utils.exception import EasyGraphError

        with pytest.raises(EasyGraphError, match="Negative weight cycle"):
            eg.multi_source_bellman_ford(g, ["s"], weight="cost", target="alone")
    finally:
        gpu.disable()


@pytest.mark.gpu
def test_batched_paths_preserve_precision_and_weight_epochs(gpu_count):
    import easygraph as eg

    from easygraph import gpu
    from easygraph.utils.exception import EasyGraphError
    from easygraph.utils.gpu_runtime import call_without_gpu

    graph = branching_graph(eg)
    sources = ["s", "alone", "a", "b", "s"]
    gpu.enable(devices=range(gpu_count))
    try:
        for weight in (1, 0.12345678901234567, (1 << 24) + 1):
            graph["s"]["a"]["cost"] = weight
            for function in (eg.multi_source_dijkstra, eg.multi_source_bellman_ford):
                expected = call_without_gpu(
                    lambda: function(graph, sources, weight="cost")
                )
                assert function(graph, sources, weight="cost") == expected
        graph.add_edge("b", "a", cost=-3)
        assert eg.multi_source_bellman_ford(graph, ["alone"], weight="cost") == {
            "alone": {"alone": 0}
        }
        with pytest.raises(EasyGraphError, match="Negative weight cycle"):
            eg.multi_source_bellman_ford(graph, ["alone", "s"], weight="cost")
    finally:
        gpu.disable()


@pytest.mark.gpu
def test_dijkstra_refreshes_shared_edge_weights(gpu_count):
    import easygraph as eg

    graph = eg.Graph()
    attrs = {}
    graph.edge_attr_dict_factory = lambda: attrs
    graph.add_edge(0, 1, weight=1)
    graph.add_edge(1, 2, weight=1)
    try:
        eg.gpu.enable(devices=range(gpu_count))
        first = eg.single_source_dijkstra(graph, 0)
        graph[0][1]["weight"] = 7
        second = eg.single_source_dijkstra(graph, 0)
        assert first == {0: 0, 1: 1, 2: 2}
        assert second == {0: 0, 1: 7, 2: 14}
        assert eg.gpu.last_execution()["backend"] == "cooperative"
    finally:
        eg.gpu.disable()


@pytest.mark.parametrize("insertion", [(1, 0), (0, 1)])
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("kind", ["Graph", "DiGraph"])
def test_equal_cost_reverse_arcs_keep_public_neighbor_order(insertion, custom, kind):
    import numpy as np

    import easygraph as eg

    from easygraph.functions._host_paths import _VIEW
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import _native
    from easygraph.utils.gpu_eggpu_backend import _ordered_path_mapping

    class Reverse(dict):
        def __iter__(self):
            return reversed(tuple(super().__iter__()))

        def items(self):
            return reversed(tuple(super().items()))

    graph = getattr(eg, kind)()
    if custom:
        graph.adjlist_inner_dict_factory = Reverse
    graph.add_nodes_from(range(40))
    # The two undirected insertions produce identical COO, but row 2 differs.
    for v in insertion:
        graph.add_edge(2, v, cost=3.0)
    for u in range(40):
        for v in range(u + 1, 40):
            if 2 not in (u, v):
                graph.add_edge(u, v, cost=3.0)
    state = PreparedGraph(graph, None)
    neighbors = tuple(graph.adj[2])
    tail = [v for v in graph.adj[neighbors[0]] if v > 2]
    for key, step in ((None, 1), ("cost", 3.0)):
        state.csr(key)
        source = np.int64(2)
        values = np.array([step, step, 0] + [2 * step] * 37)
        row = _ordered_path_mapping(state, source, values, key, integral=key is None)
        assert next(iter(row)) is source
        assert list(row) == [2, *neighbors, *tail]
        assert list(row.values()) == [0, step, step] + [2 * step] * 37
        if not custom and hasattr(_native(), "_GraphPathRows"):
            assert _VIEW not in graph.cache

    # A shallow adjacency copy still shares each row. A tracked edit must
    # discard the previous tie order even when all hop counts stay the same.
    neighbors_row = graph.adj.copy()[2]
    v = insertion[0]
    neighbors_row[v] = neighbors_row.pop(v)
    neighbors_row[v]["other"] = 1
    state.refresh()
    state.csr()
    hops = np.array([1, 1, 0] + [2] * 37)
    after = _ordered_path_mapping(state, 2, hops, None, integral=True)
    assert list(after) == [2, *reversed(neighbors), *tail]


@pytest.mark.parametrize("kind", ["Graph", "DiGraph"])
def test_weight_key_can_change_during_a_repeated_tie_query(kind, monkeypatch):
    import numpy as np

    import easygraph as eg

    from easygraph.gpu import _cooperative as engine
    from easygraph.gpu import _cooperative_paths as paths

    class Key(str):
        __hash__ = str.__hash__
        fail = False

        def __eq__(self, other):
            if self.fail:
                raise LookupError("live cost")
            return super().__eq__(other)

    key = Key("cost")
    graph = getattr(eg, kind)()
    graph.add_nodes_from(range(40))
    graph.add_edges_from((u, v) for u in range(40) for v in range(u + 1, 40))
    graph[0][1][key] = 2
    graph[0][2]["cost"] = 2
    repeat = False

    def completed(state, devices, weight, *args, **kwargs):
        state.csr(weight)
        key.fail = repeat  # Change at completion without a dictionary write.
        yield np.array([0, 2, 2] + [1] * 37)

    monkeypatch.setattr(paths, "_distances", completed)
    with eg.gpu.use(devices=[0], cache_bytes=0):
        config = engine.current()
        config.devices = (0,)
        monkeypatch.setattr(config, "probe", lambda: (0,))
        monkeypatch.setattr(config, "compatible", lambda devices: True)
        first = eg.single_source_dijkstra(graph, 0, weight="cost")
        assert list(first)[-2:] == [1, 2]
        repeat = True
        with pytest.raises(LookupError, match="live cost"):
            eg.single_source_dijkstra(graph, 0, weight="cost")


@pytest.mark.parametrize("kind", ["Graph", "DiGraph"])
@pytest.mark.parametrize("key", [None, "weight"])
def test_reinserting_edge_updates_equal_distance_order(kind, key):
    import numpy as np

    import easygraph as eg

    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.utils.gpu_eggpu_backend import _ordered_path_mapping

    graph = getattr(eg, kind)()
    graph.add_nodes_from(range(40))
    graph.add_edges_from(
        [(u, v) for u in range(40) for v in range(u + 1, 40)], weight=2
    )
    state = PreparedGraph(graph, None)
    values = np.array([0] + [1 if key is None else 2] * 39, dtype="f4")

    def project():
        state.refresh()
        state.csr(key)
        return _ordered_path_mapping(state, 0, values, key, integral=key is None)

    before = project()
    generation = graph._mutation_generation
    cached = state._path_orders.copy()
    data = dict(graph[0][1])
    assert data["weight"] == 2
    assert list(project()) == list(range(40))
    assert graph._mutation_generation == generation
    assert state._path_orders == cached

    graph.remove_edge(0, 1)
    graph.add_edges_from([(0, 1, data)])
    after = project()
    assert before == after
    assert list(before) == list(range(40))
    assert list(after) == [0, *range(2, 40), 1]
    assert graph[0][1] == data
    assert graph[0][1] is (graph.pred[1][0] if graph.is_directed() else graph[1][0])
