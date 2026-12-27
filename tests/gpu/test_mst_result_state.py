"""MST result factories and mutable output attributes, without GPU execution."""
import copy
import importlib
import pickle
import sys

from collections import OrderedDict
from collections import UserDict
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.classes._state_tracking import subscribe
from easygraph.utils import gpu_eggpu_backend as backend


mst = importlib.import_module("easygraph.functions.path.mst")


class ValidatedAttrs(dict):
    def __init__(self):
        super().__init__(factory_marker="kept")

    def __setitem__(self, key, value):
        if key == "cost" and value < 0:
            raise ValueError("negative cost")
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


class FactoryGraph(eg.Graph):
    edge_attr_dict_factory = ValidatedAttrs


def source_graph(factory=dict, graph_type=eg.Graph):
    graph = graph_type()
    if graph_type is not FactoryGraph:
        graph.edge_attr_dict_factory = factory
    graph.add_nodes_from(["a", "b", "c", "isolated"])
    for u, v, w in [("a", "b", 1.5), ("a", "c", 4.75), ("b", "c", 2.25)]:
        graph.add_edge(u, v, cost=w, metadata="edge")
    return graph


def assert_mutation_contract(tree, source, base):
    edges = tree.edges
    u, v, attrs = edges[0]
    assert isinstance(attrs, base)
    assert attrs is tree[u][v]
    if tree.is_directed():
        assert attrs is tree._pred[v][u]
    else:
        assert attrs is tree[v][u]
    source_before = source._mutation_generation
    before = tree._mutation_generation
    seen = []

    def observe(graph, generation, mapping, keys):
        if mapping is not None:
            seen.append((graph, generation, mapping, keys))

    unsubscribe = subscribe(tree, observe)
    tree.cache["__eggpu_prepared_weight"] = object()
    old = attrs["cost"]
    attrs["cost"] = old + 0.5
    assert tree._mutation_generation == before + 1
    assert source._mutation_generation == source_before
    assert "__eggpu_prepared_weight" not in tree.cache
    assert len(seen) == 1 and seen[0][0] is tree and seen[0][2] is attrs
    # UserDict's custom lookup follows the existing conservative edge-scope
    # contract; ordinary dict lookup can identify the changed attribute.
    assert seen[0][3] == (None if base is UserDict else frozenset({"cost"}))
    assert tree[u][v]["cost"] == old + 0.5
    assert len(tree.edges) == len(edges) and list(tree.nodes) == [
        "a",
        "b",
        "c",
        "isolated",
    ]
    unsubscribe()
    if base is ValidatedAttrs:
        generation = tree._mutation_generation
        with pytest.raises(ValueError, match="negative cost"):
            attrs["cost"] = -1
        assert tree._mutation_generation == generation


@pytest.mark.parametrize("factory", [dict, OrderedDict, UserDict, ValidatedAttrs])
@pytest.mark.parametrize("maximum", [False, True])
@pytest.mark.parametrize(
    "graph_type,algorithm",
    [(eg.Graph, "kruskal"), (eg.Graph, "prim"), (eg.DiGraph, "kruskal")],
)
def test_cpu_tree_factory_mutation_and_reference(
    monkeypatch, factory, graph_type, maximum, algorithm
):
    nx = pytest.importorskip("networkx")
    monkeypatch.setattr(mst, "gpu_runtime_enabled", lambda: False)
    graph = source_graph(factory, graph_type)
    function = eg.maximum_spanning_tree if maximum else eg.minimum_spanning_tree
    tree = function(graph, weight="cost", algorithm=algorithm)
    oracle = nx.Graph()
    oracle.add_nodes_from(graph.nodes)
    for u, v, attrs in graph.edges:
        oracle.add_edge(u, v, **dict(attrs))
    expected = (nx.maximum_spanning_tree if maximum else nx.minimum_spanning_tree)(
        oracle, weight="cost", algorithm=algorithm
    )
    assert {frozenset((u, v)) for u, v, _ in tree.edges} == {
        frozenset(e) for e in expected.edges
    }
    assert sum(attrs["cost"] for _, _, attrs in tree.edges) == sum(
        d["cost"] for _, _, d in expected.edges(data=True)
    )
    assert isinstance(tree, graph_type)
    assert_mutation_contract(tree, graph, factory)


@pytest.mark.parametrize("factory", [dict, OrderedDict, UserDict, ValidatedAttrs])
@pytest.mark.parametrize(
    "route",
    ["dispatch_fast", "dispatch_directed_fallback", "backend_fallback", "native_lazy"],
)
def test_cpu_mocked_gpu_result_routes(monkeypatch, factory, route):
    graph = source_graph(
        factory, eg.DiGraph if route == "dispatch_directed_fallback" else eg.Graph
    )
    edges = [("a", "b", 1.5), ("b", "c", 2.25)]
    prepared = {
        "nodes": list(graph.nodes),
        "directed": graph.is_directed(),
        "stamp": (False, 4, 3, 0),
    }
    monkeypatch.setattr(mst, "gpu_runtime_enabled", lambda: True)
    monkeypatch.setattr(backend, "eggpu_backend_enabled", lambda: True)
    monkeypatch.setattr(backend, "minimum_spanning_tree_edges", lambda G, weight: edges)
    monkeypatch.setattr(backend, "_graph_context", lambda G: prepared)
    if route.startswith("dispatch_"):
        monkeypatch.setattr(backend, "minimum_spanning_tree", lambda *a, **k: None)
        tree = mst._minimum_spanning_tree_gpu_runtime_dispatch(graph, weight="cost")
    elif route == "backend_fallback":
        monkeypatch.setattr(backend, "_cpp_gpu_mst_tree", lambda *a, **k: None)
        tree = backend.minimum_spanning_tree(graph, weight="cost")
    else:
        lazy = lazy_tree(factory=dict)
        monkeypatch.setattr(backend, "_get_cached_cpp_graph", lambda *a, **k: object())
        monkeypatch.setitem(
            sys.modules,
            "cpp_easygraph",
            SimpleNamespace(
                cpp_gpu_mst_tree=lambda *a, **k: {"tree": lazy, "kernel_seconds": 0.0}
            ),
        )
        tree = backend.minimum_spanning_tree(graph, weight="cost")
        assert tree is lazy
    assert [(u, v, d["cost"]) for u, v, d in tree.edges] == edges
    assert_mutation_contract(tree, graph, factory)


@pytest.mark.parametrize("factory", [dict, ValidatedAttrs])
@pytest.mark.parametrize("payload", ["_lazy_edge_arrays", "_lazy_edges", "eager"])
def test_public_tree_preserves_native_selection_and_attributes(
    monkeypatch, factory, payload
):
    graph = source_graph(factory)
    graph.name = "triangle"
    graph.nodes["isolated"]["color"] = "red"
    del graph["b"]["c"]["cost"]
    # The backend can choose a different edge on a tie and use its own row order.
    graph["a"]["c"]["cost"] = graph["a"]["b"]["cost"]
    native = eg.Graph()
    native.add_nodes_from(["c", "a", "b", "isolated"])
    if payload == "_lazy_edge_arrays":
        data = (
            np.array([0, 0], np.int32),
            np.array([1, 2], np.int32),
            np.array([1.5, 1.0]),
            "cost",
        )
    else:
        data = [("c", "a", {"cost": 1.5}), ("c", "b", {"cost": 1.0})]
    if payload == "eager":
        native.add_edges_from(data)
    else:
        native.cache[payload] = data
    monkeypatch.setattr(mst, "gpu_runtime_enabled", lambda: True)
    monkeypatch.setattr(backend, "eggpu_backend_enabled", lambda: True)
    monkeypatch.setattr(backend, "_get_cached_cpp_graph", lambda *a, **k: object())
    monkeypatch.setitem(
        sys.modules,
        "cpp_easygraph",
        SimpleNamespace(
            cpp_gpu_mst_tree=lambda *a, **k: {"tree": native, "kernel_seconds": 0.0}
        ),
    )

    tree = eg.minimum_spanning_tree(graph, weight="cost")
    assert tree.name == "triangle"
    assert tree.nodes["isolated"] == {"color": "red"} and not tree["isolated"]
    assert [(u, v) for u, v, _ in tree.edges] == [("a", "c"), ("b", "c")]
    for u, v, attrs in tree.edges:
        assert attrs == graph[u][v] and attrs is not graph[u][v]
    assert_mutation_contract(tree, graph, factory)
    if payload != "eager":
        assert native.cache.get(payload) is data


def lazy_tree(factory=dict, payload="arrays"):
    tree = eg.Graph()
    tree.edge_attr_dict_factory = factory
    tree.add_nodes_from(["a", "b", "c", "isolated"])
    if payload == "arrays":
        tree.cache["_lazy_edge_arrays"] = (
            np.array([0, 1], np.int32),
            np.array([1, 2], np.int32),
            np.array([1.5, 2.25]),
            "cost",
        )
    else:
        tree.cache["_lazy_edges"] = [
            ("a", "b", {"cost": 1.5}),
            ("b", "c", {"cost": 2.25}),
        ]
    return tree


@pytest.mark.parametrize("factory", [dict, OrderedDict, UserDict, ValidatedAttrs])
@pytest.mark.parametrize("payload", ["arrays", "edge_list"])
@pytest.mark.parametrize(
    "restore", ["edges_first", "adj_first", "copy", "deepcopy", "pickle"]
)
def test_lazy_result_public_mapping_identity_and_restore(factory, payload, restore):
    original = lazy_tree(factory, payload)
    if restore == "copy":
        tree = copy.copy(original)
    elif restore == "deepcopy":
        tree = copy.deepcopy(original)
    elif restore == "pickle":
        tree = pickle.loads(pickle.dumps(original))
    else:
        tree = original
    if restore == "adj_first":
        assert tree["a"]["b"]["cost"] == 1.5
    assert [(u, v, d["cost"]) for u, v, d in tree.edges] == [
        ("a", "b", 1.5),
        ("b", "c", 2.25),
    ]
    assert len(tree.adj["isolated"]) == 0
    # For an un-copied tree use a separate source to test mutation ownership.
    source = original if tree is not original else eg.Graph()
    assert_mutation_contract(tree, source, factory)
    if tree is not original:
        assert original["a"]["b"]["cost"] == 1.5


def test_class_factory_is_preserved_by_cpu_and_fast_tree(monkeypatch):
    graph = source_graph(graph_type=FactoryGraph)
    monkeypatch.setattr(mst, "gpu_runtime_enabled", lambda: False)
    cpu = eg.minimum_spanning_tree(graph, weight="cost")
    fast = FactoryGraph()
    assert mst._populate_mst_tree_fast(
        fast, graph, [("a", "b", 1.5), ("b", "c", 2.25)], weight="cost"
    )
    for tree in (cpu, fast):
        assert_mutation_contract(tree, graph, ValidatedAttrs)


@pytest.mark.parametrize("factory", [dict, UserDict, ValidatedAttrs])
@pytest.mark.parametrize("payload", ["arrays", "edge_list"])
def test_edit_returned_lazy_edge_before_any_adjacency_access(factory, payload):
    tree = lazy_tree(factory, payload)
    edges = tree.edges
    before = tree._mutation_generation
    data = edges[0][2]
    data["cost"] = 9.125
    assert tree._mutation_generation == before + 1
    assert tree["a"]["b"] is data and tree["b"]["a"] is data
    assert tree["a"]["b"]["cost"] == 9.125
    assert [(u, v, d["cost"]) for u, v, d in tree.edges] == [
        ("a", "b", 9.125),
        ("b", "c", 2.25),
    ]


def test_forest_reuses_topology_but_snapshots_live_node_attributes():
    from easygraph.gpu._cooperative_topology import _materialize
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import _native

    graph = source_graph()
    graph.name = "before"
    graph.add_nodes_from(range(256))
    state = PreparedGraph(graph, None)
    u, v, costs = state.edges("cost", ordered=True)
    selected = np.argsort(costs)[:2]
    first = _materialize(state, u, v, selected)
    assert [(a, b) for a, b, _ in first.edges] == [("a", "b"), ("b", "c")]
    native = _native()
    if hasattr(native, "_graph_forest_edges") and hasattr(
        native, "_graph_unpack_forest"
    ):
        # Reading just the edges should not allocate adjacency rows for all isolates.
        assert "_adj" not in vars(first)

    graph.name = "after"
    graph.nodes[255]["color"] = "red"
    state.refresh()
    second = _materialize(state, u, v, selected)
    graph.nodes[255]["color"] = "blue"
    assert first.name == "before" and first.nodes[255] == {}
    assert second.name == "after" and second.nodes[255] == {"color": "red"}
    assert second.edges == first.edges
    if hasattr(native, "_graph_forest_node_rows"):
        assert "_adj" not in vars(first) and "_adj" not in vars(second)
    nodes = second.nodes
    nodes[255]["color"] = "green"
    edges = second.edges
    data = edges[0][2]
    edges.clear()
    data["cost"] = 9
    assert len(second.edges) == 2 and second.edges[0][2] is data
    second.add_edge("c", "new")
    assert list(second["c"]) == ["b", "new"] and not second[255]
    assert second["a"]["b"] is second["b"]["a"] is data
    assert second.nodes is nodes and nodes[255] == {"color": "green"}
    assert graph.nodes[255] == {"color": "blue"}
    assert first["a"]["b"]["cost"] == graph["a"]["b"]["cost"] == 1.5


def _selected_tree(graph):
    from easygraph.gpu._cooperative_topology import _materialize
    from easygraph.gpu._prepared_graph import PreparedGraph

    state = PreparedGraph(graph, None)
    u, v, costs = state.edges("cost", ordered=True)
    return _materialize(state, u, v, np.argsort(costs)[:2])


@pytest.mark.parametrize("extra", [0, 256])
def test_node_attribute_exception_is_not_retried(extra):
    calls = []

    class FailOnce(dict):
        def __bool__(self):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("node callback")
            return False

    graph = source_graph()
    graph.add_nodes_from(range(extra))
    graph.nodes["isolated"] = FailOnce()
    with pytest.raises(ValueError, match="node callback"):
        _selected_tree(graph)
    assert len(calls) == 1


def test_graph_mapping_runs_before_live_node_copy():
    graph = source_graph()
    graph.add_nodes_from(range(256))
    calls = []

    class Metadata(UserDict):
        def keys(self):
            calls.append(1)
            graph.nodes["isolated"]["value"] = calls
            return super().keys()

    graph.graph = Metadata(name="edited")
    tree = _selected_tree(graph)
    assert tree.name == "edited" and calls == [1]
    assert tree.nodes["isolated"]["value"] is calls
    assert tree.nodes["isolated"] is not graph.nodes["isolated"]


def test_colliding_attribute_keys_follow_dict_update():
    calls = []

    class Key:
        def __hash__(self):
            return 7

        def __eq__(self, other):
            calls.append(1)
            return self is other

    graph = source_graph()
    graph.add_nodes_from(range(256))
    attrs = graph.nodes["isolated"] = {Key(): 1, "remove": 2, Key(): 3}
    del attrs["remove"]  # Copy and update can use different dictionary layouts.
    calls.clear()
    expected = {}
    expected.update(attrs)
    comparisons = calls.copy()
    calls.clear()
    tree = _selected_tree(graph)
    assert calls == comparisons
    assert list(tree.nodes["isolated"].items()) == list(expected.items())


def test_custom_empty_mapping_keeps_packed_edges_and_counts():
    from easygraph.gpu._prepared_graph import _native

    graph = source_graph()
    graph.add_nodes_from(range(256))
    graph.nodes["isolated"] = OrderedDict()
    tree = _selected_tree(graph)
    assert len(tree) == tree.order() == tree.number_of_nodes() == len(graph)
    assert "isolated" in tree and tree.size() == tree.number_of_edges() == 2
    split = hasattr(_native(), "_graph_forest_node_rows")
    if split:
        assert "_adj" not in vars(tree)
    assert tree.nodes["isolated"] == {}
    assert [d["cost"] for _, _, d in tree.edges] == [1.5, 2.25]
    if split:
        assert "_adj" not in vars(tree)
    tree.remove_edge("a", "b")
    assert tree.size() == 1 and not tree["isolated"]


@pytest.mark.parametrize(
    "restore", [copy.copy, copy.deepcopy, lambda t: pickle.loads(pickle.dumps(t))]
)
def test_copy_after_reading_forest_nodes(restore):
    graph = source_graph()
    graph.add_nodes_from(range(256))
    tree = _selected_tree(graph)
    tree.nodes[255]["color"] = "green"
    clone = restore(tree)
    assert clone.nodes == tree.nodes and clone.nodes[255] is not tree.nodes[255]
    assert clone["a"]["b"] is clone["b"]["a"] is clone.edges[0][2]
    before = tree._mutation_generation
    clone["a"]["b"]["cost"] = 10
    assert tree._mutation_generation == before and tree.edges[0][2]["cost"] == 1.5


@pytest.fixture
def cooperative_mst(monkeypatch):
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _forest

    # Exercise the public dispatcher, real host preparation and result builder.
    with _cooperative.use(devices=(0,), cache_bytes=0):
        config = _cooperative.current()
        config.devices = (0,)
        monkeypatch.setattr(config, "probe", lambda: config.devices)
        monkeypatch.setattr(config, "compatible", lambda devices: True)
        monkeypatch.setattr(_forest, "run", lambda *args: np.array([0, 1]))
        yield


@pytest.mark.parametrize("entry", ["direct", "graph", "workflow"])
def test_public_mst_propagates_callback_once(cooperative_mst, entry):
    from easygraph.gpu._cooperative_cuda import UnsupportedInput

    calls = []
    error = UnsupportedInput("user attribute")

    class FailOnce(dict):
        def __bool__(self):
            calls.append(1)
            if len(calls) == 1:
                raise error
            return False

    graph = source_graph()
    graph.add_nodes_from(range(256))
    graph.nodes["isolated"] = FailOnce()
    with pytest.raises(UnsupportedInput) as caught:
        if entry == "direct":
            eg.minimum_spanning_tree(graph)
        elif entry == "graph":
            graph.run("mst")
        else:
            eg.gpu.run(graph, "mst")
    assert caught.value is error and calls == [1]


def test_public_mst_preserves_exact_cpu_fallback(cooperative_mst):
    graph = eg.Graph()
    graph.add_edge("left", "right", weight=2**60 + 1)
    tree = eg.minimum_spanning_tree(graph)
    assert tree["left"]["right"]["weight"] == 2**60 + 1
    assert eg.gpu.last_execution()["backend"] == "default"


def test_public_mst_propagates_weight_lookup_once(cooperative_mst):
    from easygraph.gpu._cooperative_cuda import UnsupportedInput

    calls = []
    error = UnsupportedInput("user cost lookup")

    class Costs(dict):
        def get(self, key, default=None):
            if key == "cost":
                calls.append(key)
                if len(calls) == 1:
                    raise error
            return super().get(key, default)

    graph = source_graph(Costs)
    with pytest.raises(UnsupportedInput) as caught:
        eg.minimum_spanning_tree(graph, weight="cost")
    assert caught.value is error and calls == ["cost"]


@pytest.mark.parametrize("entry", ["direct", "graph", "workflow"])
def test_mst_uses_one_cost_observation_per_request(cooperative_mst, entry):
    calls = []

    class Costs(dict):
        def get(self, key, default=None):
            if key == "weight" and self["weight"] == 9:
                calls.append(1)
                return 1 if len(calls) == 2 else 9
            return super().get(key, default)

    graph = eg.Graph()
    graph.edge_attr_dict_factory = Costs
    graph.add_weighted_edges_from([(0, 1, 9), (0, 2, 4), (1, 2, 2)])
    for i in range(4):
        if entry == "direct":
            tree = eg.minimum_spanning_tree(graph)
        elif entry == "graph":
            tree = graph.run("mst").last("mst")
        else:
            tree = eg.gpu.run(graph, "mst").last("mst")
        assert tree.has_edge(0, 1) == (i == 1)
        assert tree.has_edge(1, 2)
        assert len(calls) == i + 1


def test_mst_subclass_can_change_view_without_editing_adjacency(cooperative_mst):
    class Custom(eg.Graph):
        price = 10

        @property
        def edges(self):
            return [
                (u, v, dict(d, weight=self.price)) if {u, v} == {0, 1} else (u, v, d)
                for u, v, d in super().edges
            ]

    graph = Custom()
    graph.add_weighted_edges_from([(0, 1, 1), (0, 2, 2), (1, 2, 3)])
    for price in (10, 0, 10):
        graph.price = price
        tree = eg.minimum_spanning_tree(graph)
        assert tree.has_edge(0, 1) == (price == 0)
        assert tree.has_edge(0, 2)
        prim = eg.minimum_spanning_tree(graph, algorithm="prim")
        assert prim.has_edge(0, 1) and prim[0][1]["weight"] == 1


def test_prim_respects_custom_adjacency_independent_of_edges(cooperative_mst):
    class Custom(eg.Graph):
        @property
        def adj(self):
            rows = {u: dict(row) for u, row in self._adj.items()}
            rows[0][1] = rows[1][0] = {"weight": 10}
            return rows

    graph = Custom()
    graph.add_weighted_edges_from([(0, 1, 1), (0, 2, 2), (1, 2, 3)])
    assert eg.single_source_dijkstra(graph, 0)[1] == 5
    for algorithm in ("kruskal", "prim", "kruskal"):
        tree = eg.minimum_spanning_tree(graph, algorithm=algorithm)
        assert tree.has_edge(0, 1) == (algorithm == "kruskal")
        assert tree.has_edge(1, 2) == (algorithm == "prim")
        assert tree.has_edge(0, 2)
