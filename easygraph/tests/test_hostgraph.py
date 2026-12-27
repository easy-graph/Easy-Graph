"""Host graph ownership, first reads and mutation visibility."""

import pickle

from collections import OrderedDict
from collections import defaultdict

import numpy as np
import pytest

import easygraph as eg

from easygraph.classes._state_tracking import subscribe
from easygraph.utils import gpu_eggpu_backend as backend


def array_tree():
    tree = eg.Graph()
    tree._node = {u: {} for u in ("a", 7, "c", "isolated")}
    tree._id = 4
    tree.cache = {
        "_lazy_edge_arrays": (
            np.array([1, 0], "i4"),
            np.array([2, 1], "i4"),
            np.array([3.0, 2.0]),
            "cost",
        )
    }
    return tree


def test_first_tree_traversal_includes_both_arcs_and_isolates():
    # The native path adapter counts slots before it decides to run a solver.
    assert backend._graph_stamp(array_tree())[1:3] == (4, 4)
    assert eg.single_source_bfs(array_tree(), "a") == {"a": 0, 7: 1, "c": 2}
    assert eg.single_source_dijkstra(array_tree(), "a", "cost") == {
        "a": 0,
        7: 2,
        "c": 5,
    }
    directed = array_tree().to_directed()
    assert list(directed) == ["a", 7, "c", "isolated"]
    assert [(u, v, d["cost"]) for u, v, d in directed.edges] == [
        ("a", 7, 2),
        (7, "c", 3),
        (7, "a", 2),
        ("c", 7, 3),
    ]


def test_compact_tree_can_retry_decode_and_factory_failure(monkeypatch):
    tree = array_tree()
    tree._node = {}
    backend._restore_bulk_mst_tree_contract(tree, {"bulk_csr": True, "nodes": range(4)})
    tree.nodes[3]["tag"] = "kept"
    tree = pickle.loads(pickle.dumps(tree))
    assert tree.nodes[3]["tag"] == "kept"
    payload = tree.cache["_lazy_edge_arrays"]

    def fail(graph):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(eg.Graph, "index2node", property(fail))
        with pytest.raises(MemoryError):
            _ = tree.edges
    assert tree.cache["_lazy_edge_arrays"] is payload

    factories = iter((OrderedDict(), None))

    def factory():
        attrs = next(factories, OrderedDict())
        if attrs is None:
            raise MemoryError
        return attrs

    tree.edge_attr_dict_factory = factory
    with pytest.raises(MemoryError):
        _ = tree.adj
    assert tree.cache["_lazy_edge_arrays"] is payload
    assert [(u, v, d["cost"]) for u, v, d in tree.edges] == [(1, 2, 3), (0, 1, 2)]
    assert tree.size() == 2 and not tree[3]
    assert tree[1][2] is tree[2][1] and tree[0][1] is tree[1][0]
    tree[2][1]["cost"] = 6
    assert tree.size("cost") == 8


@pytest.mark.parametrize("reverse", [False, True])
def test_directed_tensor_degrees_do_not_modify_edges(reverse):
    torch = pytest.importorskip("torch")
    graph = eg.DiGraph()
    weights = [torch.tensor(2.0), torch.tensor(3.0)]
    for i, weight in enumerate(weights, 1):
        u, v = (i, 0) if reverse else (0, i)
        graph.add_edge(u, v, weight=weight)
    generation = graph._mutation_generation
    for _ in range(2):
        assert graph.degree() == {0: 5, 1: 2, 2: 3}
        assert [w.item() for w in weights] == [2, 3]
    assert graph._mutation_generation == generation
    for weight in weights:
        weight.fill_(200)
    for u, v, attrs in graph.edges:
        attrs["weight"] = attrs["weight"].to(torch.uint8)
    assert graph.degree()[0] == 400


@pytest.mark.parametrize("kind", [eg.Graph, eg.MultiGraph])
def test_mutable_scalars_refresh_weighted_views(kind):
    torch = pytest.importorskip("torch")
    graph = kind()
    a, b = np.array(2.0), torch.tensor(3.0)
    graph.add_weighted_edges_from([(0, 1, a), (0, 2, b)])
    for x, y in [(2, 3), (8, 3), (8, 1)]:
        a[...] = x
        b.fill_(y)
        assert graph.degree() == {0: x + y, 1: x, 2: y}
        assert graph.size("weight") == x + y
        assert graph.e[1] == [x, y]
        assert graph.e_both_side[1] == [x, x, y, y]
        expected = torch.tensor([[0, x, y], [x, 0, 0], [y, 0, 0]], dtype=torch.double)
        assert torch.equal(graph.A.to_dense(), expected)
        degrees = expected.sum(1)
        assert torch.equal(graph.D_v.to_dense(), degrees.diag())
        factors = degrees.rsqrt().diag()
        torch.testing.assert_close(graph.D_v_neg_1_2.to_dense(), factors)
        torch.testing.assert_close(graph.L_GCN.to_dense(), factors @ expected @ factors)

    # A loop contributes twice, even when the stored type cannot hold the sum.
    graph = kind()
    graph.add_edge(0, 0, weight=np.array(200, dtype=np.uint8))
    assert graph.degree()[0] == 400
    assert graph.A.to_dense().item() == graph.D_v.to_dense().item() == 400


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("factory", [dict, OrderedDict])
def test_edge_properties_keep_type_and_refresh_after_in_place_edit(
    shared, tensor, factory
):
    graph = eg.Graph()
    graph.edge_attr_dict_factory = factory
    cost = pytest.importorskip("torch").tensor(2.0) if tensor else np.array(2.0)
    graph.add_edge(0, 1, weight=cost if shared else 1, cost=cost)
    properties = graph.e[3][0]
    assert isinstance(properties, factory) and "weight" not in properties
    previous = properties["cost"]
    assert type(previous) is type(cost)
    cost[...] = 9
    assert previous == 2
    assert graph.e[3][0]["cost"] == graph.degree("cost")[0] == 9


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_missing_edge_lookup_does_not_create_default_rows(kind):
    class AutoRows(kind):
        adjlist_outer_dict_factory = staticmethod(lambda: defaultdict(dict))
        adjlist_inner_dict_factory = staticmethod(lambda: defaultdict(dict))

    graph = AutoRows()
    graph.add_edge(0, 1)
    missing = object()
    value = graph.get_edge_data(0, 2, missing)
    assert 2 not in graph[0] and value is missing
    assert graph.get_edge_data(2, 0, missing) is missing
    eg.set_edge_attributes(graph, {(1, 2): 8, (0, 1): 3}, "weight")
    assert list(graph.adj) == [0, 1] and 2 not in graph[1]
    assert graph.edges == [(0, 1, {"weight": 3})]


def test_factory_tensor_update_refreshes_degree_and_notifies():
    torch = pytest.importorskip("torch")
    graph = eg.Graph()
    graph.edge_attr_dict_factory = OrderedDict
    seen = []

    def observe(g, version, data, keys):
        seen.append((version, keys, g.degree()))

    unsubscribe = subscribe(graph, observe)
    graph.add_nodes_from([0, 1])
    graph.add_edges_from([(0, 1, {"weight": 2, "features": torch.zeros(2)})])
    assert [degree for _, _, degree in seen] == [{0: 0}, {0: 0, 1: 0}, {0: 2, 1: 2}]
    generation = graph._mutation_generation
    graph[0][1].update(weight=7, features=torch.ones(2))
    assert graph.degree() == {0: 7, 1: 7}
    assert seen[-1] == (generation + 1, {"weight", "features"}, {0: 7, 1: 7})
    value = np.array(7.0)
    graph[0][1].update(weight=value, features=torch.zeros(2))
    unsubscribe()
    assert seen[-1][1] == {"weight", "features"}
    value[...] = 9
    assert graph.degree() == {0: 9, 1: 9}


@pytest.mark.parametrize("use_union", [False, True])
def test_factory_mixed_update_reports_resubmitted_mutable_weight(use_union):
    graph = eg.Graph()
    graph.edge_attr_dict_factory = lambda: {}
    weight = pytest.importorskip("torch").tensor(2.0) if use_union else np.array(2.0)
    graph.add_edge(0, 1, weight=weight, label="unchanged")
    seen = []

    def observe(g, version, data, keys):
        if data is not None:
            seen.append(keys)

    unsubscribe = subscribe(graph, observe)
    weight[...] = 9
    if use_union:
        graph[0][1] |= {"weight": weight, "tag": 1}
    else:
        graph[0][1].update(weight=weight, tag=1)
    unsubscribe()
    assert seen == [{"weight", "tag"}]
    assert graph.degree()[0] == 9


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("method", ["remove_node", "remove_nodes", "remove_nodes_from"])
def test_removed_label_is_released_before_pickle(kind, method):
    graph = kind()
    label = lambda: None
    graph.add_node(label)
    graph.add_edge(label, label)
    graph.add_edge(label, "stay")
    previous = graph._node_index["stay"]
    getattr(graph, method)(label if method == "remove_node" else [label])
    restored = pickle.loads(pickle.dumps(graph))
    restored.add_node("new")
    assert restored._node_index == {"stay": previous, "new": previous + 1}
    assert list(restored) == ["stay", "new"] and not restored.edges


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("factory", [dict, OrderedDict])
def test_feature_copy_keeps_device_and_independent_data(kind, factory):
    graph = kind()
    graph.edge_attr_dict_factory = factory
    graph.add_edge("a", "b", weight=2)
    graph.device = "cpu:0"
    graph.ndata["x"] = {"values": np.array([1, 2])}
    graph.cache["__eggpu_prepared_graph__"] = object()
    for clone in (graph.copy(), graph.clone()):
        assert clone.device == graph.device and not clone.cache
        clone.ndata["x"]["values"][1] = 7
        clone["a"]["b"]["weight"] = 4
        assert graph.ndata["x"]["values"].tolist() == [1, 2]
        assert graph["a"]["b"]["weight"] == 2


@pytest.mark.parametrize("method", ["copy", "clone"])
def test_nested_feature_copy_preserves_references_and_gradients(method):
    torch = pytest.importorskip("torch")
    graph = eg.Graph()
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    features = graph.ndata["x"] = {"values": x * 2}
    features["refs"] = [features, features["values"]]
    copied = getattr(graph, method)().ndata["x"]
    assert copied["refs"][0] is copied and copied["refs"][1] is copied["values"]
    assert copied["values"].data_ptr() != features["values"].data_ptr()
    copied["values"].sum().backward()
    assert x.grad.tolist() == [2, 2]


@pytest.mark.parametrize("method", ["add_edges", "add_edges_from"])
def test_factory_reads_each_completed_edge_in_batch(method):
    graph = eg.Graph()
    graph.edge_attr_dict_factory = lambda: {"weight": graph.size() + 1}
    getattr(graph, method)([(0, 1), (1, 2), (2, 3)])
    assert [data["weight"] for _, _, data in graph.edges] == [1, 2, 3]


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_shared_factory_notifies_after_linking_and_only_on_real_updates(kind):
    graph, other = kind(), kind()
    shared = {"weight": 1}
    graph.edge_attr_dict_factory = other.edge_attr_dict_factory = lambda: shared
    for g in (graph, other):
        g.add_edge(0, 1)
    seen, updates = [], []

    def observe(g, version, data, keys):
        if g is graph:
            seen.append((len(g), g.size(), g.size("weight")))
        elif data is not None:
            updates.append((keys, g.size("weight")))

    stop = [subscribe(g, observe) for g in (graph, other)]
    graph.add_edge(1, 2)
    graph.add_edge(2, 3, weight=4)
    for unsubscribe in stop:
        unsubscribe()
    assert seen == [(3, 2, 2), (4, 3, 12)]
    assert updates == [({"weight"}, 4)]


def test_factory_stream_sees_topology_before_resuming():
    graph = eg.Graph()
    graph.edge_attr_dict_factory = lambda: {}
    graph.add_nodes_from(range(3))
    assert graph.degree() == {0: 0, 1: 0, 2: 0}

    def edges():
        yield 0, 1
        if graph.degree()[1] == 1:
            yield 1, 2

    graph.add_edges_from(edges())
    assert graph.degree() == {0: 1, 1: 2, 2: 1}


@pytest.mark.parametrize("count", [512, 513])
def test_stream_publishes_first_loop_before_resuming(count):
    graph = eg.Graph()
    seen, resumed = [], []

    def observe(g, version, data, keys):
        seen.append((g.has_edge(0, 0), g.extra_selfloop))

    def edges():
        for i in reversed(range(count)):
            yield 0, i
            resumed.append((graph.has_edge(0, 0), graph.extra_selfloop))

    unsubscribe = subscribe(graph, observe)
    graph.add_edges_from(edges())
    unsubscribe()
    assert seen == resumed == [(False, False)] * (count - 1) + [(True, True)]


@pytest.mark.parametrize("method", ["add_edges", "add_edges_from"])
def test_observer_sees_complete_rows_during_star_construction(method):
    graph = eg.DiGraph()
    counts = []

    def observe(g, version, data, keys):
        n = len(g[0])
        assert g.pred[n][0] is g[0][n]
        counts.append(n)

    unsubscribe = subscribe(graph, observe)
    getattr(graph, method)([(0, v) for v in range(1, 1025)])
    unsubscribe()
    assert counts == list(range(1, 1025))


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_rejected_reverse_insertion_keeps_only_complete_edges(kind):
    class Reject(dict):
        def __setitem__(self, key, value):
            raise ValueError("rejected")

    graph = kind()
    graph.add_nodes_from(range(3))
    reverse = graph.pred if graph.is_directed() else graph.adj
    reverse[2] = Reject()
    assert graph.size() == 0
    with pytest.raises(ValueError, match="rejected"):
        graph.add_edges_from([(0, 1), (1, 2)])
    assert graph.edges == [(0, 1, {})] and graph.size() == 1
    assert graph[0][1] is reverse[1][0] and not reverse[2]

    def fail():
        raise ValueError("missing row")

    graph.node_attr_dict_factory = fail
    with pytest.raises(ValueError, match="missing row"):
        graph.add_edge(0, 3)
    assert 3 not in graph and 3 not in graph._node_index
    assert 3 not in graph.adj and 3 not in reverse


def test_bulk_selection_keeps_independent_row_order_and_weight_ownership():
    from easygraph.classes._csr_view import ReadOnlyCSR

    source = ReadOnlyCSR()
    source._bind(
        np.array([0, 1, 3, 4, 4], "i4"),
        np.array([1, 2, 0, 1], "i4"),
        np.array([7.0, 0.0, 7.0, 0.0]),
        "cost",
        False,
        False,
        0,
    )
    graph = source.py()
    assert list(graph[1]) == [2, 0] and not graph[3]
    assert graph[2][1] is graph[1][2]
    assert graph.size("cost") == 7
    graph[2][1]["cost"] = 4
    assert graph.size("cost") == 11 and source[1][2]["cost"] == 0

    directed = ReadOnlyCSR()
    directed._bind(
        np.array([0, 1, 1, 2], "i4"),
        np.array([1, 1], "i4"),
        None,
        None,
        True,
        True,
        0,
    )
    part = directed.nodes_subgraph([2, 1, 0])
    assert list(part) == [2, 1, 0] and list(part.pred[1]) == [0, 2]


def test_bulk_selection_uses_positions_and_keeps_first_label():
    from easygraph.classes._csr_view import ReadOnlyCSR

    label = pytest.importorskip("torch").tensor(0)
    source = ReadOnlyCSR()
    source._bind(
        np.array([0, 1, 2], "i4"),
        np.array([1, 0], "i4"),
        None,
        None,
        False,
        True,
        0,
    )
    graph = source.nodes_subgraph([label, 1], strict=True)
    assert graph.has_edge(label, 1) and graph.has_edge(1, label)
    assert graph[1][label] is graph[label][1] and graph.size() == 1
    nodes = list(source.nodes_subgraph([1, label, 0], strict=True))
    assert len(nodes) == 2 and nodes[0] == 1 and nodes[1] is label
