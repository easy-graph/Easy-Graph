"""Native graph and CSR contracts that can be checked without CUDA."""

import gc
import weakref

from collections import UserDict

import cpp_easygraph as cpp
import numpy as np
import pytest

import easygraph as eg


def _projection(pairs, n=3):
    # Build the three views independently of the native CSR converter.
    a = np.zeros((n, n), dtype=bool)
    for u, v in pairs:
        a[u, v] = a[v, u] = True
    degree = a.sum(axis=1, dtype="i4")
    rank = np.argsort(np.argsort(degree, kind="stable"))
    views = dict(degree=degree, unique_edge_count=len(pairs))
    for name, mask in (
        ("lower", np.triu(a, 1)),
        ("upper", np.tril(a, -1)),
        ("forward", a & (rank[:, None] < rank)),
    ):
        views[name + "_V"] = np.r_[0, mask.sum(axis=1).cumsum()].astype("i4")
        views[name + "_E"] = np.nonzero(mask)[1].astype("i4")
    return views


@pytest.fixture(params=["arrays", "files"])
def load(request, tmp_path):
    def write(name, data):
        path = tmp_path / name
        data.tofile(path)
        return str(path)

    def read(row, col, projection, costs=None, directed=False):
        row, col = np.array(row, "i4"), np.array(col, "i4")
        weights = None if costs is None else np.array(costs, "f8")
        if request.param == "arrays":
            return cpp.cpp_graph_from_csr_arrays(
                row,
                col,
                directed=directed,
                weights=weights,
                weight_key="cost",
                undirected_projection=projection,
            )
        spec = {}
        for name, data in projection.items():
            if isinstance(data, np.ndarray):
                spec[name + "_path"] = write(name, data)
            else:
                spec[name] = data
        return cpp.cpp_graph_from_csr_files(
            write("row", row),
            write("col", col),
            len(row) - 1,
            len(col),
            directed=directed,
            weights_path="" if weights is None else write("cost", weights),
            weight_key="cost",
            undirected_projection=spec,
        )

    return read


def test_projection_must_cover_exactly_the_source_edges(load):
    row, col = [0, 1, 3, 4], [1, 0, 2, 1]
    path = [(0, 1), (1, 2)]
    assert load(row, col, _projection(path)).size() == 2
    for wrong in ([(0, 2), (1, 2)], path[:1], path + [(0, 2)]):
        with pytest.raises(ValueError, match="source CSR"):
            load(row, col, _projection(wrong))
    wrong = _projection(path)
    wrong["forward_E"][0] = 2
    with pytest.raises(ValueError, match="forward"):
        load(row, col, wrong)


def test_projection_checks_weights_even_when_topology_is_unchanged(load):
    row, col = [0, 2, 4, 6], [1, 2, 0, 2, 0, 1]
    p = _projection([(0, 1), (0, 2), (1, 2)])
    p.update(weight_key="cost", weights=np.array([10.0, 1.0, 2.0]))
    g = load(row, col, p, [10, 1, 10, 2, 1, 2])
    assert g[0][1]["cost"] == 10
    for costs in ([1, 10, 1, 2, 10, 2], None):
        with pytest.raises(ValueError, match="source CSR"):
            load(row, col, p, costs)


def test_projection_skips_loops_and_uses_minimum_reciprocal_cost(load):
    row, col, costs = [0, 2, 3, 5, 5], [1, 0, 0, 2, 1], [9, -5, 3, 4, 0]
    p = _projection([(0, 1), (1, 2)], 4)
    p.update(weight_key="cost", weights=np.array([3.0, 0.0]))
    g = load(row, col, p, costs, directed=True)
    assert list(g.neighbors(0)) == [1, 0] and not g.adj[3]
    assert g[0][1]["cost"] == 9 and g[1][0]["cost"] == 3
    for wrong in (9.0, np.nextafter(3.0, 0.0)):
        p["weights"][0] = wrong
        with pytest.raises(ValueError, match="source CSR"):
            load(row, col, p, costs, directed=True)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_exported_projection_round_trip(weighted, empty):
    row = np.array([0] if empty else [0, 1, 1], "i4")
    col = np.array([] if empty else [1], "i4")
    p = _projection([] if empty else [(0, 1)], len(row) - 1)
    weights = np.full(len(col), 2.5) if weighted else None
    if weighted:
        p.update(weight_key="cost", weights=weights)

    def read(projection):
        return cpp.cpp_graph_from_csr_arrays(
            row,
            col,
            directed=True,
            weights=weights,
            weight_key="cost",
            undirected_projection=projection,
        )

    exported = cpp.cpp_graph_csr_arrays(read(p))["undirected_projection"]
    restored = cpp.cpp_graph_csr_arrays(read(exported))["undirected_projection"]
    assert restored["weight_key"] == ("cost" if weighted else "")
    np.testing.assert_array_equal(restored["weights"], weights if weighted else [])
    np.testing.assert_array_equal(restored["lower_E"], col)
    with pytest.raises(ValueError):
        read(dict(exported, weights=np.ones(len(col) + 1)))


@pytest.fixture(params=["GraphC", "DiGraphC"])
def graph(request):
    return getattr(eg, request.param)()


def test_density_across_signed_int_boundary(graph):
    graph.add_node(0)
    factor = 1 if graph.is_directed() else 2
    for n in (46341, 46342, 50000):
        graph.add_edges_from(zip(range(len(graph) - 1, n - 1), range(len(graph), n)))
        assert eg.density(graph) == factor / n
    sparse = type(graph)()
    sparse.add_nodes_from(range(65537))
    sparse.add_edge(0, 1)
    assert eg.density(sparse) == factor / 4295032832


def test_invalid_endpoint_keeps_only_completed_edges(graph):
    graph.add_edge("keep", 1)
    for append, args in (
        (graph.add_edge, (7, None)),
        (graph.add_weighted_edge, (7, None, 4)),
        (graph.add_edges, ([(7, None)],)),
        (graph.add_edges_from, ([(7, None)],)),
        (graph.add_weighted_edges_from, ([(7, None, 4)],)),
    ):
        with pytest.raises(ValueError):
            append(*args)
        assert graph.node_index == {"keep": 0, 1: 1}
    stream = iter([(1, 2), (7, []), (3, 4)])
    with pytest.raises(TypeError):
        graph.add_edges_from(stream)
    assert list(graph) == ["keep", 1, 2] and graph.has_edge(1, 2)
    assert next(stream) == (3, 4)


def test_generators_see_completed_edits_and_keep_prefix_on_error(graph):
    graph.add_node(0)
    graph.add_nodes_from(i + 1 for i in range(3) if i in graph.nodes)
    assert list(graph.nodes) == [0, 1, 2, 3]
    graph.remove_nodes_from(i for i in (3, 2, 1) if i + 1 not in graph.nodes)
    assert list(graph.nodes) == [0]

    def records():
        for i in range(3):
            if i in graph:
                yield i, i + 1, {"cost": i + 2}
                assert len(graph.edges) == i + 1
                assert graph.adj[i][i + 1]["cost"] == i + 2
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        graph.add_edges_from(records())
    assert list(graph) == [0, 1, 2, 3] and graph.size("cost") == 9
    graph.remove_nodes_from(iter(graph))
    assert not len(graph)


def test_wrapped_graph_iterators_keep_their_original_labels(graph):
    graph.add_nodes_from(range(3))
    graph.add_nodes_from(map(lambda n: n + 10, graph))
    assert list(graph) == [0, 1, 2, 10, 11, 12]
    graph.remove_nodes_from(filter(lambda n: n >= 10, graph))
    graph.add_edges_from((n, "hub") for n in graph)
    assert graph.size() == 3 and all(graph.has_edge(n, "hub") for n in range(3))
    graph.remove_nodes_from(n for n in graph if n != 1)
    assert list(graph) == [1] and not graph.edges


class _Label:
    action = None

    def __hash__(self):
        if self.action is not None:
            action, self.action = self.action, None
            action()
        return object.__hash__(self)


def test_endpoint_lookup_cannot_reuse_a_removed_id(graph):
    source = _Label()
    graph.add_nodes_from([source, "target", "other"])
    source.action = lambda: graph.remove_node("target")
    with pytest.raises(RuntimeError, match="changed"):
        graph.add_edge(source, "target")
    assert list(graph) == [source, "other"]
    assert not graph.edges and not graph._gpu_csr()[1].size
    graph.add_edge(source, "target")
    assert list(graph[source]) == ["target"]


def test_views_follow_edits_made_during_lookup(graph):
    label = _Label()
    graph.add_node(0, v=1)
    graph.add_node(label)
    label.action = lambda: graph._set_node_attribute(0, "v", 2)
    assert graph.nodes[0]["v"] == 2
    label.action = lambda: graph.add_edge(1, 1, cost=3)
    assert graph.adj[1][1] == {"cost": 3}
    assert graph.adj == graph.py().adj
    graph.add_edge(0, label)
    assert label in graph.adj[0]
    label.action = lambda: graph.remove_node(label)
    assert graph.edges == [(1, 1, {"cost": 3})]
    assert list(graph) == [0, 1] and not graph.adj[0]


def test_removal_never_exposes_a_moved_endpoint(graph):
    class Watch:
        armed = False

        def __hash__(self):
            if self.armed and not graph.has_edge("a", tail):
                self.armed = False
                graph.adj
                raise RuntimeError("partial index")
            return object.__hash__(self)

    class Collider:
        armed = False

        def __hash__(self):
            return hash(tail)

        def __eq__(self, other):
            if self.armed:
                self.armed = False
                assert len(graph) == graph.number_of_nodes() and label in graph
                assert graph.adj[label][tail] == {"cost": 4}
                raise RuntimeError("interrupted")
            return self is other

    label, collision, tail = Watch(), Collider(), "tail"
    graph.add_nodes_from([label, collision, "a", tail])
    graph.add_edge("a", tail)
    graph.add_edge(label, tail, cost=4)
    edges, columns = graph.edges, graph._gpu_csr()[1]
    collision.armed = True
    with pytest.raises(RuntimeError, match="interrupted"):
        graph.remove_node(label)
    assert graph.has_edge("a", tail) and list(graph.adj["a"]) == [tail]
    assert graph.edges == edges
    np.testing.assert_array_equal(graph._gpu_csr()[1], columns)
    label.armed = True
    graph.remove_node(label)
    assert list(graph) == [tail, collision, "a"] and list(graph.adj["a"]) == [tail]


def test_views_read_during_mutation_are_retired(graph):
    graph.add_nodes_from([0, 1, 2])
    generation = graph._mutation_generation
    seen = []

    class Cost:
        def __float__(self):
            seen.append((graph._gpu_csr("cost")[2], graph.adj, graph.edges))
            return 7.0

    graph.add_edge(0, 1, cost=Cost())
    old, adj, edges = seen[0]
    assert not old.size and not adj[0] and not edges
    assert graph._mutation_generation > generation
    assert graph.adj[0][1]["cost"] == graph.edges[0][2]["cost"] == 7
    assert graph._gpu_csr("cost")[2][0] == 7

    def records():
        for value in (4, 6):
            before = graph._mutation_generation
            yield 1, 2, value
            assert graph._mutation_generation > before
            assert graph._gpu_csr("cost")[2][-1] == graph[1][2]["cost"] == value

    graph.add_weighted_edges_from(records(), weight="cost")
    before = graph._mutation_generation
    graph.get_edge_data(0, 1).pop("cost")
    assert graph._mutation_generation > before and graph._gpu_csr("cost")[2][0] == 1
    before = graph._mutation_generation
    graph.graph.update(name="example", extra={"count": 2})
    assert graph._mutation_generation > before and graph.name == "example"
    assert graph.copy().graph["extra"] == {"count": 2}


def test_metadata_update_publishes_each_pair_and_preserves_a_failed_prefix(graph):
    metadata = graph.graph

    def pairs():
        yield "a", 1
        graph.graph["extra"] = "kept"
        yield "b", graph.graph["a"]

    metadata.update(pairs())
    assert graph.graph == {"a": 1, "b": 1, "extra": "kept"}
    before = graph._mutation_generation
    with pytest.raises(ValueError):
        metadata.update(iter([("a", 2), ("bad",)]))
    assert graph.graph["a"] == 2 and graph._mutation_generation > before


def test_conversion_fallback_keeps_factory_result_empty(graph):
    rows = graph._gpu_csr()[0]
    before = graph._mutation_generation
    convert = cpp._graph_from_python
    assert convert(lambda: graph, {0: {"tag": "text"}}, {0: {}}, dict) is None
    assert convert(lambda: graph, {0: {}}, {0: {0: {"tag": "text"}}}, dict) is None
    with pytest.raises(OverflowError):
        convert(lambda: graph, {0: {"big": 10**400}}, {0: {}}, dict)
    assert len(graph) == graph.number_of_nodes() == 0 and not graph.adj
    assert graph._mutation_generation == before
    assert np.shares_memory(rows, graph._gpu_csr()[0])


def test_construction_invalidates_views_built_by_subclass(graph):
    class Warm(type(graph)):
        def __init__(self):
            super().__init__()
            self.initial = self._mutation_generation
            self.empty = self.nodes, self.adj, self.edges, self._gpu_csr("cost")

    g = Warm()
    g.add_edge("a", "b", cost=7)
    source = eg.DiGraph() if g.is_directed() else eg.Graph()
    source.add_edge("a", "b", cost=7)
    native = cpp._graph_from_python(
        Warm, source.nodes, source.adj, type(source["a"]["b"])
    )
    for copy in (
        g.copy(),
        g.nodes_subgraph(["a", "b"]),
        g.to_index_node_graph()[0],
        native,
    ):
        assert type(copy) is Warm and copy._mutation_generation > copy.initial
        a, b = copy
        assert list(copy.nodes) == [a, b] and len(copy.edges) == 1
        assert copy.adj[a][b] == {"cost": 7}
        assert copy._gpu_csr("cost")[2].tolist() == ([7] if g.is_directed() else [7, 7])
        assert copy.empty[3][0].tolist() == [0]
        for view in copy.empty[3]:
            with pytest.raises(ValueError):
                view.setflags(write=True)

    class Seed(Warm):
        def __init__(self):
            super().__init__()
            self.add_edge("seed", "seed")

    seeded = Seed()
    seeded.remove_node("seed")
    for copy in (
        seeded.copy(),
        seeded.nodes_subgraph([]),
        seeded.to_index_node_graph()[0],
    ):
        assert len(copy) == copy.number_of_nodes() == 0 and list(copy) == []
        assert "seed" not in copy
        assert not copy.adj and not copy.edges and copy._gpu_csr()[0].tolist() == [0]
        if copy.is_directed():
            assert not copy.pred


def test_node_attributes_do_not_expand_the_graph_per_write(graph, monkeypatch):
    from easygraph.classes import _native_graphs

    class Counted(_native_graphs._NativeAttributes):
        count = 0

        def __init__(self, *args):
            super().__init__(*args)
            Counted.count += 1

    monkeypatch.setattr(_native_graphs, "_NativeAttributes", Counted)
    graph.add_edges_from((i, i + 1) for i in range(31))
    detached = graph._node_attributes(4)
    assert graph._node_attributes("missing") is None and Counted.count == 1
    before = graph._mutation_generation
    assert graph._set_node_attribute(5, "rank", 4)
    assert graph._mutation_generation > before and Counted.count == 1
    assert not graph._set_node_attribute("missing", "rank", 7)
    nodes = graph.nodes
    assert nodes[5] == {"rank": 4}
    before = graph._mutation_generation
    graph._node_attributes(5)["rank"] = 3
    assert graph._mutation_generation > before and nodes[5]["rank"] == 3
    eg.set_node_attributes(graph, 2, "rank")
    eg.set_node_attributes(graph, {i: {"score": i} for i in graph})
    assert graph.nodes is nodes and Counted.count <= 1 + len(graph)
    assert all(nodes[i] == {"rank": 2, "score": i} for i in graph)
    with pytest.raises(RuntimeError, match="changed"):
        detached["rank"] = -1
    assert graph.py().nodes[4] == {"rank": 2, "score": 4}


@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC])
def test_csr_views_survive_proxy_writes_reindex_and_collection(kind):
    graph = kind()
    a, b = ("a", 1), "b"
    graph.add_nodes_from([a, "alone", b])
    graph.add_edge(a, b, cost=0, length=7)
    graph.add_edge(b, b, cost=3)
    before = graph._mutation_generation
    with pytest.raises(AttributeError):
        graph._mutation_generation = 0
    ptr, col, costs = graph._gpu_csr("cost")
    assert ptr.dtype == col.dtype == np.int32 and costs.dtype == np.float64
    assert graph._gpu_csr(None)[2] is None
    rows, targets, lengths = graph._gpu_csr("length")
    assert np.shares_memory(ptr, rows) and np.shares_memory(col, targets)
    assert graph._mutation_generation == before
    directed = graph.is_directed()
    opposite = graph.pred if directed else graph.adj
    opposite[b][a]["cost"] = 8
    assert graph._mutation_generation > before
    assert graph._gpu_csr("cost")[2].tolist() == ([8, 3] if directed else [8, 8, 3])
    graph.remove_node("alone")
    assert graph._gpu_csr()[1].tolist() == ([1, 1] if directed else [1, 0, 1])
    ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert ref() is None
    for view in (ptr, col, costs, lengths):
        with pytest.raises(ValueError):
            view.setflags(write=True)
    assert ptr.tolist() == [0, 1, 1, 2 if directed else 3]
    assert col.tolist() == ([2, 2] if directed else [2, 0, 2])
    assert costs.tolist() == ([0, 3] if directed else [0, 0, 3])
    assert lengths.tolist() == ([7, 1] if directed else [7, 7, 1])


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_freeze_custom_mappings(kind):
    class CustomGraph(kind):
        node_dict_factory = (
            adjlist_outer_dict_factory
        ) = adjlist_inner_dict_factory = UserDict

    g = CustomGraph()
    g.add_node("alone", score=2)
    g.add_edge("s", "t", cost=7)
    frozen = cpp.cpp_egmgpu_freeze_graph_snapshot(g)
    assert list(frozen) == ["alone", "s", "t"] and frozen.nodes["alone"]["score"] == 2
    assert frozen.size() == 1 and frozen["s"]["t"] == {"cost": 7}
    assert frozen.has_edge("t", "s") == (kind is eg.Graph)


@pytest.mark.parametrize("bulk", [False, True])
def test_freeze_lazy_tree_before_adjacency_access(bulk):
    from easygraph.utils.gpu_eggpu_backend import _restore_bulk_mst_tree_contract

    tree = eg.Graph()
    labels = list(range(4)) if bulk else ["a", "b", "c", "alone"]
    if not bulk:
        tree.add_nodes_from(labels)
    tree.cache["_lazy_edge_arrays"] = ([0, 1], [1, 2], [1.5, 2.25], "cost")
    if bulk:
        _restore_bulk_mst_tree_contract(tree, dict(bulk_csr=True, nodes=range(4)))
        assert tree.number_of_edges() == 2
    frozen = cpp.cpp_egmgpu_freeze_graph_snapshot(tree)
    assert list(frozen) == labels and frozen.size() == 2
    assert frozen[labels[0]][labels[1]] == {"cost": 1.5}
    assert frozen[labels[1]][labels[2]] == {"cost": 2.25}
    assert frozen.adj == tree.adj
