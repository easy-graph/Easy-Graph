"""Induced and indexed graph copies must not share mutable edge dictionaries."""

from collections import OrderedDict

import pytest

import easygraph as eg


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
@pytest.mark.parametrize("size", [7, 333])
@pytest.mark.parametrize("indexed", [False, True])
def test_mapped_graph_preserves_weights_keys_order_and_owners(kind, size, indexed):
    g = kind()
    g.add_nodes_from(range(size))
    g.nodes[0][3] = "number"
    g.graph["purpose"] = "source"
    for u, v in [(3, 2), (0, 2), (4, 1), (1, 2), (2, 2), (0, 4)]:
        g.add_edge(u, v, weight=u + 1)
    if g.is_multigraph():
        g.add_edge(0, 2, key="other", weight=9)
        g[0][2]["other"][4] = "kept"
        attrs = g[0][2][0]
    else:
        attrs = g[0][2]
    attrs.update({1: "label", "u_of_edge": 4})
    if g.is_multigraph():
        clone = g.copy()
        assert list(clone) == list(g)
        assert all(list(clone[u]) == list(g[u]) for u in g)
        if g.is_directed():
            assert all(list(clone.pred[u]) == list(g.pred[u]) for u in g)
        assert list(clone[0][2]) == list(g[0][2])
        clone[0][2]["other"][4] = "changed"
        assert g[0][2]["other"][4] == "kept"
    if indexed:
        part, mapping, inverse = g.to_index_node_graph(begin_index=-3)
        nodes = list(g)
        assert mapping == {u: u - 3 for u in nodes}
        assert all(inverse[mapping[u]] == u for u in g)
    else:
        nodes = [2, 1, 0, 3] + list(range(5, size))
        mapping = dict(zip(nodes, nodes))
        part = g.nodes_subgraph(iter(nodes + nodes[:3]))
    assert type(part) is kind
    assert list(part) == [mapping[u] for u in nodes]
    assert part.graph == g.graph and part.graph is not g.graph
    assert list(part._node_index.values()) == list(range(len(part)))
    for u in nodes:
        i = mapping[u]
        assert part.nodes[i] == g.nodes[u] and part.nodes[i] is not g.nodes[u]
        assert list(part[i]) == [mapping[v] for v in g[u] if v in mapping]
        if g.is_directed():
            assert list(part.pred[i]) == [mapping[v] for v in g.pred[u] if v in mapping]
        for v, values in g[u].items():
            if v not in mapping:
                continue
            j = mapping[v]
            back = part.pred[j] if g.is_directed() else part[j]
            assert back[i] is part[i][j]
            assert part[i][j] == values and part[i][j] is not values
            if g.is_multigraph():
                assert list(values) == list(part[i][j])
                assert all(part[i][j][k] is not d for k, d in values.items())
    if not g.is_multigraph() and not g.is_directed():
        v = mapping[2]
        assert part._raw_selfloop_dict[v] is part[v][v]
    gen = part._mutation_generation
    original = g._mutation_generation
    change = part[mapping[0]][mapping[2]]
    if g.is_multigraph():
        change = change[0]
    change["weight"] = 0.25
    assert attrs["weight"] == 1
    assert part._mutation_generation > gen and g._mutation_generation == original
    part.add_node("new")
    assert "new" not in g


def test_mapped_lazy_tree_and_missing_vertices():
    from easygraph.utils.gpu_eggpu_backend import _ContiguousNodeDict
    from easygraph.utils.gpu_eggpu_backend import _IdentityIndexDict

    tree = eg.Graph()
    tree._node = _ContiguousNodeDict(4)
    tree._node_index = _IdentityIndexDict(4)
    tree._id = 4
    tree.cache = {"_lazy_edges": [(0, 1, {"cost": 3}), (1, 2, {"cost": 7})]}
    part = tree.nodes_subgraph([3, 1, 2])
    assert part.size(weight="cost") == 7 and not part[3]
    assert tree.size(weight="cost") == 10
    with pytest.warns(UserWarning, match="Node 5"):
        assert list(tree.nodes_subgraph([0, 5])) == [0]


@pytest.mark.parametrize(
    "kind", ["Graph", "DiGraph", "MultiGraph", "MultiDiGraph", "GraphC", "DiGraphC"]
)
def test_induced_selection_preserves_valid_rows_and_reports_missing_nodes(kind):
    if kind.endswith("C"):
        cpp = pytest.importorskip("cpp_easygraph")
        if getattr(cpp, "__file__", None) is None:
            pytest.skip("requires a compiled native extension")
    graph = getattr(eg, kind)()
    graph.add_edges_from([(1, 2), (2, 3, {"cost": 7}), (3, 3)])
    graph.add_node(4)

    with pytest.warns(UserWarning, match="Node '3'.*Skipped 2") as caught:
        sub = graph.nodes_subgraph(iter([4, 2, "3", 2, [], 3]))
    assert len(caught) == 1
    assert list(sub) == [4, 2, 3]
    assert sub.is_directed() == graph.is_directed()
    assert sub.has_edge(2, 3) and sub.has_edge(3, 3)
    assert sub.has_edge(3, 2) == (not graph.is_directed())
    assert not list(sub.neighbors(4))
    data = sub[2][3]
    assert (data[0] if graph.is_multigraph() else data)["cost"] == 7
    with pytest.raises(eg.NodeNotFound, match="Node '3'.*not in the graph"):
        graph.nodes_subgraph([2, "3", 3], strict=True)
    with pytest.warns(UserWarning, match="Node 7"):
        assert not len(graph.nodes_subgraph([7]))
    assert list(graph.nodes_subgraph([], strict=True)) == []
    assert graph.has_edge(1, 2) and list(graph) == [1, 2, 3, 4]

    def broken():
        yield 1
        raise RuntimeError("bad row")

    with pytest.raises(RuntimeError, match="bad row"):
        graph.nodes_subgraph(broken())


def test_induced_graph_keeps_custom_factories_and_mixed_labels():
    class Tags(dict):
        pass

    class Tagged(eg.DiGraph):
        node_attr_dict_factory = Tags
        adjlist_inner_dict_factory = OrderedDict

    g = Tagged()
    g.edge_attr_dict_factory = Tags
    g.add_edge((1, 2), 4, weight=6)
    for part in [g.nodes_subgraph([4, (1, 2)]), g.to_index_node_graph(4)[0]]:
        u = next(x for x in part if part[x])
        v = next(iter(part[u]))
        assert isinstance(part.nodes[u], Tags)
        assert isinstance(part[u], OrderedDict)
        assert isinstance(part[u][v], Tags)
        assert part[u][v] is part.pred[v][u]
        part[u][v]["weight"] = 1
        assert g[(1, 2)][4]["weight"] == 6


@pytest.mark.parametrize("kind", [eg.DiGraph, eg.Graph, eg.MultiGraph, eg.MultiDiGraph])
@pytest.mark.parametrize("n", [10, 260])
def test_induced_hub_order_and_skipped_neighbors(kind, n):
    g = kind()
    g.add_nodes_from(range(n + 3700))
    g.add_edges_from((i, 0) for i in range(n, n + 3700))
    active = list(reversed(range(n)))
    before = g.pred if g.is_directed() else g.adj
    for i in [None, 3, 2, 4]:
        if i is not None:
            g.add_edge(i, 0)
        part = g.nodes_subgraph(active)
        after = part.pred if g.is_directed() else part.adj
        assert list(after[0]) == [u for u in before[0] if u < n]
        assert part.number_of_edges() == len(after[0])


def test_index_materializes_missing_forest_endpoints():
    g = eg.Graph()
    g.cache["_lazy_edges"] = [(7, 9, {"cost": 12})]
    h = eg.Graph()
    h.cache["_lazy_edges"] = list(g.cache["_lazy_edges"])
    assert h.nodes_subgraph([7, 9], strict=True)[7][9]["cost"] == 12
    part, labels, _ = g.to_index_node_graph()
    assert part[labels[7]][labels[9]]["cost"] == 12


@pytest.mark.parametrize("kind", [eg.DiGraph, eg.Graph, eg.MultiGraph, eg.MultiDiGraph])
def test_mapped_subclass_insertion_hooks(kind):
    class Counted(kind):
        def __init__(self):
            super().__init__()
            self.added = []
            self.weights = []

        def add_node(self, n, **attrs):
            self.added.append(n)
            return super().add_node(n, **attrs)

        def add_edge(self, a, b, **attrs):
            self.weights.append(attrs["weight"])
            return super().add_edge(a, b, **attrs)

    g = Counted()
    g.add_edge("u", "v", weight=2)
    g.nodes["u"][3] = False
    part = g.nodes_subgraph(["v", "u"])
    assert part.added == ["v", "u"]
    assert part.weights == [2]
    assert part.nodes["u"][3] is False


@pytest.mark.parametrize("kind", [eg.MultiGraph, eg.MultiDiGraph])
def test_parallel_degree_size_after_edit_and_copy(kind):
    g = kind()
    g.add_node("alone")
    g.add_edges([(0, 1), (0, 1)], [{"weight": 0.5, "cost": 6}, {}])
    g.add_weighted_edge(0, 0, 3)
    g.add_edge(1, 0, key="back", cost=7, weight=0)
    assert g.number_of_edges() == 4
    assert g.size(weight="weight") == 4.5 and g.size(weight="cost") == 15
    assert g.degree(weight=None) == {0: 5, 1: 3, "alone": 0}
    degree = g.degree
    assert degree[0] == 7.5 and dict(degree) == degree()
    assert degree(weight="cost") == {0: 16, 1: 14, "alone": 0}
    if g.is_directed():
        assert g.in_degree(None) == {0: 2, 1: 2, "alone": 0}
        assert g.out_degree("cost") == {0: 8, 1: 7, "alone": 0}
        assert g.in_degree[0] == 3 and g.out_degree[1] == 0
        assert set(g.in_edges) == {(u, v, k) for u, v, k, d in g.edges}
    clone = g.copy()
    assert clone.degree() == g.degree() and clone.number_of_edges() == 4
    g.get_edge_data(0, 1, 0)["weight"] = 4
    assert g.size(weight="weight") == 8 and clone.size(weight="weight") == 4.5
    assert degree[0] == 11
    g.remove_edge(0, 0)
    assert degree[0] == 5 and g.number_of_edges() == 3
    assert g.size(weight="weight") == 5
