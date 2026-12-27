import pytest

import easygraph as eg

from easygraph.tests import require_cpp


@pytest.mark.parametrize("convert", [eg.from_dict_of_dicts, eg.from_dict_of_lists])
@pytest.mark.parametrize("direction", ["adj", "pred"])
@pytest.mark.parametrize("shallow", [False, True])
def test_convert_own_rows_in_place(convert, direction, shallow):
    g = eg.DiGraph([(0, 1, {"cost": 2}), (2, 0, {"cost": 3})])
    g.add_node(4)
    rows = getattr(g, direction)
    result = convert(dict(rows) if shallow else rows, create_using=g)
    assert result is g and list(g) == [0, 1, 2, 4]
    expected = {(0, 1): 2, (2, 0): 3} if direction == "adj" else {(1, 0): 2, (0, 2): 3}
    assert g.number_of_edges() == 2 and not g[4]
    for (u, v), cost in expected.items():
        assert g[u][v] == ({"cost": cost} if convert is eg.from_dict_of_dicts else {})
        assert g.pred[v][u] is g[u][v]


def test_convert_reverse_view_in_place():
    g = eg.DiGraph([(0, 1, {"weight": 3})], name="original")
    g.add_node(2, id=42)
    reverse = eg.reverse_view(g)
    assert eg.to_easygraph_graph(reverse, create_using=g) is g
    assert g.name == "original" and g.nodes[2] == {"id": 42}
    assert g.edges == [(1, 0, {"weight": 3})]
    assert reverse[0][1] is g[1][0]


@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "GraphC", "DiGraphC"])
def test_native_reuse_and_integer_labels(kind):
    if kind.endswith("C"):
        require_cpp()
    target = getattr(eg, kind)(name="stale")
    target.add_edge(0, 1)
    source = eg.DiGraph([(4, 2, {"cost": 7})], name="source")
    source.add_node(6, id=42)
    assert eg.to_easygraph_graph(source, create_using=target) is target
    assert target.nodes == source.nodes and target.graph == source.graph
    assert target[4][2] == {"cost": 7} and not target[6]
    result = eg.convert_node_labels_to_integers(target, 10, "sorted", "old")
    assert type(result) is type(target) and result.graph == source.graph
    assert result.nodes == {10: {"old": 2}, 11: {"old": 4}, 12: {"old": 6, "id": 42}}
    assert result[11][10] == {"cost": 7} and not result[12]
    assert result.has_edge(10, 11) == (not target.is_directed())
    assert target.nodes == source.nodes


@pytest.mark.parametrize("source_type", [eg.Graph, eg.MultiGraph])
def test_class_conversion_separates_attributes_from_hook_arguments(source_type):
    class Target(eg.MultiGraph):
        def new_edge_key(self, u, v):
            return "generated"

        def add_node(self, node, **attrs):
            super().add_node(node, seen=attrs["id"], **attrs)

        def add_edge(self, u, v, **attrs):
            return super().add_edge(u, v, seen=attrs["weight"], **attrs)

    g = source_type()
    g.add_nodes_from([(0, {"id": 8, "node": 0, "node_for_adding": 1, 2: 3})])
    attrs = {"key": 7, "weight": 9, "u": 2, "u_for_edge": 4, 5: 6}
    edge = (0, 0, "explicit", attrs) if g.is_multigraph() else (0, 0, attrs)
    g.add_edges_from([edge])
    h = eg.convert_graph_class(g, Target)
    key = "explicit" if g.is_multigraph() else "generated"
    assert h.nodes[0] == dict(g.nodes[0], seen=8)
    assert h[0][0] == {key: dict(attrs, seen=9)}


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_dok_constructor_matches_sparse_conversion(kind):
    sp = pytest.importorskip("scipy.sparse")
    matrix = sp.dok_matrix((3, 3))
    for weight in (0, 3):
        matrix[0, 1] = weight
        g = kind(matrix)
        direct = eg.from_scipy_sparse_matrix(matrix, create_using=kind)
        assert list(g) == [0, 1, 2] and g.adj == direct.adj


@pytest.mark.parametrize("keys", [("a", None), (None, "a"), (None, 0)])
def test_parallel_edges_deduplicate_only_reverse_input_keys(keys):
    entries = {key: {"cost": 3 if key is None else 2} for key in keys}
    rows = {0: {1: entries}, 1: {0: {None: {"cost": 4}, "b": {}}}}
    g = eg.MultiGraph(rows, multigraph_input=True)
    assert len(g[0][1]) == 3 and g[0][1]["b"] == {}
    assert g[0][1]["a" if "a" in keys else 0] == {"cost": 2}
    assert {"cost": 3} in g[0][1].values()


@pytest.mark.parametrize("convert", [eg.from_dict_of_dicts, eg.to_easygraph_graph])
def test_invalid_attribute_does_not_leave_an_empty_parallel_edge(convert):
    class Checked(dict):
        def update(self, values):
            if values.get("cost", 0) < 0:
                raise ValueError("negative cost")
            super().update(values)

    g = eg.MultiGraph()
    g.edge_attr_dict_factory = Checked
    with pytest.raises(ValueError, match="negative cost"):
        convert({0: {1: {"cost": -1}}}, create_using=g)
    assert not g.has_edge(0, 1) and not g.has_edge(1, 0)


@pytest.mark.parametrize("rows", [{0: [1]}, {1: {}, 0: [1]}])
def test_neighbor_lists_respect_constructor_selfloop_option(rows):
    g = eg.Graph(rows, extra_selfloop=True)
    reference = eg.Graph([(0, 1)], extra_selfloop=True)
    assert (
        g.adj == reference.adj and g.extra_selfloop == reference.extra_selfloop is True
    )
    assert eg.to_easygraph_graph({2: [3]}, create_using=g) is g
    assert not g.extra_selfloop and g.edges == [(2, 3, {})]
