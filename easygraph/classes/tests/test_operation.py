import pytest

import easygraph as eg

from easygraph.classes import operation


@pytest.mark.parametrize(
    "graph_type", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph]
)
def test_selfloops(graph_type):
    G = eg.complete_graph(3, create_using=graph_type)
    G.add_edge(0, 0)
    assert list(eg.selfloop_edges(G)) == [(0, 0)]
    assert list(eg.selfloop_edges(G, data=True)) == [(0, 0, {})]
    assert eg.number_of_selfloops(G) == 1


@pytest.mark.parametrize("graph_type", [eg.Graph, eg.DiGraph])
def test_set_edge_attributes_scalar(graph_type):
    G = eg.path_graph(3, create_using=graph_type)
    eg.set_edge_attributes(G, 5, "weight")
    assert G.edges == [(0, 1, {"weight": 5}), (1, 2, {"weight": 5})]


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_set_edge_attributes_parallel_scalar(graph_type):
    G = graph_type()
    G.add_edge(1, 2, key="a", weight=2, color="red")
    G.add_edge(1, 2, key="b", weight=3)
    first = G[1][2]["a"]
    assert G.size(weight="weight") == 5
    assert G.e[1] == [2, 3]

    eg.set_edge_attributes(G, 5, "weight")
    assert G[1][2]["a"] is first
    assert G[1][2] == {"a": {"weight": 5, "color": "red"}, "b": {"weight": 5}}
    assert G.size(weight="weight") == 10
    assert G.e[1] == [5, 5]

    eg.set_edge_attributes(G, {(1, 2, "b"): 7}, "weight")
    assert G.e[1] == [5, 7]
    assert G.size(weight="weight") == 12


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_set_edge_attributes_parallel_mapping(graph_type):
    G = graph_type()
    G.add_edge(1, 2, key="a", weight=2)
    G.add_edge(1, 2, key="b", weight=3)
    eg.set_edge_attributes(G, {(1, 2, "a"): 7}, "weight")
    assert G.e[1] == [7, 3]
    eg.set_edge_attributes(G, {(1, 2, "b"): {"color": "blue", "weight": 4}})
    assert G[1][2] == {"a": {"weight": 7}, "b": {"weight": 4, "color": "blue"}}
    assert G.e[1] == [7, 4]


def test_set_edge_attributes_dict():
    G = eg.path_graph(3)
    attrs = {(0, 1): 3, (1, 2): 7}
    eg.set_edge_attributes(G, attrs, "weight")
    assert G[0][1]["weight"] == 3
    assert G[1][2]["weight"] == 7


def test_set_edge_attributes_dict_of_dict():
    G = eg.path_graph(3)
    attrs = {(0, 1): {"a": 1}, (1, 2): {"b": 2}}
    eg.set_edge_attributes(G, attrs)
    assert G[0][1]["a"] == 1
    assert G[1][2]["b"] == 2


def test_set_node_attributes_scalar():
    G = eg.path_graph(3)
    eg.set_node_attributes(G, 42, "level")
    assert G.nodes == {0: {"level": 42}, 1: {"level": 42}, 2: {"level": 42}}


def test_set_node_attributes_dict():
    G = eg.path_graph(3)
    eg.set_node_attributes(G, {0: "x", 1: "y"}, name="tag")
    assert G.nodes[0]["tag"] == "x"
    assert G.nodes[1]["tag"] == "y"


def test_set_node_attributes_dict_of_dict():
    G = eg.path_graph(3)
    eg.set_node_attributes(G, {0: {"foo": 10}, 1: {"bar": 20}})
    assert G.nodes[0]["foo"] == 10
    assert G.nodes[1]["bar"] == 20


def test_add_path_structure_and_attrs():
    G = eg.Graph()
    eg.add_path(G, [10, 11, 12], weight=9)
    actual_edges = {(u, v) for u, v, _ in G.edges}
    assert actual_edges == {(10, 11), (11, 12)}
    assert G[10][11]["weight"] == 9
    assert G[11][12]["weight"] == 9


def test_topological_sort_linear():
    G = eg.DiGraph()
    G.add_edges_from([(1, 2), (2, 3)])
    assert list(operation.topological_sort(G)) == [1, 2, 3]


@pytest.mark.parametrize(
    "graph_type, edges, weighted_degree",
    [
        (eg.DiGraph, [(1, 2, {"weight": 2})], 2),
        (eg.DiGraph, [(1, 2, {"weight": 0})], 0),
        (eg.MultiDiGraph, [(1, 2), (1, 2)], 2),
    ],
    ids=["weighted", "zero_weight", "parallel"],
)
@pytest.mark.parametrize(
    "traverse, expected",
    [(eg.topological_sort, [1, 2]), (operation.topological_generations, [[1], [2]])],
    ids=["sort", "generations"],
)
def test_topological_order_counts_edges(
    graph_type, edges, weighted_degree, traverse, expected
):
    G = graph_type(edges)
    assert G.in_degree()[2] == weighted_degree
    assert list(traverse(G)) == expected


def test_topological_sort_cycle():
    G = eg.DiGraph([(0, 1), (1, 2), (2, 0)])
    with pytest.raises(AssertionError, match="contains a cycle"):
        list(operation.topological_sort(G))


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_selfloop_edges_variants(graph_type):
    G = graph_type()
    G.add_edge(0, 0, key="x", label="loop")
    G.add_edge(0, 0, key="z", weight=3)
    G.add_edge(1, 1, key="y", label="loop2")
    assert eg.number_of_selfloops(G) == 3
    assert list(eg.selfloop_edges(G)) == [(0, 0), (0, 0), (1, 1)]
    assert list(eg.selfloop_edges(G, data=True)) == [
        (0, 0, {"label": "loop"}),
        (0, 0, {"weight": 3}),
        (1, 1, {"label": "loop2"}),
    ]
    assert list(eg.selfloop_edges(G, keys=True)) == [
        (0, 0, "x"),
        (0, 0, "z"),
        (1, 1, "y"),
    ]
    assert list(eg.selfloop_edges(G, keys=True, data=True)) == [
        (0, 0, "x", {"label": "loop"}),
        (0, 0, "z", {"weight": 3}),
        (1, 1, "y", {"label": "loop2"}),
    ]
    assert list(eg.selfloop_edges(G, keys=True, data="label")) == [
        (0, 0, "x", "loop"),
        (0, 0, "z", None),
        (1, 1, "y", "loop2"),
    ]


def test_number_of_selfloops():
    G = eg.MultiGraph()
    G.add_edges_from([(0, 0), (1, 1), (1, 2)])
    assert eg.number_of_selfloops(G) == 2


def test_density_undirected():
    G = eg.complete_graph(5)
    d = eg.density(G)
    assert pytest.approx(d, 0.01) == 1.0


def test_density_directed():
    G = eg.DiGraph()
    G.add_edges_from([(0, 1), (1, 2)])
    d = eg.density(G)
    assert pytest.approx(d, 0.01) == 2 / (3 * (3 - 1))  # 2/6


def test_topological_generations_linear():
    G = eg.DiGraph()
    G.add_edges_from([(1, 2), (2, 3), (3, 4)])
    generations = list(operation.topological_generations(G))
    assert generations == [[1], [2], [3], [4]]


def test_topological_generations_branching():
    G = eg.DiGraph()
    G.add_edges_from([(1, 2), (1, 3), (2, 4), (3, 4)])
    generations = list(operation.topological_generations(G))
    # Valid topological generations: [1], [2, 3], [4]
    assert len(generations) == 3
    assert generations[0] == [1]
    assert sorted(generations[1]) == [2, 3]
    assert generations[2] == [4]
