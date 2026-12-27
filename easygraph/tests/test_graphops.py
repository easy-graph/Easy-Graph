import pickle

from collections import UserDict
from collections import defaultdict

import pytest

import easygraph as eg

from easygraph.classes.operation import topological_generations
from easygraph.tests.test_edge_attr_factory import validated_factory


@pytest.mark.parametrize("kind", [eg.MultiGraph, eg.MultiDiGraph])
def test_missing_parallel_edge_read_does_not_create_an_arc(kind):
    class AutoRows(kind):
        adjlist_inner_dict_factory = staticmethod(lambda: defaultdict(dict))

    g = AutoRows()
    g.add_nodes_from([0, 1])
    assert not g.has_edge(0, 1, "missing")
    assert g.get_edge_data(0, 1, default=7) == 7
    assert not g[0] and not g[1]
    g.add_edge(0, 1, key="first", weight=0)
    assert g.has_edge(0, 1, "first") and g.get_edge_data(0, 1, "first")["weight"] == 0
    if g.is_directed():
        assert list(eg.topological_sort(g)) == [0, 1]


@pytest.mark.parametrize("graph_type", [eg.DiGraph, eg.MultiDiGraph])
def test_topology_counts_arcs_and_preserves_source_order(graph_type):
    graph = graph_type()
    source = ("source", 1)
    graph.add_nodes_from(["end", source, "alone", 7])
    graph.add_edge(source, "middle", weight=2)
    if graph.is_multigraph():
        graph.add_edge(source, "middle", key="parallel", weight=-3)
    graph.add_edge(7, "end", weight=0)
    graph.add_edge("middle", "end", weight=-1)

    assert list(topological_generations(graph)) == [
        [source, "alone", 7],
        ["middle"],
        ["end"],
    ]
    assert list(eg.topological_sort(graph)) == [source, "alone", 7, "middle", "end"]
    assert graph.in_degree()["middle"] == (-1 if graph.is_multigraph() else 2)
    graph.add_edge("end", source, weight=0)
    with pytest.raises(AssertionError, match="contains a cycle"):
        list(eg.topological_sort(graph))


@pytest.mark.parametrize(
    "graph_type, factory",
    [(eg.DiGraph, dict), (eg.MultiDiGraph, dict), (eg.MultiDiGraph, UserDict)],
)
def test_reverse_view_tracks_topology_and_weights(graph_type, factory):
    graph = graph_type()
    graph.edge_attr_dict_factory = factory
    multi = graph.is_multigraph()
    view = graph.reverse(copy=False) if multi else eg.reverse_view(graph)
    assert view.e[:2] == ([], [])
    graph.add_node("isolate")
    graph.add_edge(1, 2, weight=3)
    if multi:
        graph.add_edge(1, 2, key="second", weight=4)
        assert list(view[2][1]) == [0, "second"]
        assert view.e[:2] == ([(2, 1), (2, 1)], [3, 4])
        graph.remove_edge(1, 2, key="second")
    assert view.e[:2] == ([(2, 1)], [3])
    assert graph.e[:2] == ([(1, 2)], [3])
    assert view[2][1] is graph[1][2]
    assert list(view.predecessors(1)) == [2]
    assert list(view) == ["isolate", 1, 2]

    graph.edges[0][-1]["weight"] = 6
    assert view.e[1] == [6]
    view.edges[0][-1]["weight"] = 9
    assert graph.e[1] == [9]
    restored, reverse = pickle.loads(pickle.dumps((graph, view)))
    assert reverse.e[1] == [9]
    restored.edges[0][-1]["weight"] = 1
    assert reverse.e[1] == [1] and view.e[1] == [9]
    graph.remove_edge(1, 2)
    graph.remove_node("isolate")
    assert view.e[:2] == ([], [])
    assert view.node_index == {1: 0, 2: 1}

    view.add_edge(1, 2, weight=5)
    del view
    assert graph.e[:2] == ([(1, 0)], [5])
    graph.edges[0][-1]["weight"] = 8
    assert graph.e[1] == [8]


@pytest.mark.parametrize(
    "graph_type", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph]
)
def test_bulk_attributes_keep_live_mappings_and_edge_keys(graph_type):
    graph = graph_type()
    graph.edge_attr_dict_factory = UserDict
    graph.add_edge(1, 2, weight=3)
    if graph.is_multigraph():
        graph.add_edge(1, 2, key="a", weight=7)
    graph.add_edge(2, 2, weight=1)
    entries = [edge[-1] for edge in graph.edges]
    assert graph.e[1][-1] == 1
    labels = []
    eg.set_edge_attributes(graph, labels, "labels")
    eg.set_edge_attributes(graph, 5, "weight")
    assert graph.e[1] == [5] * len(entries)
    for edge, original in zip(graph.edges, entries):
        assert isinstance(original, UserDict) and edge[-1] is original
        assert original["labels"] is labels
    if graph.is_multigraph():
        eg.set_edge_attributes(graph, {(1, 2, "a"): 9, (1, 2, "absent"): 4}, "weight")
        eg.set_edge_attributes(graph, {(1, 2, 0): {"weight": 6}})
        assert graph.e[1] == [6, 9, 5]


def test_plain_parallel_edge_attributes_invalidate_cached_weights():
    graph = eg.MultiGraph()
    graph.add_edge("a", "b", key="k")
    graph["a"]["b"]["k"] = {"weight": 2}
    assert graph.size(weight="weight") == 2
    eg.set_edge_attributes(graph, 3, "weight")
    assert graph.size(weight="weight") == 3
    eg.set_edge_attributes(graph, {("b", "a", "k"): {"weight": 5}})
    assert graph.size(weight="weight") == 5


def test_star_updates_do_not_rebuild_snapshots_per_item():
    class SnapshotGraph(eg.DiGraph):
        copied_entries = 0

        @property
        def nodes(self):
            self.copied_entries += len(self)
            return super().nodes.copy()

        def __getitem__(self, node):
            row = super().__getitem__(node)
            self.copied_entries += len(row)
            return row.copy()

    graph = SnapshotGraph()
    graph.add_edges_from([("hub", n) for n in range(32)])
    eg.set_node_attributes(graph, 7, "level")
    eg.set_node_attributes(graph, {n: n for n in range(33)}, "rank")
    eg.set_node_attributes(graph, {n: {"cost": -n} for n in range(32)})
    eg.set_edge_attributes(graph, 3, "weight")
    assert all(data["weight"] == 3 for _, _, data in graph.edges)
    eg.set_edge_attributes(graph, {("hub", n): n for n in range(33)}, "weight")
    eg.set_edge_attributes(graph, {("hub", n): {"cost": n} for n in range(32)})
    assert graph.copied_entries <= 3 * len(graph)
    assert graph.size(weight="weight") == sum(range(32))
    assert graph.nodes[6] == {"level": 7, "rank": 6, "cost": -6}
    assert graph.get_edge_data("hub", 6)["cost"] == 6
    assert 32 not in graph


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_invalid_multiedge_leaves_no_nodes_or_stale_index(graph_type):
    graph = graph_type()
    assert graph.node_index == {}
    generation = graph._mutation_generation
    with pytest.raises(ValueError):
        graph.add_edge(1, None)
    with pytest.raises(TypeError):
        graph.add_edge(1, [])
    with pytest.raises(TypeError):
        graph.add_edge(1, 2, key=[])
    assert list(graph) == [] and graph.node_index == {}
    assert graph.edges == [] and graph.adj == {}
    if graph.is_directed():
        assert graph.pred == {}
    assert graph._mutation_generation == generation


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
@pytest.mark.parametrize("other_graph", [False, True])
def test_rejected_reverse_row_preserves_shared_edges(graph_type, other_graph):
    class Row(dict):
        def __setitem__(self, neighbor, data):
            if neighbor == "a":
                raise ValueError("rejected neighbor")
            super().__setitem__(neighbor, data)

    graph = graph_type()
    graph.adjlist_inner_dict_factory = Row
    graph.add_node("a")
    owner = graph_type() if other_graph else graph
    shared = {}
    owner.edge_attr_dict_factory = graph.edge_attr_dict_factory = lambda: shared
    owner.add_edge("x", "y", weight=1)
    data = owner["x"]["y"][0]
    index = graph.node_index
    generation = graph._mutation_generation
    with pytest.raises(ValueError, match="rejected neighbor"):
        graph.add_edge("a", "b", weight=9)
    assert owner["x"]["y"][0] is data and data == {"weight": 1}
    assert graph.node_index == index and list(graph) == list(index)
    assert graph["a"] == {} and "b" not in graph.adj
    if graph.is_directed():
        assert graph.pred["a"] == {} and "b" not in graph.pred
    assert graph._mutation_generation == generation
    if other_graph:
        data["weight"] = 2
        assert graph._mutation_generation == generation


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_partial_shared_attribute_write_preserves_only_the_original_edge(graph_type):
    graph = graph_type()
    shared = validated_factory()
    graph.edge_attr_dict_factory = lambda: shared
    graph.add_edge(0, 1, cost=1)
    assert graph.size("cost") == 1
    with pytest.raises(ValueError, match="negative weight"):
        graph.add_edge(1, 2, cost=3, weight=-1)
    assert 2 not in graph and graph.size() == 1
    assert graph[0][1][0]["cost"] == graph.size("cost") == 3


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_rejected_parallel_key_restores_both_rows_and_edge_count(graph_type):
    class Keys(dict):
        def __setitem__(self, key, data):
            super().__setitem__(key, data)
            if len(self) > 1:
                raise ValueError("parallel edge")

    graph = graph_type()
    graph.edge_key_dict_factory = Keys
    graph.add_edge(1, 2, weight=3)
    keys = graph[1][2]
    assert graph.size() == 1
    generation = graph._mutation_generation
    with pytest.raises(ValueError, match="parallel edge"):
        graph.add_edge(1, 2, weight=7)
    reverse = graph.pred if graph.is_directed() else graph.adj
    assert graph[1][2] is reverse[2][1] is keys
    assert graph.number_of_edges(1, 2) == graph.size() == 1
    assert keys == {0: {"weight": 3}}
    assert graph._mutation_generation == generation


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_invalid_bulk_multiedge_keeps_only_successful_records(graph_type):
    graph = graph_type()
    graph.edge_attr_dict_factory = validated_factory
    data = {0: "tag", "key": "label", "attr": "literal", "weight": 4}
    with pytest.raises(ValueError, match="negative weight"):
        graph.add_edges_from(
            [(1, 2, "ok", data), (2, 3, "bad", {"weight": -1})], weight=2
        )
    assert list(graph) == [1, 2]
    assert graph.edges == [(1, 2, "ok", {"seed": "factory-state", **data})]
    if graph.is_directed():
        assert 3 not in graph.pred


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_invalid_weight_does_not_publish_a_parallel_edge(graph_type):
    graph = graph_type()
    graph.edge_attr_dict_factory = validated_factory
    graph.add_weighted_edge(1, 2, 3)
    generation = graph._mutation_generation
    with pytest.raises(ValueError, match="negative weight"):
        graph.add_weighted_edge(1, 2, -1)
    assert list(graph[1][2]) == [0]
    assert graph.size(weight="weight") == 3
    assert graph._mutation_generation == generation


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
def test_bulk_multiedges_keep_subclass_hook_and_non_keyword_data(graph_type):
    class Tagged(graph_type):
        def add_edge(self, u, v, key=None):
            return super().add_edge(u, v, key, tagged=True)

    graph = Tagged()
    assert graph.add_edges_from([(1, 2, "k", {0: "tag"})]) == ["k"]
    graph.add_weighted_edge(1, 2, 3)
    assert graph[1][2]["k"] == {"tagged": True, 0: "tag"}
    assert graph[1][2][1] == {"tagged": True, "weight": 3}
    graph.edge_attr_dict_factory = validated_factory
    with pytest.raises(ValueError, match="negative weight"):
        graph.add_edges_from([(2, 3, {"weight": -1})])
    assert list(graph) == [1, 2] and graph.size() == 2


@pytest.mark.parametrize("graph_type", [eg.MultiGraph, eg.MultiDiGraph])
@pytest.mark.parametrize("warm", [False, True])
def test_edge_key_sees_current_indices_even_after_rollback(graph_type, warm):
    class Indexed(graph_type):
        def new_edge_key(self, u, v):
            key = self.node_index[v]
            assert self.index2node[key] == v
            return key

    graph = Indexed()
    if warm:
        assert graph.node_index == graph.index2node == {}
    assert graph.add_edge("a", "b") == 1
    graph.edge_attr_dict_factory = validated_factory
    with pytest.raises(ValueError, match="negative weight"):
        graph.add_edge("a", "c", weight=-1)
    assert graph.node_index == {"a": 0, "b": 1}
    assert graph.index2node == {0: "a", 1: "b"}


def test_multidigraph_merges_explicit_keywords_without_editing_defaults():
    graph = eg.MultiDiGraph()
    defaults = {"color": "red", "weight": 1, 0: "tag"}
    graph.add_edge("a", "b", key="k", attr=defaults, weight=5)
    data = graph["a"]["b"]["k"]
    assert data == {"color": "red", "weight": 5, 0: "tag"}
    assert defaults["weight"] == 1 and graph.out_degree["a"] == 5
    graph.add_edge("a", "b", key="k", attr={"color": "blue"}, weight=7)
    graph.add_edge("a", "b", attr=None, weight=3)
    assert graph.pred["b"]["a"]["k"] is data
    assert data == {"color": "blue", "weight": 7, 0: "tag"}
    assert graph.out_degree["a"] == 10
