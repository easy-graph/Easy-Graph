import copy
import pickle

from collections import OrderedDict
from collections import UserDict
from collections import defaultdict
from functools import partial

import pytest

import easygraph as eg


class DefaultRows(eg.MultiDiGraph):
    adjlist_outer_dict_factory = partial(defaultdict, dict)


@pytest.mark.parametrize(
    "graph_type, updates",
    [
        (eg.DiGraph, {(1, 2): 5, (0, 2): 7}),
        (DefaultRows, {(1, 2, 0): 5, (0, 2, 0): 7}),
    ],
)
def test_setting_attributes_skips_missing_edges_and_sources(graph_type, updates):
    graph = graph_type()
    graph.adjlist_inner_dict_factory = partial(defaultdict, dict)
    graph.add_nodes_from([1, 2])
    eg.set_edge_attributes(graph, updates, "weight")
    assert list(eg.topological_sort(graph)) == [1, 2]
    assert graph.adj == graph.pred == {1: {}, 2: {}}


def test_reverse_copy_keeps_non_string_keys_and_owns_its_weights():
    graph = eg.DiGraph()
    graph.add_edge(1, 2)
    graph[1][2][0] = "tag"
    view = eg.reverse_view(graph)
    for clone in (view.copy(), copy.copy(view), view.clone()):
        assert clone.e[:2] == ([(1, 0)], [1])
        assert clone[2][1] == {0: "tag"}
        assert clone[2][1] is clone.pred[1][2]
        assert clone[2][1] is not graph[1][2]
        clone[2][1]["weight"] = 7
        assert clone.e[1] == [7]
        assert graph.e[1] == view.e[1] == [1]


@pytest.mark.parametrize("mapping", [UserDict, OrderedDict])
def test_bulk_weights_refresh_unbound_parallel_edge_mappings(mapping):
    graph = eg.MultiGraph()
    graph.add_edge("a", "b", key="k")
    graph["a"]["b"]["k"] = mapping(weight=2)
    assert graph.size(weight="weight") == 2
    assert graph.e[1] == [2]
    eg.set_edge_attributes(graph, 3, "weight")
    assert graph.size(weight="weight") == 3
    assert graph.e[1] == [3]
    eg.set_edge_attributes(graph, {("b", "a", "k"): {"weight": 5}})
    assert graph.e[1] == [5]


@pytest.mark.parametrize("graph_type", [eg.DiGraph, eg.MultiDiGraph])
@pytest.mark.parametrize("mode", ["pickle", "deepcopy"])
@pytest.mark.parametrize("view_first", [False, True])
def test_restore_graph_with_its_own_reverse_view(graph_type, mode, view_first):
    graph = graph_type()
    graph.add_edge(1, 2, weight=2)
    reverse = eg.reverse_view(graph)
    graph.graph["reverse"] = reverse
    graph.graph["forward"] = eg.reverse_view(reverse)
    pair = (reverse, graph) if view_first else (graph, reverse)
    if mode == "pickle":
        pair = pickle.loads(pickle.dumps(pair))
    else:
        pair = copy.deepcopy(pair)
    restored, view = reversed(pair) if view_first else pair
    assert restored.graph["reverse"] is view
    assert view.graph is restored.graph
    assert view[2][1] is restored[1][2]
    assert view.e[:2] == ([(1, 0)], [2])
    forward = restored.graph["forward"]
    assert forward.e[:2] == ([(0, 1)], [2])
    restored.edges[0][-1]["weight"] = 3
    assert forward.e[1] == view.e[1] == restored.e[1] == [3]
    view.edges[0][-1]["weight"] = 5
    assert forward.e[1] == view.e[1] == restored.e[1] == [5]
    assert graph.e[1] == [2]
