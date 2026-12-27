import copy
import pickle

import pytest

import easygraph as eg

from easygraph.classes._state_tracking import subscribe


def edge_attrs(graph):
    data = graph["u"]["v"]
    return data["first"] if graph.is_multigraph() else data


@pytest.mark.parametrize(
    "graph_type", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph]
)
@pytest.mark.parametrize(
    "mode", ["deepcopy", "copy", *range(pickle.HIGHEST_PROTOCOL + 1)]
)
def test_restored_edge_state_has_its_own_owner(graph_type, mode):
    graph = graph_type()
    if graph.is_multigraph():
        graph.add_edge("u", "v", key="first", weight=2)
        graph.add_edge("u", "v", key="second", weight=9)
    else:
        graph.add_edge("u", "v", weight=2)
    graph.add_edge("u", "u", weight=3)
    graph.add_node("isolate", group=["one"])
    # A process-local handle must not be copied or serialized.
    graph.cache["__eggpu_cpp_graph__:directed"] = lambda: None
    observed = []

    def listener(*args):
        observed.append(args)

    unsubscribe = subscribe(graph, listener)
    if mode == "deepcopy":
        restored = copy.deepcopy(graph)
    elif mode == "copy":
        restored = copy.copy(graph)
    else:
        restored = pickle.loads(pickle.dumps(graph, protocol=mode))
    assert set(restored) == set(graph)
    assert not any(k.startswith("__eggpu") for k in restored.cache)
    assert graph.cache["__eggpu_cpp_graph__:directed"] is not None
    restored.cache["degree"] = object()
    generation = restored._mutation_generation
    edge_attrs(restored)["weight"] = 5
    assert restored.cache == {}
    assert restored._mutation_generation == generation + 1
    assert edge_attrs(graph)["weight"] == 2
    assert observed == []
    if graph.is_directed():
        assert restored._adj["u"]["v"] is restored._pred["v"]["u"]
    else:
        assert restored._adj["u"]["v"] is restored._adj["v"]["u"]
    if graph.is_multigraph():
        assert restored["u"]["v"]["second"]["weight"] == 9
    edge_attrs(graph)["weight"] = 7
    assert observed
    assert edge_attrs(restored)["weight"] == 5
    unsubscribe()


@pytest.mark.parametrize("mode", ["pickle", "deepcopy"])
def test_restore_preserves_cyclic_attributes_and_edge_aliases(mode):
    graph = eg.DiGraph()
    graph.add_edge("u", "v", weight=2)
    attrs = graph["u"]["v"]
    attrs["cycle"] = attrs
    attrs["graph"] = graph
    graph.graph["edge_alias"] = attrs
    restored = (
        pickle.loads(pickle.dumps(graph)) if mode == "pickle" else copy.deepcopy(graph)
    )
    restored_attrs = restored["u"]["v"]
    assert restored.graph["edge_alias"] is restored_attrs
    assert restored_attrs["cycle"] is restored_attrs
    assert restored_attrs["graph"] is restored
    generation = restored._mutation_generation
    restored.graph["edge_alias"]["weight"] = 5
    assert restored._mutation_generation == generation + 1


@pytest.mark.parametrize("mode", ["pickle", "deepcopy"])
def test_standalone_edge_copy_does_not_retain_graph(mode):
    graph = eg.Graph()
    graph.add_edge("u", "v", weight=2)
    attrs = graph["u"]["v"]
    restored = (
        pickle.loads(pickle.dumps(attrs)) if mode == "pickle" else copy.deepcopy(attrs)
    )
    generation = graph._mutation_generation
    restored["weight"] = 5
    assert graph._mutation_generation == generation
    assert attrs["weight"] == 2
