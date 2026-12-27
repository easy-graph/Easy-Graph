import copy
import gc
import json
import pickle
import weakref

from collections import OrderedDict
from collections import UserDict
from collections import defaultdict
from functools import partial

import pytest

import easygraph as eg

from easygraph.classes._state_tracking import subscribe


GRAPH_TYPES = (eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph)


class ValidatedAttrs(dict):
    __slots__ = ("marker", "writes")

    def __init__(self, marker):
        self.marker = marker
        self.writes = 0
        super().__init__(seed=marker)

    def __setitem__(self, key, value):
        if key == "weight" and value < 0:
            raise ValueError("negative weight")
        self.writes += 1
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def describe(self):
        return self.marker, self.writes


class AliasedAttrs(ValidatedAttrs):
    def __getitem__(self, key):
        return super().__getitem__(key.lower() if isinstance(key, str) else key)

    def get(self, key, default=None):
        return super().get(key.lower() if isinstance(key, str) else key, default)


def validated_factory():
    return ValidatedAttrs("factory-state")


def aliased_factory():
    return AliasedAttrs("aliases")


def attrs(graph, u="u", v="v", key="first"):
    value = graph[u][v]
    return value[key] if graph.is_multigraph() else value


def add(graph, u="u", v="v", key="first", **data):
    if graph.is_multigraph():
        graph.add_edge(u, v, key=key, **data)
    else:
        graph.add_edge(u, v, **data)


@pytest.mark.parametrize("graph_type", GRAPH_TYPES)
@pytest.mark.parametrize(
    "factory,base",
    [
        (validated_factory, ValidatedAttrs),
        (OrderedDict, OrderedDict),
        (partial(defaultdict, list), defaultdict),
        (UserDict, UserDict),
    ],
)
def test_factory_type_state_mutation_and_actual_mapping_storage(
    graph_type, factory, base
):
    graph = graph_type()
    graph.edge_attr_dict_factory = factory
    add(graph, weight=2, other=7)
    data = attrs(graph)
    assert isinstance(data, base)
    assert dict(data)["weight"] == 2
    if isinstance(data, dict):
        assert json.loads(json.dumps(data)) == dict(data)
    if base is ValidatedAttrs:
        assert data.describe() == ("factory-state", 2)
    if base is defaultdict:
        generation = graph._mutation_generation
        assert data["new_default"] == []
        assert graph._mutation_generation == generation + 1
        assert data.default_factory is list
    if base is OrderedDict:
        assert list(data) == ["weight", "other"]
        data.move_to_end("weight")
        assert list(data) == ["other", "weight"]
    graph.cache["degree"] = object()
    generation = graph._mutation_generation
    data.update(weight=5, other=9)
    assert data["weight"] == 5
    assert graph.cache == {}
    assert graph._mutation_generation == generation + 1
    if base is ValidatedAttrs:
        assert data.writes == 4
        generation = graph._mutation_generation
        with pytest.raises(ValueError):
            data["weight"] = -1
        assert data["weight"] == 5
        assert graph._mutation_generation == generation


def test_defaultdict_custom_missing_only_invalidates_on_insertion():
    class Attrs(defaultdict):
        def __missing__(self, key):
            if key == "virtual":
                return 7
            return super().__missing__(key)

    graph = eg.Graph()
    graph.edge_attr_dict_factory = partial(Attrs, int)
    add(graph)
    data = attrs(graph)
    assert graph.degree()["u"] == 1
    generation = graph._mutation_generation
    assert data["virtual"] == 7 and "virtual" not in data
    assert graph._mutation_generation == generation
    assert data["weight"] == 0
    assert graph.degree()["u"] == 0
    assert data["weight"] == 0
    assert graph._mutation_generation == generation + 1


@pytest.mark.parametrize("graph_type", GRAPH_TYPES)
def test_factory_called_only_for_a_new_edge(graph_type):
    graph = graph_type()
    calls = []

    def factory():
        calls.append(1)
        return {"default": "kept"}

    graph.edge_attr_dict_factory = factory
    add(graph, weight=1)
    original = attrs(graph)
    add(graph, weight=2)
    assert attrs(graph) is original
    assert len(calls) == 1
    assert original["default"] == "kept"


@pytest.mark.parametrize("graph_type", GRAPH_TYPES)
def test_shared_factory_mapping_invalidates_all_graph_owners_once(graph_type):
    shared = {"weight": 1}
    first, second = graph_type(), graph_type()
    first.edge_attr_dict_factory = second.edge_attr_dict_factory = lambda: shared
    add(first)
    add(first, "v", "w", key="second")
    add(second)
    data = attrs(first)
    assert data is attrs(first, "v", "w", "second") is attrs(second)
    seen = []

    def listener(graph, generation, mapping, keys):
        if mapping is not None:
            seen.append((graph, mapping, keys))

    unsub = [subscribe(graph, listener) for graph in (first, second)]
    before = [graph._mutation_generation for graph in (first, second)]
    for graph in (first, second):
        graph.cache["degree"] = object()
    data["weight"] = 4
    assert [graph._mutation_generation for graph in (first, second)] == [
        v + 1 for v in before
    ]
    assert first.cache == second.cache == {}
    assert len(seen) == 2 and all(
        mapping is data and keys == frozenset({"weight"}) for _, mapping, keys in seen
    )
    for fn in unsub:
        fn()
    weak = weakref.ref(second)
    del second
    # The diagnostic listener records graph arguments strongly.
    seen.clear()
    unsub.clear()
    del graph, fn
    gc.collect()
    assert weak() is None
    generation = first._mutation_generation
    data["weight"] = 8
    assert first._mutation_generation == generation + 1


@pytest.mark.parametrize("graph_type", GRAPH_TYPES)
@pytest.mark.parametrize(
    "factory", [validated_factory, OrderedDict, partial(defaultdict, list), UserDict]
)
@pytest.mark.parametrize("mode", ["deepcopy", "copy", 0, pickle.HIGHEST_PROTOCOL])
def test_custom_factory_copy_and_pickle_preserve_behavior_and_rebind_owner(
    graph_type, factory, mode
):
    graph = graph_type()
    graph.edge_attr_dict_factory = factory
    add(graph, weight=2)
    source = attrs(graph)
    if mode == "deepcopy":
        restored = copy.deepcopy(graph)
    elif mode == "copy":
        restored = copy.copy(graph)
    else:
        restored = pickle.loads(pickle.dumps(graph, protocol=mode))
    target = attrs(restored)
    assert isinstance(target, source._eg_base_type)
    if isinstance(target, ValidatedAttrs):
        assert target.marker == source.marker
        assert target.describe()[0] == "factory-state"
    if isinstance(target, defaultdict):
        assert target.default_factory is list
    before = graph._mutation_generation
    generation = restored._mutation_generation
    target["weight"] = 5
    assert restored._mutation_generation == generation + 1
    assert graph._mutation_generation == before
    assert source["weight"] == 2
    if graph.is_directed():
        assert restored._adj["u"]["v"] is restored._pred["v"]["u"]
    else:
        assert restored._adj["u"]["v"] is restored._adj["v"]["u"]


@pytest.mark.parametrize("mode", ["deepcopy", 0, pickle.HIGHEST_PROTOCOL])
def test_custom_cycles_and_shared_graph_serialization(mode):
    first, second = eg.Graph(), eg.DiGraph()
    shared = ValidatedAttrs("shared")
    first.edge_attr_dict_factory = second.edge_attr_dict_factory = partial(
        lambda x: x, shared
    )
    add(first, weight=2)
    add(second)
    data = attrs(first)
    data["cycle"] = data
    data["first_graph"] = first
    first.graph["alias"] = data
    # These local factory closures are not serializable themselves. Factory
    # results and their shared owner bindings are the subject of this check.
    first.edge_attr_dict_factory = second.edge_attr_dict_factory = validated_factory
    pair = (
        copy.deepcopy((first, second))
        if mode == "deepcopy"
        else pickle.loads(pickle.dumps((first, second), protocol=mode))
    )
    a, b = pair
    restored = attrs(a)
    assert restored is attrs(b) is a.graph["alias"]
    assert restored["cycle"] is restored and restored["first_graph"] is a
    before = a._mutation_generation, b._mutation_generation
    restored["weight"] = 9
    assert (a._mutation_generation, b._mutation_generation) == (
        before[0] + 1,
        before[1] + 1,
    )
    assert data["weight"] == 2


def test_lookup_aliases_keep_edge_scope_and_invalidate_all_attributes():
    graph = eg.Graph()
    graph.edge_attr_dict_factory = aliased_factory
    add(graph, weight=2)
    seen = []

    def listener(g, generation, data, keys):
        if data is not None:
            seen.append(keys)

    unsubscribe = subscribe(graph, listener)
    attrs(graph)["weight"] = 5
    assert attrs(graph).get("WEIGHT") == 5
    assert seen == [None]
    unsubscribe()


def test_partial_custom_update_failure_still_invalidates_committed_values():
    graph = eg.Graph()
    graph.edge_attr_dict_factory = validated_factory
    add(graph, weight=1)
    before = graph._mutation_generation
    with pytest.raises(ValueError):
        attrs(graph).update([("other", 9), ("weight", -2)])
    assert attrs(graph)["other"] == 9 and attrs(graph)["weight"] == 1
    assert graph._mutation_generation == before + 1


@pytest.mark.parametrize("mode", ["deepcopy", 0, pickle.HIGHEST_PROTOCOL])
def test_ordered_factory_reordered_items_survive_serialization(mode):
    graph = eg.Graph()
    graph.edge_attr_dict_factory = OrderedDict
    add(graph, weight=1, other=2)
    data = attrs(graph)
    data.move_to_end("weight")
    restored = (
        copy.deepcopy(graph)
        if mode == "deepcopy"
        else pickle.loads(pickle.dumps(graph, protocol=mode))
    )
    assert list(attrs(restored)) == ["other", "weight"]


@pytest.mark.parametrize("factory", [OrderedDict, partial(defaultdict, list), UserDict])
def test_standalone_mapping_copy_has_no_graph_owner(factory):
    graph = eg.Graph()
    graph.edge_attr_dict_factory = factory
    add(graph, weight=2)
    generation = graph._mutation_generation
    copied = attrs(graph).copy()
    copied["weight"] = 3
    assert graph._mutation_generation == generation
    assert attrs(graph)["weight"] == 2


@pytest.mark.parametrize(
    "factory", [validated_factory, OrderedDict, partial(defaultdict, list), UserDict]
)
@pytest.mark.parametrize(
    "operation", ["delete", "pop", "popitem", "clear", "setdefault", "ior"]
)
def test_custom_mapping_mutators_notify_once_and_match_factory(factory, operation):
    graph = eg.Graph()
    graph.edge_attr_dict_factory = factory
    add(graph, weight=2, other=3)
    data = attrs(graph)
    expected = factory()
    expected.update(weight=2, other=3)

    def perform(mapping):
        if operation == "delete":
            del mapping["weight"]
        elif operation == "pop":
            return mapping.pop("weight")
        elif operation == "popitem":
            return mapping.popitem()
        elif operation == "clear":
            mapping.clear()
        elif operation == "setdefault":
            return mapping.setdefault("new", 4)
        elif mapping is expected and not hasattr(type(mapping), "__ior__"):
            # Python 3.8 lacks in-place union on the original mapping.
            mapping.update(weight=8)
        else:
            mapping |= {"weight": 8}

    generation = graph._mutation_generation
    assert perform(data) == perform(expected)
    assert dict(data) == dict(expected)
    assert graph._mutation_generation == generation + 1
