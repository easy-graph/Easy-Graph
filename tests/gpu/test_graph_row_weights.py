"""Host-side edge input and weight extraction for ordinary graphs."""

import pytest

import easygraph as eg
import easygraph.functions._host_paths as _host_paths

from easygraph.gpu import _prepared_graph as views


@pytest.fixture(scope="module")
def cpp():
    module = pytest.importorskip("cpp_easygraph")
    if not hasattr(module, "_graph_stream_rows"):
        pytest.skip("requires the compiled graph views")
    return module


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_integer_metadata_in_weight_columns(kind, cpp):
    graph = kind(
        [
            (0, 1, {7: 4, "weight": 0}),
            (0, 2, {"weight": 2.5, -3: 1}),
            (1, 2, {1 << 100: "missing"}),
        ]
    )
    state = views.PreparedGraph(graph, None)
    state._snapshot_edges("weight")
    before = state._weights["weight"]
    assert before.tolist() == [0, 2.5, 1]
    key = "".join(("wei", "ght"))
    column = cpp._graph_weights(state._attrs, key, state.n, type(graph[0][1]))
    assert column.tolist() == before.tolist()
    assert state.edges(7)[2].tolist() == [4, 1, 1]
    graph[0][1]["weight"] = 9
    state.refresh()
    assert state.edges("weight")[2].tolist() == [9, 2.5, 1]
    assert before[0] == 0


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_partial_update_invalidates_paths_and_snapshot(kind):
    error = LookupError("second field")

    class BadKey:
        def __hash__(self):
            return hash("tag")

        def __eq__(self, other):
            raise error

    graph = kind([(0, 1, {"weight": 1, "tag": 2})])
    state = views.PreparedGraph(graph, None)
    before = state.csr("weight")[2]
    assert eg.Dijkstra(graph, 0)[1] == 1
    with pytest.raises(LookupError) as caught:
        graph[0][1].update({"weight": 5, BadKey(): 3})
    assert caught.value is error
    assert graph[0][1] == {"weight": 5, "tag": 2}
    assert eg.Dijkstra(graph, 0)[1] == eg.BellmanFord(graph, 0)[1] == 5
    assert eg.multi_source_dijkstra(graph, [0])[0][1] == 5
    state.refresh()
    assert state.csr("weight")[2][0] == 5 and before[0] == 1


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_small_component_skips_unsupported_path_index(kind, cpp, monkeypatch):
    graph = kind()
    graph.add_nodes_from(range(4096))
    graph.add_weighted_edges_from((i, i + 1, 2) for i in range(31))
    monkeypatch.setattr(
        _host_paths, "_snapshot", lambda *a, **kw: pytest.fail("full index")
    )
    for data in ({7: 1, "weight": 2}, {"weight": 2, 7: 1}):
        graph.add_edges_from([(4094, 4095, data)])
        assert eg.Dijkstra(graph, 0)[31] == 62
        with monkeypatch.context() as patch:
            patch.setattr(
                cpp, "_graph_path_weight_flags", lambda *a: pytest.fail("full scan")
            )
            assert eg.multi_source_dijkstra(graph, [0, 1])[1][31] == 60
        graph.remove_edge(4094, 4095)


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_late_collision_after_identical_weight_key(cpp, metadata, warm):
    key = "weight"

    class Alias(int):
        armed = False

        def __hash__(self):
            return hash(key)

        def __eq__(self, other):
            if self.armed:
                raise LookupError("late collision")
            return self is other

    graph = eg.Graph([(0, 1)])
    attrs = graph[0][1]
    first, last = Alias(1), Alias(2)
    if metadata:
        attrs[7] = 4
    attrs[first] = attrs[key] = 1
    del attrs[first]  # Insertion order differs from lookup order.
    attrs[last] = 2
    last.armed = not warm
    state = views.PreparedGraph(graph, None)
    state._snapshot_edges(key)
    assert not state._weights
    if warm:
        assert eg.Dijkstra(graph, 0, key)[1] == 1
        assert state.csr(key)[2][0] == 1
    last.armed = True
    if warm and hasattr(cpp, "_GraphPathRows"):
        import numpy as np

        with pytest.raises(LookupError, match="late collision"):
            state.cached_path_order(0, np.array([0.0, 1.0]), key)
    assert cpp._graph_weights([attrs], key, 2, type(attrs)) is None
    assert cpp._graph_weights([{key: 1, True: 2}], key, 2, dict) is None
    for call in (
        lambda: attrs.get(key),
        lambda: state.edges(key),
        lambda: state.csr(key, reverse=True),
        lambda: state.freeze_csr(key),
        lambda: eg.Dijkstra(graph, 0, key),
        lambda: eg.BellmanFord(graph, 0, key),
        lambda: eg.multi_source_dijkstra(graph, [0, 1], key),
        lambda: eg.multi_source_bellman_ford(graph, [0, 1], key),
    ):
        with pytest.raises(LookupError, match="late collision"):
            call()


class SwitchableKey:
    enabled = False

    def __hash__(self):
        return hash("weight")

    def __eq__(self, other):
        return self.enabled and other == "weight"


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("python", [False, True])
def test_live_key_after_snapshot_only_rechecks_affected_edges(
    kind, python, monkeypatch
):
    if python:
        import easygraph.classes._native_graphs as native

        monkeypatch.setattr(native, "_cpp", None)
        monkeypatch.setattr(views, "_native", lambda: None)

    graph = kind([(0, 1), (2, 3, {7: "metadata", "weight": 1})])
    state = views.PreparedGraph(graph, views.DeviceViews(0))
    state.csr("weight")
    alias = SwitchableKey()
    graph[0][1][alias] = 5
    state.refresh()
    ptr, col, old = state.csr("weight", reverse=True)
    assert eg.Dijkstra(graph, 0)[1] == 1
    request = views.RequestGraph(state, "weight")
    assert request.host_cache("unit", lambda: True)
    untouched = graph[2][3]

    def checked_get(data, *args):
        assert data is not untouched
        return dict.get(data, *args)

    monkeypatch.setattr(type(untouched), "get", checked_get, raising=False)
    for enabled, cost in [(True, 5), (False, 1), (True, 5)]:
        alias.enabled = enabled
        assert eg.Dijkstra(graph, 0)[1] == eg.BellmanFord(graph, 0)[1] == cost
        assert request.host_cache("unit", lambda: cost == 1) == (cost == 1)
        row, columns, current = state.csr("weight", reverse=True)
        assert row is ptr and col is columns and current[0] == cost
        assert old[0] == 1


def test_live_key_checks_unreachable_cost_before_early_exit():
    alias = SwitchableKey()
    graph = eg.DiGraph([(0, 1), (2, 3, {alias: -1})])
    assert eg.Dijkstra(graph, 0)[1] == 1
    alias.enabled = True
    with pytest.raises(ValueError, match="nonnegative"):
        eg.single_source_dijkstra(graph, 0, target=0)
    assert eg.BellmanFord(graph, 2)[3] == -1
    alias.enabled = False
    assert eg.Dijkstra(graph, 2)[3] == 1


def test_copy_during_list_build_sees_committed_loop(cpp, monkeypatch):
    graph = eg.Graph()
    stream = cpp._graph_stream_rows
    copies = []

    def observe(nodes, adj, reverse, records, *args):
        # Run deterministically at the same boundary as a GC callback.
        def rows():
            yield next(records)
            copies.append((graph.extra_selfloop, graph.copy()))
            yield from records

        return stream(nodes, adj, reverse, rows(), *args)

    monkeypatch.setattr(cpp, "_graph_stream_rows", observe)
    graph.add_weighted_edges_from([[0, 0, 7]] + [[i, i + 1, 2] for i in range(4000)])
    ((flag, clone),) = copies
    assert flag and clone.extra_selfloop
    assert clone._raw_selfloop_dict[0] is clone[0][0]
    assert clone[0][0]["weight"] == 7 and len(clone) == 1


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_constructor_streams_mixed_rows(kind, cpp, monkeypatch):
    stream = cpp._graph_stream_rows
    pending = []

    def observe(*args):
        pending.append(stream(*args))
        return pending[-1]

    rows = [[i, i + 1] for i in range(1024)]
    rows += [[0, 1, {7: "tag"}], (1, 0), ["x", "x"], [0, 1, {"weight": 5}]]
    expected = kind(iter(rows))
    monkeypatch.setattr(cpp, "_graph_stream_rows", observe)
    graph = kind(rows)
    assert pending == [None]
    assert list(graph) == list(expected) and graph.edges == expected.edges
    reverse = graph.pred if graph.is_directed() else graph.adj
    assert reverse[1][0] is graph[0][1]
    if not graph.is_directed():
        assert graph._raw_selfloop_dict["x"] is graph["x"]["x"]
    assert graph[0][1] == {7: "tag", "weight": 5}


def test_only_current_list_fields_are_held(cpp):
    first, later, bad = [0, 1, {7: 4}], [2, 3], [4]
    records = iter([first, later, bad, (5, 6)])
    adj = {}

    def factory():
        first.clear()
        later[:] = [2, 4]
        return {}

    pending = cpp._graph_stream_rows(
        {}, adj, adj, records, {}, (), factory, {}, dict, None, ()
    )
    assert adj[0][1] == {7: 4} and adj[2][4] == {} and 3 not in adj
    assert pending[0] is bad and next(records) == (5, 6)


def test_list_subclass_sees_committed_loop_before_failure(cpp):
    graph = eg.Graph()
    key = 1 << 90

    class Fail(list):
        def __iter__(self):
            assert graph.extra_selfloop and graph[0][0][key] == 3
            raise LookupError("custom row")

    with pytest.raises(LookupError, match="custom row"):
        graph.add_weighted_edges_from(
            [[0, 0, 3]] * 1024 + [Fail([1, 2, 4]), [3, 4, 5]], weight=key
        )
    assert list(graph) == [0] and next(iter(graph[0][0])) is key


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_custom_mapping_costs_stay_live_across_queries(kind):
    from collections import UserDict

    from easygraph.gpu._compact_workflow import _columns

    graph = kind()
    graph.edge_attr_dict_factory = UserDict
    graph.add_edge(0, 1)
    alias = SwitchableKey()
    graph[0][1][alias] = 5
    state = views.PreparedGraph(graph, views.DeviceViews(0))
    request = views.RequestGraph(state, "weight")
    assert _columns(state, [("dijkstra", {"weighted": True})]) is None
    for enabled, cost in [(False, 1), (True, 5), (False, 1)]:
        alias.enabled = enabled
        assert eg.Dijkstra(graph, 0)[1] == cost
        assert request.host_cache("unit", lambda: cost == 1) == (cost == 1)
        for reverse in (False, True):
            assert state.csr("weight", reverse=reverse)[2][0] == cost


def test_compiled_snapshot_preserves_user_exception():
    from easygraph.gpu._compact_workflow import _columns
    from easygraph.gpu._cooperative_cuda import UnsupportedInput

    error = UnsupportedInput("custom adjacency lookup")

    class Adjacency(dict):
        def items(self):
            raise error

    graph = eg.Graph()
    graph.add_edge(0, 1)
    graph._adj[0] = Adjacency(graph._adj[0])
    state = views.PreparedGraph(graph, views.DeviceViews(0))
    with pytest.raises(UnsupportedInput) as caught:
        _columns(state, [("mst", {})])
    assert caught.value is error
