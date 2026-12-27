"""Edge weights, original identifiers and direction must survive conversion."""

import pytest

import easygraph as eg


nx = pytest.importorskip("networkx")


def _same_rows(expected, actual):
    assert list(expected) == list(actual)
    for u, row in expected.items():
        assert list(row) == list(actual[u])
        assert dict(row) == dict(actual[u])


@pytest.mark.parametrize("size", [7, 1024])
@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "MultiGraph", "MultiDiGraph"])
def test_networkx_snapshot_and_conversion_back(kind, size):
    g = getattr(nx, kind)()
    g.graph["title"] = {"version": 1}
    g.add_nodes_from(range(size))
    g.nodes[2][7] = "non-string key"
    # Reverse insertion order would be lost by rebuilding from the edge list.
    for u, v, w in ((3, 1, 8), (2, 1, 0), (1, 3, 6), (3, 3, 2)):
        g.add_edge(u, v, weight=w)
    if g.is_multigraph():
        g.add_edge(3, 1, key="other", weight=100)
    a = eg.from_networkx(g)
    b = eg.to_networkx(a)
    for copy in (a, b):
        assert copy.is_directed() == g.is_directed()
        assert copy.is_multigraph() == g.is_multigraph()
        assert tuple(copy.nodes) == tuple(g.nodes)
        assert dict(copy.nodes) == dict(g.nodes)
        assert copy.graph == g.graph
        _same_rows(g.adj, copy.adj)
        if g.is_directed():
            _same_rows(g.pred, copy.pred)
    assert b.number_of_edges() == g.number_of_edges()
    if not g.is_directed() and not g.is_multigraph():
        assert a._raw_selfloop_dict[3] is a[3][3]
    key = (0,) if g.is_multigraph() else ()
    x = a.get_edge_data(3, 1, *key)
    y = b.get_edge_data(3, 1, *key)
    z = g.get_edge_data(3, 1, *key)
    marker = object()
    assert a.get_edge_data(1, "absent", default=marker) is marker
    assert a.get_edge_data("absent", 1) is None
    assert x is not y and x is not z and y is not z
    mirror = a.pred[1][3] if g.is_directed() else a[1][3]
    assert (mirror[0] if g.is_multigraph() else mirror) is x
    before = a._mutation_generation
    x["weight"] = 1
    assert a._mutation_generation > before
    a.graph["title"]["version"] = 2
    b.nodes[2][7] = "edited"
    assert g.graph["title"]["version"] == b.graph["title"]["version"] == 1
    assert g.nodes[2][7] == a.nodes[2][7] == "non-string key"
    assert y["weight"] == z["weight"] != 1
    b.add_edge(2, 3)
    assert not a.has_edge(2, 3)


def test_weighted_paths_on_filtered_heterogeneous_labels():
    g = nx.DiGraph()
    mid = ("m", 4)
    g.add_node(9)
    g.add_weighted_edges_from([("x", "y", 9), ("x", mid, 2), (mid, "y", 1), (9, 5, 1)])
    part = g.subgraph([9, "x", "y", mid])
    a = eg.from_networkx(part)
    assert tuple(a) == tuple(part)
    assert 5 not in a
    assert eg.single_source_dijkstra(a, "x", weight="weight")["y"] == 3
    a[mid]["y"]["weight"] = 12
    assert eg.single_source_dijkstra(a, "x", weight="weight")["y"] == 9
    assert g[mid]["y"]["weight"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("directed", [False, True])
def test_gpu_distances_follow_imported_weights_and_later_edits(width, directed):
    import numpy as np

    pytest.importorskip("cupy")
    team = tuple(d.id for d in eg.gpu.info().devices if d.supported)[:width]
    if len(team) < width:
        pytest.skip("insufficient compatible CUDA devices")
    g = nx.DiGraph() if directed else nx.Graph()
    g.add_nodes_from(["isolate", "start", "end", "middle", *range(1024)])
    g.add_weighted_edges_from(
        [("start", "end", 7), ("start", "middle", 2), ("middle", "end", 1)]
    )
    g.add_edge("end", 0)
    g.add_edges_from((i, (i + 1) % 1024) for i in range(1024))
    h = eg.from_networkx(g)
    first = None
    with eg.gpu.use(devices=team):
        for weight in (1, 12, 0, 0.5):
            h.get_edge_data("middle", "end")["weight"] = weight
            g["middle"]["end"]["weight"] = weight
            run = eg.gpu.run(h, ["bfs", "dijkstra"], source="start", output="array")
            assert all(
                s.backend == "cooperative" and s.devices == team for s in run.steps
            )
            hops = nx.single_source_shortest_path_length(g, "start")
            costs = nx.single_source_dijkstra_path_length(g, "start")
            np.testing.assert_array_equal(run.last("bfs"), [hops.get(u, -1) for u in g])
            got = run.last("dijkstra")
            np.testing.assert_array_equal(got, [costs.get(u, np.inf) for u in g])
            if first is None:
                first = got
    assert first[2] == 3
    # A new workflow sees edits on the source. It should still use the
    # requested devices when handed a NetworkX graph directly.
    g["middle"]["end"]["weight"] = 4
    direct = eg.gpu.run(g, ["dijkstra"], source="start", output="array", devices=team)
    assert direct.steps[0].backend == "cooperative"
    assert direct.steps[0].devices == team
    assert direct.last("dijkstra")[2] == 6
    assert first[2] == 3


@pytest.fixture
def conversions(monkeypatch):
    from easygraph import convert

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    original = convert._convert_networkx
    calls = []

    def record(source, *args, **kwargs):
        calls.append(source)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(convert, "_convert_networkx", record)
    return calls


def test_workflow_reads_networkx_once_per_call(conversions):
    import threading

    import numpy as np

    g = nx.Graph()
    g.add_nodes_from(["alone", "head", "tail", "other"])
    g.add_weighted_edges_from(
        [("head", "tail", 9), ("head", "other", 1), ("other", "tail", 2)]
    )
    g.graph["unrelated"] = threading.Lock()
    first = eg.gpu.run(g, ["bfs", "dijkstra"], source="head", output="array")
    assert conversions == [g]
    np.testing.assert_array_equal(first.last("bfs"), [-1, 0, 1, 1])
    np.testing.assert_array_equal(first.last("dijkstra"), [np.inf, 0, 3, 1])
    g["head"]["tail"]["weight"] = 0.25
    second = eg.gpu.run(g, ["dijkstra"], source="head", output="array")
    assert conversions == [g, g]
    np.testing.assert_array_equal(second.last("dijkstra"), [np.inf, 0, 0.25, 1])
    assert first.last("dijkstra")[2] == 3
    with pytest.raises(TypeError, match="simple Graph"):
        eg.gpu.run(nx.MultiGraph(g), ["bfs"], source="head")


@pytest.mark.parametrize("preset", ["w2", "q3"])
def test_weight_updates_share_one_snapshot_and_leave_the_source_intact(
    conversions, preset
):
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 7)])
    inputs = [graph, graph] if preset == "w2" else graph
    result = eg.gpu.run(
        inputs, preset, source="A", cycles=1, updates=[[("B", "C", 10)]]
    )
    assert conversions == [graph]
    costs = [s.value["A"]["C"] for s in result.steps if s.operation == "sssp"]
    assert costs == ([7, 7] if preset == "w2" else [7])
    assert graph["B"]["C"]["weight"] == 1
    fresh = eg.gpu.run(graph, ["dijkstra"], source="A")
    assert conversions == [graph, graph]
    assert fresh.last("dijkstra")["C"] == 3


def test_w2_reads_each_distinct_graph_once(conversions):
    left, right = nx.DiGraph(), nx.DiGraph()
    left.add_edge("A", "B", weight=2)
    right.add_edge("A", "C", weight=4)
    run = eg.gpu.run(
        [left, right], "w2", source="A", updates=[[("A", "B", 5)], [("A", "B", 1)]]
    )
    assert conversions == [left, right]
    assert [(s.graph_index, s.value) for s in run.steps if s.operation == "bfs"] == [
        (0, {"A": 0, "B": 1}),
        (1, {"A": 0, "C": 1}),
    ] * 2
    assert [s.value["A"]["B"] for s in run.steps if s.operation == "sssp"] == [
        5,
        5,
        1,
        1,
    ]
    assert left["A"]["B"]["weight"] == 2 and right["A"]["C"]["weight"] == 4
