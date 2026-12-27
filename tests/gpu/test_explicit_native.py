"""Direct EasyGraph calls on mutable native graphs, with and without CUDA."""

import os

import numpy as np
import pytest

import easygraph as eg


if not hasattr(pytest.importorskip("cpp_easygraph"), "Graph"):
    pytest.skip("requires the compiled graph classes", allow_module_level=True)


@pytest.fixture(
    params=[None, pytest.param((0,), marks=pytest.mark.gpu)], ids=["masked", "cuda"]
)
def checked(request, monkeypatch):
    """Require a fresh dispatch decision for each ordinary public call."""
    devices = request.param
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    if devices is None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1"):
            pytest.skip("select an allocated GPU with CUDA_VISIBLE_DEVICES")
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("no visible CUDA device")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("CUDA driver unavailable")

    def check(operation, result, *, empty=False):
        info = eg.gpu.last_execution()
        assert info and info["operation"] == operation, info
        # Empty row selections return a host result without launching a kernel.
        assert info["devices"] == (() if empty else devices or ())
        if devices:
            assert info["backend"] == "cooperative" and info["placement"] == "explicit"
        else:
            assert info["backend"] == "default"
        return result

    with eg.gpu.use(devices=devices):
        yield check


def _dense(values, expected, dtype=np.float64):
    assert isinstance(values, np.ndarray) and values.dtype == dtype
    assert values.shape == np.shape(expected)
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-14)


def test_native_forest_and_ego_rows(checked):
    hub = ("hub", 4)
    g = eg.GraphC()
    g.add_nodes_from([1009, -7, hub, 0, "alone"])
    g.graph["name"] = "campus"
    g.nodes["alone"]["class"] = 9
    g.add_weighted_edges_from(
        [(1009, -7, 9), (-7, hub, 2), (hub, 1009, 1.5), (hub, 0, 0)],
        weight="cost",
        code=17,
    )
    groups = checked("wcc", eg.connected_components(g))
    assert groups == [{1009, -7, hub, 0}, {"alone"}]
    _dense(checked("kcore", eg.k_core(g)), [2, 2, 2, 1, 0], np.intc)
    coefficients = checked("lcc", eg.clustering(g))
    assert list(coefficients) == list(g)
    assert list(coefficients.values()) == pytest.approx([1, 1, 1 / 3, 0, 0])
    assert checked("lcc", eg.clustering(g, nodes=hub)) == pytest.approx(1 / 3)

    tree = checked("mst", eg.minimum_spanning_tree(g, weight="cost"))
    assert type(tree) is eg.GraphC and list(tree) == list(g)
    assert tree.graph["name"] == "campus"
    assert tree.nodes["alone"]["class"] == 9
    assert len(tree.edges) == 3 and set(tree[hub]) == {1009, -7, 0}
    assert tree[hub][1009] == {"cost": 1.5, "code": 17}
    tree[hub][1009]["cost"] = 99
    assert g[hub][1009]["cost"] == 1.5

    nodes = [hub, "alone", -7, hub, 0]
    for metric, value, other in [
        (eg.effective_size, 7 / 3, 1),
        (eg.efficiency, 7 / 9, 1 / 2),
        (eg.constraint, 11 / 18, 145 / 144),
    ]:
        result = checked(metric.__name__, metric(g, nodes=iter(nodes)))
        _dense(result, [value, np.nan, other, value, 1])

    # The hub's local constraints are 1/4, 1/4, 1/9. Node -7 has 4/9, 9/16.
    scores = checked("hierarchy", eg.hierarchy(g, nodes=nodes))
    assert isinstance(scores, dict) and list(scores) == [hub, "alone", -7, 0]
    for node, parts in [(hub, [9, 9, 4]), (-7, [64, 81])]:
        p = np.array(parts) / sum(parts)
        assert scores[node] == pytest.approx(p @ np.log(len(p) * p) / np.log(len(p)))
    assert scores["alone"] == scores[0] == 0
    batch = checked("ego_metrics", eg.gpu.ego_metrics(g, nodes=iter(nodes)))
    _dense(batch["effective_size"], [7 / 3, np.nan, 1, 7 / 3, 1])
    _dense(batch["efficiency"], [7 / 9, np.nan, 1 / 2, 7 / 9, 1])
    _dense(batch["constraint"], [11 / 18, np.nan, 145 / 144, 11 / 18, 1])
    assert batch["hierarchy"] == pytest.approx(scores)
    empty = checked("ego_metrics", eg.gpu.ego_metrics(g, nodes=[]), empty=True)
    for field in ("constraint", "efficiency", "effective_size"):
        _dense(empty[field], [])
    assert empty["hierarchy"] == {}


END = ("end", 1)


@pytest.fixture
def routes():
    g = eg.DiGraphC()
    g.add_nodes_from([END, 0, "s", -7, 1009, "alone"])
    # Two equally short routes from s to 0. Only 0 and -7 can reach one another.
    g.add_weighted_edges_from(
        [
            ("s", -7, 2),
            ("s", 1009, 3),
            (-7, 0, 2),
            (1009, 0, 1),
            (0, -7, 3),
            (0, END, 1),
        ],
        weight="cost",
    )
    return g


def test_native_directed_projections_and_revisions(routes):
    from easygraph.gpu._cooperative_metrics import _transition
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph

    routes.add_edge(0, 0, cost=0, toll=9)
    routes.add_edge("s", END, toll=5)
    state = PreparedGraph(routes, DeviceViews(0))
    ptr, col, cost = state.csr("cost", reverse=True)
    assert ptr.dtype == col.dtype == np.int32
    assert ptr.tolist() == [0, 2, 5, 5, 7, 8, 8]
    assert col.tolist() == [1, 2, 1, 3, 4, 1, 2, 2]
    assert cost.tolist() == [1, 1, 0, 2, 1, 3, 2, 3]
    row, src, toll = state.csr("toll", reverse=True)
    assert row is ptr and src is col
    assert toll.tolist() == [1, 5, 9, 1, 1, 1, 1, 1]
    assert state.csr(reverse=True)[2].strides == (0,)
    assert not state._orders and not state._attrs
    request = RequestGraph(state, "cost")
    _, _, probabilities, dangling = _transition(request, "cost", False)
    _dense(probabilities, [1 / 4, 1 / 6, 0, 1, 1, 3 / 4, 1 / 3, 1 / 2])
    assert dangling.tolist() == [True, False, False, False, False, True]

    # Mirror absent arcs, keep the loop once and preserve both reciprocal costs.
    weak = state.csr(undirected=True)
    assert weak[1].dtype == np.int32 and weak[2].strides == (0,)
    assert weak[0].tolist() == [0, 2, 6, 9, 11, 13, 13]
    assert weak[1].tolist() == [1, 2, 0, 1, 3, 4, 0, 3, 4, 1, 2, 1, 2]
    mirrored = state.csr("cost", undirected=True)
    assert mirrored[2].tolist() == [1, 1, 1, 0, 3, 1, 1, 2, 3, 2, 2, 1, 3]
    assert not state._attrs
    assert np.shares_memory(state.edges("cost")[1], state.csr("cost")[1])

    routes.pred[0][-7]["cost"] = 9
    state.refresh()
    assert state.csr("cost", reverse=True)[2][3] == 9
    assert cost[3] == 2 and not cost.flags.writeable
    routes.remove_node("alone")
    routes.remove_node(0)
    # A second, uncached weight must not borrow the previous generation's rows.
    with pytest.raises(RuntimeError, match="Graph changed"):
        state.csr("new", reverse=True)
    state.refresh()
    assert state.labels == (END, 1009, "s", -7)
    assert state.csr("cost", reverse=True)[2].tolist() == [1, 3, 2]


def test_native_forest_keeps_public_tie_order_after_endpoint_query(monkeypatch):
    from easygraph.gpu import _forest
    from easygraph.gpu._cooperative_topology import _mst
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph

    g = eg.GraphC()
    g.add_nodes_from([END, -7, 0, "alone"])
    for i, (u, v) in enumerate([(END, -7), (0, END), (-7, 0), (0, 0)]):
        g.add_edge(u, v, cost=1, code=i)
    state = PreparedGraph(g, DeviceViews(0))
    u, v, code = state.edges("code")
    assert u.dtype == v.dtype == np.int32 and not state._attrs
    assert list(zip(u, v, code)) == [(0, 1, 0), (0, 2, 1), (1, 2, 2), (2, 2, 3)]

    # Any two triangle edges span it. Simulate only the device's rank selection.
    expected = [d["code"] for a, b, d in g.edges if a != b][:2]
    monkeypatch.setattr(_forest, "run", lambda *args: np.array([0, 1]))
    tree = _mst(RequestGraph(state, "cost"), (), weight="cost")
    assert sorted(d["code"] for _, _, d in tree.edges) == sorted(expected)
    assert list(tree) == list(g)
    assert state.edges("code")[2] is code


def test_native_subclass_keeps_custom_projection():
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._prepared_graph import PreparedGraph

    class Custom(eg.DiGraphC):
        @property
        def edges(self):
            return [(1, 0, {"cost": 9})]

    g = Custom()
    g.add_edge(0, 1, cost=2)
    state = PreparedGraph(g, DeviceViews(0))
    ptr, col, cost = state.csr("cost", reverse=True)
    assert (ptr.tolist(), col.tolist(), cost.tolist()) == ([0, 1, 1], [1], [9])


def test_native_directed_scores(checked, routes):
    g = routes
    rank = checked("pr", eg.pagerank(g, alpha=0.6, weight="cost", max_iter=1, tol=0))
    assert isinstance(rank, list)
    # One uniform step distributes 0.1 to every node before incoming arcs.
    np.testing.assert_allclose(rank, [0.125, 0.3, 0.1, 0.215, 0.16, 0.1], rtol=1e-12)
    bc = eg.betweenness_centrality(
        g, "cost", ["s", 1009, "s"], normalized=False, endpoints=True
    )
    _dense(checked("bc", bc), [3, 7, 8, 5, 7, 0])
    cc = eg.closeness_centrality(g, weight="cost", sources=[1009, "s", "alone", 1009])
    _dense(checked("closeness", cc), [9 / 35, 8 / 35, 0, 9 / 35])
    _dense(checked("closeness", eg.closeness_centrality(g, sources=[]), empty=True), [])
    _dense(
        checked("bc", eg.betweenness_centrality(g, sources=[]), empty=True),
        [0.0] * len(g),
    )
    groups = checked("scc", eg.strongly_connected_components(g))
    assert isinstance(groups, list) and all(isinstance(c, set) for c in groups)
    expected = [{END}, {0, -7}, {1009}, {"s"}, {"alone"}]
    assert len(groups) == len(expected) and all(c in groups for c in expected)
    weak = checked("wcc", eg.weakly_connected_components(g))
    assert list(weak) == [{END, 0, "s", -7, 1009}, {"alone"}]


def test_native_distance_order_and_live_edits(checked, routes):
    g = routes
    edge = g.pred[0][1009]
    hops = checked("bfs", eg.bfs(G=g, source="s"))
    assert list(hops) == ["s", *g.adj["s"], 0, END]
    assert list(hops.values()) == [0, 1, 1, 2, 3]
    assert all(type(x) is int for x in hops.values())
    dist = checked("dijkstra", eg.single_source_dijkstra(g, "s", "cost"))
    assert list(dist.items()) == [("s", 0), (-7, 2), (1009, 3), (0, 4), (END, 5)]

    sources = ["s", 1009, "s"]
    first = checked("sssp", eg.multi_source_dijkstra(g, iter(sources), "cost"))
    start = [5, 4, 0, 2, 3, np.inf]
    other = [2, 1, np.inf, 4, 0, np.inf]
    _dense(first, [start, other, start])
    retained = first[1, :4]
    with pytest.warns(UserWarning, match="Source node '1009'"):
        partial = eg.multi_source_dijkstra(g, ["s", "1009", "s"], "cost", target=1009)
    prefix = [np.inf, np.inf, 0, 2, 3, np.inf]
    _dense(checked("sssp", partial), [prefix, [np.nan] * 6, prefix])

    edge["cost"] = 0
    new = checked("sssp", eg.multi_source_dijkstra(g, sources, "cost"))
    assert new[0, 0] == 4 and new[1, 1] == 0 and not np.shares_memory(new, first)
    edge["cost"] = -0.5
    with pytest.raises(ValueError, match="finite nonnegative"):
        eg.single_source_dijkstra(g, "s", "cost")
    signed = checked("bellman_ford", eg.multi_source_bellman_ford(g, sources, "cost"))
    assert list(signed) == ["s", 1009]
    assert signed[1009] == {1009: 0, 0: -0.5, END: 0.5, -7: 2.5}
    assert signed["s"][END] == 3.5
    g.add_edge(0, 1009, cost=0)
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        eg.multi_source_bellman_ford(g, sources, "cost")

    # A deletion fills the hole with the tail. The reinserted label now comes last.
    g.remove_node(1009)
    g.add_edge("s", 1009, cost=0.25)
    final = checked("sssp", eg.multi_source_dijkstra(g, ["s"], "cost"))
    _dense(final, [[5, 4, 0, 2, np.inf, 0.25]])
    _dense(retained, other[:4])
    assert dist[END] == 5


def test_masked_device_cannot_silently_return_native_cpu_distances(monkeypatch, routes):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with eg.gpu.use(devices=[0]):
        # A completed inner CPU query must not satisfy the outer GPU request.
        with eg.gpu.use():
            assert eg.bfs(routes, "s")[END] == 3
        with pytest.warns(UserWarning, match="Source node 'missing'"):
            assert eg.bfs(routes, "missing") == {}
        with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
            eg.bfs(routes, "s")
        assert eg.gpu.last_execution() is None


def test_native_directed_component_and_forest_contract(monkeypatch):
    g = eg.DiGraphC()
    g.add_edge(1, 2, weight=4)
    assert not eg.is_strongly_connected(g)
    # Keep the CPU Kruskal projection of directed arcs, even without a reverse edge.
    assert eg.minimum_spanning_tree(g).edges == [(1, 2, {"weight": 4})]
    g.add_edge(2, 1, weight=-1)
    assert eg.is_strongly_connected(g)
    assert eg.minimum_spanning_tree(g).edges == [(2, 1, {"weight": -1})]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with eg.gpu.use(count=1), pytest.raises(
        eg.EasyGraphNotImplemented, match="undirected"
    ):
        eg.minimum_spanning_tree(g)


def test_signed_cancellation_and_unreachable_cycle(checked):
    g = eg.DiGraphC()
    g.add_weighted_edges_from([(0, 1, 1e20), (1, 2, 1.0), (2, 3, -1e20)])
    g.add_edge(9, 9, weight=-1.0)
    run = eg.multi_source_bellman_ford
    paths = checked("bellman_ford", run(g, [0, 3]))
    assert paths[0][3] == 1 and paths[3] == {3: 0}
    g.add_edge(3, 0, weight=-1.0)
    assert checked("bellman_ford", run(g, [0]))[0][3] == 1
    g[1][2]["weight"] = -1.0
    with pytest.raises(eg.EasyGraphError, match="Negative weight cycle"):
        run(g, [0])
