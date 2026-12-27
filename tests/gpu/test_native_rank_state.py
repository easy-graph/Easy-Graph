"""CSR state must follow mutations, including edits to incoming and loop edges."""

import copy
import pickle

import numpy as np
import pytest

import easygraph as eg

from easygraph.analysis import sparse_pagerank


@pytest.mark.parametrize("directed", [False, True])
def test_native_mutations_keep_csr_reverse_rows_and_vertex_mapping(directed):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_rank"):
        pytest.skip("requires the current native extension")
    nx = pytest.importorskip("networkx")
    native = (eg.DiGraphC if directed else eg.GraphC)()
    model = (nx.DiGraph if directed else nx.Graph)()
    assert eg.pagerank(native) == []
    names = ["first", 3, ("loop", 1), "last", "unconnected"]
    rows = [
        (names[i], names[j], {"cost": x, "flow": y})
        for i, j, x, y in [
            (0, 1, 1, 5),
            (0, 0, 4, 1),
            (1, 1, 2, 3),
            (1, 2, 7, 0),
            (2, 2, 0, 9),
            (3, 2, 3, 2),
            (0, 3, 1, 0),
            (3, 3, 8, 1),
        ]
    ]
    for g in (native, model):
        g.add_nodes_from(names)
        g.add_edges_from(rows)
        g.add_node("first", limit=9)

    def check(actual):
        assert set(actual) == set(model)
        assert actual.adj == {k: dict(v) for k, v in model.adj.items()}
        if directed:
            assert actual.pred == {k: dict(v) for k, v in model.pred.items()}
        assert actual.node_index == dict(zip(actual, range(len(actual))))
        for weight in (None, "flow", "cost", "other"):
            expected = nx.pagerank(model, weight=weight, tol=1e-14, max_iter=500)
            observed = eg.pagerank(actual, weight=weight)
            np.testing.assert_allclose(
                observed, [expected[u] for u in actual], rtol=0, atol=1e-12
            )

    check(native)
    for g in (model, native):
        g.add_edges_from([("first", 3, {"cost": 8})], cost=2)
        g.add_edge("first", "last", flow=9)
        g.remove_edge(3, names[2])
    check(native)
    other = native.copy()
    check(other)
    # Remove a vertex with a self-loop and move another loop into its slot.
    for g in (model, other):
        for v in ("unconnected", 3):
            g.remove_node(v)
        g.add_edge("added", "first", cost=2)
        if directed:
            g.remove_edges_from([("last", ("loop", 1)), ("unknown", "first")])
    check(other)
    assert "added" not in native and native.has_edge("last", ("loop", 1))
    other.remove_nodes(list(other))
    assert not len(other) and eg.pagerank(other) == []


@pytest.mark.parametrize("directed", [False, True])
def test_python_graph_rank_view_invalidation_and_serialization(directed):
    g = eg.DiGraph() if directed else eg.Graph()
    g.add_nodes_from(range(512))
    g.add_edges_from([(i, (i + 1) % 512, {"prob": 0.5}) for i in range(512)])
    g.add_edge(3, 17, prob=4)
    for step in range(4):
        expected = sparse_pagerank(g, weight="prob")
        observed = eg.pagerank(g, weight="prob")
        assert observed == pytest.approx(expected, abs=1e-12)
        observed[3] = 91
        assert eg.pagerank(g, weight="prob") == pytest.approx(expected, abs=1e-12)
        cloned = pickle.loads(pickle.dumps(g)) if step % 2 else copy.deepcopy(g)
        assert eg.pagerank(cloned, weight="prob") == pytest.approx(expected, abs=1e-12)
        if step == 0:
            g[3][17]["prob"] = 0.12
        elif step == 1:
            g.remove_node(22)
        elif step == 2:
            g.add_edge(23, 0, prob=5)
    with pytest.raises(ValueError):
        g[3][17]["prob"] = float("nan")
        eg.pagerank(g, weight="prob")


def test_sparse_cpu_fixed_iteration_budget_and_threshold(monkeypatch):
    g = eg.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 1)
    g.add_node(2)
    expected = np.full(3, 1 / 3)
    P = np.array([[0, 1, 0], [0, 1, 0], [1 / 3] * 3], dtype=float)
    for k in range(1, 6):
        expected = 0.15 / 3 + 0.85 * P.T @ expected
        scores = eg.pagerank(g, max_iter=k, tol=0)
        np.testing.assert_allclose(list(scores.values()), expected, atol=5e-15, rtol=0)
        monkeypatch.setenv("EASYGRAPH_CPU_PR_TOL", "0")
        monkeypatch.setenv("EASYGRAPH_CPU_PR_MAX_ITER", str(k))
        assert eg.pagerank(g) == pytest.approx(scores, abs=5e-15)
    for key in ("tol", "alpha"):
        with pytest.raises(ValueError):
            eg.pagerank(g, **{key: float("nan")})


@pytest.mark.parametrize("directed", [False, True])
def test_native_link_views_keep_their_weight_direction_and_mutation(
    directed, monkeypatch
):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_rank"):
        pytest.skip("requires the current native extension")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    g = (eg.DiGraphC if directed else eg.GraphC)()
    g.add_nodes_from([(0, {"feature": 9}), 1, 2], feature=4)
    assert g.nodes == {0: {"feature": 9}, 1: {"feature": 4}, 2: {"feature": 4}}
    g.add_edges_from(
        [
            (0, 1, dict(weight=6, cost=2)),
            (1, 2, dict(weight=6, cost=2)),
            (0, 2, dict(weight=1, cost=10)),
        ]
    )
    # An unrelated prepared weight must not leak into the next algorithm.
    g.generate_linkgraph("weight")
    for attr, dist in (
        ("weight", [0, 6, 1]),
        (None, [0, 1, 1]),
        ("cost", [0, 2, 4]),
        ("weight", [0, 6, 1]),
    ):
        np.testing.assert_array_equal(
            cpp.cpp_dijkstra_multisource(g, [0], attr), [dist]
        )
        if not directed:
            assert cpp.cpp_average_shortest_path_length(g, attr) == pytest.approx(
                {"weight": 13 / 3, None: 1, "cost": 8 / 3}[attr]
            )
        weak = cpp.cpp_ego_graph_csr(g, 2, 1, True, True, None)
        # Weak traversal selects nodes. The induced edges retain their direction.
        assert weak["nodes"] == [0, 1, 2]
        assert weak["V"] == ([0, 2, 3, 3] if directed else [0, 2, 4, 6])
        for row, node in enumerate(weak["nodes"]):
            lo, hi = weak["V"][row : row + 2]
            assert {weak["nodes"][j] for j in weak["E"][lo:hi]} == set(g.adj[node])
        normal = cpp.cpp_ego_graph_csr(g, 2, 1, True, False, None)
        assert normal["nodes"] == ([2] if directed else [0, 1, 2])
    g.remove_node(1)
    g.add_edges_from([(2, 1, {"cost": 3}), (1, 0, {"cost": 1})])
    # Deletion fills the gap from the tail. Compare by label.
    new = cpp.cpp_dijkstra_multisource(g, [0], "cost")[0]
    assert dict(zip(g, new)) == (
        {0: 0, 2: 10, 1: 13} if directed else {0: 0, 2: 4, 1: 1}
    )
    p = g.py()
    assert p.nodes == g.nodes and p.adj == g.adj and p.node_index == g.node_index
    old = p.degree("cost")[0]
    p[0][2]["cost"] = 23
    assert p.degree("cost")[0] == old + 13 and g[0][2]["cost"] == 10
    assert (p.pred if directed else p.adj)[2][0] is p[0][2]
    p.nodes[0]["feature"] = -1
    assert g.nodes[0]["feature"] == 9
    with pytest.warns(UserWarning, match="Node 999"):
        assert g.nodes_subgraph([0, 0, 2, 999]).number_of_edges() == 1
    sub, ix, rev = g.to_index_node_graph(2**40)
    assert list(sub) == list(range(2**40, 2**40 + 3))
    assert all(rev[ix[u]] == u for u in g)
    assert sub[ix[0]][ix[2]]["cost"] == 10


@pytest.mark.parametrize("directed", [False, True])
def test_native_degrees_components_and_file_input(directed, tmp_path):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_rank"):
        pytest.skip("requires the current native extension")
    g = (eg.DiGraphC if directed else eg.GraphC)()
    groups = (
        cpp.cpp_connected_components_directed
        if directed
        else cpp.cpp_connected_components_undirected
    )
    assert groups(g) == []
    g.add_node(("isolate", 1))
    assert eg.degree_centrality(g) == {("isolate", 1): 1}
    path = tmp_path / "weighted.csv"
    path.write_text("a,b,1.25\nb,a,2\nb,b,4\n# comment\nc,d,3\nd,c,2\n")
    g.add_edges_from_file(str(path), True, True)
    assert {frozenset(row) for row in groups(g)} == {
        frozenset({("isolate", 1)}),
        frozenset("ab"),
        frozenset("cd"),
    }
    assert set(cpp.cpp_plain_bfs(g, "c")) == set("cd")
    assert set(g.nbunch_iter(["a", "missing", "b"])) == set("ab")
    p = g.py()
    for attr in (None, "weight", "missing"):
        assert g.degree(attr) == p.degree(attr)
        assert g.size(attr) == p.size(attr)
    assert eg.degree_centrality(g) == pytest.approx(eg.degree_centrality(p))
    if directed:
        assert eg.in_degree_centrality(g) == pytest.approx(eg.in_degree_centrality(p))
        assert eg.out_degree_centrality(g) == pytest.approx(eg.out_degree_centrality(p))
    g.remove_edge("b", "b")
    g.add_edge("b", "a", weight=3)
    assert g["b"]["a"]["weight"] == 3
    path.write_text("c,d,missing\n")
    with pytest.raises(ValueError, match="line 1"):
        g.add_edges_from_file(str(path), True)
    assert g["b"]["a"]["weight"] == 3


@pytest.mark.parametrize("directed", [False, True])
def test_native_core_tracks_both_incidences_and_has_no_dummy_vertex(
    directed, monkeypatch
):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_rank"):
        pytest.skip("requires the current native extension")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    g = (eg.DiGraphC if directed else eg.GraphC)()
    for edits in (
        [],
        [(0, 0), (1, 2), (2, 1), (1, 0), (4, 1)],
        [(2, 4), (4, 2), (0, 3)],
    ):
        g.add_edges_from(edits)
        assert list(eg.k_core(g)) == list(eg.k_core(g.py()))
    g.remove_node(2)
    assert list(eg.k_core(g)) == list(eg.k_core(g.py()))
    g.add_edge(4, 0, cost=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        cpp.cpp_dijkstra_multisource(g, [4], "cost")
    if directed:
        assert cpp.cpp_spfa(g, 4, "cost")[g.node_index[0]] == -1
    g.add_edge(0, 4, cost=-1)
    with pytest.raises(ValueError, match="negative weight cycle"):
        cpp.cpp_spfa(g, 4, "cost")


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("device", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_native_structural_metrics_keep_sinks_weights_and_order(
    directed, device, monkeypatch, request
):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_rank"):
        pytest.skip("requires the current native extension")
    if device:
        cp = pytest.importorskip("cupy")
        try:
            available = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError:
            available = 0
        if not available or not hasattr(cpp, "cpp_gpu_constraint_dense"):
            pytest.skip("requires CUDA support")
        if hasattr(cpp, "cpp_egmgpu_single_execute"):
            assert not cpp.cpp_egmgpu_runtime_status()["running"]
            cpp.cpp_egmgpu_runtime_start(devices=(0,), backend="peer_to_peer")
            request.addfinalizer(lambda: cpp.cpp_egmgpu_runtime_shutdown(drain=True))
    g = (eg.DiGraphC if directed else eg.GraphC)()
    labels = ["Z", "Q", "sink", "U", "orphan", "V"]
    g.add_nodes_from(labels)
    g.add_edges_from(
        [
            ("U", "V", {"cost": 2.0, "flow": 5.0}),
            ("V", "U", {"cost": 7.0, "flow": 3.0}),
            ("Z", "V", {"flow": 4.0}),
            ("Z", "U", {}),
            ("Q", "sink", {"cost": 10.0}),
            ("Z", "sink", {"flow": 0.75}),
            ("V", "sink", {}),
        ]
    )
    selected = ["orphan", "V", "sink", "Q"]
    ix = [g.node_index[v] for v in selected]
    for i, w in enumerate((None, "flow", "cost", None, "flow", "cost")):
        if i == 3:
            g.add_edge("Z", "sink", cost=1.25, flow=7.0)
            g.remove_edge("V", "sink")
        for name in ("effective_size", "constraint", "hierarchy", "efficiency"):
            monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
            from easygraph.functions.structural_holes import evaluation

            monkeypatch.setattr(evaluation, "gpu_runtime_enabled", lambda: False)
            values = getattr(eg, name)(g.py(), weight=w)
            expected = [values[u] for u in selected]
            monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE" if device else "FALSE")
            result = getattr(cpp, "cpp_" + name)(g, selected, w)
            if isinstance(result, dict):
                result = [result[v] for v in selected]
            np.testing.assert_allclose(
                result, expected, rtol=0.0, atol=1.0e-12, equal_nan=True
            )
            if device and name != "efficiency":
                data = getattr(cpp, "cpp_gpu_" + name + "_dense")(g, selected, w)
                assert len(data["values_dense"]) == len(g)
                np.testing.assert_allclose(
                    data["values_dense"][ix],
                    expected,
                    rtol=0.0,
                    atol=1.0e-12,
                    equal_nan=True,
                )
                assert data["values_dense"][0] == 0.0
            if device and hasattr(cpp, "cpp_egmgpu_single_execute"):
                raw = cpp.cpp_egmgpu_single_execute(
                    g, name, dict(weight=w, nodes=ix), 0
                )
                np.testing.assert_allclose(
                    raw["values_dense"],
                    expected,
                    rtol=0.0,
                    atol=1.0e-12,
                    equal_nan=True,
                )


@pytest.mark.parametrize("directed", [False, True])
def test_native_attribute_writes_are_atomic_and_rebuild_weighted_views(
    directed, monkeypatch
):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_from_python"):
        pytest.skip("requires the current native extension")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    g = (eg.DiGraph if directed else eg.Graph)(name="example")
    g.add_nodes_from((u, {"seq": i}) for i, u in enumerate(["u", "v", "s", "t"]))
    g.add_edge("u", "v", weight=7)
    g.add_edge("v", "s", weight=1)
    g.add_edge("v", "v", weight=2)
    h = g.cpp()
    assert h.adj == g.adj and h.nodes == g.nodes
    assert h.name == "example" and list(h) == list(g)
    assert sorted(h.all_neighbors("v")) == sorted(g.all_neighbors("v"))
    assert sorted(h.neighbors("v")) == sorted(g.neighbors("v"))
    stale = h["u"]["v"]
    first = cpp.cpp_spfa(h, "u", "weight")
    assert first[h.node_index["s"]] == 8.0
    before = eg.pagerank(h, weight="weight")
    h["u"]["v"]["weight"] = 5
    assert h.degree()["u"] == 5 and g.degree()["u"] == 7
    assert h.py()["u"]["v"]["weight"] == 5
    assert cpp.cpp_spfa(h, "u", "weight")[h.node_index["s"]] == 6.0
    # If this came from the same adjacency mapping it may still be current.
    if stale["weight"] == 7:
        with pytest.raises(RuntimeError, match="changed"):
            stale["weight"] = 10
    if directed:
        h.pred["v"]["u"]["weight"] = 4
        assert sorted(h.predecessors("v")) == sorted(g.predecessors("v"))
    else:
        h.adj["v"]["u"]["weight"] = 4
    assert h["u"]["v"]["weight"] == 4
    h["v"]["v"] |= {"weight": 10.0, "foo": 1}
    assert h["v"]["v"].pop("foo") == 1
    after = eg.pagerank(h, weight="weight")
    assert not np.allclose(
        list(before.values()) if hasattr(before, "values") else before,
        list(after.values()) if hasattr(after, "values") else after,
    )
    for u, v, data in h.edges:
        data.update(cost=3.0)
        assert h[u][v]["cost"] == 3.0
    h.nodes["s"].setdefault("height", 4)
    h.nodes["v"]["value"] = 3.5
    del h.nodes["v"]["seq"]
    assert "seq" not in h.py().nodes["v"]
    assert h.nodes["s"]["height"] == 4
    for item in (h.adj, h.edges, h.nodes):
        assert copy.deepcopy(item) == item == pickle.loads(pickle.dumps(item))
    with pytest.raises(TypeError, match="numeric"):
        h["u"]["v"].update(weight=1.5, cost=object())
    assert h["u"]["v"]["weight"] == 4
    with pytest.raises(TypeError, match="topology"):
        h["u"]["v"] = {}
    removed = h["u"]["v"]
    h.remove_edge("u", "v")
    with pytest.raises(KeyError):
        removed["weight"] = 3
    assert not h.has_edge("u", "v")


@pytest.mark.parametrize("directed", [False, True])
def test_mutual_rows_are_shared_by_cpu_gpu_and_invalidated(directed, monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_mutual_view"):
        pytest.skip("requires the current native extension")
    from easygraph.functions.structural_holes import _rows
    from easygraph.functions.structural_holes import evaluation

    monkeypatch.setattr(evaluation, "gpu_runtime_enabled", lambda: False)
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "FALSE")
    for labels in (tuple(range(37)), tuple("node-" + str(i) for i in range(37))):
        g = (eg.DiGraph if directed else eg.Graph)()
        g.add_nodes_from(labels)
        for i, u in enumerate(labels[:34]):
            for j in (1, 3, 7):
                g.add_edge(u, labels[(i + j) % 35], cost=float(1 + i % 4))
        g.add_edge(labels[1], labels[0], cost=7.0)
        selected = [labels[i] for i in (36, 21, 34, 0, 2, 11, 12)]
        for i, weight in enumerate((None, "cost", "cost", "other")):
            with monkeypatch.context() as patches:
                patches.setattr(_rows, "mutual_view", lambda *args, **kw: None)
                expected = eg.gpu.ego_metrics(g, nodes=selected, weight=weight)
            found = eg.gpu.ego_metrics(g, nodes=selected, weight=weight)
            state = _rows.mutual_view(g, weight)
            assert state is not None and state is _rows.mutual_view(g, weight)
            columns = state[-1].columns()
            assert all(x is None or not x.flags.writeable for x in columns)
            for name, results in found.items():
                assert list(results) == selected
                np.testing.assert_allclose(
                    list(results.values()),
                    list(expected[name].values()),
                    atol=1.0e-12,
                    rtol=1.0e-12,
                    equal_nan=True,
                )
            assert pickle.loads(pickle.dumps(g)).adj == g.adj
            if i == 1:
                g[labels[0]][labels[1]]["cost"] = 4.0
                assert state is not _rows.mutual_view(g, weight)
        g.add_edge(labels[4], labels[4], cost=1.0)
        assert _rows.mutual_view(g, "cost") is None
        g.remove_edge(labels[4], labels[4])
        g[labels[0]][labels[1]]["cost"] = 0.0
        assert _rows.mutual_view(g, "cost") is None


@pytest.mark.parametrize("directed", [False, True])
def test_centrality_distances_and_weight_edits_follow_public_order(directed):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_centrality_view"):
        pytest.skip("requires the current native extension")
    nx = pytest.importorskip("networkx")
    labels = ["q", 11, "r", "t", 3]
    edges = [("q", 11, 0.6), ("q", "r", 0.9), (11, "r", 0.6), ("r", "t", 0.125)]
    original = eg.DiGraph() if directed else eg.Graph()
    expected = nx.DiGraph() if directed else nx.Graph()
    for g in original, expected:
        g.add_nodes_from(labels)
        g.add_weighted_edges_from(edges)
    native = original.cpp()
    for v in [0.6, 0.125, 0.6]:
        for g in original, native, expected:
            g["q"][11]["weight"] = v
        incoming = expected.reverse(copy=False) if directed else expected
        for weight in ["weight", None]:
            closeness = nx.closeness_centrality(incoming, distance=weight)
            bc = nx.betweenness_centrality(expected, normalized=False, weight=weight)
            for g in (original, native):
                np.testing.assert_allclose(
                    eg.betweenness_centrality(g, weight, None, False),
                    [bc[i] for i in labels],
                    atol=1e-14,
                    rtol=1e-13,
                )
                np.testing.assert_allclose(
                    eg.closeness_centrality(g, weight, [11, 3, "q", 11]),
                    [closeness[i] for i in (11, 3, "q", 11)],
                    atol=1e-14,
                    rtol=1e-13,
                )
        cloned = pickle.loads(pickle.dumps(original))
        np.testing.assert_allclose(
            eg.closeness_centrality(cloned), eg.closeness_centrality(native)
        )
    assert cpp.cpp_closeness_centrality(
        native, weight="weight", cutoff=0.61, sources=["q"]
    ).tolist() == pytest.approx([1 / (4 * 0.6)])
    assert (
        cpp.cpp_betweenness_centrality(
            native, weight="weight", cutoff=0.61, sources=["q"]
        ).tolist()
        == [0] * 5
    )


def test_betweenness_preserves_exponential_path_counts(monkeypatch):
    from importlib import import_module

    # Wildcard hypergraph exports historically also provide `centrality`.
    host = import_module("easygraph.functions.centrality._host")

    levels = 1050
    graph = eg.DiGraph()
    graph.add_nodes_from(range(2 * levels + 2))
    graph.add_edges_from(
        (2 * i + a, 2 * i + 2 + b)
        for i in range(levels)
        for a in (0, 1)
        for b in (0, 1)
    )
    expected = np.r_[0, 0, np.repeat(np.arange(levels - 1, -1, -1), 2)]
    cpp = pytest.importorskip("cpp_easygraph")
    if hasattr(cpp, "_graph_centrality_view"):
        for g in (graph, graph.cpp()):
            for weight in (None, "weight"):
                np.testing.assert_allclose(
                    eg.betweenness_centrality(g, weight, sources=[0], normalized=False),
                    expected,
                )
    monkeypatch.setattr(host, "scores", lambda *args: None)
    for weight in (None, "weight"):
        np.testing.assert_allclose(
            eg.betweenness_centrality(graph, weight, sources=[0], normalized=False),
            expected,
        )


def test_native_centrality_source_selection_is_a_snapshot():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_centrality"):
        pytest.skip("requires the current native extension")
    g = eg.Graph()
    g.add_edges_from([(0, 1), (1, 2)])
    native = g.cpp()

    def changing_sources():
        yield 2
        native.add_edge(1, 3)
        yield 0

    with pytest.raises(RuntimeError, match="changed"):
        cpp.cpp_closeness_centrality(native, sources=changing_sources())
    np.testing.assert_allclose(
        eg.closeness_centrality(native, sources=[1, 3]), [1.0, 0.6]
    )


def test_explicit_cpu_worker_caps_preserve_duplicate_and_noncontiguous_sources():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_native_centrality"):
        pytest.skip("requires the current native extension")
    g = eg.DiGraph()
    g.add_edges_from([(v, (v + jump) % 900) for v in range(900) for jump in (1, 3)])
    row = np.arange(0, 1801, 2)
    col = np.sort((np.arange(900)[:, None] + [1, 3]) % 900, axis=1).ravel()
    compact = eg.gpu.from_csr(row, col)
    queries = [73, 733, 3, 73, 8, 90, 44]
    for op, fn in [
        ("bc", eg.betweenness_centrality),
        ("closeness", eg.closeness_centrality),
    ]:
        expected = fn(g, sources=queries)
        args = {"sources": queries, "n_workers": 2}
        for graph in (g, g.cpp()):
            np.testing.assert_allclose(fn(graph, **args), expected, rtol=1.0e-12)
        # The ordinary graph inserted vertex 3 before 2. Compact rows
        # follow numeric order, while closeness follows the sources.
        ordered = np.asarray(expected)[np.argsort(list(g))] if op == "bc" else expected
        np.testing.assert_allclose(
            compact.run([(op, args)]).last(op), ordered, rtol=1.0e-12
        )
        with pytest.raises(ValueError, match="n_workers"):
            compact.run([(op, {"n_workers": 0})])
    expected = eg.constraint(g)
    observed = compact.run([("constraint", {"n_workers": 2})]).last("constraint")
    np.testing.assert_allclose(observed, [expected[v] for v in compact], rtol=1e-12)


@pytest.mark.gpu
def test_native_gpu_centrality_numerical_limits_and_empty_sources(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available or not hasattr(cpp, "cpp_gpu_constraint_dense"):
        pytest.skip("requires native CUDA support")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")
    empty = eg.DiGraphC()
    assert len(eg.betweenness_centrality(empty)) == 0
    assert len(eg.closeness_centrality(empty)) == 0

    g = eg.DiGraphC()
    g.add_nodes_from([0, 1, 2, 3])
    g.add_edges_from([(0, 1, {"w": 0.0}), (1, 2, {"w": 2.0}), (0, 2, {"w": 3.0})])
    np.testing.assert_allclose(eg.closeness_centrality(g, "w", [0, 1]), [2 / 3, 1 / 6])
    np.testing.assert_allclose(
        eg.betweenness_centrality(g, "w", iter([0]), False), [0, 1, 0, 0]
    )
    np.testing.assert_allclose(eg.betweenness_centrality(g, None, []), np.zeros(4))
    assert len(eg.closeness_centrality(g, None, [])) == 0
    for factor in (1.0, 1.0e105, 1.0):
        g[0][1]["w"] = factor * 0.5
        g[1][2]["w"] = factor * 2.0
        g[0][2]["w"] = factor * 3.0
        np.testing.assert_allclose(
            eg.betweenness_centrality(g, "w", [0], False), [0, 1, 0, 0]
        )
        np.testing.assert_allclose(
            eg.closeness_centrality(g, "w", [0]), [4.0 / (9.0 * factor)], atol=0.0
        )
    np.testing.assert_allclose(
        cpp.cpp_closeness_centrality(g, "w", cutoff=1.0, sources=[0]), [2 / 3]
    )
    levels = 1050
    g = eg.DiGraphC()
    g.add_nodes_from(list(range(2 * levels + 2)))
    g.add_edges_from(
        [
            (2 * i + a, 2 * i + 2 + b, {"w": 2.0})
            for i in range(levels)
            for a in (0, 1)
            for b in (0, 1)
        ]
    )
    expected = np.r_[0, 0, np.repeat(np.arange(levels - 1, -1, -1), 2)]
    for weight in (None, "w"):
        np.testing.assert_allclose(
            eg.betweenness_centrality(g, weight, [0], False), expected
        )


@pytest.mark.parametrize("directed", [False, True])
def test_native_bulk_core_uses_the_stored_adjacency(directed):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_core_csr"):
        pytest.skip("requires the current native extension")
    # A pair, a loop and an isolated vertex. Bulk graphs deliberately have
    # no dictionary of nodes and their labels already start at zero.
    row = np.array([0, 1, 2, 3, 3], dtype=np.int32)
    col = np.array([1, 0, 2], dtype=np.int32)
    expected = [2, 2, 2, 0] if directed else [1, 1, 2, 0]
    graph = cpp.cpp_graph_from_csr_arrays(row, col, directed=directed)
    assert list(cpp.cpp_cpu_k_core(graph)) == expected
    with pytest.raises(ValueError, match="endpoint"):
        cpp._graph_core_csr(row, np.array([1, -1, 2], dtype=np.int32), None, None)
    with pytest.raises(ValueError, match="geometry"):
        cpp._graph_core_csr(row, col, row, col[:2])


@pytest.mark.gpu
def test_native_core_follows_edits_across_cuda_devices(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if (
        not available
        or not hasattr(cpp, "cpp_gpu_constraint_dense")
        or not hasattr(cpp, "_graph_core_csr")
    ):
        pytest.skip("requires the native CUDA build")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")
    g = eg.DiGraphC()
    g.add_nodes_from(list(range(1100)))
    g.add_edges_from([(i, i + 1) for i in range(1098)] + [(1099, 1099)])
    for step, device in enumerate([0, available - 1, 0]):
        if step == 1:
            g.add_edge(1098, 0)
        if step == 2:
            g.remove_edge(1098, 0)
        expected = [2 if step == 1 else 1] * 1099 + [2]
        with cp.cuda.Device(device):
            assert list(cpp.cpp_gpu_k_core(g)["values_dense"]) == expected
            assert list(eg.k_core(g)) == expected
            assert list(cpp.cpp_cpu_k_core(g)) == expected


def _native_extension():
    cpp = pytest.importorskip("cpp_easygraph")
    # In a source checkout the C++ source directory is a namespace package.
    if getattr(cpp, "__file__", None) is None:
        pytest.skip("requires a compiled native extension")
    return cpp


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("label", [0, ("custom", 2)])
def test_native_freeze_preserves_self_loops_and_owns_their_weights(directed, label):
    cpp = _native_extension()
    graph = eg.DiGraph() if directed else eg.Graph()
    graph.add_node(label)
    graph.add_edge(label, label, fee=1.25)
    graph.add_edge("other", label, fee=0.75)
    frozen = cpp.cpp_egmgpu_freeze_graph_snapshot(graph)
    graph[label][label]["fee"] = -1.0
    graph.remove_edge("other", label)
    assert frozen[label][label]["fee"] == 1.25
    assert frozen.number_of_edges() == 2
    arrays = cpp.cpp_graph_csr_arrays(frozen)
    assert not arrays["simple_sorted_topology"]
    assert arrays["undirected_projection"] is None
    np.testing.assert_array_equal(arrays["indices"], [0, 0] if directed else [0, 1, 0])


@pytest.mark.parametrize("size", [0, 1, 71, 531])
def test_native_freeze_orients_each_unique_edge_once_in_sorted_order(size):
    cpp = _native_extension()
    g = eg.DiGraph()
    rng = np.random.default_rng(302)
    nodes = ["v%d" % i for i in rng.permutation(size)]
    g.add_nodes_from(nodes)
    adjacent = [set() for _ in nodes]
    if size > 1:
        for u, v in rng.integers(0, size - 1, (14 * size, 2)).tolist():
            if u == v:
                continue
            g.add_edge(nodes[u], nodes[v])
            if u % 3 == 0:
                g.add_edge(nodes[v], nodes[u])
            adjacent[u].add(v)
            adjacent[v].add(u)
    frozen = cpp.cpp_egmgpu_freeze_graph_snapshot(g)
    p = cpp.cpp_graph_csr_arrays(frozen)["undirected_projection"]
    degree = list(map(len, adjacent))
    assert p["unique_edge_count"] == sum(degree) // 2
    np.testing.assert_array_equal(p["degree"], degree)
    for name, keep in [
        ("lower", lambda u, v: u < v),
        ("upper", lambda u, v: u > v),
        ("forward", lambda u, v: (degree[u], u) < (degree[v], v)),
    ]:
        indices = []
        offsets = [0]
        for u, row in enumerate(adjacent):
            indices.extend(sorted(v for v in row if keep(u, v)))
            offsets.append(len(indices))
        np.testing.assert_array_equal(p[name + "_V"], offsets)
        np.testing.assert_array_equal(p[name + "_E"], indices)


def test_byte_strengths_repeated_empty_and_invalid_rows():
    cpp = pytest.importorskip("cpp_easygraph")
    update = getattr(cpp, "_graph_byte_strengths", None)
    if update is None:
        pytest.skip("Optional byte cost reducer is unavailable")
    row = np.array([0, 2, 2, 4, 4], dtype="i4")
    weights = np.array([0, 255, 211, 219], dtype="u1")
    selected = np.array([2, 0, 2, 1, 3], dtype="i4")
    np.testing.assert_array_equal(
        update(row, weights, selected), [430.0, 255.0, 430.0, 0.0, 0.0]
    )
    assert update(row, weights, selected[:0]).size == 0
    assert update(row, weights.astype("f8"), selected) is None
    assert update(row, weights, selected[::2]) is None
    for invalid in [-1, 4, 2**31 - 1]:
        with pytest.raises(ValueError):
            update(row, weights, np.array([invalid], dtype="i4"))
    for invalid in [[0, -1, 4, 4, 4], [0, 5, 2, 4, 4], [0, 2, 2, 4, 5]]:
        with pytest.raises(ValueError):
            update(np.array(invalid, dtype="i4"), weights, selected)
