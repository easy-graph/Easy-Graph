"""Native path and selected-row contracts on labelled graphs."""

from fractions import Fraction

import numpy as np
import pytest

import easygraph as eg


cpp = pytest.importorskip("cpp_easygraph")
if not all(isinstance(getattr(cpp, name, None), type) for name in ("Graph", "DiGraph")):
    pytest.skip(
        "requires the compiled cpp_easygraph extension", allow_module_level=True
    )


def requires(*names):
    missing = [
        name for name in names if not callable(getattr(cpp, "cpp_" + name, None))
    ]
    return pytest.mark.skipif(
        bool(missing), reason=f"missing native bindings {missing}"
    )


class Label:
    on_hash = None

    def __hash__(self):
        callback, self.on_hash = self.on_hash, None
        if callback is not None:
            callback()
        return object.__hash__(self)


@requires("dijkstra_rows", "dijkstra_distances", "spfa", "eccentricity")
@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC])
def test_layout_requested_during_insertion(kind):
    graph = kind()
    graph.add_edge("a", "b", cost=2)
    label = Label()
    label.on_hash = lambda: graph.generate_linkgraph("cost")
    graph.add_node(label)
    np.testing.assert_equal(
        eg.multi_source_dijkstra(graph, ["a"], "cost"), [[0, 2, np.inf]]
    )
    assert eg.single_source_dijkstra(graph, label, "cost") == {label: 0}
    np.testing.assert_equal(eg.Spfa(graph, label, "cost"), [np.inf, np.inf, 0])
    with pytest.raises(eg.EasyGraphError, match="connected"):
        eg.eccentricity(graph, "a", weight="cost")


@requires("bfs_distances")
def test_bfs_target_lookup_cannot_invalidate_the_source_index():
    graph = eg.GraphC()
    target = Label()
    graph.add_edge(target, "source")
    target.on_hash = lambda: graph.remove_node("source")
    with pytest.raises(RuntimeError, match="Graph changed"):
        cpp.cpp_bfs_distances(graph, "source", target)
    assert eg.single_source_bfs(graph, target) == {target: 0}


@requires("spfa")
def test_spfa_rechecks_the_source_after_hashing():
    graph = eg.GraphC()
    label = Label()
    graph.add_edge("a", label)

    def replace():
        graph.remove_node(label)
        graph.add_node("extra")
        graph.add_node(label)

    label.on_hash = replace
    with pytest.raises(RuntimeError, match="Graph changed"):
        cpp.cpp_spfa(graph, label)
    assert eg.Spfa(graph, label) == [np.inf, np.inf, 0]
    for spfa in [eg.Spfa, cpp.cpp_spfa]:
        with pytest.warns(UserWarning, match="Source node") as caught:
            assert spfa(graph, "absent") == []
        assert len(caught) == 1


@requires("eccentricity")
@pytest.mark.parametrize("public", [False, True])
def test_eccentricity_keeps_all_labels_when_hash_clears_request(public):
    graph = eg.GraphC()
    label = Label()
    graph.add_edge(label, "b")
    graph.add_edge("b", "c")
    labels = [label, "b"]
    label.on_hash = labels.clear
    fn = eg.eccentricity if public else cpp.cpp_eccentricity
    assert fn(graph, labels, None, None) == {label: 2, "b": 1}
    assert not labels


@requires("constraint")
def test_constraint_owns_the_requested_labels():
    graph = eg.GraphC()
    label = Label()
    graph.add_edge("a", label)
    requested = [label, "a", label]
    label.on_hash = requested.clear
    np.testing.assert_equal(cpp.cpp_constraint(graph, requested), [1, 1, 1])
    assert not requested


@requires("dijkstra_distances")
def test_dijkstra_allows_read_only_projections_and_rejects_edits(monkeypatch):
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    graph = eg.GraphC()
    label = Label()
    graph.add_edge("a", label, weight=2, cost=9)
    label.on_hash = lambda: graph.generate_linkgraph("cost")
    assert eg.single_source_dijkstra(graph, "a") == {"a": 0, label: 2}
    label.on_hash = lambda: graph.add_edge("a", label, weight=5)
    with pytest.raises(RuntimeError, match="Graph changed"):
        eg.single_source_dijkstra(graph, "a")
    assert eg.single_source_dijkstra(graph, "a")[label] == 5
    label.on_hash = lambda: graph.add_edge("a", label, cost=4)
    with pytest.raises(RuntimeError, match="Graph changed"):
        cpp.cpp_dijkstra_distances(graph, "a", "cost", label)
    assert eg.single_source_dijkstra(graph, "a", "cost", label)[label] == 4


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def dijkstra_rows(request, monkeypatch):
    cuda = request.param == "cuda"
    if cuda:
        from easygraph._gpu_context import cuda_devices_hidden

        if cuda_devices_hidden() or not hasattr(cpp, "cpp_gpu_device_csr_cache_stats"):
            pytest.skip("requires the CUDA extension and a visible device")
        if not eg.gpu.info().devices:
            pytest.skip("no visible CUDA device")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1" if cuda else "0")
    return cpp.cpp_dijkstra_rows


@requires("dijkstra_rows")
def test_dijkstra_owns_the_requested_labels(dijkstra_rows):
    graph = eg.GraphC()
    label = Label()
    graph.add_edge("a", label)
    for as_iterator in (False, True):
        requested = [label, "a", label]
        label.on_hash = requested.clear
        rows = dijkstra_rows(
            graph, iter(requested) if as_iterator else requested, target=label
        )
        np.testing.assert_equal(rows, [[np.inf, 0], [0, 1], [np.inf, 0]])
        assert not requested

    def edit_weight():
        graph.add_edge("a", label, weight=3)
        yield "a"

    with pytest.raises(RuntimeError, match="Graph changed"):
        dijkstra_rows(graph, edit_weight())
    np.testing.assert_equal(dijkstra_rows(graph, ["a"]), [[0, 3]])


@requires("dijkstra_rows")
def test_native_dijkstra_missing_labels(dijkstra_rows):
    graph = eg.GraphC()
    graph.add_edge("a", "b", weight=2)
    with pytest.warns(UserWarning, match="Source node") as caught:
        rows = dijkstra_rows(graph, ["a", "missing", "a", "absent", "b"], target="a")
    assert len(caught) == 1
    first, missing = [0, np.inf], [np.nan, np.nan]
    np.testing.assert_equal(rows, [first, missing, first, missing, [2, 0]])
    with pytest.warns(UserWarning, match="Source node"):
        np.testing.assert_equal(dijkstra_rows(graph, ["absent"]), [missing])
    with pytest.warns(UserWarning, match="Target node") as caught:
        rows = dijkstra_rows(graph, None, target="absent")
    assert len(caught) == 1
    np.testing.assert_equal(rows, [[0, 2], [2, 0]])


@requires("constraint")
@pytest.mark.parametrize("request_type", ["replacement", "generator", "tuple"])
def test_metric_generator_rebuilds_csr(request_type):
    graph = eg.GraphC()
    graph.add_edge("a", "b")
    grow = request_type != "replacement"

    def selection():
        if not grow:
            graph.remove_node("b")
        graph.add_edge("a", "c")
        assert cpp.cpp_constraint(graph, ["c"])[0] == 1
        yield "c"

    class ChangingTuple(tuple):
        checked = False

        def __iter__(self):
            if self.checked:
                return selection()
            self.checked = True
            return super().__iter__()

    if request_type == "tuple":
        labels = ChangingTuple(("a",))
        assert all(v in graph for v in labels)
    else:
        labels = selection()
    with pytest.raises(RuntimeError, match="Graph changed"):
        cpp.cpp_constraint(graph, labels)
    scores = cpp.cpp_constraint(graph, iter(["c", "a", "c"]))
    np.testing.assert_equal(scores, [1, 0.5 if grow else 1, 1])


@requires("efficiency")
@pytest.mark.parametrize("node", [7, "s"])
def test_efficiency_preserves_missing_and_repeated_positions(node, monkeypatch):
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    graph = eg.GraphC()
    graph.add_edge(node, 9)
    for labels, expected in [
        ([node, 42, node], [1, np.nan, 1]),
        ([42, 43], [np.nan, np.nan]),
    ]:
        with pytest.warns(UserWarning, match="Node 42") as caught:
            scores = eg.efficiency(graph, nodes=labels)
        assert len(caught) == 1
        np.testing.assert_equal(scores, expected)


@pytest.mark.gpu
@requires("efficiency", "gpu_device_csr_cache_stats")
@pytest.mark.parametrize("node", [7, "s"])
def test_efficiency_legacy_and_scoped_cuda_selection(monkeypatch, node):
    from easygraph._gpu_context import cuda_devices_hidden

    if cuda_devices_hidden() or not eg.gpu.info().devices:
        pytest.skip("requires an allocated GPU")
    pytest.importorskip("cupy")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    graph = eg.GraphC()
    graph.add_edge(node, 9)
    for labels, expected in [
        ([node, 42, node], [1, np.nan, 1]),
        ([42, 43], [np.nan, np.nan]),
    ]:
        with pytest.warns(UserWarning, match="Node 42") as caught:
            scores = eg.efficiency(graph, nodes=iter(labels))
        assert len(caught) == 1
        assert list(scores) == list(dict.fromkeys(labels))
        np.testing.assert_equal(list(scores.values()), expected[:2])
        with eg.gpu.use(devices=[0]), pytest.warns(
            UserWarning, match="Node 42"
        ) as caught:
            values = eg.efficiency(graph, nodes=labels)
        assert len(caught) == 1
        np.testing.assert_equal(values, expected)


@requires("bfs_distances", "dijkstra_distances", "dijkstra_rows")
@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC])
def test_order_through_target_and_dense_rows(kind):
    graph = kind()
    a, b = ("branch", 1), 4
    graph.add_weighted_edges_from(
        [
            ("s", a, 2),
            ("s", b, 2),
            ("s", "far", 99),
            ("s", "s", 0),
            (a, "tie", 0),
            (b, "tie", 0),
            (a, "far", 1),
            (b, "far", 1),
        ]
    )
    graph.add_node("alone")
    adjacent = [v for v in graph.adj["s"] if v != "s"]
    left, right = (v for v in adjacent if v != "far")
    hops = [("s", 0)] + [(v, 1) for v in adjacent] + [("tie", 2)]
    costs = [("s", 0), (left, 2), (right, 2), ("tie", 2), ("far", 3)]
    for weight, order in [(None, hops), ("weight", costs)]:
        for stop, (target, _) in enumerate(order + [("alone", None)], 1):
            prefix = order[:stop]
            if weight is None:
                assert list(eg.single_source_bfs(graph, "s", target).items()) == prefix
            assert (
                list(eg.single_source_dijkstra(graph, "s", weight, target).items())
                == prefix
            )
            settled = dict(prefix)
            expected = [settled.get(v, np.inf) for v in graph]
            isolated = [0 if v == "alone" else np.inf for v in graph]
            rows = eg.multi_source_dijkstra(graph, ["s", "alone", "s"], weight, target)
            np.testing.assert_equal(rows, [expected, isolated, expected])


@requires("spfa", "Floyd", "average_shortest_path_length")
@pytest.mark.parametrize("small", [-1.0, -0.125, -float.fromhex("0x1p-1074")])
def test_signed_path_cancellation_and_cycle(small):
    graph = eg.DiGraphC()
    costs = [1e20, small, -1e20]
    graph.add_weighted_edges_from((i, i + 1, w) for i, w in enumerate(costs))
    expected = float(sum(map(Fraction, costs)))
    assert eg.Spfa(graph, 0)[3] == expected
    assert eg.Floyd(graph)[0][3] == expected
    graph.add_edge(3, 0, weight=2)
    # On a directed cycle all edges contribute equally to the all-pairs sum.
    mean = float((sum(map(Fraction, costs)) + 2) / 2)
    for method in ["floyd-warshall", "bellman-ford"]:
        assert eg.average_shortest_path_length(graph, "weight", method) == mean
    graph[3][0]["weight"] = -small
    assert eg.Floyd(graph)[0][0] == eg.Spfa(graph, 0)[0] == 0
    graph[3][0]["weight"] = 0
    for function, args in [(eg.Spfa, (0,)), (eg.Floyd, ())]:
        with pytest.raises(
            ValueError, match="negative weight cycle|Negative weight cycle"
        ):
            function(graph, *args)


@requires("spfa")
def test_spfa_negative_edge_only_affects_reachable_sources():
    graph = eg.GraphC()
    graph.add_weighted_edges_from([(0, 1, 1e20), (1, 2, -1)])
    graph.add_node(3)
    assert eg.Spfa(graph, 3) == [np.inf, np.inf, np.inf, 0]
    assert eg.Spfa(graph, 0, None) == [0, 1, 2, np.inf]
    with pytest.raises(ValueError, match="negative weight cycle"):
        eg.Spfa(graph, 0)


@requires("bfs_distances", "plain_bfs")
@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC])
def test_native_bfs_warns_once_for_unknown_labels(kind):
    graph = kind()
    graph.add_edge("s", "t")
    with pytest.warns(UserWarning, match="Source node") as seen:
        assert cpp.cpp_bfs_distances(graph, "missing", "absent") == {}
    assert len(seen) == 1
    with pytest.warns(UserWarning, match="Source node"):
        assert cpp.cpp_plain_bfs(graph, []) == []
    with pytest.warns(UserWarning, match="Target node"):
        assert cpp.cpp_bfs_distances(graph, "s", "absent") == {"s": 0, "t": 1}


@requires("average_shortest_path_length")
@pytest.mark.parametrize("kind", [eg.GraphC, eg.DiGraphC])
def test_native_average_rejects_disconnected_graph_before_costs(kind):
    graph = kind()
    graph.add_edge("s", "t", cost=-1)
    if graph.is_directed():
        # Reachable from s, but t cannot return to s.
        graph.add_edge("t", "t", cost=-1)
    else:
        graph.add_node("isolated")

    def cost(*_):
        pytest.fail("examined edge costs on a disconnected graph")

    for average in (
        cpp.cpp_average_shortest_path_length,
        eg.average_shortest_path_length,
    ):
        for method in ("bellman-ford", "floyd-warshall", "dijkstra"):
            for weight in (cost, "cost"):
                with pytest.raises(eg.EasyGraphError, match="not .*connected"):
                    average(graph, weight, method)


@requires("average_shortest_path_length")
def test_average_checks_method_before_graph_size_and_connectivity():
    graph = eg.DiGraphC()
    average = eg.average_shortest_path_length
    with pytest.raises(eg.EasyGraphPointlessConcept):
        average(graph)
    graph.add_node("s")
    with pytest.raises(ValueError, match="method"):
        average(graph, method="dijktra")
    assert average(graph) == 0
    graph.add_edge("s", "t", cost=-2)
    with pytest.raises(eg.EasyGraphError, match="strongly connected"):
        average(graph)
    graph.add_edge("t", "s", cost=5)
    for name in ["single_source_bfs", "unweighted"]:
        assert average(graph, "cost", name) == 1
    for name in [
        "Floyed",
        "Floyd",
        "floyd-warshall",
        "floyd-warshall-numpy",
        "bellman-ford",
    ]:
        assert average(graph, "cost", name) == 1.5
    with pytest.raises(ValueError, match="nonnegative"):
        average(graph, "cost")


@pytest.mark.parametrize(
    "kind",
    [
        eg.Graph,
        pytest.param(
            eg.GraphC, marks=requires("average_shortest_path_length", "constraint")
        ),
    ],
)
def test_average_weight_callback_is_private_and_detects_edits(kind):
    graph = kind()
    graph.add_edge("a", "b", cost=3)
    average = eg.average_shortest_path_length

    def directional(u, v, data):
        return data.pop("cost") if u == "a" else 7

    assert average(graph, directional) == 5
    assert average(graph, "cost", "dijkstra") == 3

    def change(u, v, data):
        graph.add_edge(u, v, cost=9)
        eg.constraint(graph, [u])
        return data["cost"]

    with pytest.raises(RuntimeError, match="Graph changed"):
        average(graph, change)
    assert average(graph, "cost") == 9


spanning_algorithms = pytest.mark.parametrize(
    "algorithm",
    [
        pytest.param(eg.Prim, marks=requires("Prim")),
        pytest.param(eg.Kruskal, marks=requires("Kruskal")),
    ],
)


@spanning_algorithms
def test_spanning_tree_keeps_original_labels_during_hash_callback(algorithm):
    graph = eg.GraphC()
    a, b = Label(), Label()
    graph.add_edge(a, b, weight=7)

    def replace():
        a.on_hash = b.on_hash = None
        graph.remove_node(a)
        graph.remove_node(b)
        graph.add_edge("x", "y", weight=99)

    a.on_hash = b.on_hash = replace
    tree = algorithm(graph)
    assert set(graph) == {"x", "y"}
    assert tree in ({a: {b: 7}, b: {}}, {a: {}, b: {a: 7}})


@spanning_algorithms
def test_spanning_tree_distinguishes_unit_and_named_none(algorithm):
    graph = eg.GraphC()
    graph.add_edge("a", "b", **{"None": 9})
    for weight, expected in [(None, 1), ("None", 9)]:
        tree = algorithm(graph, weight=weight)
        assert [w for row in tree.values() for w in row.values()] == [expected]


@requires("boruvka_mst_edges", "graph_csr_arrays")
@pytest.mark.parametrize(
    "make_tree,cost,named_none",
    [(eg.minimum_spanning_tree, 3, 7), (eg.maximum_spanning_tree, 11, 13)],
)
def test_boruvka_switches_unit_and_named_weights_without_losing_isolates(
    make_tree, cost, named_none
):
    graph = eg.GraphC()
    graph.add_node("isolated")
    graph.add_edges_from(
        [
            (1, 2, {"cost": 1, "None": 8}),
            (1, 3, {"cost": 9, "None": 2}),
            (2, 3, {"cost": 2, "None": 5}),
        ]
    )
    unit = make_tree(graph, weight=None, algorithm="boruvka")
    assert type(unit) is type(graph) and list(unit) == list(graph)
    assert len(unit.edges) == 2 and not unit["isolated"]
    assert "None" not in cpp.cpp_graph_csr_arrays(graph)["weights"]
    for key, expected in [("cost", cost), ("None", named_none)]:
        tree = make_tree(graph, weight=key, algorithm="boruvka")
        assert sum(data[key] for _, _, data in tree.edges) == expected
    assert "None" in cpp.cpp_graph_csr_arrays(graph)["weights"]
