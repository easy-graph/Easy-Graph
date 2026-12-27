"""Public graph lifetimes shared by host algorithms and retained CUDA views."""

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._prepared_graph import DeviceViews
from easygraph.gpu._prepared_graph import PreparedGraph


def _graph(kind):
    if kind.endswith("C"):
        cpp = pytest.importorskip("cpp_easygraph")
        if getattr(cpp, "__file__", None) is None:
            pytest.skip("requires a compiled native extension")
    return getattr(eg, kind)()


@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "GraphC", "DiGraphC"])
def test_edge_removal_contract_and_partial_iterators(kind):
    from easygraph.exception import EasyGraphError
    from easygraph.utils.exception import EasyGraphError as LegacyError

    graph = _graph(kind)
    graph.add_edges_from([(1, 2), (2, 3), (1, 1), (3, 4), (4, 5)])
    graph.add_node(6)
    before = eg.single_source_bfs(graph, 1)
    with pytest.raises(
        eg.EdgeNotFound, match="No edge .*'1'.*remove_edges_from"
    ) as err:
        graph.remove_edge("1", 2)
    assert eg.EasyGraphError is EasyGraphError is LegacyError
    assert isinstance(err.value, KeyError) and isinstance(err.value, EasyGraphError)
    assert eg.single_source_bfs(graph, 1) == before

    graph.remove_edges_from(iter([("1", 2), (1, 1), (1, 1), (6, 2), (4, 5, {})]))
    assert not graph.has_edge(1, 1)
    assert eg.single_source_bfs(graph, 1) == {1: 0, 2: 1, 3: 2, 4: 3}

    def edits():
        yield 3, 4
        assert eg.single_source_bfs(graph, 1) == {1: 0, 2: 1, 3: 2}
        yield 2, 3
        raise RuntimeError("interrupted input")

    with pytest.raises(RuntimeError, match="interrupted input"):
        graph.remove_edges_from(edits())
    assert eg.single_source_bfs(graph, 1) == {1: 0, 2: 1}
    if graph.is_directed():
        assert not list(graph.predecessors(3))
    else:
        assert not graph.has_edge(3, 2)
    with pytest.raises(eg.EdgeNotFound, match="remove_edges_from"):
        graph.remove_edges(iter([(1, 2), (1, 2)]))
    assert eg.single_source_bfs(graph, 1) == {1: 0}
    assert before[5] == 4


@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "GraphC", "DiGraphC"])
def test_remove_nodes_checks_first_and_supports_missing_tolerant_edits(kind):
    graph = _graph(kind)
    last = ("end", 0)
    graph.add_edges_from([(1, 2), (2, 2), (2, 3), (3, last)])
    before = eg.single_source_bfs(graph, 1)
    with pytest.raises(eg.EasyGraphError, match="No node '2'.*remove_nodes_from"):
        graph.remove_nodes(iter([2, "2"]))
    with pytest.raises(eg.EasyGraphError, match="No node '2'"):
        graph.remove_node("2")
    assert eg.single_source_bfs(graph, 1) == before
    graph.remove_nodes(iter([2, 2]))
    assert not graph.has_edge(1, 2)
    assert graph.has_edge(3, last)
    assert eg.single_source_bfs(graph, 1) == {1: 0}
    graph.remove_nodes_from(iter([999, 2, 1, 1]))
    assert set(graph) == {3, last}
    if graph.is_directed():
        assert set(graph.predecessors(3)) == set()
        assert set(graph.predecessors(last)) == {3}
    graph.remove_nodes_from(list(graph))
    assert len(graph) == 0


@pytest.mark.parametrize("kind", ["GraphC", "DiGraphC"])
def test_native_invalid_batches_report_the_original_problem(kind):
    g = _graph(kind)
    with pytest.raises(AssertionError, match="same length"):
        g.add_nodes([1, 2], [{}])
    with pytest.raises(AssertionError, match="same length"):
        g.add_edges([(1, 2)], [{}, {}])
    with pytest.raises(ValueError, match="edge pair"):
        g.add_edges([(1,)])
    assert len(g) == 0
    g.add_edges([[1, 2]])
    with pytest.raises(ValueError, match="edge pair"):
        g.remove_edges([()])
    with pytest.raises(KeyError, match="No edge"):
        g.remove_edge(2, 3)
    assert g.has_edge(1, 2)
    g.remove_edges([[1, 2]])
    assert not g.has_edge(1, 2)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_independent_lists_shared_attributes_and_copy_order(kind):
    graph = kind()
    graph.add_nodes_from([2, "b", 1, 4, 3])
    graph.add_weighted_edges_from(
        [(1, "b", 4), (1, 4, 3), (4, 1, 3), ("b", 2, 1), (4, 4, 5)]
    )
    original = list(graph.edges)
    graph.edges.clear()
    assert graph.edges == original
    assert graph.size(weight="weight") == (16 if graph.is_directed() else 13)
    assert graph.size() == len(original)
    clone = graph.copy()
    assert clone.edges == original
    assert list(clone) == list(graph)
    for v in graph:
        assert list(graph[v]) == list(clone[v])
        if graph.is_directed():
            assert list(graph.pred[v]) == list(clone.pred[v])
    assert clone[1]["b"] is not graph[1]["b"]
    inverse = clone.pred if clone.is_directed() else clone.adj
    assert clone[1]["b"] is inverse["b"][1]
    old = graph._mutation_generation
    clone[1]["b"]["weight"] += 6
    assert graph._mutation_generation == old
    assert graph[1]["b"]["weight"] == 4
    assert clone.size(weight="weight") == graph.size(weight="weight") + 6
    assert graph.size() == clone.size()
    graph.remove_node(4)
    assert set(graph) == {2, "b", 1, 3}
    assert graph.size() == 2


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_batch_remove_updates_both_indices_and_isolates(kind):
    g = kind()
    g.add_edges_from([(0, 1), (1, 2), (1, 1), (2, 1), (2, 3), (4, 5)])
    state = None if g.is_multigraph() else PreparedGraph(g, DeviceViews(0))
    if state:
        state.csr()
    g.remove_nodes_from([9, 1, 5, 1])
    assert set(g) == {0, 2, 3, 4}
    assert set(g.adj) == set(g)
    assert not g.adj[0] and not g.adj[4] and list(g.adj[2]) == [3]
    if g.is_directed():
        assert set(g.pred) == set(g)
        assert not g.pred[2] and list(g.pred[3]) == [2]
    if state:
        state.refresh()
        assert state.labels == (0, 2, 3, 4)
        assert list(state.csr()[1]) == ([2] if g.is_directed() else [2, 1])


def test_native_lazy_tree_preserves_topology_across_edits():
    from easygraph.utils.gpu_eggpu_backend import _ContiguousNodeDict
    from easygraph.utils.gpu_eggpu_backend import _IdentityIndexDict

    g = eg.Graph()
    g._node = _ContiguousNodeDict(5)
    g._node_index = _IdentityIndexDict(5)
    g._id = 5
    g.nodes[4]["label"] = "isolated"
    g.cache = {
        "_lazy_edge_arrays": (
            np.array([0, 1, 2]),
            np.array([1, 2, 3]),
            np.array([5.0, 4.0, 3.0]),
            "cost",
        ),
        "_lazy_edge_count": 3,
        "index2node": _IdentityIndexDict(5),
    }
    assert g.copy().size(weight="cost") == 12.0
    g.remove_edge(1, 2)
    assert g.size() == 2 and g.size(weight="cost") == 8.0
    g.remove_nodes_from([1])
    g.add_edge(4, "new", cost=1)
    assert set(g) == {0, 2, 3, 4, "new"}
    assert g.nodes[4]["label"] == "isolated" and g.size(weight="cost") == 4.0


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_tensor_positions_match_labels_and_follow_edits(kind):
    torch = pytest.importorskip("torch")
    graph = kind()
    graph.add_nodes_from(["isolated", 99, "A"])
    graph.add_weighted_edges_from([("A", 99, 2.0), (99, 99, 3.0)])
    directed = graph.is_directed()
    assert set(graph.e[0]) == ({(2, 1), (1, 1)} if directed else {(1, 2), (1, 1)})
    assert all(not x for x in graph.e[3])
    assert torch.equal(kind().A.to_dense(), torch.zeros(0, 0))
    a = graph.A.to_dense()
    assert a.shape == (3, 3)
    assert a[2, 1] == 2 and a[1, 1] == (3 if directed else 6)
    assert a[1, 2] == (0 if directed else 2)
    assert not a[0].any()
    graph["A"][99]["weight"] = 8.0
    arcs, weights = graph.e_both_side
    assert len(arcs) == (2 if directed else 4)
    assert graph.A.to_dense()[2, 1] == 8
    assert a[2, 1] == 2
    graph.remove_node("isolated")
    assert graph.A.to_dense()[1, 0] == 8


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_remove_selfloop_retains_vertices_and_invalidates_all_indices(kind):
    g = kind()
    g.add_edges_from([(2, 2), (2, 2), (0, 1), (1, 1)])
    before = g._mutation_generation
    assert g.has_edge(1, 1)
    g.remove_selfloop()
    assert g._mutation_generation > before
    assert set(g) == {0, 1, 2}
    assert g.has_edge(0, 1) and not g.has_edge(1, 1) and not g.has_edge(2, 2)
    assert not g[2]
    if g.is_directed():
        assert not g.pred[2] and set(g.pred[1]) == {0}
    g.remove_selfloop()
    assert g.has_edge(0, 1)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
@pytest.mark.parametrize("n", [4, 2051])
def test_degree_widens_weight_scalars_before_adding(kind, n):
    graph = kind()
    graph.add_nodes_from(range(n))
    for u, v in ((0, 1), (1, 2), (1, 3), (1, 1)):
        graph.add_edge(u, v, cost=np.uint8(200) if u != v else np.array(200, "u1"))
    with np.errstate(over="raise"):
        assert graph.degree(weight="cost")[1] == 1000
        assert graph.degree(weight=None)[1] == 5
        assert graph.size(weight="cost") == 800
        if graph.is_directed():
            assert graph.in_degree(weight="cost")[1] == 400
            assert graph.out_degree(weight="cost")[1] == 600


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_large_graph_views_match_python_in_values_types_and_order(kind, monkeypatch):
    graph = kind()
    graph.add_nodes_from(["isolate", 2, 1, 3, 4, "hub", *range(10, 2150)])
    graph.add_weighted_edges_from(
        [
            (1, "hub", 1.0),
            (3, "hub", -1e16),
            (2, "hub", 1e16),
            ("hub", "hub", 2.5),
            (1, 2, 1 << 80),
            (4, 1, 2**63),
        ]
    )
    graph.add_edges_from([(17, 2), (1819, "hub")])
    methods = ["degree"]
    if graph.is_directed():
        methods.extend(["in_degree", "out_degree"])

    def snapshot():
        return [
            [(k, v, type(v)) for k, v in getattr(graph, name)().items()]
            for name in methods
        ]

    expected_edges = list(graph._iter_adjacency_edges())
    assert graph.edges == expected_edges
    for (_, _, left), (_, _, right) in zip(graph.edges, expected_edges):
        assert left is right
    actual = snapshot()
    # Node 1819 has just one edge. At the hub a change of 0.25 could
    # disappear in the sum with 1e16 even when the cached view is fresh.
    graph[1819]["hub"]["weight"] = np.float64(0.75)
    changed = snapshot()
    assert (1819, 1, int) in actual[0]
    assert (1819, 0.75, float) in changed[0]
    monkeypatch.setattr(graph, "_native_degree", lambda *a, **kw: None)
    graph.cache.clear()
    assert snapshot() == changed
    del graph[1819]["hub"]["weight"]
    assert snapshot() == actual


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("weighted", [False, True])
def test_bulk_build_rows_keeps_order_duplicates_and_owner(kind, weighted, monkeypatch):
    from easygraph.classes._native_graphs import _cpp

    if not hasattr(_cpp, "_graph_build_rows"):
        pytest.skip("requires the host accelerator")
    calls = []
    build = _cpp._graph_build_rows

    def capture(*args):
        calls.append(build(*args))
        return calls[-1]

    monkeypatch.setattr(_cpp, "_graph_build_rows", capture)
    edges = [(i, (i + 1) % 1200, i + 1) for i in range(1200)]
    edges.extend([(3, 3, 42), (1, 0, 16), (0, 1, 112), (0, "A", 100), (0, "A", 201)])
    if not weighted:
        edges = [(u, v, {"cost": value, "tag": v}) for u, v, value in edges]
    fast, slow = kind(), kind()
    for graph, source in [(fast, edges), (slow, iter(edges))]:
        graph.add_nodes_from(["Z", 0, 1])
        if weighted:
            graph.add_weighted_edges_from(source, weight="cost", tag="edge")
        else:
            graph.add_edges_from(source, tag="edge", cost=-1)
    assert calls == [True]
    assert list(fast) == list(slow)
    assert fast.edges == slow.edges and fast.size() == slow.size()
    assert fast.degree("cost") == slow.degree("cost")
    if fast.is_directed():
        assert fast.pred[1][0] is fast[0][1]
        assert fast[1][0]["cost"] == 16
    else:
        assert fast[1][0] is fast[0][1]
    assert fast[0]["A"]["cost"] == 201
    old = fast.degree("cost")[0]
    fast[0][1]["cost"] += 8
    assert fast.degree("cost")[0] == old + 8
    before = fast[0][1]
    fast.add_edges_from([(0, 1)] * 1024, label="another")
    assert calls == [True, False] and fast[0][1] is before
    assert before["label"] == "another" and before["cost"] == 120


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_bulk_validation_falls_back_before_partial_input_error(kind):
    g = kind()
    g.size()
    edges = [(u, u + 1) for u in range(1024)]
    with pytest.raises(ValueError):
        g.add_edges_from(edges + [(None, 12)])
    assert g.size() == 1024 and len(g) == 1025
    assert g[0][1] == {}


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph, eg.MultiGraph, eg.MultiDiGraph])
def test_gcn_integer_edges_parallel_loops_gradients_and_removal(kind):
    torch = pytest.importorskip("torch")
    g = kind()
    g.add_nodes_from(["z", 12, 7, "A"])
    arcs = [(12, 7, 1), (7, 12, 3), (7, 7, 4), (12, 7, 2), (12, "A", 8)]
    for u, v, value in arcs:
        g.add_edge(u, v, weight=value)

    def check():
        ref = torch.zeros((4, 4), dtype=torch.double)
        nodes = list(g)
        for edge in g.edges:
            i, j = nodes.index(edge[0]), nodes.index(edge[1])
            ref[i, j] += edge[-1]["weight"]
            if not g.is_directed():
                ref[j, i] += edge[-1]["weight"]
        assert len(g.e[0]) == len(g.edges)
        assert g.e[1] == [e[-1]["weight"] for e in g.edges]
        torch.testing.assert_close(g.A.to_dense().double(), ref)
        degrees = ref.sum(1)
        inv = degrees.rsqrt()
        inv[~torch.isfinite(inv)] = 0
        expected = inv[:, None] * ref * inv[None, :]
        torch.testing.assert_close(g.D_v.to_dense().double(), degrees.diag())
        torch.testing.assert_close(
            g.D_v_neg_1_2.to_dense().double(), inv.diag(), rtol=1e-6, atol=1e-7
        )
        laplacian = g.L_GCN
        assert laplacian.is_coalesced()
        torch.testing.assert_close(
            laplacian.to_dense().double(), expected, rtol=1e-6, atol=1e-7
        )
        features = (
            torch.arange(12, dtype=torch.float64).reshape((4, 3)).requires_grad_()
        )
        result = g.smoothing_with_GCN(features)
        torch.testing.assert_close(result, expected @ features, rtol=1e-6, atol=1e-7)
        result.sum().backward()
        torch.testing.assert_close(
            features.grad, expected.T @ torch.ones_like(result), rtol=1e-6, atol=1e-7
        )
        assert torch.count_nonzero(g.smoothing_with_GCN(features, drop_rate=1.0)) == 0
        return laplacian

    old = check()
    g.remove_edge(12, 7)
    assert check() is not old
    if g.is_multigraph():
        g[7][7][0]["weight"] = 9
    else:
        g[7][7]["weight"] = 9
    check()
    assert kind().L_GCN.shape == (0, 0)


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_text_edge_batches_ownership_and_bad_records(tmp_path, kind):
    path = tmp_path / "edges.txt"
    with path.open("w") as stream:
        stream.write("first first 1.5\nignored\nmalformed A weight\n")
        for i in range(66002):
            stream.write(f"{i%400}, v{i%100}, {i}\n")
        stream.write("first,first,2.75\nlast 14 0\n")
    g = kind()
    g.add_edges_from_file(path, weighted=True)
    assert set(g) == {str(i) for i in range(400)} | {f"v{i}" for i in range(100)} | {
        "first",
        "last",
    }
    assert g["1"]["v1"]["weight"] == 66001
    assert g["first"]["first"]["weight"] == 2.75
    assert g["last"]["14"]["weight"] == 0
    if g.is_directed():
        assert not g.has_edge("14", "last")
        assert g.pred["v1"]["1"] is g["1"]["v1"]
    else:
        assert g.extra_selfloop
        assert g._raw_selfloop_dict["first"] is g["first"]["first"]
        assert g["1"]["v1"] is g["v1"]["1"]
    old = g.degree("weight")["1"]
    g["1"]["v1"]["weight"] += 2
    assert g.degree("weight")["1"] == old + 2

    import io

    edges = io.BytesIO(b"u v 9\nu v\nv v 4\nu v 7\n")
    result = eg.read_weighted_edgelist(edges, create_using=kind)
    assert result["u"]["v"] == {"weight": 7.0}
    assert result["v"]["v"] == {"weight": 4.0}
    assert list(result) == ["u", "v"]

    def streaming():
        yield "a b 5"
        assert g["a"]["b"]["weight"] == 5
        yield "c d 6"

    eg.parse_edgelist(streaming(), create_using=g, data=(("weight", float),))
    assert g["c"]["d"]["weight"] == 6


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_large_tensor_order_dtype_ownership_and_precision_fallback(kind, monkeypatch):
    torch = pytest.importorskip("torch")
    from easygraph.classes._native_graphs import _cpp

    if not hasattr(_cpp, "_graph_tensor_coo"):
        pytest.skip("requires the optional C++ tensor builder")
    builder = _cpp._graph_tensor_coo
    calls = []

    def checked(*args):
        result = builder(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(_cpp, "_graph_tensor_coo", checked)
    n = 3017
    labels = ["x" + str(i) for i in range(n)]
    g = kind()
    g.add_nodes_from(labels)
    g.add_weighted_edges_from(
        [
            (labels[i], labels[(i + j) % n], i % 11)
            for i in range(n - 71)
            for j in (7, 3, 12, 0)
        ]
    )
    for value, used in [
        (11, True),
        (3.25, True),
        (2**54 + 1, False),
        (np.float64(2.15), False),
    ]:
        g["x0"]["x3"]["weight"] = value
        built = g.A
        assert calls[-1] is used
        assert built.is_coalesced()
        with monkeypatch.context() as local:
            local.setattr(_cpp, "_graph_tensor_coo", None)
            g.cache.pop("A")
            original = g.A
        torch.testing.assert_close(original.indices(), built.indices())
        torch.testing.assert_close(original.values(), built.values(), rtol=0, atol=0)
        if not isinstance(value, float):
            assert built.dtype == torch.long
        # New live weights may not leak into the returned tensor.
        assert original.values().data_ptr() != built.values().data_ptr()
    g.add_edge(("tuple", 1), "x7", weight=2.0)
    assert g.A.shape == (n + 1, n + 1)
    assert not calls[-1]


def test_sparse_dropout_keeps_hybrid_coo_blocks_and_gradients():
    torch = pytest.importorskip("torch")
    from easygraph.utils.sparse import sparse_dropout

    i = torch.tensor([[2, 1, 1, 0], [8, 1, 1, 4]])
    y = torch.arange(1, 13, dtype=torch.float64).view(4, 3).requires_grad_()
    m = torch.sparse_coo_tensor(i, y, (4, 9, 3))
    for probability in (0, 0.3, 1):
        out = sparse_dropout(m, p=probability, fill_value=-1.0)
        assert out.is_coalesced()
        torch.testing.assert_close(out.indices(), m.coalesce().indices())
        hit = out.values()[:, 0] == -1.0
        if probability == 0:
            assert not hit.any()
        if probability == 1:
            assert hit.all()
        expected = m.coalesce().values().clone()
        expected[hit] = -1.0
        torch.testing.assert_close(expected, out.values())
        (grad,) = torch.autograd.grad(out.values().sum(), y, retain_graph=True)
        torch.testing.assert_close(
            grad, (~hit)[[2, 1, 1, 0]].to(y.dtype).view(4, 1).expand(4, 3)
        )
    with pytest.raises(ValueError):
        sparse_dropout(m, p=-0.01)


def test_coalesced_tiny_loop_rounds_each_incidence_first():
    torch = pytest.importorskip("torch")
    g = eg.Graph()
    g.add_nodes_from(list(range(2048)))
    value = 2.0**-150
    g.add_edge(2, 2, weight=value)
    expected = torch.tensor(value) * 2
    torch.testing.assert_close(g.A.values().squeeze(), expected, rtol=0, atol=0)


def test_materialized_forest_keeps_order_isolates_and_ownership():
    from easygraph.gpu._cooperative_topology import _materialize
    from easygraph.gpu._prepared_graph import _native

    g = eg.Graph()
    g.add_nodes_from(["root", *range(513)])
    g.add_edges_from(
        [("root", i, {"cost": i % 7, "color": "blue"}) for i in range(511)]
    )
    prepared = PreparedGraph(g, DeviceViews(0))
    u, v, _ = prepared.edges("cost")
    selected = np.arange(510, -1, -1, dtype=np.int64)
    result = _materialize(prepared, u, v, selected)
    assert list(result) == list(g)
    assert list(result["root"]) == list(reversed(list(g["root"])))
    assert not result[511] and not result[512]
    assert result[3]["root"] == {"cost": 3, "color": "blue"}
    assert result[3]["root"] is result["root"][3]
    assert result[3]["root"] is not g[3]["root"]
    again = PreparedGraph(result, DeviceViews(0))
    assert again.edges("cost")[2][-4] == 3
    result[3]["root"]["cost"] = -1
    again.refresh()
    assert again.edges("cost")[2][-4] == -1
    assert prepared.edges("cost")[2][3] == 3 and g["root"][3]["cost"] == 3
    build = getattr(_native(), "_graph_forest", None)
    if build:
        with pytest.raises(ValueError, match="edge index"):
            build(
                prepared.labels,
                u,
                v,
                prepared._attrs,
                np.array([len(u)], dtype=np.int64),
                type(g["root"][0]),
                dict,
            )


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("extra", [None, ("custom", 1)])
def test_large_copy_preserves_both_orders_and_rebinds_edge_owners(kind, extra):
    g = kind()
    g.add_nodes_from(["x", *range(1536), "hub"])
    g.add_weighted_edges_from(
        [(5, "hub", 1), (1, "hub", 3), ("hub", "x", 2), ("hub", "hub", 9), ("x", 1, 7)]
    )
    g.add_edges_from([(i, (i * 31) % 1507) for i in range(1507)])
    g.remove_nodes_from([23, 7, 9, 10])
    if extra is not None:
        g.add_edge(extra, "hub", color="gold")
    g.nodes["x"]["label"] = "source"
    h = g.copy()
    assert list(g) == list(h) and h.edges == g.edges
    assert all(list(h[v]) == list(g[v]) for v in g)
    inverse = h.adj
    if h.is_directed():
        inverse = h.pred
        assert all(list(h.pred[v]) == list(g.pred[v]) for v in g)
    for u, v, attr in h.edges:
        assert attr is inverse[v][u] and attr is not g[u][v]
    before = g._mutation_generation
    size = h.size(weight="weight")
    h[5]["hub"]["weight"] += 1
    h["hub"]["hub"]["weight"] += 1
    h.nodes["x"]["label"] = "changed"
    assert h.size(weight="weight") == size + 2
    assert g._mutation_generation == before and g.nodes["x"]["label"] == "source"
    assert g["hub"]["hub"]["weight"] == 9 and g[5]["hub"]["weight"] == 1
    h.remove_node("hub")
    assert "hub" in g and "hub" not in h


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
@pytest.mark.parametrize("weighted", [False, True])
def test_streaming_graph_remains_observable_before_next_edge_and_after_error(
    kind, weighted
):
    """A generator may read cached degrees or call a solver between yields."""
    graph = kind()
    graph.add_nodes_from(range(4))
    assert graph.size() == 0

    def edges():
        yield (0, 1, 2) if weighted else (0, 1)
        assert graph.size() == 1 and graph.degree("cost")[0] == (2 if weighted else 1)
        assert graph[0][1]["tag"] == "stream"
        assert graph[0][1] is (graph.pred[1][0] if graph.is_directed() else graph[1][0])
        yield (0, 1, 4) if weighted else (0, 1, {"cost": 4})
        assert graph.size() == 1 and graph.degree("cost")[0] == 4
        yield (1, 2, 1) if weighted else (1, 2)
        assert graph.degree("cost")[1] == 5 and graph.size() == 2
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        if weighted:
            graph.add_weighted_edges_from(edges(), weight="cost", tag="stream")
        else:
            graph.add_edges_from(edges(), tag="stream")
    assert graph.size() == 2
    graph[0][1]["cost"] = 8
    assert graph.degree("cost")[1] == 9


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_native_stream_updates_between_yields_and_recovers_python_records(
    kind, monkeypatch
):
    from easygraph.classes._native_graphs import _cpp

    consume = getattr(_cpp, "_graph_stream_rows", None)
    if consume is None:
        pytest.skip("requires the optional graph reader")
    calls = []

    def track(*args):
        calls.append(True)
        return consume(*args)

    monkeypatch.setattr(_cpp, "_graph_stream_rows", track)
    g = kind()

    def edges():
        yield from ((i, i + 1) for i in range(541))
        assert g.size() == 541
        yield (np.int32(540), np.int32(541), {"cost": 3})
        assert g.degree("cost")[541] == 3
        yield 541, 541, {"cost": 2}
        assert g.degree("cost")[541] == 7
        # A non-tuple record resumes normal Python semantics. The next
        # update must still change the same owner-bound attribute mapping.
        yield [541, 542, {"cost": 6}]
        edge = g[541][542]
        assert g.degree("cost")[541] == 13
        yield (541, 542, {"cost": 4})
        assert g[541][542] is edge and g.degree("cost")[541] == 11

    g.add_edges_from(edges())
    assert calls == [True]
    assert g.number_of_edges() == 543
    g[540][541]["cost"] = 5
    assert g.degree("cost")[541] == 13


@pytest.mark.parametrize("kind", [eg.Graph, eg.DiGraph])
def test_native_stream_does_not_overread_after_exhaustion_or_error(kind):
    g = kind()
    first = iter(range(3000))
    g.add_edges_from(zip(first, range(1, 1234)))
    assert next(first) == 1234
    assert g.size() == 1233

    def records():
        yield from ((i, i + 1, i % 43) for i in range(1500))
        yield (None, 1511, 3)
        yield (1512, 1514, 47)

    stream = records()
    with pytest.raises(ValueError):
        g.add_weighted_edges_from(stream)
    assert next(stream) == (1512, 1514, 47)
    assert g.size() == 1500
    assert g[1499][1500]["weight"] == 1499 % 43


@pytest.mark.parametrize("kind", (eg.Graph, eg.DiGraph))
@pytest.mark.parametrize("dtype", ("f4", ">f8", "i2", "u1"))
@pytest.mark.parametrize("native", (True, False))
def test_numeric_matrix_keeps_types_order_and_mutable_attributes(
    kind, dtype, native, monkeypatch
):
    from easygraph.classes import _native_graphs

    if not native:
        monkeypatch.setattr(_native_graphs, "_cpp", None)
    # Strided and reversed input. Duplicate edges have stable positions and
    # their most recent value wins, including the other orientation.
    rows = np.array([[1, 3, 9], [3, 1, 2], [5, 5, 1], [3, 7, 3]], dtype=dtype)
    if rows.dtype.kind == "f":
        rows[:, :2] += 0.5
        rows[:, 2] /= 4
    repeats = 2049 if native else 263
    edges = np.repeat(np.tile(rows, (repeats, 1)), 2, axis=1)[::-1, ::2]
    edges.flags.writeable = False
    graph, ref = kind(), kind()
    graph.add_weighted_edges_from(edges, weight="cost", label="test")
    for u, v, value in edges:
        ref.add_edge(u, v, cost=value, label="test")
    assert list(graph) == list(ref)
    assert all(type(u) is rows.dtype.type for u in graph)
    opposite = graph.pred if graph.is_directed() else graph.adj
    for u, row in graph.adj.items():
        assert list(row.items()) == list(ref.adj[u].items())
        for v, attrs in row.items():
            assert type(v) is type(attrs["cost"]) is rows.dtype.type
            assert attrs is opposite[v][u]

    u, v = rows[0, :2]
    original = graph.degree("cost")[u]
    graph[u][v]["cost"] = int(graph[u][v]["cost"]) + 2
    assert graph.degree("cost")[u] > original


@pytest.mark.parametrize("kind", (eg.Graph, eg.DiGraph))
def test_repeated_numeric_keys_distinguish_nan_and_signed_costs(kind):
    # Reusing a NaN object would merge two different dictionary keys.
    matrix = np.tile(np.array([[1.0, 2.0, 0.0], [3.0, 4.0, -0.0]]), (4097, 1))
    matrix[-2:, 0] = np.nan
    graph = kind()
    graph.add_weighted_edges_from(matrix, weight="cost")
    missing = [key for key in graph if np.isnan(key)]
    assert len(missing) == 2 and missing[0] is not missing[1]
    assert list(graph[missing[0]]) == [2] and list(graph[missing[1]]) == [4]
    assert not np.signbit(graph[1][2]["cost"])
    assert np.signbit(graph[3][4]["cost"])
    graph[1][2]["cost"] = 5
    assert graph[missing[0]][2]["cost"] == 0
    assert np.signbit(graph[3][4]["cost"])
