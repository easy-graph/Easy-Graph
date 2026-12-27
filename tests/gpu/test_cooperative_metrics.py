"""Regressions for weighted GPU metrics and their shared ego-network scan."""

import math

import numpy as np
import pytest


pytestmark = pytest.mark.gpu


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("requires CUDA")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires a CUDA driver")
    import easygraph.gpu as api

    api.enable(devices=(0,))
    try:
        yield api
    finally:
        api.disable()


def labeled_graph(nx):
    import easygraph as eg

    g, ref = eg.DiGraph(), nx.DiGraph()
    edges = [
        ("a", "b", 2.0),
        ("a", "c", 1.0),
        ("c", "b", 1.0),
        ("b", "d", 3.0),
        ("d", "b", 5.0),
        ("d", "a", 2.0),
        ("d", "t", 1.0),
    ]
    for graph in (g, ref):
        graph.add_nodes_from(["t", "i", "a", "c", "d", "b"])
        for u, v, w in edges:
            graph.add_edge(u, v, length=w)
    return g, ref


def test_positive_weight_centrality_and_rank(gpu):
    import easygraph as eg

    nx = pytest.importorskip("networkx")
    graph, ref = labeled_graph(nx)
    for value in (1.0, 4.0):
        graph.add_edge("a", "c", length=value)
        ref.add_edge("a", "c", length=value)
        expected = nx.betweenness_centrality(ref, weight="length", endpoints=True)
        np.testing.assert_allclose(
            eg.betweenness_centrality(graph, weight="length", endpoints=True),
            [expected[n] for n in graph.nodes],
            atol=1.0e-12,
        )
        queries = ["d", "i", "a"]
        expected = nx.closeness_centrality(ref.reverse(copy=False), distance="length")
        np.testing.assert_allclose(
            eg.closeness_centrality(graph, weight="length", sources=queries),
            [expected[n] for n in queries],
            atol=1.0e-12,
        )
        rank = eg.pagerank(
            graph, alpha=0.8, weight="length", tol=1.0e-12, max_iter=1000
        )
        expected = nx.pagerank(
            ref, alpha=0.8, weight="length", tol=1.0e-14, max_iter=1000
        )
        np.testing.assert_allclose(
            [rank[n] for n in graph.nodes],
            [expected[n] for n in graph.nodes],
            atol=1.0e-10,
        )
        assert gpu.last_execution()["backend"] == "cooperative"


def _effective_size_formula(graph, weight):
    # Use Burt's per-alter denominator directly. Some sparse NetworkX/SciPy
    # combinations broadcast row maxima over columns in the all-nodes call,
    # and disagree with NetworkX's individual redundancy expression.
    import networkx as nx

    alters = {u: set(nx.all_neighbors(graph, u)) for u in graph}

    def tie(u, v):
        return sum(
            graph[a][b].get(weight, 1)
            for a, b in ((u, v), (v, u))
            if graph.has_edge(a, b)
        )

    maximum = {v: max((tie(v, w) for w in alters[v]), default=0) for v in graph}
    expected = {}
    for v in graph:
        strength = sum(tie(v, w) for w in alters[v])
        expected[v] = (
            sum(
                1
                - sum(
                    tie(v, w) / strength * tie(u, w) / maximum[u]
                    for w in alters[v] & alters[u]
                )
                for u in alters[v]
            )
            if strength
            else np.nan
        )
    return expected


def test_fused_ego_metrics_include_order_sink_and_isolate(gpu):
    import easygraph as eg

    from easygraph.gpu._cooperative_metrics import ego_metrics
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._prepared_graph import PreparedGraph
    from easygraph.gpu._prepared_graph import RequestGraph

    nx = pytest.importorskip("networkx")
    graph, ref = labeled_graph(nx)
    requested = ["t", "d", "i", "a", "c"]
    prepared = PreparedGraph(graph, DeviceViews(1 << 20))
    for weight in (None, "length"):
        result = ego_metrics(RequestGraph(prepared, weight), (0,), requested, weight)
        size = _effective_size_formula(ref, weight)
        # At d, two directed arcs connect the same neighbor b. Use the
        # independent exact fractions to check the row normalization.
        assert size["d"] == pytest.approx(19 / 8 if weight is None else 49 / 22)
        constraint = nx.constraint(ref, weight=weight)
        for name, vals in result.items():
            assert list(vals) == requested
            separate = getattr(eg, name)(graph, nodes=requested, weight=weight)
            np.testing.assert_allclose(
                list(vals.values()),
                [separate[n] for n in requested],
                atol=1.0e-12,
                equal_nan=True,
            )
        for v in requested:
            degree = ref.degree(v, weight=weight)
            np.testing.assert_allclose(
                result["effective_size"][v], size[v], atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                result["efficiency"][v],
                size[v] / degree if degree else np.nan,
                atol=1.0e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                result["constraint"][v], constraint[v], atol=1.0e-12, equal_nan=True
            )
            alters = set(nx.all_neighbors(ref, v))
            expected = 0.0
            if len(alters) > 1:
                parts = np.array(
                    [nx.local_constraint(ref, v, u, weight=weight) for u in alters]
                )
                prob = parts / parts.sum()
                expected = np.sum(prob * np.log(len(alters) * prob)) / math.log(
                    len(alters)
                )
            assert abs(result["hierarchy"][v] - expected) < 1.0e-12


@pytest.mark.parametrize(
    "operation,symbol",
    [("betweenness_centrality", "betweenness"), ("constraint", "constraint")],
)
def test_session_close_waits_for_borrowed_worker(
    gpu, tmp_path, monkeypatch, operation, symbol
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import easygraph as eg

    from easygraph.gpu.io import write_partitioned_graph

    cpp = pytest.importorskip("cpp_easygraph")
    native_name = "cpp_egmgpu_replicated_" + symbol
    if not hasattr(cpp, native_name):
        pytest.skip("requires the optional CUDA-native extension")
    nx = pytest.importorskip("networkx")
    graph, ref = labeled_graph(nx)
    edges = np.array([(0, 1), (1, 2)], dtype=np.int64)
    manifest = write_partitioned_graph(
        3, edges, tmp_path / "g", devices=(0,), directed=True
    )
    entered, proceed, closing, closed = Event(), Event(), Event(), Event()
    native = getattr(cpp, native_name)

    def hold_worker_group(*args, **kwargs):
        entered.set()
        assert proceed.wait(20)
        return native(*args, **kwargs)

    monkeypatch.setattr(cpp, native_name, hold_worker_group)
    with gpu.Session.native({"g": manifest}, devices=(0,)) as session:

        def close_session():
            closing.set()
            session.close()
            closed.set()

        with ThreadPoolExecutor(2) as pool:
            result = pool.submit(getattr(eg, operation), graph)
            try:
                assert entered.wait(20)
                shutdown = pool.submit(close_session)
                assert closing.wait(10)
                assert not closed.wait(0.2)
            finally:
                proceed.set()
            actual = result.result(20)
            shutdown.result(20)
    expected = getattr(nx, operation)(ref)
    values = actual if symbol == "betweenness" else [actual[v] for v in graph.nodes]
    np.testing.assert_allclose(
        values, [expected[v] for v in graph.nodes], atol=1.0e-10, equal_nan=True
    )


def test_centrality_deep_tied_layers(gpu):
    import easygraph as eg

    nx = pytest.importorskip("networkx")
    graph, reference = eg.DiGraph(), nx.DiGraph()
    edges = [(i, i + 1) for i in range(74)]
    edges += [(74, i) for i in range(75, 145)]
    edges += [(i, 145) for i in range(75, 145)]
    for g in (graph, reference):
        g.add_nodes_from(range(147))
        g.add_edges_from(edges)

    expected_bc = nx.betweenness_centrality(reference, endpoints=True)
    np.testing.assert_allclose(
        eg.betweenness_centrality(graph, endpoints=True),
        [expected_bc[i] for i in range(147)],
        rtol=1e-9,
        atol=1e-12,
    )
    sources = [74, 33, 0, 145, 146, 33]
    outbound = nx.closeness_centrality(reference.reverse())
    np.testing.assert_allclose(
        eg.closeness_centrality(graph, sources=sources),
        [outbound[node] for node in sources],
    )


@pytest.mark.parametrize("directed", [True, False])
def test_bit_parallel_closeness_handles_leftovers_and_long_paths(gpu, directed):
    import cupy as cp

    import easygraph as eg

    nx = pytest.importorskip("networkx")
    n = 2113
    rng = np.random.default_rng(103)
    pairs = [tuple(edge) for edge in rng.integers(0, n - 1, size=(7 * n, 2)).tolist()]
    g = eg.DiGraph() if directed else eg.Graph()
    ref = nx.DiGraph() if directed else nx.Graph()
    for graph in (g, ref):
        graph.add_nodes_from(range(n))
        graph.add_edges_from(pairs)

    def expected(source):
        distance = nx.single_source_shortest_path_length(ref, source)
        total = sum(distance.values())
        return (len(distance) - 1) ** 2 / ((n - 1) * total) if total else 0.0

    selected = [n - 1, 0, 13, 0] + rng.integers(0, n - 1, size=67).tolist()
    samples = [selected, list(range(23, 124)), [n - 1, 2, 0] * 1367]
    if cp.cuda.runtime.getDeviceCount() > 1:
        gpu.enable(devices=(0, 1))
    oracle = {s: expected(s) for query in samples for s in set(query)}
    for query in samples:
        scores = eg.closeness_centrality(g, sources=query)
        np.testing.assert_allclose(scores, [oracle[s] for s in query], rtol=1.0e-13)
        assert gpu.last_execution()["backend"] == "cooperative"

    # The fast path must decline an unfinished traversal. Recheck the
    # result after increasing the diameter and after removing the long path.
    g.remove_nodes_from(list(g))
    ref.clear()
    chain = [(i, i + step) for i in range(n) for step in range(1, 6) if i + step < n]
    for graph in (g, ref):
        graph.add_nodes_from(range(n))
        graph.add_edges_from(chain)
    # More than two full batches per shard force the early-retry path.
    sources = [0, n // 2, n - 1] * 2731
    oracle = {s: expected(s) for s in set(sources)}
    np.testing.assert_allclose(
        eg.closeness_centrality(g, sources=sources),
        [oracle[s] for s in sources],
        rtol=1.0e-13,
    )
    sources = sources[:36]
    for graph in (g, ref):
        graph.add_edges_from((0, j) for j in range(1, n))
    np.testing.assert_allclose(
        eg.closeness_centrality(g, sources=sources),
        [expected(s) for s in sources],
        rtol=1.0e-13,
    )


def test_brandes_split_rows_keep_path_counts_across_stripes(gpu):
    import cupy as cp

    from scipy.sparse import csr_matrix

    nx = pytest.importorskip("networkx")
    # Uneven hub boundaries share cache lines but must not share partials.
    # Several predecessor layers lead to the same weighted distance.
    n = 1199
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    for i in range(1, 324):
        g.add_edge(0, i, weight=1)
        g.add_edge(i, 324, weight=2)
    g.add_edge(0, 324, weight=3)
    for u in (324, 325, 326):
        for v in range(327, 1141 + u % 3):
            g.add_edge(u, v, weight=1 + (v % 5))
    g.add_edge(324, 325, weight=1)
    g.add_edge(325, 326, weight=1)
    g.add_edge(327, 0, weight=1)
    g.add_edge(1188, 1188, weight=2)
    matrix = csr_matrix(nx.to_scipy_sparse_array(g, format="csr", dtype=np.uint8))
    graph = gpu.from_csr(matrix.indptr, matrix.indices, matrix.data)
    sources = [0, 324, 1188, 0, 325, 327, 1, 1198]
    for weight in (None, "weight", "weight"):
        expected = nx.betweenness_centrality_subset(
            g, sources, list(g), normalized=False, weight=weight
        )
        route = [("bc", dict(weight=weight, normalized=False, sources=sources))]
        for width in range(1, min(2, cp.cuda.runtime.getDeviceCount()) + 1):
            result = graph.run(route, devices=range(width))
            assert result.steps[0].backend == "cooperative"
            np.testing.assert_allclose(
                result.last("bc"), list(expected.values()), atol=1e-10, rtol=1e-10
            )
        if weight:
            g[324][1140]["weight"] = 8.5
            graph.update_weights([(324, 1140, 8.5)])
