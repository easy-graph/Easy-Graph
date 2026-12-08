"""Regressions for weighted GPU metrics and their shared ego-network scan."""

import math

import numpy as np
import pytest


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


def labeled_graph():
    import easygraph as eg

    nx = pytest.importorskip("networkx")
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
    import networkx as nx

    graph, ref = labeled_graph()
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


def test_fused_ego_metrics_include_order_sink_and_isolate(gpu):
    import easygraph as eg
    import networkx as nx
    from easygraph.gpu._cooperative_metrics import ego_metrics
    from easygraph.gpu._prepared_graph import DeviceViews, PreparedGraph, RequestGraph

    graph, ref = labeled_graph()
    requested = ["t", "d", "i", "a", "c"]
    prepared = PreparedGraph(graph, DeviceViews(1 << 20))
    for weight in (None, "length"):
        result = ego_metrics(RequestGraph(prepared, weight), (0,), requested, weight)
        size = nx.effective_size(ref, weight=weight)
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
    graph, ref = labeled_graph()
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
    import networkx as nx

    expected = getattr(nx, operation)(ref)
    values = actual if symbol == "betweenness" else [actual[v] for v in graph.nodes]
    np.testing.assert_allclose(
        values, [expected[v] for v in graph.nodes], atol=1.0e-10, equal_nan=True
    )

def test_centrality_deep_tied_layers(gpu):
    import easygraph as eg
    import networkx as nx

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
