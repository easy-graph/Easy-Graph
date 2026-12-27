"""Public centrality contracts on ordinary and native graphs."""

from math import sqrt

import numpy as np
import pytest

import easygraph as eg


@pytest.mark.parametrize("graph_type", [eg.Graph, eg.GraphC])
def test_eigenvector_row_order_and_first_step(graph_type):
    labels = ["a", 9, ("c", 1), "leaf"]
    a, b, c, d = labels
    start = dict(zip(labels, [1, 2, 3, 4]))
    expected = dict(zip(labels, np.array([9, 4, 3, 1]) / sqrt(107)))
    for order in (labels, [d, b, a, c]):
        graph = graph_type()
        graph.add_nodes_from(order)
        graph.add_edges_from([(a, b), (b, c), (c, a), (a, d)])
        first = eg.eigenvector_centrality(graph, max_iter=1, tol=10, nstart=start)
        assert list(first) == order
        assert first == pytest.approx(expected, rel=1e-13)
        scores = eg.eigenvector_centrality(graph, tol=1e-12)
        x = np.array([scores[v] for v in labels])
        product = [x[1] + x[2] + x[3], x[0] + x[2], x[0] + x[1], x[0]]
        np.testing.assert_allclose(x, product / np.linalg.norm(product), rtol=1e-11)
        assert scores[a] > scores[b] > scores[d] > 0


def test_eigenvector_default_weight_and_named_column():
    import cpp_easygraph as cpp

    graph = eg.GraphC()
    graph.add_edge("a", "b", weight=2)
    graph.add_edges_from([("a", "c"), ("b", "c")])
    unit = dict.fromkeys(graph, 1 / sqrt(3))
    ratio = sqrt(3) - 1
    high = 1 / sqrt(2 + ratio**2)
    weighted = {"a": high, "b": high, "c": high * ratio}
    assert eg.eigenvector_centrality(graph, weight=None) == pytest.approx(unit)
    assert eg.eigenvector_centrality(graph, weight="weight") == pytest.approx(weighted)
    assert cpp.cpp_eigenvector_centrality(graph) == pytest.approx(weighted)
    assert eg.eigenvector_centrality(graph) == pytest.approx(unit)


@pytest.mark.parametrize("graph_type", [eg.DiGraph, eg.DiGraphC])
def test_eigenvector_incoming_weights_and_partial_start(graph_type):
    graph = graph_type()
    graph.add_edge("b", "a", cost=2)
    graph.add_edge("a", "c")
    graph.add_edge("c", "b", cost=3)
    params = dict(weight="cost", nstart={"a": 3, "c": 2}, max_iter=1, tol=10)
    assert eg.eigenvector_centrality(graph, **params) == pytest.approx(
        {"a": 2 / 7, "b": 6 / 7, "c": 3 / 7}
    )
    graph["b"]["a"]["cost"] = 6
    assert eg.eigenvector_centrality(graph, **params) == pytest.approx(
        {"a": 2 / 3, "b": 2 / 3, "c": 1 / 3}
    )


@pytest.mark.parametrize("leaves", [2, 3])
def test_eigenvector_bipartite_and_iteration_limit(leaves):
    graph = eg.GraphC()
    for i in range(leaves):
        graph.add_edge("hub", i, small=1e-200, large=1e200)
    expected = dict.fromkeys(range(leaves), 1 / sqrt(2 * leaves))
    expected["hub"] = 1 / sqrt(2)
    for key in (None, "small", "large"):
        actual = eg.eigenvector_centrality(graph, weight=key)
        assert actual == pytest.approx(expected, rel=1e-12)
    with pytest.raises(eg.EasyGraphError, match="did not converge"):
        eg.eigenvector_centrality(graph, nstart=dict.fromkeys(graph, 1), max_iter=1)
    graph.add_node("alone")
    expected["alone"] = 0.0
    assert eg.eigenvector_centrality(graph) == pytest.approx(expected, rel=1e-12)


def test_eigenvector_empty_singleton_and_isolates():
    graph = eg.GraphC()
    with pytest.raises(eg.EasyGraphPointlessConcept):
        eg.eigenvector_centrality(graph)
    graph.add_node("x")
    with pytest.raises(eg.EasyGraphPointlessConcept):
        eg.eigenvector_centrality(graph)
    graph.add_nodes_from(["y", "z"])
    assert eg.eigenvector_centrality(graph) == {"x": 0.0, "y": 0.0, "z": 0.0}


@pytest.mark.parametrize("graph_type", [eg.Graph, eg.GraphC])
def test_katz_l1_and_last_accepted_iterate(graph_type):
    graph = graph_type()
    graph.add_edge("u", "v")
    with pytest.raises(RuntimeError, match="failed to converge"):
        eg.katz_centrality(graph, alpha=0.5, max_iter=1, tol=0.8, normalized=False)
    # The three L1 differences are 1, 0.5 and 0.25.
    result = eg.katz_centrality(graph, alpha=0.5, max_iter=3, tol=0.3, normalized=False)
    assert result == {"u": 1.875, "v": 1.875}


def test_articulation_at_each_possible_dfs_root():
    nodes = ["left", 16, ("right", 2), "last"]
    for hub in nodes:
        graph = eg.GraphC()
        graph.add_nodes_from(nodes)
        graph.add_edges_from([(hub, v) for v in nodes if v != hub])
        assert list(eg.generator_articulation_points(graph)) == [hub]
        assert len(eg.biconnected_components(graph)) == 3


@pytest.mark.parametrize("graph_type", [eg.DiGraph, eg.DiGraphC])
@pytest.mark.parametrize("diamond", [False, True])
def test_large_path_totals_and_ties(graph_type, diamond):
    graph = graph_type()
    graph.add_edge("s", "a", cost=1e308)
    graph.add_edge("a", "t", cost=1e308)
    if diamond:
        graph.add_edge("s", "b", cost=1e308)
        graph.add_edge("b", "t", cost=1e308)
    scores = eg.betweenness_centrality(graph, weight="cost", normalized=False)
    np.testing.assert_equal(scores, [0, 0.5, 0, 0.5] if diamond else [0, 1, 0])
    sources = ["t", "s", "a", "s"]
    close = eg.closeness_centrality(graph, weight="cost", sources=sources)
    start = (3 / 4 if diamond else 2 / 3) / 1e308
    expected = [0, start, (1 / (len(graph) - 1)) / 1e308, start]
    np.testing.assert_allclose(close, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("graph_type", [eg.DiGraph, eg.DiGraphC])
@pytest.mark.parametrize("workers", [None, 2])
def test_remote_cost_and_missing_sources(graph_type, workers):
    graph = graph_type()
    graph.add_edge("s", "a", cost=1)
    graph.add_edge("a", "t", cost=1)
    graph.add_edge("u", "v", cost=1e308)
    options = dict(weight="cost", n_workers=workers)
    bc = eg.betweenness_centrality(graph, sources=["s"], normalized=False, **options)
    close = eg.closeness_centrality(graph, sources=["s"], **options)
    np.testing.assert_array_equal(bc, [0, 1, 0, 0, 0])
    np.testing.assert_allclose(close, [1 / 3])
    with pytest.warns(UserWarning, match="Skipping missing sources"):
        empty = eg.betweenness_centrality(graph, sources=["missing"], **options)
    with pytest.warns(UserWarning, match="Skipping missing sources"):
        missing = eg.closeness_centrality(graph, sources=["missing"] * 2, **options)
    np.testing.assert_array_equal(empty, np.zeros(5))
    np.testing.assert_array_equal(missing, [np.nan, np.nan])
    for values in (bc, close, empty, missing):
        if graph_type is eg.DiGraphC:
            assert isinstance(values, np.ndarray) and values.dtype == np.float64
        else:
            assert type(values) is list and all(type(x) is float for x in values)


@pytest.mark.parametrize("small", [1e-100, 2.0**-1016, 2.0**-1025 + 5e-324])
def test_native_small_distances_survive_gpu_fallback(monkeypatch, small):
    import cpp_easygraph as cpp

    graph = eg.DiGraphC()
    graph.add_edge(0, 1, cost=small)
    graph.add_edge(2, 3, cost=1e308)
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "TRUE")
    # A host recovery must not return a CUDA timing record.
    close = cpp.cpp_closeness_centrality(graph, weight="cost", sources=iter([0, 2, 0]))
    assert isinstance(close, np.ndarray)
    np.testing.assert_allclose(close * [small, 1e308, small], [1 / 3] * 3, rtol=2e-15)


def test_paired_tiny_tie_with_huge_incoming_edge():
    from easygraph._gpu_context import call_without_gpu

    small = 2.0**-1025 + 5e-324
    graph = eg.DiGraph()
    graph.add_edge("s", "a", cost=small)
    graph.add_edge("a", "t", cost=small)
    graph.add_edge("s", "t", cost=2 * small)
    graph.add_edge("u", "t", cost=1e308)
    result = call_without_gpu(
        lambda: eg.gpu.centralities(
            graph, ["s", "a", "s"], weight="cost", normalized=False
        )
    )
    assert result.steps[1].shared_with == "bc"
    np.testing.assert_array_equal(result.last("bc"), [0, 1, 0, 0])
    np.testing.assert_allclose(
        np.asarray(result.last("closeness")) * small, [4 / 9, 1 / 3, 4 / 9], rtol=2e-15
    )


@pytest.mark.parametrize("first,second", [(1e308, 1.0), (1.0, 1e308)])
def test_native_rounded_increment_is_not_a_tie(first, second):
    import cpp_easygraph as cpp

    graph = eg.DiGraphC()
    graph.add_edge(0, 1, cost=first)
    graph.add_edge(1, 2, cost=second)
    graph.add_edge(0, 2, cost=1e308)
    scores = cpp.cpp_betweenness_centrality(
        graph, weight="cost", sources=iter([0]), normalized=False, endpoints=True
    )
    np.testing.assert_array_equal(scores, [2, 1, 1])
