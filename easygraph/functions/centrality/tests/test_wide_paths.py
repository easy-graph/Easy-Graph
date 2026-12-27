from decimal import Decimal

import numpy as np
import pytest

import easygraph as eg


class OrdinaryGraph(eg.DiGraph):
    """Use Python arithmetic even if the native extension is installed."""


@pytest.mark.parametrize("workers", [None, 2])
def test_huge_equal_paths_keep_source_order_and_ties(workers):
    h = 2.0**1023
    graph = OrdinaryGraph()
    graph.add_nodes_from(range(4))
    graph.add_weighted_edges_from(
        [(0, 1, h), (0, 2, h / 2), (1, 3, h), (2, 3, 1.5 * h)]
    )
    params = dict(sources=[0, 3, 0], weight="weight", n_workers=workers)
    bc = eg.betweenness_centrality(graph, normalized=False, **params)
    assert bc == [0, 1, 1, 0]
    close = eg.closeness_centrality(graph, **params)
    np.testing.assert_allclose(
        np.asarray(close) * h, [6 / 7, 0, 6 / 7], atol=0, rtol=1e-15
    )


@pytest.mark.parametrize(
    "kind", [np.uint64, lambda v: np.array(v, dtype=np.uint64), float]
)
def test_increment_does_not_turn_into_a_tie(kind):
    graph = OrdinaryGraph()
    graph.add_weighted_edges_from(
        [(0, 1, kind(2**53)), (1, 2, kind(1)), (0, 2, kind(2**53))]
    )
    assert eg.betweenness_centrality(
        graph, weight="weight", sources=[0], normalized=False
    ) == [0, 0, 0]


@pytest.mark.parametrize("order", ["ta", "at"])
@pytest.mark.parametrize("zero", [0, 0.0])
def test_zero_cost_preserves_large_integer_tie(order, zero):
    graph = OrdinaryGraph()
    for node in order:
        graph.add_edge("s", node, weight=2**53 + 1)
    graph.add_edge("a", "t", weight=zero)
    scores = eg.betweenness_centrality(
        graph, weight="weight", sources=["s"], normalized=False
    )
    assert scores[graph.node_index["a"]] == 0.5


def test_decimal_positive_cycle():
    graph = OrdinaryGraph()
    graph.add_weighted_edges_from([(0, 1, Decimal("1e30")), (1, 2, 1), (2, 1, 1)])
    assert eg.betweenness_centrality(
        graph, weight="weight", sources=[0], normalized=False
    ) == [0, 1, 0]


@pytest.mark.parametrize("workers", [None, 2])
def test_closeness_decimal_distance(workers):
    graph = OrdinaryGraph()
    graph.add_edge(0, 1, weight=Decimal("2"))
    scores = eg.closeness_centrality(graph, weight="weight", n_workers=workers)
    assert scores == [Decimal("0.5"), 0]
    assert isinstance(scores[0], Decimal)


@pytest.mark.parametrize("weight", [None, "weight"])
def test_betweenness_nan_source(weight):
    source = float("nan")
    graph = OrdinaryGraph()
    graph.add_edge(source, 1, weight=0)
    graph.add_edge(1, 2, weight=1)
    params = dict(weight=weight, sources=[source], normalized=False)
    assert eg.betweenness_centrality(graph, **params) == [0, 1, 0]
    assert eg.betweenness_centrality(graph, endpoints=True, **params) == [2, 2, 1]


def test_parallel_nan_source_keeps_query_order_and_duplicates():
    source = float("nan")
    graph = OrdinaryGraph()
    graph.add_weighted_edges_from([(source, "a", 0), ("a", "t", 2)])
    params = dict(weight="weight", sources=["t", source, source], n_workers=2)
    assert eg.betweenness_centrality(graph, normalized=False, **params) == [0, 2, 0]
    assert eg.closeness_centrality(graph, **params) == [0, 1, 1]
