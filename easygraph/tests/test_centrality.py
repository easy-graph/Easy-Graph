"""Label and numerical contracts for the two sparse centralities."""

from math import sqrt

import numpy as np
import pytest

import easygraph as eg

from easygraph.classes._native_graphs import _cpp


directed = [eg.DiGraph]
undirected = [eg.Graph]
if hasattr(_cpp, "DiGraph"):
    directed.append(eg.DiGraphC)
if hasattr(_cpp, "Graph"):
    undirected.append(eg.GraphC)


@pytest.mark.parametrize("kind", directed)
def test_katz_outgoing_walks_and_bias(kind):
    for u, v in [(0, 1), (1, 0)]:
        graph = kind()
        graph.add_nodes_from([1, "isolated", 0])
        graph.add_edge(u, v, weight=9)
        scores = eg.katz_centrality(graph, normalized=False)
        assert list(scores) == list(graph)
        assert scores == {u: 1.1, v: 1, "isolated": 1}
        beta = {0: 2, 1: 3}
        biased = eg.katz_centrality(graph, beta=beta, normalized=False)
        assert biased == {u: beta[u] + 0.1 * beta[v], v: beta[v], "isolated": 1}
        norm = sqrt(sum(x * x for x in biased.values()))
        assert eg.katz_centrality(graph, beta=beta) == pytest.approx(
            {node: value / norm for node, value in biased.items()}
        )


def test_katz_chain_and_stopping_iteration():
    graph = eg.DiGraph()
    graph.add_edges_from((i, i + 1) for i in range(4095))
    scores = eg.katz_centrality(graph, alpha=0.25, normalized=False, tol=1e-12)
    # There is one walk of each length 0..(4095-i) starting at i.
    assert len(scores) == 4096
    for i in (0, 4085, 4093, 4094, 4095):
        assert scores[i] == pytest.approx((1 - 0.25 ** (4096 - i)) / 0.75, abs=1e-13)
    with pytest.raises(RuntimeError, match="converge"):
        eg.katz_centrality(graph, max_iter=1)
    first = eg.katz_centrality(graph, max_iter=1, tol=500, normalized=False)
    assert first[0] == 1.1 and first[4095] == 1


def test_eigenvector_small_graphs_and_isolates():
    graph = eg.Graph()
    for node in ("x", 7):
        with pytest.raises(eg.EasyGraphPointlessConcept):
            eg.eigenvector_centrality(graph)
        graph.add_node(node)
    assert eg.eigenvector_centrality(graph) == {"x": 0, 7: 0}
    graph.add_edge("x", 7, cost=1e-14)
    expected = {"x": 1 / sqrt(2), 7: 1 / sqrt(2)}
    assert eg.eigenvector_centrality(graph) == pytest.approx(expected)
    graph.add_node("alone")
    expected["alone"] = 0
    assert eg.eigenvector_centrality(graph, weight="cost") == pytest.approx(expected)


@pytest.mark.parametrize("kind", undirected)
def test_eigenvector_default_weight_and_explicit_weight(kind):
    graph = kind()
    graph.add_edges_from([("A", "B", {"weight": 2}), ("B", "C"), ("C", "A")])
    for options in ({}, {"weight": None}):
        actual = eg.eigenvector_centrality(graph, **options)
        assert actual == pytest.approx(dict.fromkeys("ABC", 1 / sqrt(3)))
    # By symmetry x_A = x_B and x_C / x_A = sqrt(3) - 1.
    ratio = sqrt(3) - 1
    x = 1 / sqrt(2 + ratio * ratio)
    assert eg.eigenvector_centrality(graph, weight="weight") == pytest.approx(
        {"A": x, "B": x, "C": ratio * x}
    )


@pytest.mark.parametrize("kind", directed)
def test_eigenvector_incoming_strength_with_missing_and_zero_weights(kind):
    graph = kind()
    graph.add_edge("source", 3, strength=2)
    graph.add_edge("source", "sink", strength=0)
    graph.add_edge(3, "sink")
    step = eg.eigenvector_centrality(
        graph, max_iter=1, tol=2, nstart={"source": 2, 3: 3}, weight="strength"
    )
    assert step == pytest.approx({"source": 0, 3: 4 / 5, "sink": 3 / 5})


@pytest.mark.parametrize("order", ["ABCD", "DCAB"])
@pytest.mark.parametrize("kind", undirected)
def test_eigenvector_by_label_and_one_step(order, kind):
    graph = kind()
    graph.add_nodes_from(order)
    graph.add_edges_from([("A", "B"), ("B", "C"), ("C", "A"), ("A", "D")])
    matrix = np.array([[0, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
    _, vectors = np.linalg.eigh(matrix)
    actual = eg.eigenvector_centrality(graph, tol=1e-12)
    assert list(actual) == list(graph)
    assert actual == pytest.approx(dict(zip("ABCD", abs(vectors[:, -1]))), abs=1e-11)
    start = dict(zip("ABCD", [1, 2, 3, 4]))
    step = eg.eigenvector_centrality(graph, max_iter=1, tol=2, nstart=start)
    expected = dict(zip("ABCD", [9, 4, 3, 1]))
    assert step == pytest.approx({u: s / sqrt(107) for u, s in expected.items()})
    with pytest.raises(eg.EasyGraphError, match="converge"):
        eg.eigenvector_centrality(graph, max_iter=1, nstart=start)
