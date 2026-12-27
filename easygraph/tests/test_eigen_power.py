"""Convergence and weighted rows in native eigenvector centrality."""

from math import factorial
from math import pi
from math import sin
from math import sqrt

import pytest

import easygraph as eg

from easygraph.tests import require_cpp


@pytest.mark.parametrize("prefix", [0, 1, 2])
def test_large_transient_does_not_hide_dominant_loop(prefix):
    require_cpp()
    graph = eg.DiGraphC()
    graph.add_edge(0, 1, weight=1e7)
    graph.add_edge(2, 2, weight=1)
    # Each extra edge keeps the normalized product within 1e-6 of the
    # sink for one more step before only the loop remains.
    target = 0
    for node in range(3, 3 + prefix):
        graph.add_edge(node, target, weight=1)
        target = node
    expected = dict.fromkeys(graph, 0.0)
    expected[2] = 1.0
    scores = eg.eigenvector_centrality(graph, weight="weight")
    assert scores == pytest.approx(expected, abs=1e-6)


def test_path_converges_with_default_iteration_limit():
    require_cpp()
    graph = eg.GraphC()
    graph.add_edges_from([(i, i + 1) for i in range(15)])
    expected = {i: sqrt(2 / 17) * sin((i + 1) * pi / 17) for i in range(16)}
    assert eg.eigenvector_centrality(graph, weight=None) == pytest.approx(
        expected, abs=3e-6
    )


def test_weighted_directed_cycle_converges():
    require_cpp()
    graph = eg.DiGraphC()
    for i in range(6):
        graph.add_edge(i, (i + 1) % 6, weight=i + 1)
    scores = eg.eigenvector_centrality(graph, weight="weight")
    # Each edge multiplies the preceding score by its weight / eigenvalue.
    eigenvalue = factorial(6) ** (1 / 6)
    ratios = [factorial(i) / eigenvalue**i for i in range(6)]
    length = sqrt(sum(r * r for r in ratios))
    expected = {i: r / length for i, r in enumerate(ratios)}
    assert scores == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("native", [False, True])
def test_cancelling_weights_do_not_isolate_a_node(native):
    # A zero in nstart sends the public wrapper through Python even on GraphC.
    solve = (
        require_cpp().cpp_eigenvector_centrality
        if native
        else eg.eigenvector_centrality
    )
    graph = eg.GraphC() if native else eg.Graph()
    graph.add_weighted_edges_from([(0, 1, 1), (0, 2, -1), (1, 1, 2)])
    scores = solve(
        graph, weight="weight", nstart={0: 0, 1: 1, 2: 0}, max_iter=2, tol=0.3
    )
    # The unnormalized products are (1, 2, 0) and (2, 5, -1).
    assert scores == pytest.approx({0: 2 / sqrt(30), 1: 5 / sqrt(30), 2: -1 / sqrt(30)})
