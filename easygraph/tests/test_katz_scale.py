from math import sqrt

import numpy as np
import pytest

import easygraph as eg

from easygraph.tests import require_cpp


@pytest.fixture(params=[eg.Graph, eg.GraphC])
def chain(request):
    if request.param is eg.GraphC:
        require_cpp()
    graph = request.param()
    graph.add_edges_from([(0, 1), (1, 2)])
    return graph


def test_katz_large_finite_scores(chain):
    # In units of beta, the ends satisfy u = 1 + v/10 and the center v = 1 + u/5.
    with np.errstate(over="raise", invalid="raise"):
        scores = eg.katz_centrality(chain, beta=1e308, normalized=False)
    assert {i: x / 1e308 for i, x in scores.items()} == pytest.approx(
        {0: 55 / 49, 1: 60 / 49, 2: 55 / 49}, rel=1e-14
    )


@pytest.mark.parametrize("beta", [1e200, 1e308])
def test_katz_large_unit_scores(chain, beta):
    unit = 1 / sqrt(386)
    assert eg.katz_centrality(chain, beta=beta) == pytest.approx(
        {0: 11 * unit, 1: 12 * unit, 2: 11 * unit}, rel=1e-14
    )


def test_katz_tiny_and_zero_bias(chain):
    beta = {0: -4e-200, 1: 3e-200, 2: 0}
    assert eg.katz_centrality(chain, alpha=0, beta=beta) == pytest.approx(
        {0: -0.8, 1: 0.6, 2: 0}
    )
    assert eg.katz_centrality(chain, alpha=0, beta=0) == dict.fromkeys(chain, 0.0)


@pytest.mark.parametrize("kind", [eg.DiGraph, eg.DiGraphC])
def test_katz_amplified_opposite_scores(kind):
    if kind is eg.DiGraphC:
        require_cpp()
    graph = kind()
    graph.add_edges_from([(0, 1), (0, 2)])
    # On this acyclic graph alpha can exceed one. The two sinks cancel exactly.
    beta = {0: 1.0, 1: 1e308, 2: -1e308}
    assert eg.katz_centrality(graph, alpha=2, beta=beta, normalized=False) == beta
