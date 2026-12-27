"""Sparse PageRank, numerical stability and public API parity."""

import math

import numpy as np
import pytest

import easygraph as eg

from easygraph.analysis import PageRankNotConverged
from easygraph.analysis import sparse_pagerank


def test_sparse_dangling_zero_strength_and_extreme_scales():
    assert sparse_pagerank(eg.Graph()) == {}

    def rank(scale):
        g = eg.DiGraph()
        g.add_nodes_from(["i", "a", "b", "c"])
        g.add_edges_from(
            [
                ("a", "a", {"strength": scale}),
                ("a", "b", {"strength": scale}),
                ("b", "c", {"strength": 0}),
                ("c", "a", {"strength": scale}),
            ]
        )
        return sparse_pagerank(g, weight="strength")

    base = rank(1.0)
    assert math.isclose(sum(base.values()), 1.0)
    assert rank(float.fromhex("0x0.0000000000001p-1022")) == pytest.approx(base)
    assert rank(1.7e308) == pytest.approx(base)
    with pytest.raises(ValueError):
        rank(float("inf"))
    g = eg.DiGraph()
    g.add_edge("x", "y")
    with pytest.raises(PageRankNotConverged):
        sparse_pagerank(g, max_iter=1, tol=1e-15)


@pytest.mark.parametrize("directed", [False, True])
def test_sparse_pagerank_matches_personalized_reference(directed):
    nx = pytest.importorskip("networkx")
    gen = np.random.default_rng(92)
    g = nx.DiGraph() if directed else nx.Graph()
    g.add_nodes_from(range(73))
    for u, v in gen.integers(0, 66, (530, 2)):
        g.add_edge(int(u), int(v), strength=float(gen.choice([0, 1, 0.2, 4])))
    converted = eg.DiGraph() if directed else eg.Graph()
    converted.add_nodes_from(g)
    converted.add_edges_from(g.edges(data=True))
    kwargs = dict(
        alpha=0.81,
        weight="strength",
        tol=1e-13,
        max_iter=340,
        nstart={8: 1},
        dangling={3: 1, 8: 2},
        personalization={11: 3, 30: 2, 69: 1},
    )
    actual = sparse_pagerank(converted, **kwargs)
    assert actual == pytest.approx(nx.pagerank(g, **kwargs), abs=5e-12)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "strength"])
def test_public_pagerank_matches_dense_stationary_distribution(directed, weight):
    from easygraph.functions.centrality.pagerank import google_matrix

    gen = np.random.default_rng(529)
    for n in (1, 2, 3, 7, 32):
        g = eg.DiGraph() if directed else eg.Graph()
        labels = ["007", ("node", 2), 0, *range(3, n)][:n]
        g.add_nodes_from(labels)
        for _ in range(3 * n):
            u, v = gen.integers(0, max(n - 1, 1), 2)
            g.add_edge(labels[u], labels[v], strength=float(gen.choice([0, 0.1, 1, 7])))
        if n > 2:
            g.add_edge(labels[1], labels[0])
        for alpha in (0, 0.85, 0.977):
            matrix = google_matrix(g, alpha, weight)
            # Solve for stationarity and unit mass independently of iteration.
            system = np.vstack([np.eye(n) - matrix.T, np.ones(n)])
            target = np.append(np.zeros(n), 1)
            expected = np.linalg.lstsq(system, target, rcond=None)[0]
            result = eg.pagerank(g, alpha, weight)
            assert list(result) == labels
            assert list(result.values()) == pytest.approx(
                expected, rel=1e-11, abs=5e-12
            )


def test_no_dense_allocation_or_stale_edges(monkeypatch):
    def dense(*args, **kwargs):
        pytest.fail("Dense graph materialization requested")

    monkeypatch.setattr(eg, "to_numpy_array", dense)
    g = eg.DiGraph()
    g.add_nodes_from(range(20000))
    g.add_edge(0, 1, strength=1)
    g.add_edge(0, 2, strength=1)
    assert eg.pagerank(g, weight="strength")[1] == eg.pagerank(g)[2]
    g[0][1]["strength"] = 9
    result = eg.pagerank(g, weight="strength")
    assert len(result) == len(g)
    assert result[1] > result[2]
    assert math.isclose(math.fsum(result.values()), 1)


def test_damping_one_periodic_graph_and_empty_rows():
    g = eg.DiGraph()
    g.add_edges_from([(1, 2), (1, 3), (2, 1), (3, 1)])
    for alpha in (0.999, 0.9999, 0.99999):
        center = (alpha + (1 - alpha) / 3) / (1 + alpha)
        assert eg.pagerank(g, alpha=alpha)[1] == pytest.approx(center, abs=2e-12)
    assert eg.pagerank(g, alpha=1) == pytest.approx({1: 0.5, 2: 0.25, 3: 0.25})
    g = eg.Graph()
    g.add_nodes_from(["x", "y"])
    assert eg.pagerank(g, weight="strength") == {"x": 0.5, "y": 0.5}
    with pytest.raises(ValueError):
        eg.pagerank(g, alpha=1.1)
    g.add_edge("x", "y", strength=-1)
    with pytest.raises(ValueError):
        eg.pagerank(g, weight="strength")
