"""PageRank must preserve mass in each closed component."""

import math

import pytest

import easygraph as eg


@pytest.mark.parametrize("d", [120, 128, 8192])
@pytest.mark.parametrize("compact", [True, False], ids=["CSRGraph", "DiGraph"])
def test_mirrored_weighted_pagerank(d, compact):
    # Each hub sends tiny shares to its leaves. A relay returns their
    # combined mass so the hub has only two incoming contributions.
    leaves = range(1, d + 1)
    relay = d + 1
    side = d + 2
    last = 2 * side - 1
    edges = [(0, 0, 1.0)]
    edges.extend((0, i, 2.0**-54) for i in leaves)
    edges.extend((i, relay, 1.0) for i in leaves)
    edges.append((relay, 0, 1.0))
    # Reverse both insertion and column order of the large and small weights.
    edges += [(last - u, last - v, w) for u, v, w in reversed(edges)]
    if compact:
        graph = eg.gpu.from_coo(*zip(*edges))
    else:
        graph = eg.DiGraph()
        graph.add_weighted_edges_from(edges)

    scores = eg.pagerank(graph, weight="weight", alpha=1, max_iter=128, tol=1e-30)
    # At stationarity the hub has (2**54 + d) leaf shares and the relay has d.
    leaf = 1 / (2 * (2**54 + 3 * d))
    for start in (0, side):
        mass = math.fsum(scores[i] for i in range(start, start + side))
        assert mass == pytest.approx(0.5, abs=2e-14)
    for i in (1, last - 1):
        assert scores[i] == pytest.approx(leaf, rel=5e-14, abs=0)
