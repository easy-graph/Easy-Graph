"""A large in-degree must not make a convergent PageRank look periodic."""

import math

import numpy as np
import pytest

from easygraph.analysis import PageRankNotConverged
from easygraph.analysis import _rank_multiply
from easygraph.analysis import sparse_pagerank


class Star(dict):
    @property
    def adj(self):
        return self

    def is_multigraph(self):
        return False


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("weight", [None, "strength"])
def test_star_with_an_extra_arc(directed, weight):
    # With no extra arc all leaves are equal. The extra arc also checks
    # asymmetry from a different out-degree.
    n = 4101
    graph = Star({i: {-1: {}} for i in range(n)})
    graph[-1] = {} if directed else {i: {} for i in range(n)}
    graph[1][0] = {}
    if not directed:
        graph[0][1] = {}
    scores = sparse_pagerank(graph, weight=weight)
    assert abs(math.fsum(scores.values()) - 1.0) < 1e-14
    incoming = {u: [] for u in graph}
    for u, row in graph.items():
        for v in row:
            incoming[v].append(scores[u] / len(row))
    base = (0.15 + (0.85 * scores[-1] if directed else 0.0)) / len(graph)
    assert (
        math.fsum(
            abs(scores[v] - (base + 0.85 * math.fsum(incoming[v]))) for v in graph
        )
        < 1e-13
    )
    with pytest.raises(PageRankNotConverged):
        sparse_pagerank(graph, weight=weight, max_iter=1)


def test_long_rows_across_chunk_boundaries():
    from scipy.sparse import csc_matrix

    # Some columns send to multiple hubs. Other rows are empty. The hub order
    # changes from column to column, and the final chunk contains ordinary rows.
    n = 8193
    rows = np.arange(n * 128, dtype=np.int32) % 129
    rows[-1] = n - 1
    ptr = np.arange(0, n * 128 + 1, 128, dtype=np.int32)
    values = np.linspace(0, 1, len(rows))
    matrix = csc_matrix((values, rows, ptr), shape=(n, n))
    x = np.linspace(1, 2, n)
    ref = matrix @ x
    step = _rank_multiply(matrix, 1e-13)
    np.testing.assert_allclose(step(x), ref, rtol=2e-13, atol=1e-15)
    np.testing.assert_allclose(step(x[::-1]), matrix @ x[::-1], rtol=2e-13, atol=1e-15)
    np.testing.assert_array_equal(matrix @ x, ref)
