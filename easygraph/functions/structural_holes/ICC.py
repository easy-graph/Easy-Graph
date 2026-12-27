"""Unweighted structural-hole scores from Rezvani et al. (CIKM 2015).

The algorithms rank a fixed graph. They ignore edge attributes and loops.
For disconnected inputs, an unreachable vertex costs n**3 in a full
distance sum. A bounded sum includes only vertices within the hop limit.
Reference: https://doi.org/10.1145/2806416.2806431 (Algorithms 1–3).
"""

import operator

from heapq import nlargest
from heapq import nsmallest

from easygraph.functions._node_checks import warn_missing
from easygraph.functions.structural_holes.AP_Greedy import _distances
from easygraph.functions.structural_holes.AP_Greedy import _indexed_rows
from easygraph.functions.structural_holes.AP_Greedy import _reachable_after_deletion
from easygraph.utils.decorators import not_implemented_for


__all__ = ["ICC", "BICC", "AP_BICC"]


def _sum_from(G, source, cutoff=None):
    """Traverse one candidate without building all pairs of distances."""
    seen = {source}
    layer = [source]
    distance = total = 0
    while layer and (cutoff is None or distance < cutoff):
        following = []
        for u in layer:
            for v in G.neighbors(u):
                if v not in seen:
                    seen.add(v)
                    following.append(v)
        distance += 1
        total += distance * len(following)
        layer = following
    if cutoff is None:
        total += (len(G) - len(seen)) * len(G) ** 3
    return total


def inverse_closeness_centrality(G, v):
    if v not in G:
        warn_missing(v, "Source node")
        return float("nan")
    return _sum_from(G, v) / max(1, len(G) - 1)


def bounded_inverse_closeness_centrality(G, v, l):
    if v not in G:
        warn_missing(v, "Source node")
        return float("nan")
    return _sum_from(G, v, operator.index(l)) / max(1, len(G) - 1)


def approximate_inverse_closeness_centrality(G):
    """Number of ordered pairs separated by each deletion, before scaling."""
    nodes = list(G)
    scores = _reachable_after_deletion(_indexed_rows(G, nodes), count_lost=True)
    return {v: {"c": score} for v, score in zip(nodes, scores)}


def _select(G, k, K=None, limit=None, *, cuts=False):
    k = min(operator.index(k), len(G))
    if k < 0:
        raise ValueError("k must be nonnegative")
    if limit is not None:
        K = operator.index(K)
        if K < k:
            raise ValueError("K must cover the requested number of nodes")
        if limit < 1:
            raise ValueError("l must be a positive hop count")
    if not k:
        return []
    nodes = list(G)
    rows = _indexed_rows(G, nodes)
    pool = range(len(nodes))
    chosen = []
    if cuts:
        # A constant n**3 factor in the paper cancels in the ranking.
        lost = _reachable_after_deletion(rows, count_lost=True)
        chosen = nlargest(k, (i for i in pool if lost[i]), key=lost.__getitem__)
        if len(chosen) == k:
            return [nodes[i] for i in chosen]
        pool = [i for i in pool if not lost[i]]

    need = k - len(chosen)
    if K is not None and K < len(pool):
        if limit == 1:
            bounded = list(map(len, rows))
        else:
            _, bounded = _distances(rows, per_node=True, cutoff=limit)
        pool = nlargest(K, pool, key=bounded.__getitem__)

    # Keep only integer sums. The common divisor n - 1 cannot affect ranks.
    # Restrict exact work to the short list when the filter removed vertices.
    if len(pool) < len(nodes):

        def rank(i):
            return _sum_from(G, nodes[i]), i

    else:
        count, distances = _distances(rows, per_node=True)
        penalty = len(nodes) ** 3

        def rank(i):
            return distances[i] - count[i] * penalty, i

    chosen.extend(nsmallest(need, pool, key=rank))
    return [nodes[i] for i in chosen]


@not_implemented_for("multigraph")
@not_implemented_for("directed")
def ICC(G, k):
    """Return up to k vertices with the smallest average hop distance.

    G is a simple undirected graph. Ties follow iteration order. Missing
    paths cost len(G)**3, so an isolate cannot outrank a connected node.
    See Rezvani et al., https://doi.org/10.1145/2806416.2806431, Algorithm 1.
    """
    return _select(G, k)


@not_implemented_for("multigraph")
@not_implemented_for("directed")
def BICC(G, k, K, l):
    """Filter by the largest distance sums within l hops, then run ICC.

    G is a simple undirected graph. K is the candidate count and must
    cover the requested k vertices. Both rankings break ties in graph
    order. For example, BICC(G, k=3, K=10, l=2) inspects two-hop
    neighborhoods and ranks up to ten candidates by full hop distance.
    See Rezvani et al., https://doi.org/10.1145/2806416.2806431, Algorithm 2.
    """
    return _select(G, k, K, operator.index(l))


@not_implemented_for("multigraph")
@not_implemented_for("directed")
def AP_BICC(G, k, K, l):
    """Prioritize articulation points and use BICC to fill up to k slots.

    Rank cuts by the number of ordered pairs their removal disconnects.
    When fewer than k cuts exist, consider K non-cuts using their l-hop
    sums on the original graph. The BICC input and tie rules apply.
    See Rezvani et al., https://doi.org/10.1145/2806416.2806431, Algorithm 3.
    """
    return _select(G, k, K, operator.index(l), cuts=True)
