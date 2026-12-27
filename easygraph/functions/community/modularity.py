from array import array
from math import nan
from warnings import warn

from easygraph.functions._node_checks import warn_missing
from easygraph.utils import not_implemented_for


__all__ = ["modularity"]


@not_implemented_for("multigraph")
def modularity(G, communities, weight="weight"):
    r"""
    Returns the modularity of the given partition of the graph.
    Modularity is defined in [1]_ as

    .. math::

        Q = \frac{1}{2m} \sum_{ij} \left( A_{ij} - \frac{k_ik_j}{2m}\right)
            \delta(c_i,c_j)

    where m is the number of edges, A is the adjacency matrix of
    `G`,

    .. math::

        k_i\ is\ the\ degree\ of\ i\ and\ \delta(c_i, c_j)\ is\ 1\ if\ i\ and\ j\ are\ in\ the\ same\ community\ and\ 0\ otherwise.

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph

    communities : list or iterable of set of nodes
        These node sets must represent a partition of G's nodes.

    weight : string, optional (default : 'weight')
        The key for edge weight.

    Returns
    ----------
    Q : float
        The modularity of the partition. A missing node, overlapping groups or
        zero total edge weight issues a warning and returns NaN. An empty
        collection contributes zero terms when the graph has nonzero weight.

    References
    ----------
    .. [1] M. E. J. Newman *Networks: An Introduction*, page 224.
       Oxford University Press, 2011.

    """
    # The community sums factor the expected-edge term. Scanning the actual
    # adjacency avoids all absent pairs in a large community.
    compact = getattr(G, "_compact_csr", False)
    membership = array("i", [-1]) * len(G) if compact else {}
    count = assigned = 0
    for members in communities:
        before = assigned
        for node in members:
            if compact:
                pos = G._index.get(node)
                missing = pos is None
            else:
                pos = node
                missing = node not in G
            if missing:
                warn_missing(node, "Community member", "Modularity is undefined.")
                return nan
            seen = membership[pos] >= 0 if compact else pos in membership
            if seen:
                warn(
                    "Each node must occur exactly once. Modularity is undefined.",
                    stacklevel=2,
                )
                return nan
            membership[pos] = count
            assigned += 1
        if assigned > before:
            count += 1
    if not assigned:
        if G.size(weight=weight):
            return 0.0
        warn("Modularity is undefined for zero total edge weight.", stacklevel=2)
        return nan
    if assigned != len(G):
        warn(
            "Include every node in a community. Modularity is undefined.", stacklevel=2
        )
        return nan

    if compact:
        with G._cost_guard:
            total, internal, outgoing, incoming = _csr_terms(G, membership, weight)
    elif count == len(G) and not G.is_directed():
        # Only self-loops can be internal. Reuse the graph's degree cache.
        outgoing = incoming = G.degree(weight=weight).values()
        total = float(sum(outgoing))
        internal = 2.0 * sum(
            1.0 if weight is None else float(row[u].get(weight, 1))
            for u, row in G.adj.items()
            if u in row
        )
    else:
        total, internal, outgoing, incoming = _graph_terms(G, membership, count, weight)
    if total == 0:
        warn("Modularity is undefined for zero total edge weight.", stacklevel=2)
        return nan
    expected = sum((a / total) * (b / total) for a, b in zip(outgoing, incoming))
    return float(internal / total - expected)


def _graph_terms(G, membership, count, weight):
    directed = G.is_directed()
    outgoing = [0.0] * count
    incoming = [0.0] * count if directed else outgoing
    total = internal = 0.0
    for u, neighbors in G.adj.items():
        group = membership[u]
        volume = 0.0
        for v, data in neighbors.items():
            cost = 1.0 if weight is None else float(data.get(weight, 1))
            if not directed and u == v:
                cost *= 2
            volume += cost
            other = membership[v]
            if directed:
                incoming[other] += cost
            if other == group:
                internal += cost
        total += volume
        outgoing[group] += volume
    return total, internal, outgoing, incoming


def _csr_terms(G, labels, weight):
    """Compute the cut in bounded blocks, without expanding Python edge objects."""
    import numpy as np

    row, col = G._row, G._col
    costs = G._weight if weight == "weight" else None
    labels = np.asarray(labels)
    outgoing = np.bincount(labels, weights=G.degree_values(weight, incoming=False))
    incoming = (
        np.bincount(labels, weights=G.degree_values(weight, outgoing=False))
        if G.is_directed()
        else outgoing
    )
    total = float(outgoing.sum())
    # Internal mass is total minus the cut. A loop never crosses the cut,
    # so degree_values already accounts for both ends of an undirected loop.
    cut = 0.0
    block = 1 << 18
    start = 0
    while start < len(G):
        first = int(row[start])
        end = min(len(G), start + block)
        if int(row[end]) - first > block:
            stop = row.searchsorted(row.dtype.type(first + block), side="right")
            end = max(start + 1, int(stop) - 1)
        last = int(row[end])
        sources = (
            labels[start]
            if end == start + 1
            else np.repeat(labels[start:end], np.diff(row[start : end + 1]))
        )
        for i in range(first, last, block):
            edges = slice(i, min(i + block, last))
            cross = labels[col[edges]] != sources
            cut += (
                np.count_nonzero(cross)
                if costs is None
                else costs[edges].sum(where=cross, dtype=np.float64)
            )
        start = end
    return total, total - cut, outgoing, incoming
