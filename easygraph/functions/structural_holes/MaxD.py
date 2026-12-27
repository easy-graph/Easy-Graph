"""MaxD with local flow state and the EasyGraph community-kernel heuristic."""

import math
import operator
import warnings

from heapq import nlargest

import numpy as np

from easygraph.utils import not_implemented_for

from ._communities import known_communities


__all__ = ["get_structural_holes_MaxD"]


def _kernels(G, groups, index, degree):
    groups = [] if groups is None else list(groups)
    if len(groups) < 2:
        warnings.warn("MaxD requires at least two nonempty communities.", stacklevel=3)
        return []
    kernels = []
    for group in known_communities(G, groups, require_nonempty=True):
        size = min(len(group), max(2, len(group) // 100))
        kernels.append(nlargest(size, group, key=lambda v: (degree[v], index[v])))
    return kernels


@not_implemented_for("multigraph")
def get_community_kernel(G, C, weight="weight"):
    """Select the highest-degree vertices of each input community."""
    index = {v: i for i, v in enumerate(G)}
    return _kernels(G, C, index, G.degree(weight=weight))


def _networks(G, index, kernels):
    """Compare each kernel with the union of earlier kernels.

    The two opposite unit links of the original construction together
    provide capacity two in each direction. An overlapping terminal is
    not a source or a sink on that cut. Ignore loops, which carry no flow.
    """
    from scipy.sparse import csr_matrix

    n = len(index)
    rows, cols = [], []
    for u, v, _ in G.edges:
        if u != v:
            a, b = index[u], index[v]
            rows.extend((a, b))
            cols.extend((b, a))
    previous = set()
    for group in kernels:
        current = {index[v] for v in group}
        sources = current - previous
        sinks = previous - current
        previous.update(current)
        if not sources or not sinks:
            continue
        size = len(sources) + len(sinks)
        values = np.full(len(rows) + size, 2, dtype=np.int32)
        values[len(rows) :] = n
        source = rows + [n] * len(sources) + list(sinks)
        target = cols + list(sources) + [n + 1] * len(sinks)
        matrix = csr_matrix((values, (source, target)), shape=(n + 2, n + 2))
        endpoints = np.repeat(np.arange(n + 2, dtype=np.int32), np.diff(matrix.indptr))
        yield matrix, endpoints


def _flow(networks, disabled, through=None, cutoff=None):
    """Evaluate one deletion set with an independent residual graph per cut."""
    from scipy.sparse.csgraph import maximum_flow

    n = len(disabled) - 2
    total = 0
    for matrix, rows in networks:
        capacity = matrix.copy()
        capacity.data[disabled[rows] | disabled[matrix.indices]] = 0
        result = maximum_flow(capacity, n, n + 1)
        total += int(result.flow_value)
        if through is not None:
            # Before SciPy 1.8 the signed flow matrix was named residual.
            flow = result.flow if hasattr(result, "flow") else result.residual
            positive = flow.maximum(0).sum(axis=1)
            through += np.asarray(positive).ravel()[:n]
        if cutoff is not None and total >= cutoff:
            break
    return total


@not_implemented_for("multigraph")
def get_structural_holes_MaxD(G, k, C):
    """Find up to k structural hole spanners on an undirected graph.

    Supply two or more nonempty communities in C. Unknown members are
    skipped with a warning. If this empties a community, return an empty
    list. Communities may overlap. An oversized k is capped at len(G).

    This is EasyGraph's kernel-based variant of MaxD [1]_. It uses the
    original community order, ranks candidates by flow plus weighted
    degree and keeps the candidate yielding the smallest remaining cut.
    Ties in this ranking favor the later vertex in graph order.

    .. [1] Lou and Tang, Mining Structural Hole Spanners Through
       Information Diffusion in Social Networks, WWW 2013.
    """
    k = operator.index(k)
    if k < 0:
        raise ValueError("k must be nonnegative")
    if not k:
        return []
    n = len(G)
    if k > n:
        warnings.warn(
            f"Requested {k} nodes, but the graph has only {n}. Using {n}.", stacklevel=2
        )
        k = n
    if not k:
        return []
    nodes = list(G)
    index = {v: i for i, v in enumerate(nodes)}
    degree = G.degree(weight="weight")
    if not all(math.isfinite(degree[v]) for v in nodes):
        raise ValueError("MaxD requires finite weighted degrees")
    kernels = _kernels(G, C, index, degree)
    if not kernels:
        return []

    networks = list(_networks(G, index, kernels))
    disabled = np.zeros(n + 2, dtype=bool)
    result = []
    while len(result) < k:
        score = np.array([degree[v] for v in nodes], dtype=float)
        value = _flow(networks, disabled, score)
        available = (i for i in range(n) if not disabled[i])
        top = nlargest(k, available, key=lambda i: (score[i], i))
        if not value:
            # Deleting more vertices can never reconnect these cuts.
            result.extend(nodes[i] for i in top[: k - len(result)])
            break
        best, minimum = top[0], value + 1
        for candidate in top:
            disabled[candidate] = True
            cut = _flow(networks, disabled, cutoff=minimum)
            disabled[candidate] = False
            if cut < minimum:
                best, minimum = candidate, cut
                if not cut:
                    break
        disabled[best] = True
        result.append(nodes[best])
    return result
