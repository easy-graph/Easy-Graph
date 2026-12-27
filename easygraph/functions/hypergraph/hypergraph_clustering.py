"""Algorithms for computing nodal clustering coefficients."""

from collections import Counter
from itertools import combinations
from math import fsum

import numpy as np

from easygraph.utils.exception import EasyGraphError


__all__ = [
    "hypergraph_clustering_coefficient",
    "hypergraph_local_clustering_coefficient",
    "hypergraph_two_node_clustering_coefficient",
]


def hypergraph_clustering_coefficient(H):
    r"""Return the clustering coefficients for
    each node in a Hypergraph.

    This clustering coefficient is defined as the
    clustering coefficient of the unweighted pairwise
    projection of the hypergraph, i.e.,
    :math:`c = A^3_{i,i}/\binom{k}{2},`
    where :math:`A` is the adjacency matrix of the network
    and :math:`k` is the pairwise degree of :math:`i`.

    Parameters
    ----------
    H : Hypergraph
        Hypergraph

    Returns
    -------
    dict
        nodes are keys, clustering coefficients are values.

    Notes
    -----
    The clustering coefficient is undefined when the number of
    neighbors is 0 or 1, but we set the clustering coefficient
    to 0 in these cases. For more discussion, see
    https://arxiv.org/abs/0802.2512

    See Also
    --------
    local_clustering_coefficient
    two_node_clustering_coefficient

    References
    ----------
    "Clustering Coefficients in Protein Interaction Hypernetworks"
    by Suzanne Gallagher and Debra Goldberg.
    DOI: 10.1145/2506583.2506635

    Example
    -------
    >>> import easygraph as eg
    >>> H = eg.random_hypergraph(3, [1, 1])
    >>> cc = eg.clustering_coefficient(H)
    >>> cc
    {0: 1.0, 1: 1.0, 2: 1.0}
    """
    adj = H.adjacency_matrix()
    k = np.array(adj.sum(axis=1))
    l = []
    for i in k:
        l.append(i[0])
    k = np.array(l)
    denom = k * (k - 1) / 2
    mat = adj.dot(adj).dot(adj)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.nan_to_num(0.5 * mat.diagonal() / denom)
    r = {}
    for i in range(0, len(H.v)):
        r[i] = result[i]
    return r


def hypergraph_local_clustering_coefficient(H):
    """Compute the local clustering coefficient.

    This clustering coefficient is based on the
    overlap of the edges connected to a given node,
    normalized by the size of the node's neighborhood.

    Parameters
    ----------
    H : Hypergraph
        Hypergraph

    Returns
    -------
    dict
        keys are node IDs and values are the
        clustering coefficients.

    Notes
    -----
    The clustering coefficient is undefined when the number of
    neighbors is 0 or 1, but we set the clustering coefficient
    to 0 in these cases. For more discussion, see
    https://arxiv.org/abs/0802.2512

    See Also
    --------
    clustering_coefficient
    two_node_clustering_coefficient

    References
    ----------
    "Properties of metabolic graphs: biological organization or representation
    artifacts?"  by Wanding Zhou and Luay Nakhleh.
    https://doi.org/10.1186/1471-2105-12-132

    "Hypergraphs for predicting essential genes using multiprotein complex data"
    by Florian Klimm, Charlotte M. Deane, and Gesine Reinert.
    https://doi.org/10.1093/comnet/cnaa028

    Example
    -------
    >>> import easygraph as eg
    >>> H = eg.random_hypergraph(3, [1, 1])
    >>> cc = eg.hypergraph_local_clustering_coefficient(H)
    >>> cc
    {0: 1.0, 1: 1.0, 2: 1.0}

    """
    memberships = H.n_e_dict
    members = [set(edge) for edge in H.e[0]]

    def extra_overlap(e1, e2):
        left = members[e1] - members[e2]
        right = members[e2] - members[e1]
        if not left or not right:
            return 0.0
        # Test adjacency by shared edge ID without expanding large hyperedges.
        incident_left = {e for v in left for e in memberships[v]}
        incident_right = {e for v in right for e in memberships[v]}
        linked = sum(not incident_right.isdisjoint(memberships[v]) for v in left)
        linked += sum(not incident_left.isdisjoint(memberships[v]) for v in right)
        return linked / (len(left) + len(right))

    result = {}
    for n in H.v:
        incident = memberships[n]
        degree = len(incident)
        if degree <= 1:
            result[n] = 0
        else:
            total = fsum(extra_overlap(i, j) for i, j in combinations(incident, 2))
            result[n] = 2 * total / (degree * (degree - 1))
    return result


def hypergraph_two_node_clustering_coefficient(H, kind="union"):
    """Return the clustering coefficients for
    each node in a Hypergraph.

    This definition averages over all of the
    two-node clustering coefficients involving the node.

    Parameters
    ----------
    H : Hypergraph
        Hypergraph
    kind : string, optional
        The type of two node clustering coefficient. Options
        are "union", "max", and "min". By default, "union".

    Returns
    -------
    dict
        nodes are keys, clustering coefficients are values.

    Notes
    -----
    Nodes without a neighbor have coefficient zero. A single neighbor
    contributes its pair coefficient. See https://arxiv.org/abs/0802.2512

    See Also
    --------
    clustering_coefficient
    local_clustering_coefficient

    References
    ----------
    "Clustering Coefficients in Protein Interaction Hypernetworks"
    by Suzanne Gallagher and Debra Goldberg.
    DOI: 10.1145/2506583.2506635

    Example
    -------
    >>> import easygraph as eg
    >>> H = eg.random_hypergraph(3, [1, 1])
    >>> cc = eg.hypergraph_two_node_clustering_coefficient(H, kind="union")
    >>> cc
    {0: 0.5, 1: 0.5, 2: 0.5}
    """
    if kind not in ("union", "min", "max"):
        raise EasyGraphError("Invalid kind of clustering.")
    # Only visit incident edges. Count overlaps one source at a time:
    # a single large hyperedge need not materialize its pairwise projection.
    memberships = {v: [] for v in H.v}
    for edge in H.e[0]:
        for v in edge:
            memberships[v].append(edge)
    degree = {v: len(incident) for v, incident in memberships.items()}
    result = {}
    for u, incident in memberships.items():
        counts = Counter(v for edge in incident for v in edge if v != u)
        if counts:
            values = (
                _pair_overlap(common, degree[u], degree[v], kind)
                for v, common in counts.items()
            )
            result[u] = fsum(values) / len(counts)
        else:
            result[u] = 0.0
    return result


def _pair_overlap(common, left, right, kind):
    if kind == "union":
        denom = left + right - common
    elif kind == "min":
        denom = min(left, right)
    elif kind == "max":
        denom = max(left, right)
    else:
        raise EasyGraphError("Invalid kind of clustering.")
    return common / denom if denom else np.nan


def _uv_cc(u, v, memberships, kind="union"):
    """Return a single normalized overlap from edge-membership sets."""
    left, right = memberships[u], memberships[v]
    return _pair_overlap(len(left.intersection(right)), len(left), len(right), kind)
