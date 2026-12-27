import math

from itertools import combinations
from typing import List

import numpy as np

from easygraph.utils.decorators import not_implemented_for

from ._communities import known_communities


__all__ = ["get_structural_holes_HIS"]


@not_implemented_for("multigraph")
def get_structural_holes_HIS(G, C: List[frozenset], epsilon=1e-4, weight="weight"):
    """Structural hole spanners detection via HIS method.

    Both **HIS** and **MaxD** are methods in [1]_.
    The authors developed these two methods to find the structural holes spanners,
    based on theory of information diffusion.

    Returns the value of `S`, `I`, `H` ,defined in **HIS** of [1], of each node in the graph.
    Note that `H` quantifies the possibility that a node is a structural hole spanner.
    To use `HIS` method, you should provide the community detection result as parameter.

    Parameters
    ----------
    C : list of frozenset
        Each frozenset denotes a community of nodes.

    epsilon : float
        Stop after the maximum change in influence falls below this
        positive, finite threshold. Isolates keep their initial influence.

    weight : string, optional (default : 'weight')
        The key for edge weight.

    Returns
    -------
    S : list of tuple
        The `S` value in [1]_.

    I : dict
        The `I` value in [1]_.

    H : dict
        The `H` value in [1]_.

    See Also
    --------
    MaxD

    Examples
    --------

    >>> get_structural_holes_HIS(G,
    ...                          C = [frozenset([1,2,3]), frozenset([4,5,6])], # Two communities
    ...                          epsilon = 0.01,
    ...                          weight = 'weight'
    ...                          )


    References
    ----------
    .. [1] https://www.aminer.cn/structural-hole

    """
    if not G.nodes or C is None:
        return [], {}, {}
    C = known_communities(G, C)
    if not C:
        return [], {}, {}
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    subsets = [
        group for n in range(2, len(C) + 1) for group in combinations(range(len(C)), n)
    ]
    if not subsets:
        influence, scores = initialize(G, C, subsets, weight=weight)
        return subsets, influence, scores

    # The adjacency is fixed over all iterations. Index it once so a
    # segmented maximum can gather all neighbors without a dense n x n array.
    nodes = list(G.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    neighbors = G.adj
    counts = np.fromiter((len(neighbors[u]) for u in nodes), dtype=np.intp)
    active = np.flatnonzero(counts)
    offsets = (counts.cumsum() - counts)[active]
    destinations = np.fromiter(
        (index[v] for u in nodes for v in neighbors[u]), dtype=np.intp
    )
    degree = G.degree(weight=weight)
    influence = np.asarray(
        [[degree[v] if v in community else 0.0 for v in nodes] for community in C],
        dtype=float,
    )
    if not np.isfinite(influence).all():
        raise ValueError("HIS requires finite initial degrees")
    beta = [0.5 - 0.5 ** len(group) for group in subsets]
    groups = [
        [j for j, group in enumerate(subsets) if i in group] for i in range(len(C))
    ]

    def scores(values):
        return [np.minimum.reduce([values[i] for i in group]) for group in subsets]

    holes = scores(influence)
    while active.size:
        weighted = [b * h for b, h in zip(beta, holes)]
        updated = influence.copy()
        for i, relevant in enumerate(groups):
            bonus = np.maximum.reduce([weighted[s] for s in relevant])
            spread = 0.3 * influence[i] + bonus
            best = np.maximum.reduceat(spread[destinations], offsets)
            updated[i, active] = np.maximum(influence[i, active], best)
        change = np.max(updated - influence)
        influence = updated
        holes = scores(influence)
        if change < epsilon:
            break

    def as_mapping(rows):
        return {
            node: {j: float(col[i]) for j, col in enumerate(rows)}
            for i, node in enumerate(nodes)
        }

    return subsets, as_mapping(influence), as_mapping(holes)


def initialize(G, C: List[frozenset], S: [tuple], weight="weight"):
    I, H = dict(), dict()
    degree = G.degree(weight=weight)
    for node in G.nodes:
        I[node] = dict()
        H[node] = dict()

    for node in G.nodes:
        for index, community in enumerate(C):
            if node in community:
                I[node][index] = degree[node]
            else:
                I[node][index] = 0

    for node in G.nodes:
        for index, subset in enumerate(S):
            H[node][index] = min(I[node][i] for i in subset)

    return I, H


def update_P(G, C, alphas, betas, S, I, H):
    P = dict()
    for node in G.nodes:
        P[node] = dict()

    for node in G.nodes:
        for cmnt_index in range(len(C)):
            subsets_including_current_cmnt = []
            for subset_index in range(len(S)):
                if cmnt_index in S[subset_index]:
                    subsets_including_current_cmnt.append(
                        alphas[cmnt_index] * I[node][cmnt_index]
                        + betas[subset_index] * H[node][subset_index]
                    )
            P[node][cmnt_index] = max(subsets_including_current_cmnt)
    return P


def update_I_H(G, C, S, P, I):
    I_new, H_new = dict(), dict()
    for node in G.nodes:
        I_new[node] = dict()
        H_new[node] = dict()

    for node in G.nodes:
        for cmnt_index in range(len(C)):
            P_max = max(
                (P[neighbour][cmnt_index] for neighbour in G.adj[node]),
                default=I[node][cmnt_index],
            )
            I_new[node][cmnt_index] = (
                P_max if (P_max > I[node][cmnt_index]) else I[node][cmnt_index]
            )
        for subset_index, subset in enumerate(S):
            H_new[node][subset_index] = min(I_new[node][i] for i in subset)
    return I_new, H_new


def is_convergence(G, C, I, I_new, epsilon):
    deltas = []
    for node in G.nodes:
        for cmnt_index in range(len(C)):
            deltas.append(abs(I[node][cmnt_index] - I_new[node][cmnt_index]))
    return max(deltas) < epsilon
