import math
import random
import warnings

from collections import Counter
from collections import deque

import easygraph as eg

from easygraph.functions._node_checks import warn_missing
from easygraph.utils import not_implemented_for

from ._communities import known_communities


__all__ = [
    "sum_of_shortest_paths",
    "nodes_of_max_cc_without_shs",
    "structural_hole_influence_index",
]


def _known_nodes(G, nodes):
    labels = dict.fromkeys(nodes)
    selected = [v for v in labels if v in G]
    if len(selected) != len(labels):
        warn_missing(
            next(v for v in labels if v not in G), hint="Skipping missing nodes."
        )
    return selected


def _distance_sum(G):
    n = len(G)
    penalty = (n**3 + 2) // 3
    # Small native and dense weighted problems benefit from a contiguous
    # matrix. Stream the rows on larger or sparse inputs.
    native = getattr(G, "cflag", False)
    dense = n <= 1024 and G.number_of_edges() * 8 >= n * n
    if not G.is_directed() and native and (n <= 192 or dense):
        rows = eg.Floyd(G).values()
    else:
        unit = all(d.get("weight", 1) == 1 for _, _, d in G.edges)
        if dense and not unit and not G.is_directed():
            rows = eg.Floyd(G).values()
        else:
            distance = eg.single_source_bfs if unit else eg.single_source_dijkstra
            return sum(
                sum(row.values()) + (n - len(row)) * penalty
                for row in (distance(G, v) for v in G)
            )
    return sum(penalty if d == math.inf else d for row in rows for d in row.values())


@not_implemented_for("multigraph")
def sum_of_shortest_paths(G, S):
    r"""Measure the change in total shortest-path distance after deleting S.

    Each ordered pair with no path contributes ceil(n³ / 3), using the
    vertex count of its own graph. Edge weights must be finite and nonnegative.

    Parameters
    ----------
    G: easygraph.Graph or easygraph.DiGraph

    S: iterable of node labels
        Nodes to remove once. Unknown labels issue a warning and are skipped.

    Returns
    -------
    differ_between_sum : int
        The difference between the sum of lengths of all pairs shortest paths in G and the one in G\S.
        C(G/S)-C(G)

    Examples
    --------
    >>> G_t=eg.datasets.get_graph_blogcatalog()
    >>> S_t=eg.AP_Greedy(G_t, 10000)
    >>> diff = sum_of_shortest_paths(G_t, S_t)
    >>> print(diff)

    References
    ----------
    .. [1] https://dl.acm.org/profile/81484650642

    """
    selected = _known_nodes(G, S)
    if not selected:
        return 0
    before = _distance_sum(G)
    remaining = G.copy()
    remaining.remove_nodes(selected)
    return _distance_sum(remaining) - before


@not_implemented_for("multigraph")
def nodes_of_max_cc_without_shs(G, S):
    r"""Count nodes in the largest component after deletion of S.

    Directed inputs use weak connectivity. An empty remainder gives zero.

    Parameters
    ----------
    G: easygraph.Graph or easygraph.DiGraph

    S: iterable of node labels
        Nodes to remove once. Unknown labels issue a warning and are skipped.

    Returns
    -------
    G_S_nodes_of_max_CC: int
        The number of nodes in the maximum connected component in graph G\S.

    Examples
    --------
    >>> G_t=eg.datasets.get_graph_blogcatalog()
    >>> S_t=eg.AP_Greedy(G_t, 10000)
    >>> maxx = nodes_of_max_cc_without_shs(G_t, S_t)
    >>> print(maxx)

    References
    ----------
    .. [1] https://dl.acm.org/profile/81484650642

    """
    selected = _known_nodes(G, S)
    if selected:
        G = G.copy()
        G.remove_nodes(selected)
    components = (
        eg.weakly_connected_components if G.is_directed() else eg.connected_components
    )
    return max(map(len, components(G)), default=0)


@not_implemented_for("multigraph")
def structural_hole_influence_index(
    G_original,
    S,
    C,
    model,
    variant=False,
    seedRatio=0.05,
    randSeedIter=10,
    countIterations=100,
    Directed=True,
    *,
    seed=None,
):
    """Returns the SHII metric of each seed.

    Parameters
    ----------
    G_original: easygraph.Graph or easygraph.DiGraph

    S: iterable of node labels
        A list of nodes which are structural hole spanners.

    C: list of list
        Each list includes the nodes in one community.

    model: string
        Propagation Model. Should be IC or LT.

    variant: bool, default is False
        Whether returns variant SHII ml_metrics or not.
        variant SHII = # of the influenced outsider / # of the influenced insiders
        SHII = # of the influenced outsiders / # of the total influenced nodes

    seedRatio: float, default is 0.05
        # of sampled seeds / # of nodes of the community that the given SHS belongs to.

    randSeedIter: int, default is 10
        How many iterations to sample seeds.

    countIterations: int default is 100
        Number of monte carlo simulations to be used.

    Directed: bool, default is True
        Follow outgoing edges by default. False uses the undirected projection.

    seed : int, optional
        Use an independent random generator to reproduce a run. The IC model
        retains EasyGraph's activation rule with a fresh uniform threshold
        and an independent uniform draw plus 0.1. The order of draws changed
        when thresholds began to be generated on demand. Supply one community
        for each node. An incomplete assignment warns and returns an empty dict.

    Returns
    -------
    seed_shii_pair : dict
        the SHII metric of each seed

    Examples
    --------
    # >>> structural_hole_influence_index(G, [3, 20, 9], Com, 'LT', seedRatio=0.1, Directed=False)

    References
    ----------
    .. [1] https://dl.acm.org/doi/pdf/10.1145/2939672.2939807
    .. [2] https://github.com/LifangHe/KDD16_HAM/tree/master/SHII_metric

    """
    if model not in ("IC", "LT"):
        raise ValueError("model must be 'IC' or 'LT'")
    if not math.isfinite(seedRatio) or seedRatio < 0:
        raise ValueError("seedRatio must be finite and nonnegative")
    if randSeedIter < 1 or countIterations < 1:
        raise ValueError("randSeedIter and countIterations must be positive")

    G = G_original
    seeds = _known_nodes(G, S)
    if not seeds:
        return {}
    groups = known_communities(G, C)
    community = {v: i for i, group in enumerate(groups) for v in group}
    for v in G:
        if v not in community:
            warnings.warn(
                f"Node {v!r} has no community. Assign every node before measuring"
                " influence.",
                stacklevel=2,
            )
            return {}

    # The undirected projection includes both directions exactly once,
    # including on inputs with reciprocal edges. Keep isolates in the domain.
    project = not Directed and G.is_directed()
    if project:
        neighbors = {v: tuple(dict.fromkeys(G.all_neighbors(v))) for v in G}
    else:
        neighbors = {v: tuple(G.neighbors(v)) for v in G}
    counts = Counter(community.values())
    if model == "LT":
        if G.is_directed() and Directed:
            degree = G.in_degree()
        else:
            degree = {v: len(row) for v, row in neighbors.items()}
    rng = random if seed is None else random.Random(seed)
    scores = {}
    for source in seeds:
        group = community[source]
        size = max(1, math.ceil(counts[group] * seedRatio))
        chosen, candidates = _seed_frontier(neighbors, source, size)
        sample = min(size - len(chosen), len(candidates))
        total = 0.0
        for _ in range(randSeedIter):
            initial = chosen + rng.sample(candidates, sample)
            for _ in range(countIterations):
                if model == "IC":
                    active = _cascade(neighbors, initial, rng)
                else:
                    active = _threshold(neighbors, initial, degree, rng)
                insiders = sum(community[v] == group for v in active)
                outsiders = len(active) - insiders
                total += outsiders / (insiders if variant else len(active))
        scores[source] = total / (countIterations * randSeedIter)
    return scores


def _seed_frontier(neighbors, source, size):
    """Take complete BFS levels, then sample the final level without replacement."""
    chosen = [source]
    seen = {source}
    frontier = [source]
    while frontier and len(chosen) < size:
        following = []
        for v in frontier:
            for w in neighbors[v]:
                if w not in seen:
                    seen.add(w)
                    following.append(w)
        if len(chosen) + len(following) >= size:
            return chosen, following
        chosen.extend(following)
        frontier = following
    return chosen, []


def _cascade(neighbors, initial, rng):
    active = set(initial)
    queue = deque(initial)
    while queue:
        v = queue.popleft()
        for w in neighbors[v]:
            # Each pair gets at most one trial. Generate its threshold here
            # instead of indexing an n-by-n array with user-supplied labels.
            if w not in active and rng.random() + 0.1 >= rng.random():
                active.add(w)
                queue.append(w)
    return active


def _threshold(neighbors, initial, degree, rng):
    active = set(initial)
    queue = deque(initial)
    remaining = {}
    while queue:
        v = queue.popleft()
        for w in neighbors[v]:
            if w in active:
                continue
            if w not in remaining:
                remaining[w] = rng.random() + 1.0e-5
            if not math.isfinite(degree[w]) or degree[w] <= 0:
                raise ValueError("The LT model needs positive finite incoming strength")
            remaining[w] -= 1.0 / degree[w]
            if remaining[w] <= 0:
                active.add(w)
                queue.append(w)
    return active


if __name__ == "__main__":
    G = eg.datasets.get_graph_karateclub()
    Com = []
    t1 = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 17, 18, 20, 22]
    Com.append(t1)
    t2 = [9, 10, 15, 16, 19, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]
    Com.append(t2)
    print("community_label:", Com)
    result = structural_hole_influence_index(
        G, [3, 20, 9], Com, "IC", seedRatio=0.1, Directed=False
    )
    print(result)
