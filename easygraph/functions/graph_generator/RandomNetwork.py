import math
import random

from itertools import chain
from itertools import combinations
from itertools import permutations
from operator import index

import easygraph as eg

from easygraph.classes.graph import Graph


__all__ = [
    "erdos_renyi_M",
    "erdos_renyi_P",
    "fast_erdos_renyi_P",
    "WS_Random",
    "graph_Gnm",
]


def _edge_at(n, slot, directed):
    """Map a zero-based slot to a distinct loop-free edge."""
    if directed:
        u, v = divmod(slot, n - 1)
        return u, v + (v >= u)
    # Row u of the strict lower triangle starts at u * (u - 1) // 2.
    u = (1 + math.isqrt(1 + 8 * slot)) // 2
    return u, slot - u * (u - 1) // 2


def _gnm_edges(n, count, directed):
    """Sample without replacement, sampling omissions for dense graphs."""
    limit = n * (n - 1) // (1 if directed else 2)
    if count <= 0:
        return
    # The original loop added edges until it reached the requested count.
    count = math.ceil(min(count, limit))
    if count <= limit // 2:
        for slot in random.sample(range(limit), count):
            yield _edge_at(n, slot, directed)
    else:
        omitted = set(random.sample(range(limit), limit - count))
        pairs = permutations if directed else combinations
        for slot, edge in enumerate(pairs(range(n), 2)):
            if slot not in omitted:
                yield edge


def erdos_renyi_M(n, edge, directed=False, FilePath=None):
    """Return an Erdős-Rényi graph with a fixed number of edges.

    Parameters
    ----------
    n : int
        The number of nodes.
    edge : int
        The number of edges, capped at the size of the complete graph.
    directed : bool, optional (default=False)
        If True, this function returns a directed graph.
    FilePath : path-like, optional
        Write the sorted adjacency pairs only when a path is supplied.
        Pass "RandomNetwork.txt" to request the former default file.

    Returns
    -------
    G : graph
        an Erdős-Rényi random graph.

    Examples
    --------
    Returns an Erdős-Rényi random graph G.

    >>> G = erdos_renyi_M(100, 180)

    References
    ----------
    .. [1] P. Erdős and A. Rényi, On Random Graphs, Publ. Math. 6, 290 (1959).
    .. [2] E. N. Gilbert, Random Graphs, Ann. Math. Stat., 30, 1141 (1959).
    """
    G = eg.DiGraph() if directed else eg.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(_gnm_edges(len(G), edge, directed))
    writeRandomNetworkToFile(n, G.adj, FilePath)
    return G


def erdos_renyi_P(n, p, directed=False, FilePath=None):
    """Return an Erdős-Rényi graph with independent edge probability p.

    Parameters
    ----------
    n : int
        The number of nodes.
    p : float
        Probability for edge creation.
    directed : bool, optional (default=False)
        If True, sample both directions independently.
    FilePath : path-like, optional
        Write the sorted adjacency pairs only when a path is supplied.
        Pass "RandomNetwork.txt" to request the former default file.

    Returns
    -------
    G : graph
        an Erdős-Rényi random graph.

    Examples
    --------
    Returns an Erdős-Rényi random graph G

    >>> G = erdos_renyi_P(100, 0.5)

    References
    ----------
    .. [1] P. Erdős and A. Rényi, On Random Graphs, Publ. Math. 6, 290 (1959).
    .. [2] E. N. Gilbert, Random Graphs, Ann. Math. Stat., 30, 1141 (1959).
    """
    G = eg.DiGraph() if directed else eg.Graph()
    G.add_nodes_from(range(n))
    if p > 0:
        pairs = permutations if directed else combinations
        edges = pairs(range(n), 2)
        if p < 1:
            edges = (edge for edge in edges if random.random() < p)
        G.add_edges_from(edges)
    writeRandomNetworkToFile(n, G.adj, FilePath)
    return G


def fast_erdos_renyi_P(n, p, directed=False, FilePath=None):
    """Return an Erdős-Rényi graph by skipping absent edges in sparse graphs.

    Parameters
    ----------
    n : int
        The number of nodes.
    p : float
        Probability for edge creation.
    directed : bool, optional (default=False)
        If True, sample both directions independently.
    FilePath : path-like, optional
        Write the sorted adjacency pairs only when a path is supplied.
        Pass "RandomNetwork.txt" to request the former default file.

    Returns
    -------
    G : graph
        an Erdős-Rényi random graph.

    Examples
    --------
    Returns an Erdős-Rényi random graph G

    >>> G = fast_erdos_renyi_P(100, 0.5)

    References
    ----------
    .. [1] P. Erdős and A. Rényi, On Random Graphs, Publ. Math. 6, 290 (1959).
    .. [2] E. N. Gilbert, Random Graphs, Ann. Math. Stat., 30, 1141 (1959).
    """
    if not 0 < p < 1:
        return erdos_renyi_P(n, p, directed, FilePath)

    G = eg.DiGraph() if directed else eg.Graph()
    G.add_nodes_from(range(n))
    n = len(G)
    limit = n * (n - 1) // (1 if directed else 2)
    log_q = math.log1p(-p)
    slot = 0
    while slot < limit:
        # Count only valid edges in a geometric gap, never diagonal entries.
        gap = math.log1p(-random.random()) / log_q
        if gap >= limit - slot:
            break
        slot += int(gap)
        G.add_edge(*_edge_at(n, slot, directed))
        slot += 1

    writeRandomNetworkToFile(n, G.adj, FilePath)
    return G


def WS_Random(n, k, p, FilePath=None):
    """Returns a small-world graph.

    Parameters
    ----------
    n : int
        The number of nodes
    k : int
        Each node is joined to the next `k` nodes around the ring.
    p : float
        The probability of rewiring each edge
    FilePath : path-like, optional
        Write the sorted adjacency pairs only when a path is supplied.
        Pass "RandomNetwork.txt" to request the former default file.

    Returns
    -------
    G : graph
        a small-world graph

    Examples
    --------
    Returns a small-world graph G

    >>> G = WS_Random(100, 10, 0.3)

    """
    n, k = index(n), index(k)
    if k >= n:
        print("k>=n, choose smaller k or larger n")
        return
    if 2 * k >= n - 1:
        # Every pair is already joined. No rewiring can change this graph.
        G = eg.complete_graph(n)
    else:
        G = eg.Graph()
        G.add_nodes_from(range(n))
        steps = range(1, k + 1)
        G.add_edges_from((u, (u + d) % n) for u in range(n) for d in steps)
        for u in range(n):
            row = G[u]
            free = n - 1 - len(row)
            if not free or not p:
                continue
            # Give non-neighbors slots 0..free-1 without scanning all n nodes.
            # Replace blocked low IDs by the same number of available high IDs.
            high = (v for v in range(free, n) if v != u and v not in row)
            slots = {v: next(high) for v in chain(row, (u,)) if v < free}
            for d in steps:
                if random.random() < p:
                    slot = random.randrange(free + 1)
                    if slot == free:  # The old endpoint is also eligible.
                        continue
                    old = (u + d) % n
                    new = slots.get(slot, slot)
                    slots[slot] = old
                    G.remove_edge(u, old)
                    G.add_edge(u, new)
    writeRandomNetworkToFile(n, G.adj, FilePath)
    return G


def writeRandomNetworkToFile(n, adjacent, FilePath):
    """Write one sorted pair per adjacency entry, including both undirected arcs."""
    if FilePath is None:
        return
    with open(FilePath, "w") as f:
        for u in sorted(adjacent):
            for v in sorted(adjacent[u]):
                f.write(f"{u} {v}\n")


def graph_Gnm(num_v: int, num_e: int):
    r"""Return a random graph with ``num_v`` vertices and ``num_e`` edges. Edges are drawn uniformly from the set of possible edges.

    Args:
        ``num_v`` (``int``): The nonnegative number of vertices.
        ``num_e`` (``int``): The number of edges, from 0 through num_v * (num_v - 1) // 2.

    Examples:
        >>> g = eg.graph_Gnm(4, 5)
        >>> g.number_of_edges()
        5
    """
    num_v = index(num_v)
    if num_v < 0:
        raise AssertionError("num_v must be nonnegative")
    if not 0 <= num_e <= num_v * (num_v - 1) // 2:
        raise AssertionError("num_e is outside the possible range of edge counts")
    g = Graph()
    g.add_nodes_from(range(num_v))
    g.add_edges_from(_gnm_edges(len(g), num_e, False), weight=1.0)
    return g
