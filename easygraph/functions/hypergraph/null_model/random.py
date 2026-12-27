import math
import random
import warnings

from collections import defaultdict
from functools import partial
from itertools import chain
from itertools import combinations
from itertools import islice
from operator import index

import numpy as np

from scipy.special import comb

import easygraph as eg

# from easygraph.classes.hypergraph import Hypergraph
from easygraph.utils.exception import EasyGraphError

from .lattice import *
from .uniform import _index_to_edge


__all__ = [
    "random_hypergraph",
    "chung_lu_hypergraph",
    "dcsbm_hypergraph",
    "watts_strogatz_hypergraph",
    "uniform_hypergraph_Gnp",
]


def uniform_hypergraph_Gnp_parallel(edges, prob):
    return [e for e in edges if random.random() < prob]


def split_edges(edges, worker):
    # A range of combination ranks can exceed the limit of len(range(...)).
    if isinstance(edges, range) and edges.step == 1:
        count = edges.stop - edges.start
    else:
        count = len(edges)
    size = max(1, (count + worker - 1) // worker)
    return [edges[i : i + size] for i in range(0, count, size)]


def _sample_gnp_ranks(ranks, num_v, k, prob):
    """Skip geometric runs of rejected combinations in a disjoint rank range."""
    # As in uniform._sample_block, divide as integers so even a gap larger
    # than the largest float can land inside the range.
    rate_num, rate_den = (-math.log1p(-prob)).as_integer_ratio()
    rank = ranks.start
    edges = []
    while rank < ranks.stop:
        num, den = random.expovariate(1.0).as_integer_ratio()
        rank += (num * rate_den) // (den * rate_num)
        if rank >= ranks.stop:
            break
        edges.append(_index_to_edge(rank, num_v, k))
        rank += 1
    return edges


def uniform_hypergraph_Gnp(k: int, num_v: int, prob: float, n_workers=None):
    r"""Return a random ``k``-uniform hypergraph with ``num_v`` vertices and probability ``prob`` of choosing a hyperedge.

    Args:
        ``num_v`` (``int``): The Number of vertices.
        ``k`` (``int``): The Number of vertices in each hyperedge.
        ``prob`` (``float``): Probability of choosing a hyperedge.
        ``n_workers`` (``int``, optional): Number of worker processes.

    Examples:
        >>> import easygraph as eg
        >>> hg = eg.random.uniform_hypergraph_Gnp(3, 5, 0.5)
        >>> hg.e
        ([(0, 1, 3), (0, 1, 4), (0, 2, 4), (1, 3, 4), (2, 3, 4)], [1.0, 1.0, 1.0, 1.0, 1.0])
    """
    # similar to BinomialRandomUniform in sagemath, https://doc.sagemath.org/html/en/reference/graphs/sage/graphs/hypergraph_generators.html

    num_v, k = index(num_v), index(k)
    assert num_v > 1, "num_v must be greater than 1"
    assert k > 1, "k must be greater than 1"
    assert 0 <= prob <= 1, "prob must be between 0 and 1"
    if n_workers is not None:
        n_workers = index(n_workers)
        if n_workers <= 0:
            raise ValueError("n_workers must be greater than 0")
    if not prob or k > num_v:
        return eg.Hypergraph(num_v)

    # Unranking costs up to k binary searches per selected edge.
    sparse = prob * k * num_v.bit_length() < 1
    if sparse:
        candidates = range(math.comb(num_v, k))
        sample = partial(_sample_gnp_ranks, num_v=num_v, k=k, prob=prob)
    else:
        candidates = combinations(range(num_v), k)
        sample = partial(uniform_hypergraph_Gnp_parallel, prob=prob)
    if n_workers is None:
        return eg.Hypergraph(num_v, e_list=sample(candidates))

    from multiprocessing import Pool

    if sparse:
        batches = split_edges(candidates, n_workers)
        n_workers = len(batches)
    else:
        total = math.comb(num_v, k)
        n_workers = min(n_workers, total)
        size = min(4096, (total + n_workers - 1) // n_workers)
        batches = iter(lambda: tuple(islice(candidates, size)), ())
    H = eg.Hypergraph(num_v)
    with Pool(n_workers) as pool:
        for edges in pool.imap(sample, batches):
            H.add_hyperedges(edges)
    return H


def _sample_edge_ids(labels, sizes, scale, rng):
    """Sample incidences in decreasing size order, skipping rejected runs."""
    if not labels or scale <= 0:
        return
    j = 0
    p = min(scale * sizes[labels[0]], 1)
    while j < len(labels) and p > 0:
        if p < 1:
            r = rng.random()
            if not r:
                break
            j += math.floor(math.log(r) / math.log1p(-p))
            if j >= len(labels):
                break
        label = labels[j]
        q = min(scale * sizes[label], 1)
        if rng.random() < q / p:
            yield label
        p = q
        j += 1


def _from_edge_columns(num_v, edges):
    """Keep each sampled column in order, even when memberships coincide."""
    H = eg.Hypergraph(num_v)
    group = "main"
    batch = {}
    for edge in edges:
        key = tuple(sorted(edge))
        # Hypergraph merges identical edges within a group.
        if key in batch:
            H.add_hyperedges(list(batch), group_name=group)
            batch.clear()
            group = f"repeat_{H.num_groups}"
        batch[key] = None
    if batch:
        H.add_hyperedges(list(batch), group_name=group)
    return H


def dcsbm_hypergraph(k1, k2, g1, g2, omega, seed=None):
    """A function to generate a Degree-Corrected Stochastic Block Model
    (DCSBM) hypergraph.

    Parameters
    ----------
    k1 : dict
        This is a dictionary where the keys are node ids
        and the values are node degrees.
    k2 : dict
        This is a dictionary where the keys are edge ids
        and the values are edge sizes.
    g1 : dict
        This a dictionary where the keys are node ids
        and the values are the group ids to which the node belongs.
        The keys must match the keys of k1.
    g2 : dict
        This a dictionary where the keys are edge ids
        and the values are the group ids to which the edge belongs.
        The keys must match the keys of k2.
    omega : 2D array or nested list
        This is a matrix with entries which specify the number of edges
        between a given node community and edge community.
        The number of rows must match the number of node communities
        and the number of columns must match the number of edge
        communities.
    seed : int or None (default)
        Seed for the random number generator.

    Returns
    -------
    Hypergraph

    Warns
    -----
    warnings.warn
        If the sums of the edge sizes and node degrees are not equal, the
        algorithm still runs, but raises a warning.
        Also if the sum of the omega matrix does not match the sum of degrees,
        a warning is raised.

    Notes
    -----
    The sums of k1 and k2 should be the same. If they are not the same, this function
    returns a warning but still runs. The sum of k1 (and k2) and omega should be the
    same. If they are not the same, this function returns a warning but still runs and
    the number of entries in the incidence matrix is determined by the omega matrix.
    Nonempty edge IDs retain their input order and separate incidence columns,
    even if their sampled memberships coincide.

    References
    ----------
    Implemented by Mirah Shi in HyperNetX and described for bipartite networks by
    Larremore et al. in https://doi.org/10.1103/PhysRevE.90.012805

    Examples
    --------
    >>> import easygraph as eg; import random; import numpy as np
    >>> n = 50
    >>> k1 = {i : random.randint(1, n) for i in range(n)}
    >>> k2 = {i : sorted(k1.values())[i] for i in range(n)}
    >>> g1 = {i : random.choice([0, 1]) for i in range(n)}
    >>> g2 = {i : random.choice([0, 1]) for i in range(n)}
    >>> omega = np.array([[n//2, 10], [10, n//2]])
    >>> H = eg.dcsbm_hypergraph(k1, k2, g1, g2, omega)

    """
    rng = random if seed is None else random.Random(seed)
    if isinstance(omega, (list, tuple)):
        omega = np.asarray(omega)

    # sort dictionary by degree in decreasing order
    node_labels = [n for n, _ in sorted(k1.items(), key=lambda d: d[1], reverse=True)]
    edge_labels = [m for m, _ in sorted(k2.items(), key=lambda d: d[1], reverse=True)]

    # Verify that the sum of node and edge degrees and the sum of node degrees and the
    # sum of community connection matrix differ by less than a single edge.
    if abs(sum(k1.values()) - sum(k2.values())) > 1:
        warnings.warn(
            "The sum of the degree sequence does not match the sum of the size sequence"
        )

    if abs(sum(k1.values()) - np.sum(omega)) > 1:
        warnings.warn(
            "The sum of the degree sequence does not "
            "match the entries in the omega matrix"
        )

    # get indices for each community
    community1_nodes = defaultdict(list)
    for label in node_labels:
        group = g1[label]
        community1_nodes[group].append(label)

    community2_nodes = defaultdict(list)
    for label in edge_labels:
        group = g2[label]
        community2_nodes[group].append(label)

    kappa1 = defaultdict(lambda: 0)
    kappa2 = defaultdict(lambda: 0)
    for id, g in g1.items():
        kappa1[g] += k1[id]
    for id, g in g2.items():
        kappa2[g] += k2[id]

    members = defaultdict(list)
    for group1, nodes in community1_nodes.items():
        for group2, labels in community2_nodes.items():
            total = kappa1[group1] * kappa2[group2]
            if not total:
                continue
            group_constant = omega[group1, group2] / total
            for u in nodes:
                for v in _sample_edge_ids(labels, k2, k1[u] * group_constant, rng):
                    members[v].append(u)

    return _from_edge_columns(len(k1), (members[v] for v in k2 if v in members))


def watts_strogatz_hypergraph(n, d, k, l, p, seed=None):
    """Rewire ring lattice edges, keeping their smallest vertex fixed.

    Parameters
    ----------
    n : int
    The number of nodes
    d : int
        Edge size
    k: int
        Number of edges of which a node is a part. Should be a multiple of 2.
    l: int
        Overlap between edges
    p  : float
        The probability of rewiring each edge
    seed : int or None
        Seed for the random number generator.

    Returns
    -------
    Hypergraph
        Each rewired edge has d distinct vertices. Coincident edges remain
        separate columns.
    """
    H = ring_lattice(n, d, k, l)
    if not p:
        return H
    # Keep np.random.seed effective. Generator.choice can sample small
    # subsets without permuting all n vertices for every edge.
    if seed is None:
        seed = np.random.randint(2**31)
    rng = np.random.default_rng(seed)
    kept, rewired = [], []
    for e in H.e[0]:
        if rng.random() < p:
            node = min(e)
            # Leave a gap for the fixed endpoint in the sampled vertex IDs.
            neighbors = rng.choice(n - 1, size=d - 1, replace=False)
            neighbors += neighbors >= node
            rewired.append((node, *neighbors))
        else:
            kept.append(e)
    return _from_edge_columns(n, chain(kept, rewired))


def chung_lu_hypergraph(k1, k2, seed=None):
    """A function to generate a Chung-Lu hypergraph

    Parameters
    ----------
    k1 : dict
        Dict where the keys are node ids
        and the values are node degrees.
    k2 : dict
        dict where the keys are edge ids
        and the values are edge sizes.
    seed : integer or None (default)
            The seed for the random number generator.

    Returns
    -------
    Hypergraph object
        The generated hypergraph

    Warns
    -----
    warnings.warn
        If the sums of the edge sizes and node degrees are not equal, the
        algorithm still runs, but raises a warning.

    Notes
    -----
    The sums of k1 and k2 should be the same. If they are not the same,
    this function returns a warning but still runs.
    Nonempty edge IDs retain their input order and separate incidence columns,
    even if their sampled memberships coincide.

    References
    ----------
    Implemented by Mirah Shi in HyperNetX and described for
    bipartite networks by Aksoy et al. in https://doi.org/10.1093/comnet/cnx001

    Example
    -------
    >>> import easygraph as eg
    >>> import random
    >>> n = 100
    >>> k1 = {i : random.randint(1, 100) for i in range(n)}
    >>> k2 = {i : sorted(k1.values())[i] for i in range(n)}
    >>> H = eg.chung_lu_hypergraph(k1, k2)

    """
    rng = random if seed is None else random.Random(seed)

    # sort dictionary by degree in decreasing order
    node_labels = [n for n, _ in sorted(k1.items(), key=lambda d: d[1], reverse=True)]
    edge_labels = [m for m, _ in sorted(k2.items(), key=lambda d: d[1], reverse=True)]

    if sum(k1.values()) != sum(k2.values()):
        warnings.warn(
            "The sum of the degree sequence does not match the sum of the size sequence"
        )

    S = sum(k1.values())

    members = defaultdict(list)
    if S:
        for u in node_labels:
            for v in _sample_edge_ids(edge_labels, k2, k1[u] / S, rng):
                members[v].append(u)
    return _from_edge_columns(len(k1), (members[v] for v in k2 if v in members))


def random_hypergraph(N, ps, order=None, seed=None):
    """Generates a random hypergraph

    Generate N nodes, and connect any d+1 nodes
    by a hyperedge with probability ps[d-1].

    Parameters
    ----------
    N : int
        Number of nodes
    ps : list of float
        List of probabilities (between 0 and 1) to create a
        hyperedge at each order d between any d+1 nodes. For example,
        ps[0] is the wiring probability of any edge (2 nodes), ps[1]
        of any triangles (3 nodes).
    order: int of None (default)
        If None, ignore. If int, generates a uniform hypergraph with edges
        of order `order` (ps must have only one element).
    seed : integer or None (default)
            Seed for the random number generator.

    Returns
    -------
    Hypergraph object
        The generated hypergraph

    References
    ----------
    Described as 'random hypergraph' by M. Dewar et al. in https://arxiv.org/abs/1703.07686

    Example
    -------
    >>> import easygraph as eg
    >>> H = eg.random_hypergraph(50, [0.1, 0.01])

    """
    if seed is not None:
        np.random.seed(seed)

    if order is not None:
        if len(ps) != 1:
            raise EasyGraphError("ps must contain a single element if order is an int")

    if (np.any(np.array(ps) < 0)) or (np.any(np.array(ps) > 1)):
        raise EasyGraphError("All elements of ps must be between 0 and 1 included.")

    nodes = range(N)
    hyperedges = []

    for i, p in enumerate(ps):
        if order is not None:
            d = order
        else:
            d = i + 1  # order, ps[0] is prob of edges (d=1)

        potential_edges = combinations(nodes, d + 1)
        n_comb = comb(N, d + 1, exact=True)
        mask = np.random.random(size=n_comb) <= p  # True if edge to keep

        edges_to_add = [e for e, val in zip(potential_edges, mask) if val]

        hyperedges += edges_to_add

    H = eg.Hypergraph(num_v=N)
    H.add_hyperedges(hyperedges)

    return H
