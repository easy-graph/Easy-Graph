"""Generate random uniform hypergraphs."""
import itertools
import math
import operator
import random
import sys
import warnings

from collections import Counter

import numpy as np

import easygraph as eg

from easygraph.utils.exception import EasyGraphError


__all__ = [
    "uniform_hypergraph_configuration_model",
    "uniform_HSBM",
    "uniform_HPPM",
    "uniform_erdos_renyi_hypergraph",
    "uniform_hypergraph_Gnm",
]


def split_num_e(num_e, worker):
    group_size, remainder = divmod(num_e, worker)
    return [group_size + (i < remainder) for i in range(worker)]


def _check_gnm_capacity(num_e, num_v, k):
    if not 2 <= k <= num_v:
        raise ValueError("k must be between 2 and num_v")
    if not 0 <= num_e <= math.comb(num_v, k):
        raise ValueError("num_e exceeds the number of possible hyperedges")


def uniform_hypergraph_Gnm_parallel(num_e, num_v, k):
    _check_gnm_capacity(num_e, num_v, k)
    edges = set()
    while len(edges) < num_e:
        edges.add(tuple(sorted(random.sample(range(num_v), k))))
    return list(edges)


def uniform_hypergraph_Gnm(k: int, num_v: int, num_e: int, n_workers=None):
    r"""Return a random ``k``-uniform hypergraph with ``num_v`` vertices and ``num_e`` hyperedges.

    Args:
        ``k`` (``int``): The Number of vertices in each hyperedge.
        ``num_v`` (``int``): The Number of vertices.
        ``num_e`` (``int``): The Number of hyperedges.

    Examples:
        >>> import easygraph as eg
        >>> hg = eg.uniform_hypergraph_Gnm(3, 5, 4)
        >>> hg.e
        ([(0, 1, 2), (0, 1, 3), (0, 3, 4), (2, 3, 4)], [1.0, 1.0, 1.0, 1.0])
    """
    # similar to UniformRandomUniform in sagemath, https://doc.sagemath.org/html/en/reference/graphs/sage/graphs/hypergraph_generators.html

    num_e = operator.index(num_e)
    if num_e <= 0:
        raise ValueError("num_e must be greater than 0")
    if n_workers is None:
        edges = uniform_hypergraph_Gnm_parallel(num_e, num_v, k)
        return eg.Hypergraph(num_v=num_v, e_list=edges)

    from functools import partial
    from multiprocessing import Pool

    _check_gnm_capacity(num_e, num_v, k)
    if n_workers <= 0:
        raise ValueError("n_workers must be greater than 0")
    n_workers = min(n_workers, num_e)
    sample = partial(uniform_hypergraph_Gnm_parallel, num_v=num_v, k=k)
    edges = set()
    with Pool(n_workers) as pool:
        for batch in pool.imap(sample, split_num_e(num_e, n_workers)):
            edges.update(batch)
    # Different workers may have selected the same edge.
    while len(edges) < num_e:
        edges.add(tuple(sorted(random.sample(range(num_v), k))))
    return eg.Hypergraph(num_v=num_v, e_list=list(edges))


def uniform_hypergraph_configuration_model(k, m, seed=None):
    """
    A function to generate an m-uniform configuration model

    Parameters
    ----------
    k : dictionary
        This is a dictionary where the keys are node ids
        and the values are node degrees. The input is left unchanged.
    m : int
        specifies the hyperedge size
    seed : integer or None (default)
        The seed for the random number generator

    Returns
    -------
    Hypergraph object
        The generated hypergraph

    Warns
    -----
    warnings.warn
        If the sums of the degrees are not divisible by m, the
        algorithm still runs, but raises a warning and adds an
        additional connection to random nodes to satisfy this
        condition.

    Notes
    -----
    This algorithm normally creates multi-edges and loopy hyperedges.
    We remove the loopy hyperedges.

    References
    ----------
    "The effect of heterogeneity on hypergraph contagion models"
    by Nicholas W. Landry and Juan G. Restrepo
    https://doi.org/10.1063/5.0020034


    Example
    -------
    >>> import easygraph as eg
    >>> import random
    >>> n = 1000
    >>> m = 3
    >>> k = {1: 1, 2: 2, 3: 3, 4: 3}
    >>> H = eg.uniform_hypergraph_configuration_model(k, m)

    """
    if seed is not None:
        random.seed(seed)

    # Making sure we have the right number of stubs
    remainder = sum(k.values()) % m
    if remainder != 0:
        warnings.warn(
            "This degree sequence is not realizable. "
            "Increasing the degree of random nodes so that it is."
        )
        k = dict(k)
        random_ids = random.sample(list(k.keys()), int(round(m - remainder)))
        for id in random_ids:
            k[id] = k[id] + 1

    stubs = []
    # Creating the list to index through
    for id in k:
        stubs.extend([id] * int(k[id]))

    H = eg.Hypergraph(num_v=len(k))

    while len(stubs) != 0:
        u = random.sample(range(len(stubs)), m)
        edge = set()
        for index in u:
            edge.add(stubs[index])
        if len(edge) == m:
            H.add_hyperedges(list(edge))

        for index in sorted(u, reverse=True):
            del stubs[index]

    return H


def _at_least_one(p, trials):
    """Probability of at least one independent hit, including very small p."""
    if not 0 <= p <= 1:
        raise EasyGraphError("Entries of 'p' not in [0,1].")
    if p == 1 or trials == 1:
        return float(p)
    # exp(-40) is below half an ulp at one. At the other extreme,
    # -log(1-p) rounds to p, which can be smaller than a float.
    if p * trials >= 40:
        return 1.0
    if p < sys.float_info.epsilon / 2:
        return -math.expm1(-p * trials)
    return -math.expm1(trials * math.log1p(-p))


def uniform_HSBM(n, m, p, sizes, seed=None):
    """Create a uniform hypergraph stochastic block model (HSBM).

    Parameters
    ----------
    n : int
        The number of nodes
    m : int
        The hyperedge size
    p : m-dimensional numpy array
        Each unordered set of m distinct vertices is sampled independently.
        If all permutations of its community labels have the same entry,
        that entry is the edge probability. Otherwise each of the m! vertex
        orders gets an independent trial with its corresponding entry.
        One or more hits produce a single unit-weight edge.
    sizes : list or 1D numpy array
        The sizes of the community blocks in order
    seed : integer or None (default)
        The seed for the random number generator

    Returns
    -------
    Hypergraph
        The constructed SBM hypergraph

    Raises
    ------
    EasyGraphError
        - If the length of sizes and p do not match.
        - If p is not a tensor with every dimension equal
        - If p is not m-dimensional
        - If the entries of p are not in the range [0, 1]
        - If the sum of the vector of sizes does not equal the number of nodes.

    See Also
    --------
    uniform_HPPM

    References
    ----------
    Nicholas W. Landry and Juan G. Restrepo.
    "Polarization in hypergraphs with community structure."
    Preprint, 2023. https://doi.org/10.48550/arXiv.2302.13967
    """
    p = np.asarray(p)
    # Check if dimensions match
    if len(sizes) != np.size(p, axis=0):
        raise EasyGraphError("'sizes' and 'p' do not match.")
    if len(np.shape(p)) != m:
        raise EasyGraphError("The dimension of p does not match m")
    # Check that p has the same length over every dimension.
    if len(set(np.shape(p))) != 1:
        raise EasyGraphError("'p' must be a square tensor.")
    if not np.all((p >= 0) & (p <= 1)):
        raise EasyGraphError("Entries of 'p' not in [0,1].")
    sizes = [operator.index(size) for size in sizes]
    if any(size < 0 for size in sizes) or sum(sizes) != n:
        raise EasyGraphError("Sum of sizes does not match n")

    rng = np.random if seed is None else np.random.RandomState(seed)
    H = eg.Hypergraph(num_v=n)
    offsets = list(itertools.accumulate(sizes, initial=0))
    blocks = {}
    # Skip sparse zeros in NumPy, but avoid a large coordinate array for
    # dense tensors. Both iterators visit entries in C order.
    if np.count_nonzero(p) * m < p.size:
        entries = ((block, p[block]) for block in zip(*p.nonzero()))
    else:
        entries = np.ndenumerate(p)
    for block, prob in entries:
        if prob:
            key = tuple(sorted(block))
            first, count, hit = blocks.get(key, (prob, 0, 0.0))
            if first != prob:
                first = None
            blocks[key] = (first, count + 1, hit + (1 - hit) * float(prob))

    orders = math.factorial(m)
    for block, (prob, count, hit) in blocks.items():
        parts = [(offsets[i], sizes[i], k) for i, k in Counter(block).items()]
        # Each label order represents this many orders of distinct vertices.
        # Missing (zero) entries also break symmetry.
        repeats = math.prod(math.factorial(k) for _, _, k in parts)
        if prob is None or count * repeats != orders:
            prob = _at_least_one(hit, repeats)
        _sample_block(H, parts, prob, rng)
    return H


def uniform_HPPM(n, m, rho, k, epsilon, seed=None):
    """Construct the m-uniform hypergraph planted partition model (m-HPPM)

    Parameters
    ----------
    n : int > 0
        Number of nodes
    m : int > 0
        Hyperedge size
    rho : float between 0 and 1
        The first community has ``int(rho * n)`` nodes.
    k : float >= 0
        Degree scale for ordered trials. The finite graph's expected degree
        can differ from k.
    epsilon : float between 0 and 1
        Imbalance parameter
    seed : integer or None (default)
        The seed for the random number generator

    Returns
    -------
    Hypergraph
        The constructed m-HPPM hypergraph.

    Raises
    ------
    EasyGraphError
        - If rho is not between 0 and 1
        - If k is negative or an ordered probability exceeds one.
        - If epsilon is not between 0 and 1

    Notes
    -----
    Let ``p = k / (m * n**(m-1))`` and ``q = rho**m + (1-rho)**m``.
    Each order of m distinct vertices is tried independently with probability
    ``p_in = p * (1 + epsilon * (1/q - 1))`` within one community and
    ``p_out = p * (1 - epsilon)`` across communities. Merging all hits gives
    independent unit-weight edges with probabilities ``P_in`` and ``P_out``,
    where ``P = 1 - (1 - p)**factorial(m)`` for the respective trial probability.

    For a vertex in a community of size s, let ``a = comb(s-1, m-1)``.
    Its expected degree is ``a * P_in + (comb(n-1, m-1) - a) * P_out``.

    See Also
    --------
    uniform_HSBM

    References
    ----------
    Nicholas W. Landry and Juan G. Restrepo.
    "Polarization in hypergraphs with community structure."
    Preprint, 2023. https://doi.org/10.48550/arXiv.2302.13967
    """

    n, m = operator.index(n), operator.index(m)
    if n < 1 or m < 1:
        raise EasyGraphError("n and m must be positive.")
    if rho < 0 or rho > 1:
        raise EasyGraphError("The value of rho must be between 0 and 1")
    if k < 0:
        raise EasyGraphError("k must be non-negative")
    if epsilon < 0 or epsilon > 1:
        raise EasyGraphError("epsilon must be between 0 and 1")

    left = int(rho * n)
    right = n - left
    scale = m * n ** (m - 1)
    orders = math.factorial(m)
    if scale > sys.float_info.max or orders > sys.float_info.max:
        # Keep the tiny ordered probabilities until multiplication by m!.
        from fractions import Fraction

        rho = Fraction(float(rho))
        epsilon = Fraction(float(epsilon))
        k = Fraction(k if isinstance(k, int) else float(k))
    p = k / scale
    q = rho**m + (1 - rho) ** m
    p_in = _at_least_one((1 + (1 / q - 1) * epsilon) * p, orders)
    p_out = _at_least_one((1 - epsilon) * p, orders)

    # Visit feasible community counts in the same order as the symmetric HSBM.
    rng = np.random if seed is None else np.random.RandomState(seed)
    H = eg.Hypergraph(num_v=n)
    _sample_block(H, [(0, left, m)], p_in, rng)
    for i in range(min(m - 1, left), max(1, m - right) - 1, -1):
        _sample_block(H, [(0, left, i), (left, right, m - i)], p_out, rng)
    _sample_block(H, [(left, right, m)], p_in, rng)
    return H


def uniform_erdos_renyi_hypergraph(n, m, p, p_type="degree", seed=None):
    """Generate an m-uniform Erdős–Rényi hypergraph

    Each unordered set of `m` vertices is sampled independently. A vertex
    belongs to `comb(n - 1, m - 1)` possible edges.

    Parameters
    ----------
    n : int > 0
        Number of nodes
    m : int > 0
        Hyperedge size
    p : float or int >= 0
        Mean expected degree if p_type="degree" and
        probability of an m-hyperedge if p_type="prob"
    p_type : str
        "degree" or "prob", by default "degree"
    seed : integer or None (default)
        The seed for the random number generator

    Returns
    -------
    Hypergraph
        The Erdos Renyi hypergraph


    See Also
    --------
    random_hypergraph
    """
    if n < 1 or m < 1:
        raise EasyGraphError("n and m must be positive.")
    if p_type == "degree":
        capacity = math.comb(n - 1, m - 1)
        if not 0 <= p <= capacity:
            raise EasyGraphError(
                "Expected degree must be between 0 and comb(n-1, m-1)."
            )
    elif p_type == "prob":
        capacity = 1
        if not 0 <= p <= 1:
            raise EasyGraphError("Probability not in [0,1].")
    else:
        raise EasyGraphError("Invalid p_type!")

    H = eg.Hypergraph(num_v=n)
    rng = np.random if seed is None else np.random.RandomState(seed)
    _sample_block(H, [(0, n, m)], p, rng, capacity)
    return H


def _sample_block(H, parts, p, rng, scale=1):
    """Sample with probability p/scale over (offset, size, k) communities."""
    if not p:
        return
    counts = [math.comb(size, k) for _, size, k in parts]
    total = math.prod(counts)
    if not total:
        return
    if p == scale:
        pools = [
            itertools.combinations(range(start, start + size), k)
            for start, size, k in parts
        ]
        if len(pools) == 1:
            for edge in pools[0]:
                H.add_hyperedges(edge)
        else:
            for pieces in itertools.product(*pools):
                H.add_hyperedges(list(itertools.chain.from_iterable(pieces)))
        return

    ranks = _geometric_ranks(total, p, scale, rng)
    if total > 1 << 53:
        # Float gaps can lose low rank bits. Conditional on the number of
        # hits, all subsets of that size are equally likely. Draw full-width
        # ranks without replacement, rejecting out-of-range bit patterns.
        hits = sum(1 for _ in ranks)
        bits = (total - 1).bit_length()
        mask = (1 << bits) - 1
        selected = set()
        while len(selected) < hits:
            rank = int.from_bytes(rng.bytes((bits + 7) // 8), "little") & mask
            if rank < total:
                selected.add(rank)
        ranks = sorted(selected)
    for rank in ranks:
        edge = []
        for (start, size, k), count in zip(parts, counts):
            rank, local = divmod(rank, count)
            edge.extend(start + v for v in _index_to_edge(local, size, k))
        H.add_hyperedges(edge)


def _geometric_ranks(total, p, scale, rng):
    # A geometric gap is floor(Exp(1) / -log(1-q)). Both the gap and the
    # scale can exceed float range. For subnormal q the rate rounds to q.
    numerator, denominator = float(p).as_integer_ratio()
    denominator *= scale
    q = numerator / denominator
    if q >= sys.float_info.min:
        numerator, denominator = (-math.log1p(-q)).as_integer_ratio()
    index = 0
    while index < total:
        a, b = (-math.log1p(-rng.random())).as_integer_ratio()
        index += (a * denominator) // (b * numerator)
        if index >= total:
            break
        yield index
        index += 1


def _index_to_edge(index, n, m):
    """Unrank one m-subset in itertools.combinations order without a scan."""
    # Reflect the combination so its rank is a sum of binomial coefficients.
    rank = math.comb(n, m) - index - 1
    upper = n
    edge = []
    for k in range(m, 0, -1):
        lower = k - 1
        while upper - lower > 1:
            mid = (lower + upper) // 2
            if math.comb(mid, k) <= rank:
                lower = mid
            else:
                upper = mid
        edge.append(n - lower - 1)
        rank -= math.comb(lower, k)
        upper = lower
    return edge
