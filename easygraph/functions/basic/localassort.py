import numpy as np

import easygraph as eg


__all__ = [
    "localAssort",
]


def localAssort(
    edgelist, node_attr, pr=np.arange(0.0, 1.0, 0.1), undir=True, missingValue=-1
):
    """Calculate the multiscale assortativity.
    Node indices must start at 0. Categories can be arbitrary hashable labels.
    A score is NaN when no comparable edges are reachable or its global
    normalization is zero. Confidence is zero for a node without evidence.

    Parameters
    ----------
    edgelist : array_like
        the network represented as an edge list,
        i.e., a E x 2 array of node pairs
    node_attr : array_like
        n length array of node attribute values
    pr : array, optional
        Walk probabilities in [0, 1], default 0 through 0.9 in steps of 0.1.
        The integrated estimate uses up to 1000 steps independently of pr.
    undir : bool, optional
        indicate if network is undirected (default: True)
    missingValue : int, optional
        token to indicate missing attribute values (default: -1)
    Returns
    -------
    assortM : array_like
        n x len(pr) array of local assortativities, each column corresponds to
        a value of the input restart probabilities, pr. Note if only number of
        restart probabilties is greater than one (i.e., len(pr) > 1).
    assortT : array_like
        n length array of multiscale assortativities
    Z : array_like
        Length-n array of unnormalized observed mass (Appendix F of [1]_).

    References
    ----------
    For full details see [1]_
    .. [1] Peel, L., Delvenne, J. C., & Lambiotte, R. (2018). "Multiscale
        mixing patterns in networks.' PNAS, 115(16), 4057-4062.
    """
    import scipy.sparse as sparse

    attrs = np.asarray(node_attr, dtype=object)
    pr = np.asarray(pr, dtype=float)
    if attrs.ndim != 1:
        raise ValueError("Provide one attribute per node, in node index order.")
    if pr.ndim != 1 or not pr.size or not np.all((0 <= pr) & (pr <= 1)):
        raise ValueError("Provide at least one walk probability between 0 and 1.")

    n = len(attrs)
    scales = np.full((n, len(pr)), np.nan) if len(pr) > 1 else None
    total = np.full(n, np.nan)
    confidence = np.zeros(n)
    adjacency, degree = createA(edgelist, n, undir)
    if not adjacency.nnz:
        return scales, total, confidence

    # Attribute values are labels, not column numbers.
    labels = {}
    categories = np.array(
        [-1 if x == missingValue else labels.setdefault(x, len(labels)) for x in attrs],
        dtype=np.intp,
    )
    arcs = adjacency.tocoo()
    known = (categories[arcs.row] >= 0) & (categories[arcs.col] >= 0)
    if not known.any():
        return scales, total, confidence

    src = arcs.row[known]
    head, tail = categories[src], categories[arcs.col[known]]
    weights = arcs.data[known].astype(float, copy=False)
    outgoing = np.bincount(head, weights, minlength=len(labels))
    incoming = np.bincount(tail, weights, minlength=len(labels))
    expected = (outgoing @ incoming) / weights.sum() ** 2

    # Only the trace and the total of each local mixing matrix are needed.
    # Accumulate both contributions by source once, even for many classes.
    inverse = np.divide(1.0, degree, out=np.zeros(n), where=degree != 0)
    transition = sparse.diags(inverse) @ adjacency
    mass = np.bincount(src, weights, minlength=n) * inverse
    same = np.bincount(src, weights * (head == tail), minlength=n) * inverse

    # Walk two columns (same category and observed mass) backwards
    # through the transition matrix. This computes every starting node's
    # weighted sums without constructing a rank vector per starting node.
    features = np.column_stack((same, mass))
    ranks, integrated, _ = _mix(
        transition, features, pr if scales is not None else pr[:0]
    )
    confidence = integrated[:, 1].clip(0, 1)
    if expected >= 1:
        return scales, total, confidence

    def normalize(agreement, support, output):
        np.divide(agreement, support, out=output, where=support > 0)
        output -= expected
        output /= 1 - expected

    normalize(integrated[:, 0], confidence, total)
    if scales is not None:
        normalize(ranks[:, 0], ranks[:, 1], scales)
    return scales, total, confidence


def createA(E, n, undir=True):
    """Create adjacency matrix and degree sequence."""
    if undir:
        G = eg.Graph()
    else:
        G = eg.DiGraph()
    G.add_nodes_from(range(n))

    for edge in E:
        if not hasattr(edge, "__len__") or len(edge) < 2:
            raise ValueError("Each edge needs a source and a target index.")
        G.add_edge(edge[0], edge[1])

    if len(G) != n:
        raise ValueError("Each endpoint must index a row of node_attr, starting at 0.")
    if not n:
        from scipy.sparse import csr_matrix

        return csr_matrix((0, 0)), np.empty(0)
    A = eg.to_scipy_sparse_matrix(G)

    degree = np.array(A.sum(1)).flatten()

    return A, degree


@np.errstate(under="ignore")  # Damped walks can have vanishingly small tails.
def _mix(transition, values, alphas, limit=1000):
    """Apply the walk series to every input column with one sparse product per step."""
    # Make the walk lazy to converge on cycles. Replacing P by (I+P)/2
    # preserves (1-a)(I-aP)^-1 when the new probability is b=2a/(1+a).
    beta = 2 * alphas / (1 + alphas)
    # TotalRank still integrates over a, not b. Expanding da/db = 2/(2-b)^2
    # gives the moments integral b**k da. The omitted tail is below 2**-58.
    k = np.arange(limit + 1, dtype=float)
    moments = sum((j + 1) / (2.0 ** (j + 1) * (k + j + 1)) for j in range(64))
    integrated = np.zeros_like(values)
    ranks = np.zeros(values.shape + (len(beta),))
    powers = np.ones_like(beta)
    for step in range(1, limit + 1):
        integrated += (moments[step - 1] - moments[step]) * values
        if powers.size:
            ranks += values[..., None] * (powers * (1 - beta))
            powers *= beta
        previous = values
        values = (previous + transition @ previous) * 0.5
        if np.max(np.abs(values - previous)) <= 1e-13:
            break
    else:
        if powers.size and powers.max() > 1e-6:
            import warnings

            warnings.warn(
                "Walk probabilities near 1 may need more iterations. "
                "Use a smaller maximum probability for a tighter estimate.",
                stacklevel=3,
            )
    # Put the remaining mass on the final iterate, keeping weights nonnegative.
    integrated += moments[step] * values
    ranks += values[..., None] * powers
    return ranks, integrated, step


def calculateRWRrange(W, i, alphas, n, maxIter=1000):
    """
    Calculate the personalised TotalRank and personalised PageRank vectors.
    Parameters
    ----------
    W : array_like
        transition matrix (row normalised adjacency matrix)
    i : int
        index of the personalisation node
    alphas : array_like
        array of (1 - restart probabilties)
    n : int
        number of nodes in the network
    maxIter : int, optional
        maximum number of interations (default: 1000)
    Returns
    -------
    pPageRank_all : array_like
        personalised PageRank for all input alpha values (only calculated if
        more than one alpha given as input, i.e., len(alphas) > 1)
    pTotalRank : array_like
        personalised TotalRank (personalised PageRank with alpha integrated
        out)

    it : int
        number of iterations
    References
    ----------
    See [2]_ and [3]_ for further details.
    .. [2] Boldi, P. (2005). "TotalRank: Ranking without damping." In Special
        interest tracks and posters of the 14th international conference on
        World Wide Web (pp. 898-899).
    .. [3] Boldi, P., Santini, M., & Vigna, S. (2007). "A deeper investigation
        of PageRank as a function of the damping factor." In Dagstuhl Seminar
        Proceedings. Schloss Dagstuhl-Leibniz-Zentrum für Informatik.
    """
    if not 0 <= i < n or maxIter < 1:
        raise ValueError(
            "Provide a valid starting index and a positive iteration limit."
        )
    start = np.zeros(n)
    start[i] = 1.0
    return _mix(W.T, start, np.asarray(alphas, dtype=float), maxIter)
