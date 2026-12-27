from easygraph.utils.decorators import hybrid
from easygraph.utils.decorators import not_implemented_for

from ._spectral import incoming_matrix


__all__ = ["katz_centrality"]


@not_implemented_for("multigraph")
@hybrid("cpp_katz_centrality")
def katz_centrality(G, alpha=0.1, beta=1.0, max_iter=1000, tol=1e-6, normalized=True):
    r"""
    Compute the Katz centrality for nodes in a graph.

    Count unweighted walks starting at each node, attenuated by their length.
    With adjacency rows indexed by source, the scores solve

    .. math::

        x = \alpha A x + \beta

    where:
        - \( A \) is the adjacency matrix of the graph,
        - \( \alpha \) is a scalar attenuation factor,
        - \( \beta \) is the bias vector (typically all ones),
        - and \( x \) is the resulting centrality vector.

    The algorithm runs an iterative fixed-point method until convergence.

    Parameters
    ----------
    G : easygraph.Graph
        An EasyGraph graph instance. Must be simple (non-multigraph).

    alpha : float, optional (default=0.1)
        Attenuation factor, must be smaller than the reciprocal of the largest
        eigenvalue of the adjacency matrix to ensure convergence.

    beta : float or dict, optional (default=1.0)
        Bias term. Can be a constant scalar applied to all nodes, or a dictionary
        mapping node IDs to values. Unspecified nodes receive 1.

    max_iter : int, optional (default=1000)
        Maximum number of iterations before the algorithm terminates.

    tol : float, optional (default=1e-6)
        Convergence tolerance. Iteration stops when the L1 norm of the difference
        between successive iterations is below this threshold.

    normalized : bool, optional (default=True)
        If True, the result vector will be normalized to unit norm (L2).

    Returns
    -------
    dict
        A dictionary mapping node IDs to Katz centrality scores.

    Raises
    ------
    RuntimeError
        If the algorithm fails to converge within `max_iter` iterations.

    Examples
    --------
    >>> import easygraph as eg
    >>> from easygraph import katz_centrality
    >>> G = eg.Graph()
    >>> G.add_edges_from([(0, 1), (1, 2), (2, 3)])
    >>> katz_centrality(G, alpha=0.05)
    {0: 0.487..., 1: 0.512..., 2: 0.512..., 3: 0.487...}
    """
    import numpy as np

    nodes = list(G.nodes)
    n = len(nodes)
    if not n:
        return {}
    A = incoming_matrix(nodes, G.adj).T
    # Attenuate before summing, but let opposite scores cancel before amplification.
    amplify = abs(alpha) > 1
    if not amplify:
        A.data *= alpha
    x = np.ones(n)
    if isinstance(beta, dict):
        b = np.array([beta.get(node, 1.0) for node in nodes], dtype=float)
    else:
        b = beta

    for _ in range(max_iter):
        previous = x
        x = A @ previous
        x = (alpha * x if amplify else x) + b
        # A step larger than float64 range exceeds any finite tolerance.
        with np.errstate(over="ignore"):
            if np.abs(x - previous).sum() < tol:
                break
    else:
        raise RuntimeError(
            f"Katz centrality failed to converge in {max_iter} iterations"
        )

    if normalized:
        scale = np.max(np.abs(x))
        if scale > 0:
            x /= scale
            x /= np.linalg.norm(x)

    return dict(zip(nodes, x.tolist()))
