import numpy as np

import easygraph as eg

from easygraph.utils import *


__all__ = ["NOBE", "NOBE_GA"]


@not_implemented_for("multigraph")
def NOBE(G, K):
    """Graph embedding via NOBE[1].

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph
        Edge weights and directions are ignored. Reciprocal edges count once.

    K : int
        Embedding dimension k

    Returns
    -------
    Y : numpy.ndarray
        One embedding per row in G.nodes order. Isolates have zero rows.
        If K equals the augmented arc count, the last column is zero.

    Examples
    --------
    >>> NOBE(G,K=15)

    References
    ----------
    .. [1] https://www.researchgate.net/publication/325004496_On_Spectral_Graph_Embedding_A_Non-Backtracking_Perspective_and_Graph_Approximation

    """
    if K == 0:
        return np.zeros((len(G), 0), dtype=complex)
    index = {node: i for i, node in enumerate(G.nodes)}
    LG = graph_to_d_atleast2(G)
    P, pair = Transition(LG, sparse=True)
    if not pair:
        return np.zeros((len(G), K), dtype=complex)
    V = eigs_nodes(P, K)
    return embedding(V, pair, K, len(G), index, G)


@not_implemented_for("multigraph")
def NOBE_GA(G, K):
    """Graph embedding via NOBE-GA[1].

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph
        Edge weights and directions are ignored. Reciprocal edges count once.

    K : int
        Embedding dimension k

    Returns
    -------
    Y : numpy.ndarray
        One embedding per row in G.nodes order.
        If K equals twice the node count, the last column is zero.

    Examples
    --------
    >>> NOBE_GA(G,K=15)

    References
    ----------
    .. [1] https://www.researchgate.net/publication/325004496_On_Spectral_Graph_Embedding_A_Non-Backtracking_Perspective_and_Graph_Approximation

    """
    N = len(G)
    if K == 0 or not N:
        return np.zeros((N, K), dtype=complex)
    from scipy import sparse

    nodes = G.nodes
    if G.is_directed():
        G = eg.Graph(G)
    degree = G.degree(weight=None)
    # Right multiplication by (D-I)^-1 (I-D^-1) scales each column by
    # 1/d for d > 1. Leaves and isolates have no non-backtracking step.
    scale = [0.5 / degree[u] if degree[u] > 1 else 0.0 for u in nodes]
    adj = eg.to_scipy_sparse_matrix(G, nodelist=nodes, weight=None)
    M_D = adj @ sparse.diags(scale)
    cross = sparse.eye(N) * 0.5
    T_ua = sparse.bmat([[M_D, cross], [cross, M_D]], format="csr")
    return _leading_vectors(T_ua, K)[:N]


def graph_to_d_atleast2(G):
    LG = eg.Graph(G) if G.is_directed() else G.copy()
    new_node = len(G)
    degree = LG.degree(weight=None)
    for u in G.nodes:
        if degree[u] == 1:
            # Labels increase monotonically, so only original nodes can collide.
            while new_node in degree:
                new_node += 1
            v = next(iter(G.all_neighbors(u)))
            LG.add_edge(u, new_node)
            LG.add_edge(new_node, v)
            new_node += 1
    return LG


def Transition(LG, *, sparse=False):
    from scipy.sparse import csr_matrix

    LLG = eg.DiGraph()
    for u, v, _ in LG.edges:
        LLG.add_edge(u, v)
        LLG.add_edge(v, u)
    pair = [[u, v] for u, v, _ in LLG.edges]
    index = {(u, v): i for i, (u, v) in enumerate(pair)}
    columns, indptr = [], [0]
    for u, v in pair:
        columns.extend(index[v, w] for w in LLG.neighbors(v) if w != u)
        indptr.append(len(columns))
    counts = np.diff(indptr)
    data = np.repeat(1.0 / np.maximum(counts, 1), counts)
    P = csr_matrix((data, columns, indptr), shape=(len(pair), len(pair)))
    return (P if sparse else P.toarray()), pair


def _leading_vectors(matrix, K, *, laplacian=False):
    from scipy import linalg
    from scipy.sparse import issparse
    from scipy.sparse import linalg as sparse_linalg

    n = matrix.shape[0]
    if not 0 <= K <= n:
        raise ValueError("K must be between 0 and the matrix size")
    # ARPACK cannot select the entire spectrum. A full symmetric solve also
    # avoids losing repeated modes on tiny Laplacians (at most 32 KiB).
    if K + 1 >= n - 1 or (laplacian and n <= 64):
        solve = linalg.eigh if laplacian else linalg.eig
        values, vectors = solve(matrix.toarray() if issparse(matrix) else matrix)
    else:
        start = np.random.default_rng(0).standard_normal(n)
        # Request an extra pair of modes for ties at the cutoff on rings.
        count = min(K + 3, n - 2)
        if laplacian:
            values, vectors = sparse_linalg.eigsh(matrix, count, which="SA", v0=start)
        else:
            values, vectors = sparse_linalg.eigs(matrix, count, which="LR", v0=start)
    # Skip just one leading direction, even when its eigenvalue is repeated.
    order = np.argsort(values.real if laplacian else -values.real, kind="stable")
    result = vectors[:, order[1 : K + 1]]
    if result.shape[1] < K:
        # Preserve the requested width when only n - 1 directions remain.
        result = np.column_stack((result, np.zeros(n)))
    return result


def eigs_nodes(P, K):
    from scipy import sparse

    P = sparse.csr_matrix(P)
    L = sparse.eye(P.shape[0]) - (P + P.T) * 0.5
    return _leading_vectors(L, K, laplacian=True)


def embedding(V, pair, K, N, dict, G):
    Y = np.zeros([N, K], dtype=complex)
    for idx, (_, u) in enumerate(pair):
        if u in dict:
            Y[dict[u]] += V[idx]
    return Y
