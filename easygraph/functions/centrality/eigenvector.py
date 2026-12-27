from easygraph.exception import EasyGraphError
from easygraph.exception import EasyGraphPointlessConcept
from easygraph.utils.decorators import not_implemented_for

from ._spectral import incoming_matrix


__all__ = ["eigenvector_centrality"]


@not_implemented_for("multigraph")
def eigenvector_centrality(G, max_iter=100, tol=1.0e-6, nstart=None, weight=None):
    """Calculate eigenvector centrality for nodes in the graph

    Eigenvector centrality is based on the idea that a node's importance
    depends on the importance of its neighboring nodes.
    Specifically, a node's centrality is proportional to the sum of
    centrality values of its predecessors on a directed graph.

    Parameters
    ----------
    G : graph object
        An undirected or directed graph

    max_iter : int, optional (default=100)
        Maximum number of iterations for the power method

    tol : float, optional (default=1.0e-6)
        Power iteration stops when the L2 distance between consecutive
        unit vectors is less than this value.

    nstart : dictionary, optional (default=None)
        Dictionary mapping nodes to initial centrality values.
        Unspecified nodes start at 1.

    weight : string or None, optional (default=None)
        Name of the edge attribute to be used as edge weight
        If None, all edges are considered to have weight 1

    Returns
    -------
    centrality : dictionary
        Dictionary mapping nodes to their eigenvector centrality values

    Raises
    ------
    EasyGraphPointlessConcept
        When the graph has fewer than two nodes

    EasyGraphError
        When iteration fails to converge or reaches a zero product on a
        graph with a cycle of nonzero edges.

    Notes
    -----
    With nstart, use power iteration. Otherwise the Python solver uses
    ARPACK, or a dense eigensolver for two nodes. The native solver uses
    power iteration and, without nstart, damps oscillations and verifies
    the candidate with another matrix product.

    Isolates score zero. Opposite edge weights can cancel without making
    a node isolated. With negative weights a nonnegative dominant vector
    need not exist and power iteration may fail to converge. A nonzero
    result has unit L2 norm.
    """
    if len(G) == 0:
        raise EasyGraphPointlessConcept("cannot compute centrality for the null graph")

    if len(G) == 1:
        raise EasyGraphPointlessConcept(
            "cannot compute eigenvector centrality for a single node graph"
        )

    use_native = getattr(G, "cflag", False)
    if use_native and nstart is not None:
        # Older extensions use 1/n for missing entries even in graph order.
        if len(nstart) != len(G) or any(u not in nstart for u in G):
            nstart = {u: nstart.get(u, 1.0) for u in G}
        # A start with zeros or cancellation can miss a whole cycle.
        # Older extensions can silently accept the resulting zero product.
        use_native = min(nstart.values()) > 0
    if use_native:
        from warnings import warn

        import cpp_easygraph

        native = getattr(cpp_easygraph, "cpp_eigenvector_centrality", None)
        if native is None:
            reason = "cpp_eigenvector_centrality is unavailable"
        else:
            # The direct extension entry historically defaults to "weight".
            result = native(G, max_iter=max_iter, tol=tol, nstart=nstart, weight=weight)
            if list(result) == list(G):
                return result
            # Older extensions used hash order for both nstart and output.
            # Relabeling the result alone cannot repair the initial vector.
            reason = "Native eigenvector labels do not follow CSR order"
        warn(f"{reason}. Using Python.", stacklevel=2)

    import numpy as np

    from scipy.linalg import norm
    from scipy.sparse import linalg

    nodes = list(G.nodes)
    A = incoming_matrix(nodes, G, weight)
    A.eliminate_zeros()
    if not A.nnz:
        return dict.fromkeys(nodes, 0.0)
    # Exclude isolates without introducing artificial eigenvalues.
    active = (A.getnnz(axis=1) != 0) | (A.getnnz(axis=0) != 0)
    if not active.all():
        A = A[active][:, active]
    failure = f"Eigenvector calculation did not converge in {max_iter} iterations"
    if nstart is not None:
        v = np.array([nstart.get(u, 1.0) for u in nodes], dtype=float)[active]
        length = norm(v)
        if not length:
            raise EasyGraphError("Initial vector is zero on all non-isolated nodes")
        v /= length
        for _ in range(max_iter):
            previous = v
            v = A @ previous
            length = norm(v)
            if not length:
                # On a DAG all eigenvalues are zero. A cycle can instead
                # leave a nonzero dominant mode untouched by this start.
                from scipy.sparse.csgraph import connected_components

                if (
                    A.diagonal().any()
                    or connected_components(A, connection="strong", return_labels=False)
                    < A.shape[0]
                ):
                    raise EasyGraphError(
                        "Eigenvector calculation did not converge (zero product)"
                    )
                v = previous
                break
            v /= length
            if norm(v - previous) < tol:
                break
        else:
            raise EasyGraphError(failure)
    elif A.shape[0] <= 2:
        # ARPACK requires k < N - 1 for nonsymmetric sparse matrices.
        values, vectors = np.linalg.eig(A.toarray())
        v = vectors[:, values.real.argmax()].real
    else:
        try:
            _, vectors = linalg.eigs(A, k=1, which="LR", maxiter=max_iter, tol=tol)
        except linalg.ArpackNoConvergence as exc:
            raise EasyGraphError(failure) from exc
        v = vectors[:, 0].real

    if v.sum() < 0:
        v = -v
    scores = np.zeros(len(nodes))
    scores[active] = v / norm(v)
    return dict(zip(nodes, scores.tolist()))
