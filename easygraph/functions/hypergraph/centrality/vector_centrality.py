import easygraph as eg

from easygraph.exception import EasyGraphError


__all__ = ["vector_centrality"]


def vector_centrality(H):
    """The vector centrality of nodes in the line graph of the hypergraph.

    Parameters
    ----------
    H : eg.Hypergraph


    Returns
    -------
    dict
        Centrality, where keys are node IDs and values are lists of centralities.

    References
    ----------
    "Vector centrality in hypergraphs", K. Kovalenko, M. Romance, E. Vasilyeva,
    D. Aleja, R. Criado, D. Musatov, A.M. Raigorodskii, J. Flores, I. Samoylenko,
    K. Alfaro-Bittner, M. Perc, S. Boccaletti,
    https://doi.org/10.1016/j.chaos.2022.112397

    """

    # If the hypergraph is empty, then return an empty dictionary
    if H.num_v == 0:
        return dict()

    edges = H.e[0]
    if not edges:
        return {node: [] for node in H.v}

    LG = H.get_linegraph()
    if not eg.is_connected(LG):
        raise EasyGraphError("This method is not defined for disconnected hypergraphs.")
    LGcent = eigenvector_centrality(LG)

    D = max(map(len, edges))
    vc = {node: [0.0] * (D - 1) for node in H.v}
    # Identical memberships in different groups have distinct line graph IDs.
    for index, edge in enumerate(edges):
        k = len(edge)
        if k >= 2:
            contribution = LGcent[index] / k
            for node in edge:
                vc[node][k - 2] += contribution

    return vc


def eigenvector_centrality(G, max_iter=1000, tol=1.0e-6):
    nodes = list(G.nodes)
    x = {v: 1.0 for v in nodes}

    for _ in range(max_iter):
        # A + I has the same eigenvectors and breaks bipartite oscillation.
        x_new = x.copy()
        for v in G:
            for nbr in G.neighbors(v):
                x_new[v] += x[nbr]

        # Normalize
        norm = sum(v**2 for v in x_new.values()) ** 0.5
        if norm == 0:
            return x_new
        x_new = {k: v / norm for k, v in x_new.items()}

        # Check convergence
        if all(abs(x_new[v] - x[v]) < tol for v in nodes):
            return x_new
        x = x_new
    raise EasyGraphError(
        f"Eigenvector centrality failed to converge in {max_iter} iterations"
    )
