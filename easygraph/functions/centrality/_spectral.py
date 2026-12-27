"""Sparse adjacency shared by Katz and eigenvector centrality."""


def incoming_matrix(nodes, rows, weight=None):
    """Put each edge u -> v at (v, u) in the caller's node order."""
    import numpy as np

    from scipy.sparse import csr_matrix

    n = len(nodes)
    index = dict(zip(nodes, range(n)))
    targets, sources, values = [], [], []
    for i, u in enumerate(nodes):
        for v, attrs in rows[u].items():
            if v in index:
                targets.append(index[v])
                sources.append(i)
                if weight is not None:
                    values.append(attrs.get(weight, 1))
    if weight is None:
        values = np.ones(len(targets))
    return csr_matrix((values, (targets, sources)), shape=(n, n), dtype=float)
