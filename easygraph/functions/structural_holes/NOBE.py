import numpy as np

import easygraph as eg

from easygraph.utils import not_implemented_for


__all__ = ["NOBE_SH", "NOBE_GA_SH"]


@not_implemented_for("multigraph")
def NOBE_SH(G, K, topk):
    """detect SH spanners via NOBE[1].

    Parameters
    ----------
    G : easygraph.Graph
        An unweighted and undirected graph.

    K : int
        Embedding dimension k

    topk : int
        top - k structural hole spanners

    Returns
    -------
    SHS : list
        The top-k structural hole spanners.

    Examples
    --------
    >>> NOBE_SH(G,K=8,topk=5)

    References
    ----------
    .. [1] https://www.researchgate.net/publication/325004496_On_Spectral_Graph_Embedding_A_Non-Backtracking_Perspective_and_Graph_Approximation

    """
    return _spanners(G, K, topk, eg.graph_embedding.NOBE)


@not_implemented_for("multigraph")
def NOBE_GA_SH(G, K, topk):
    """detect SH spanners via NOBE-GA[1].

    Parameters
    ----------
    G : easygraph.Graph
        An unweighted and undirected graph.

    K : int
        Embedding dimension k

    topk : int
        top - k structural hole spanners

    Returns
    -------
    SHS : list
        The top-k structural hole spanners.

    Examples
    --------
    >>> NOBE_GA_SH(G,K=8,topk=5)

    References
    ----------
    .. [1] https://www.researchgate.net/publication/325004496_On_Spectral_Graph_Embedding_A_Non-Backtracking_Perspective_and_Graph_Approximation

    """
    return _spanners(G, K, topk, eg.NOBE_GA)


def _spanners(G, K, topk, embedding):
    from operator import index

    K, topk = index(K), index(topk)
    if K <= 0:
        raise ValueError("Embedding dimension K must be a positive integer.")
    if topk <= 0:
        raise ValueError("Parameter topk must be a positive integer.")
    if not len(G):
        raise ValueError(f"{embedding.__name__}_SH is not defined for an empty graph.")
    if K > len(G):
        raise ValueError("The number of clusters K cannot exceed the number of nodes.")
    try:
        from sklearn.cluster import KMeans
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
        raise ImportError(
            "NOBE spanner detection requires scikit-learn. "
            "Install it with python -m pip install scikit-learn."
        ) from exc

    vectors = embedding(G, K)
    if np.iscomplexobj(vectors):
        vectors = np.abs(vectors)
    labels = KMeans(n_clusters=K, random_state=0).fit(vectors).labels_
    groups = dict(zip(G.nodes, labels))
    clusters = {}
    for node, group in groups.items():
        clusters.setdefault(group, []).append(node)
    scores = RDS(groups, clusters, dict(zip(groups, vectors)), K)
    return sorted(scores, key=scores.__getitem__, reverse=True)[:topk]


def RDS(com, cluster, vector, K):
    rds = {}
    Uc = {}
    Rc = {}
    for i in cluster:
        sum_vec = np.zeros(K)
        for j in cluster[i]:
            sum_vec += vector[j]
        Uc[i] = sum_vec / len(cluster[i])
    for i in cluster:
        sum_dist = 0
        for j in cluster[i]:
            sum_dist += np.linalg.norm(vector[j] - Uc[i])
        Rc[i] = sum_dist
    # A point at its own centre cannot be a relative outlier. A group
    # with no spread cannot contribute a finite comparison distance.
    for i, group in com.items():
        if Rc[group] == 0:
            rds[i] = 0.0
            continue
        own = np.linalg.norm(vector[i] - Uc[group]) / Rc[group]
        if own == 0:
            rds[i] = 0.0
            continue
        best = 1.0
        for j in cluster:
            if j == group or Rc[j] == 0:
                continue
            other = np.linalg.norm(vector[i] - Uc[j]) / Rc[j]
            if other == 0:
                best = np.inf
                break
            best = max(best, own / other)
        rds[i] = best
    return rds


if __name__ == "__main__":
    G = eg.datasets.get_graph_karateclub()
    print(NOBE_SH(G, K=2, topk=3))
    print(NOBE_GA_SH(G, K=2, topk=3))
