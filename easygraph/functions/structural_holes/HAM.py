__all__ = ["get_structural_holes_HAM"]
from collections import Counter

import numpy as np

from easygraph.utils import *


eps = 2.220446049250313e-16


def sym(w):
    import scipy.linalg as spl

    """
    Initialize a random orthogonal matrix F = w * (wT * w)^ (-1/2)
    Parameters
    ----------
    w : A random matrix.

    Returns
    -------
    F : a random orthogonal matrix.
    """
    return w.dot(spl.inv(spl.sqrtm(w.T.dot(w))))


def avg_entropy(predicted_labels, actual_labels):
    """
    Calculate the average entropy between predicted_labels and actual_labels.

    Parameters
    ----------
    predicted_labels : a Ndarray of predicted_labels.
    actual_labels : a Ndarray of actual_labels.

    Returns
    -------
    A float of average entropy.
    """
    import scipy.stats as stat

    actual_labels_dict = {}
    predicted_labels_dict = {}
    for label in np.unique(actual_labels):
        actual_labels_dict[label] = np.nonzero(actual_labels == label)[0]
    for label in np.unique(predicted_labels):
        predicted_labels_dict[label] = np.nonzero(predicted_labels == label)[0]
    avg_value = 0
    N = len(predicted_labels)
    # store entropy for each community
    for label, items in predicted_labels_dict.items():
        N_i = float(len(items))
        p_i = []
        for label2, items2 in actual_labels_dict.items():
            common = set(items.tolist()).intersection(set(items2.tolist()))
            p_ij = float(len(common)) / N_i
            p_i.append(p_ij)
        entropy_i = stat.entropy(p_i)
        avg_value += entropy_i * (N_i / float(N))
    return avg_value


def load_adj_matrix(G):
    """
    Build a sparse adjacency matrix in graph node order.
    Parameters
    ----------
    G : graph
        An undirected graph.

    Returns
    -------
    A : A sparse matrix A
    """
    import scipy.sparse as sps

    index = {node: i for i, node in enumerate(G.nodes)}
    listE = []
    for u, v, _ in G.edges:
        listE.append(index[u])
        listE.append(index[v])
    adj_tuples = np.asarray(listE, dtype=np.intp).reshape(-1, 2)
    n = len(G)
    vals = np.ones(len(adj_tuples), dtype=int)
    A = sps.csr_matrix(
        (vals, (adj_tuples[:, 0], adj_tuples[:, 1])), shape=(n, n)
    )
    A = A + A.T
    return sps.csr_matrix(A)


def majority_voting(votes):
    """
    majority voting.

    Parameters
    ----------
    votes : a Ndarray of votes

    Returns
    -------
    the most common label.
    """
    C = Counter(votes)
    pairs = C.most_common(2)
    if len(pairs) == 0:
        return 0
    if pairs[0][0] > 0:
        return pairs[0][0]
    elif len(pairs) > 1:
        return pairs[1][0]
    else:
        return 0


def label_by_neighbors(AdjMat, labels):
    """
    Classify SHS using majority voting.

    Parameters
    ----------
    AdjMat : adjacency matrix
    labels : a Ndarray of labeled communities of the nodes.

    Returns
    -------
    labels : a Ndarray of labeled communities of the nodes.
    """
    assert AdjMat.shape[0] == len(labels), "dimensions are not equal"
    idxs = np.flatnonzero(labels == 0)
    if len(idxs) and not np.any(labels > 0):
        raise ValueError("At least one positive community label is required.")
    isolate_label = None
    while len(idxs):
        next_labels = np.zeros(len(idxs), dtype=labels.dtype)
        for i, idx in enumerate(idxs):
            neighbors = np.nonzero(AdjMat[idx, :] > 0)[1]
            if len(neighbors) == 0:
                if isolate_label is None:
                    isolate_label = majority_voting(labels)
                next_labels[i] = isolate_label
            else:
                next_labels[i] = majority_voting(labels[neighbors])
        if not next_labels.any():
            # The remaining components have no labeled neighbor to vote.
            labels[idxs] = majority_voting(labels)
            break
        labels[idxs] = next_labels
        idxs = idxs[next_labels == 0]
    return labels


@not_implemented_for("multigraph")
def get_structural_holes_HAM(G, k, c, ground_truth_labels):
    """Structural hole spanners detection via HAM method.

    Using HAM [1]_ to jointly detect SHS and communities.

    Parameters
    ----------
    G : easygraph.Graph
        An undirected graph.

    k : int
        top - k structural hole spanners

    c : int
        The number of communities, at most the number of nodes left after
        excluding the top k spanners.

    ground_truth_labels : list of lists
        The label of each node's community.

    Returns
    -------
    top_k_nodes : list
        The top-k structural hole spanners.

    SH_score : dict
        Integer scores from 0 to n - 1. The highest score ranks first.

    cmnt_labels : dict
        The communities label of each node.


    Examples
    --------

    >>> get_structural_holes_HAM(G,
    ...                         k = 2, # To find top two structural holes spanners.
    ...                          c = 2,
    ...                          ground_truth_labels = [[0], [0], [1], [0], [1]] # The ground truth labels for each node - community detection result, for example.
    ...                         )

    References
    ----------
    .. [1] https://dl.acm.org/doi/10.1145/2939672.2939807

    """
    if k <= 0 or k > G.number_of_nodes():
        raise ValueError("`k` must be between 1 and number of nodes in the graph.")
    if c <= 0:
        raise ValueError("Number of communities `c` must be greater than 0")
    if c > G.number_of_nodes() - k:
        raise ValueError("At least c nodes must remain after excluding k spanners.")
    if len(ground_truth_labels) != G.number_of_nodes():
        raise ValueError(
            "Length of `ground_truth_labels` must match number of nodes in the graph."
        )
    import scipy.linalg as spl
    import scipy.sparse as sps

    from scipy.cluster.vq import kmeans
    from scipy.cluster.vq import vq

    node_of_index = list(G.nodes)
    A = load_adj_matrix(G)
    n = A.shape[0]  # the number of nodes

    epsilon = 1e-4  # smoothing value: epsilon
    max_iter = 50  # maximum iteration value
    rng = np.random.RandomState(5433)

    # Inv of degree matrix D^-1
    invD = sps.diags((np.array(A.sum(axis=0))[0, :] + eps) ** (-1.0), 0)
    # Laplacian matrix L = I - D^-1 * A
    L = (sps.identity(n) - invD.dot(A)).tocsr()
    # Initialize a random orthogonal matrix F
    F = sym(rng.random((n, c)))

    # Algorithm 1
    for step in range(max_iter):
        Q = sps.identity(n).tocsr()
        P = L.dot(F)
        for i in range(n):
            Q[i, i] = 0.5 / (spl.norm(P[i, :]) + epsilon)

        R = L.T.dot(Q).dot(L)

        W, V = np.linalg.eigh(R.todense())
        Wsort = np.argsort(W)  # sort from smallest to largest
        F = V[:, Wsort[0:c]]  # select the smallest eigenvectors

    # find SH spanner
    SH = np.zeros((n,))
    for i in range(n):
        SH[i] = np.linalg.norm(F[i, :])
    SHrank = np.argsort(SH, kind="stable")  # node indices, best first

    to_keep_index = np.sort(SHrank[k:])
    cluster_matrix = F[to_keep_index, :]
    labelbook, distortion = kmeans(cluster_matrix, c, seed=rng)
    HAM_labels, dist = vq(cluster_matrix, labelbook)

    # Classify SHS using majority voting.
    predLabels = np.zeros(len(ground_truth_labels))
    predLabels[to_keep_index] = HAM_labels + 1
    HAM_predLabels = label_by_neighbors(A, predLabels)

    # Only the mutual information diagnostics require scikit-learn.
    allLabels = np.asarray(ground_truth_labels)
    HAM_labels_keep = allLabels[to_keep_index]
    try:
        from sklearn import metrics
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
    else:
        for name, metric in (
            ("AMI", metrics.adjusted_mutual_info_score),
            ("NMI", metrics.normalized_mutual_info_score),
        ):
            print(name)
            print("HAM:", metric(HAM_labels, HAM_labels_keep.T[0]))
            print("HAM_all:", metric(HAM_predLabels, allLabels.T[0]))

    print("Entropy")
    print("HAM: " + str(avg_entropy(HAM_labels, HAM_labels_keep.T[0])))
    print("HAM_all: " + str(avg_entropy(HAM_predLabels, allLabels.T[0])))

    top_k_nodes = [node_of_index[i] for i in SHrank[:k]]
    scores = [0] * n
    for rank, index in enumerate(SHrank):
        scores[index] = n - 1 - rank
    SH_score = dict(zip(node_of_index, scores))
    cmnt_labels = dict(zip(node_of_index, map(int, HAM_predLabels)))

    return top_k_nodes, SH_score, cmnt_labels
