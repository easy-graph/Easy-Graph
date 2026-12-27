from math import isinf
from operator import index

import numpy as np

from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.gpu_runtime import *
from easygraph.utils.misc import split


__all__ = ["average_clustering", "clustering"]


def _edge_weight(data, weight):
    # Do comparisons, negation and division in Python scalar precision even
    # when NumPy supplied a single-precision weight or a fixed-width integer.
    value = data.get(weight, 1)
    return value.item() if isinstance(value, np.generic) else value


def _clustering_scale(G, weight):
    if weight is None:
        return 1
    maximum = max((_edge_weight(data, weight) for _, _, data in G.edges), default=1)
    if maximum:
        return maximum
    # With nonpositive ties, retain the sign. All-zero triangles contribute zero.
    return -min(_edge_weight(data, weight) for _, _, data in G.edges) or 1


def _coefficients(G, nodes, weight, scale):
    """Count each pair of adjacent neighbors once, without ordering their labels."""
    adj = G.adj
    pred = G._pred if G.is_directed() else None
    scores = {}

    def strength(attrs):
        if weight is None:
            return 1
        value = _edge_weight(attrs, weight)
        normalized = value / scale
        if isinf(normalized):
            # The cube root can fit even when the ratio itself does not.
            return float(np.cbrt(value) / np.cbrt(scale))
        # Keep the products in Python FP64, including subnormal partial sums.
        return float(np.cbrt(normalized))

    for v in nodes:
        out = adj[v]
        degree = len(out) - (v in out)
        if pred is not None:
            degree += len(pred[v]) - (v in pred[v])
        if degree < 2:
            scores[v] = 0
            continue

        # A directed triangle can use either orientation of each side.
        # Combining reciprocal strengths counts every orientation exactly once.
        denom = degree * (degree - 1) // 2
        if pred is None and weight is None:
            remaining = set(out)
            remaining.discard(v)
            triangles = 0
            while len(remaining) > 1:
                u = remaining.pop()
                triangles += len(adj[u].keys() & remaining)
        else:
            values = {u: strength(d) for u, d in out.items() if u != v}
            if pred is not None:
                for u, d in pred[v].items():
                    if u != v:
                        values[u] = values.get(u, 0) + strength(d)
                reciprocal = degree - len(values)
                denom = degree * (degree - 1) - 2 * reciprocal
            # Leave room for every orientation in the weighted sum. A power
            # of two keeps the ordinary terms exact until the final division.
            factor = 0.5 ** (denom - 1).bit_length() if weight is not None else 1
            denom *= factor
            remaining = set(values)
            triangles = 0
            while len(remaining) > 1:
                u = remaining.pop()
                left = values[u] * factor
                rows = (adj[u],) if pred is None else (adj[u], pred[u])
                for row in rows:
                    for w in row.keys() & remaining:
                        triangles += left * values[w] * strength(row[w])
        scores[v] = triangles / denom if denom else 0
    return scores


def _cluster_nodes(G, nodes, weight, workers):
    scale = _clustering_scale(G, weight)
    selected = G.nbunch_iter(nodes)
    if workers is None:
        return _coefficients(G, selected, weight, scale)

    import os

    from multiprocessing import Pool

    selected = list(selected)
    if len(selected) < 2:
        return _coefficients(G, selected, weight, scale)
    groups = split(selected, min(workers, os.cpu_count() or 1))
    if len(groups) == 1:
        return _coefficients(G, selected, weight, scale)
    with Pool(len(groups)) as pool:
        batches = pool.starmap(
            _coefficients, [(G, group, weight, scale) for group in groups]
        )
    return {v: score for batch in batches for v, score in batch.items()}


def average_clustering(G, nodes=None, weight=None, count_zeros=True, n_workers=None):
    r"""Compute the average clustering coefficient for the graph G.

    The clustering coefficient for the graph is the average,

    .. math::

       C = \frac{1}{n}\sum_{v \in G} c_v,

    where :math:`n` is the number of nodes in `G`.

    Parameters
    ----------
    G : graph

    nodes : container of nodes, optional (default=all nodes in G)
       Compute average clustering for nodes in this container.

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used as a weight.
       If None, then each edge has weight 1.

    count_zeros : bool
       If False include only the nodes with nonzero clustering in the average.

    Returns
    -------
    avg : float
       Average clustering

    Examples
    --------
    >>> G = eg.complete_graph(5)
    >>> print(eg.average_clustering(G))
    1.0

    Notes
    -----
    This is a space saving routine; it might be faster
    to use the clustering function to get a list and then take the average.

    Self loops are ignored.

    References
    ----------
    .. [1] Generalizations of the clustering coefficient to weighted
       complex networks by J. Saramäki, M. Kivelä, J.-P. Onnela,
       K. Kaski, and J. Kertész, Physical Review E, 75 027105 (2007).
       http://jponnela.com/web_documents/a9.pdf
    .. [2] Marcus Kaiser,  Mean clustering coefficients: the role of isolated
       nodes and leafs on clustering measures for small-world networks.
       https://arxiv.org/abs/0802.2512
    """
    # Use the public dispatcher so a CSR graph can reuse a compiled
    # projection, including when this call is made inside a GPU session.
    from easygraph import clustering as coefficients

    scores = coefficients(G, nodes, weight=weight, n_workers=n_workers)
    if hasattr(scores, "values"):
        c = scores.values()
        if len(c) == 0 and nodes is not None:
            # A missing batch has already emitted a node-specific warning.
            return float("nan")
    elif np.isnan(scores):
        return scores
    else:
        c = [scores]
    if not count_zeros:
        c = [v for v in c if abs(v) > 0]
    if len(c) == 0:
        import warnings

        warnings.warn(
            "No clustering coefficients to average. Returning NaN.", stacklevel=2
        )
        return float("nan")
    count = len(c)
    with np.errstate(over="ignore"):
        total = sum(c)
    if isinf(total):
        return sum(value / count for value in c)
    return total / count


@_check_sources
@not_implemented_for("multigraph")
def clustering(G, nodes=None, weight=None, n_workers=None):
    r"""Compute the clustering coefficient for nodes.

    For unweighted graphs, the clustering of a node :math:`u`
    is the fraction of possible triangles through that node that exist,

    .. math::

      c_u = \frac{2 T(u)}{deg(u)(deg(u)-1)},

    where :math:`T(u)` is the number of triangles through node :math:`u` and
    :math:`deg(u)` is the degree of :math:`u`.

    For weighted graphs, there are several ways to define clustering [1]_.
    the one used here is defined
    as the geometric average of the subgraph edge weights [2]_,

    .. math::

       c_u = \frac{1}{deg(u)(deg(u)-1)}
             \sum_{vw} (\hat{w}_{uv} \hat{w}_{uw} \hat{w}_{vw})^{1/3}.

    The edge weights :math:`\hat{w}_{uv}` are normalized by the maximum weight
    in the network :math:`\hat{w}_{uv} = w_{uv}/\max(w)`.

    The value of :math:`c_u` is assigned to 0 if :math:`deg(u) < 2`.

    Additionally, this weighted definition has been generalized to support negative edge weights [3]_.

    For directed graphs, the clustering is similarly defined as the fraction
    of all possible directed triangles or geometric average of the subgraph
    edge weights for unweighted and weighted directed graph respectively [4]_.

    .. math::

       c_u = \frac{1}{deg^{tot}(u)(deg^{tot}(u)-1) - 2deg^{\leftrightarrow}(u)}
             T(u),

    where :math:`T(u)` is the number of directed triangles through node
    :math:`u`, :math:`deg^{tot}(u)` is the sum of in degree and out degree of
    :math:`u` and :math:`deg^{\leftrightarrow}(u)` is the reciprocal degree of
    :math:`u`.


    Parameters
    ----------
    G : graph

    nodes : container of nodes, optional (default=all nodes in G)
       Compute clustering for nodes in this container.

    weight : string or None, optional (default=None)
       The edge attribute that holds the numerical value used as a weight.
       If None, then each edge has weight 1.

    Returns
    -------
    out : float, or collections.abc.Mapping
       Clustering coefficient at specified nodes. The GPU bulk-result path may
       return an immutable dense-backed mapping. Call ``dict(out)`` for an
       independently mutable dictionary.

    Examples
    --------
    >>> G = eg.complete_graph(5)
    >>> print(eg.clustering(G, 0))
    1.0
    >>> print(eg.clustering(G))
    {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

    Notes
    -----
    Self loops are ignored.

        References
        ----------
        .. [1] Generalizations of the clustering coefficient to weighted
           complex networks by J. Saramäki, M. Kivelä, J.-P. Onnela,
           K. Kaski, and J. Kertész, Physical Review E, 75 027105 (2007).
           http://jponnela.com/web_documents/a9.pdf
        .. [2] Intensity and coherence of motifs in weighted complex
           networks by J. P. Onnela, J. Saramäki, J. Kertész, and K. Kaski,
           Physical Review E, 71(6), 065103 (2005).
        .. [3] Generalization of Clustering Coefficients to Signed Correlation Networks
           by G. Costantini and M. Perugini, PloS one, 9(2), e88669 (2014).
        .. [4] Clustering in complex directed networks by G. Fagiolo,
           Physical Review E, 76(2), 026107 (2007).
    """

    if n_workers is not None:
        from easygraph.functions.centrality._host import worker_limit

        n_workers = worker_limit(n_workers)
        if n_workers == 1:
            n_workers = None
    if getattr(G, "cflag", False):
        if n_workers is None:
            import cpp_easygraph

            return cpp_easygraph.cpp_clustering(G, nodes, weight)
        G = G.py()
    gpu_result = _clustering_gpu_runtime_dispatch(G, nodes=nodes, weight=weight)
    if gpu_result is not None:
        if nodes in G:
            return gpu_result[nodes]
        return gpu_result

    values = _cluster_nodes(G, nodes, weight, n_workers)
    return values[nodes] if nodes in G else values


def _clustering_gpu_runtime_dispatch(G, nodes=None, weight=None):
    # The current GPU path uses triangle count on an undirected projection.
    # Ordinary directed and weighted calls retain their established CPU
    # semantics.  A directed immutable bulk graph is the exception when it
    # carries an explicit logical-undirected projection: the native LCC path
    # consumes that validated projection without materializing Python
    # adjacency dictionaries.
    bulk = getattr(G, "_eggpu_bulk_csr", False)
    bulk_projection = bulk and getattr(G, "undirected_projection", None) is not None
    if (
        not gpu_runtime_enabled()
        or weight is not None
        or (G.is_directed() and not bulk_projection)
    ):
        return None

    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if eggpu_backend.eggpu_backend_enabled():
            values = eggpu_backend.clustering(G)
            if nodes is None:
                return values
            if nodes in G:
                nodes = (nodes,)
            # Bulk IDs can implement __index__ without being Python ints.
            return {
                node: values.get(index(node) if bulk else node, 0.0) for node in nodes
            }
    except Exception:
        if gpu_strict_errors() or bulk:
            raise
    return None
