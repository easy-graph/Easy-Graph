from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.functions.path import single_source_bfs
from easygraph.functions.path import single_source_dijkstra
from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.gpu_runtime import gpu_runtime_enabled
from easygraph.utils.gpu_runtime import gpu_strict_errors
from easygraph.utils.misc import split
from easygraph.utils.misc import split_len


__all__ = [
    "closeness_centrality",
]


def _closeness(G, node, weight, size):
    try:
        distances = (
            single_source_bfs(G, node) if weight is None
            else single_source_dijkstra(G, node, weight=weight)
        )
        total = sum(distances.values())
    except OverflowError:
        # Adding a large Python integer to a float can fail before the sum.
        return _exact_closeness(G, node, weight, size)
    if not total:
        return 0.0
    reached = len(distances) - 1
    if not isinstance(total, float):
        # Keep the numerator integral for Decimal and large integer distances.
        return reached * reached / (total * (size - 1))
    factor = reached * reached / (size - 1)
    if total == float("inf"):
        # Finite distances may overflow their sum. Divide by the scale last.
        scale = max(distances.values())
        if scale == float("inf"):
            return _exact_closeness(G, node, weight, size)
        return factor / sum(d / scale for d in distances.values()) / scale
    return factor / total


def _exact_closeness(G, node, weight, size):
    from fractions import Fraction

    from .betweenness import _weighted_search

    distances, _, _ = _weighted_search(G, node, weight, exact=True, predecessors=False)
    total = sum(distances.values())
    if not total:
        return 0.0
    return float(Fraction((len(distances) - 1) ** 2, size - 1) / total)


def closeness_centrality_parallel(nodes, G, weight):
    size = len(G)
    return [(node, _closeness(G, node, weight, size)) for node in nodes]


@_check_sources
@not_implemented_for("multigraph")
def closeness_centrality(G, weight=None, sources=None, n_workers=None):
    r"""
    Compute closeness centrality for nodes.

    .. math::

        C_{WF}(u) = \frac{n-1}{N-1} \frac{n - 1}{\sum_{v=1}^{n-1} d(u, v)},

    Directed graphs use outgoing distances from ``u``. For incoming distances,
    copy all nodes, including isolates, and reverse the edges with their data.

    >>> import easygraph as eg
    >>> G = eg.DiGraph()
    >>> G.add_edge(0, 1, weight=2)
    >>> G.add_node(2)
    >>> incoming = eg.DiGraph()
    >>> incoming.add_nodes_from(G.nodes.items())
    >>> incoming.add_edges_from((v, u, data) for u, v, data in G.edges)
    >>> eg.closeness_centrality(incoming, weight="weight")
    [0.0, 0.25, 0.0]

    Parameters
    ----------
    G : graph
      A easygraph graph

    weight : None or string, optional (default=None)
      If None, all edge weights are considered equal.
      Otherwise holds the name of the edge attribute used as weight.

    sources : None or nodes list, optional (default=None)
      If None, all nodes are returned
      Otherwise, the source vertices in output order. Missing nodes warn and
      retain their positions with NaN scores.

    Returns
    -------
    scores : list of float or numpy.ndarray
      Closeness scores ordered by ``sources`` when it is provided, otherwise
      by the graph's internal node order. Native ``GraphC`` and ``DiGraphC``
      return a one-dimensional float64 array. Ordinary graphs return a list.
    """
    from ._host import scores
    from ._host import worker_limit

    n_workers = worker_limit(n_workers)
    if getattr(G, "cflag", False):
        if n_workers is not None:
            import cpp_easygraph

            native = getattr(cpp_easygraph, "_graph_native_centrality", None)
            if native is not None:
                return native(G, weight, None, sources, False, False, False, n_workers)
            return closeness_centrality(
                G.py(), weight=weight, sources=sources, n_workers=n_workers
            )
        import cpp_easygraph

        # The public signature has no cutoff argument. Bind by name so
        # positional sources and the unit-weight default match Graph.
        result = cpp_easygraph.cpp_closeness_centrality(
            G, weight=weight, sources=sources
        )
        return result["values_dense"] if isinstance(result, dict) else result
    gpu_result = _closeness_centrality_gpu_runtime_dispatch(
        G,
        weight=weight,
        sources=sources,
        n_workers=n_workers,
    )
    if gpu_result is not None:
        return gpu_result

    result = scores(G, weight, sources, False, False, False, n_workers)
    if result is not None:
        return result

    if n_workers is not None:
        from .betweenness import _parallel_sources

        G, sources = _parallel_sources(G, sources)
    if sources is not None:
        output_nodes = list(sources)
    else:
        order = G.index2node
        output_nodes = [order[i] for i in range(len(G))]
    length = len(G)

    if n_workers is not None:
        # use parallel version for large graph
        import random

        from functools import partial
        from multiprocessing import Pool

        nodes = list(output_nodes)
        random.shuffle(nodes)

        if len(nodes) > n_workers * 30000:
            nodes = split_len(nodes, step=30000)
        else:
            nodes = split(nodes, n_workers)
        local_function = partial(
            closeness_centrality_parallel, G=G, weight=weight
        )
        with Pool(n_workers) as p:
            ret = p.imap(local_function, nodes)
            res = [x for i in ret for x in i]
        closeness = dict(res)
        return [closeness[node] for node in output_nodes]
    return [_closeness(G, node, weight, length) for node in output_nodes]


def _closeness_centrality_gpu_runtime_dispatch(
    G, weight=None, sources=None, n_workers=None
):
    if not gpu_runtime_enabled():
        return None
    if n_workers is not None:
        if gpu_strict_errors():
            raise RuntimeError("EGGPU closeness does not support n_workers")
        return None
    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if eggpu_backend.eggpu_backend_enabled():
            values = eggpu_backend.closeness_centrality(
                G,
                weight=weight,
                sources=sources,
            )
            if hasattr(values, "tolist"):
                values = values.tolist()
            if isinstance(values, dict):
                output_nodes = (
                    list(sources)
                    if sources is not None
                    else [G.index2node[i] for i in range(len(G))]
                )
                return [float(values[node]) for node in output_nodes]
            return [float(value) for value in values]
    except Exception:
        if gpu_strict_errors():
            raise
    return None
