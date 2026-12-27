import easygraph as eg

from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.gpu_runtime import gpu_runtime_enabled
from easygraph.utils.gpu_runtime import gpu_strict_errors


__all__ = ["pagerank"]


@not_implemented_for("multigraph")
def pagerank(G, alpha=0.85, weight=None, max_iter=None, tol=None):
    """
    Returns the PageRank value of each node in G.

    Parameters
    ----------
    G : graph
        Undirected graph will be considered as directed graph with two directed edges for each undirected edge.

    alpha : float
        The damping factor. Default is 0.85

    weight : None or string, optional (default=None)
        If None, all edge weights are considered equal.
        Otherwise holds the name of the edge attribute used as weight.

    max_iter : int, optional
        Maximum number of power iterations. By default the budget grows
        with damping up to 20,000. Set EASYGRAPH_CPU_PR_MAX_ITER to
        override that default. Supply a limit and tol=0 to run exactly
        this many iterations. The public function returns the final iterate.

    tol : float, optional
        Stop when the L1 change falls below len(G) * tol. The default
        targets 1e-13 over the whole graph, independent of its size.
        EASYGRAPH_CPU_PR_TOL overrides the per-vertex tolerance.

    Returns
    -------
    scores : collections.abc.Mapping
        A node-to-score mapping. CPU execution returns a ``dict``; the GPU
        bulk-result path may return an immutable dense-backed mapping. Use
        ``dict(scores)`` when an independently mutable dictionary is required.
        The native GraphC interface returns a list in node_index order.
    """
    from easygraph.analysis import _iteration_policy
    from easygraph.analysis import _power_iteration

    policy = _iteration_policy(len(G), alpha, max_iter, tol)
    limit, threshold, lazy = policy
    if getattr(G, "cflag", False):
        import cpp_easygraph

        native = getattr(cpp_easygraph, "_graph_native_rank", None)
        if native is not None:
            return native(G, alpha, limit, threshold, weight, lazy)
        return cpp_easygraph.cpp_pagerank(
            G,
            alpha=alpha,
            weight=weight,
            max_iterator=500 if max_iter is None else int(max_iter),
            threshold=1e-6 if tol is None else float(tol),
        )
    if gpu_runtime_enabled() and not lazy:
        gpu_result = _pagerank_gpu_runtime_dispatch(
            G, alpha=alpha, weight=weight, max_iter=limit, tol=threshold
        )
        if gpu_result is not None:
            return gpu_result
    result = _native_rank(G, alpha, weight, limit, threshold, lazy)
    if result is not None:
        return result
    return _power_iteration(G, alpha, weight, policy)


def _native_rank(G, alpha, weight, limit, threshold, lazy):
    """Keep a single, generation-bound transition for standard graph rows."""
    from easygraph.classes.directed_graph import DiGraph
    from easygraph.classes.graph import Graph
    from easygraph.classes.graph import _CacheAwareEdgeAttrDict

    if (
        type(G) not in (Graph, DiGraph)
        or (weight is not None and type(weight) is not str)
        or G.edge_attr_dict_factory is not dict
        or limit > 2**31 - 1
    ):
        return None
    from easygraph.classes._native_graphs import _cpp

    build = getattr(_cpp, "_graph_rank_view", None)
    if build is None:
        return None
    cache_key = "__eggpu_cpu_rank"
    rows = G.adj
    generation = G._mutation_generation
    previous = G.cache.get(cache_key)
    if previous is not None and previous[:2] == (generation, weight):
        labels, view = previous[2:]
    else:
        labels = tuple(G)
        view = build(
            rows, dict(zip(labels, range(len(labels)))), weight, _CacheAwareEdgeAttrDict
        )
        if view is None:
            return None
        G.cache[cache_key] = generation, weight, labels, view
    result = view.scores(labels, alpha, limit, threshold, lazy)
    if generation != G._mutation_generation:
        raise RuntimeError("Graph changed during PageRank execution")
    return result


def google_matrix(G, alpha, weight=None):
    import numpy as np

    M = eg.to_numpy_array(G, weight=weight).astype(float)
    N = len(G)
    if N == 0:
        return M

    with np.errstate(over="ignore"):
        sums = M.sum(axis=1)
    for i in np.flatnonzero(np.isposinf(sums)):
        largest = M[i].max()
        if np.isfinite(largest):
            M[i] /= largest
            sums[i] = M[i].sum()
    dangling = sums == 0
    M[dangling] = 1.0 / N
    sums[dangling] = 1.0
    M /= sums[:, np.newaxis]

    return alpha * M + (1 - alpha) * np.repeat(1.0 / N, N)


def _pagerank_gpu_runtime_dispatch(G, alpha, weight, max_iter, tol):
    if not gpu_runtime_enabled():
        return None

    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if eggpu_backend.eggpu_backend_enabled():
            return eggpu_backend.pagerank(
                G,
                alpha=alpha,
                max_iter=int(max_iter),
                eps=float(tol),
                weight=weight,
            )
    except Exception:
        if gpu_strict_errors() or getattr(G, "_eggpu_bulk_csr", False):
            raise
    return None
