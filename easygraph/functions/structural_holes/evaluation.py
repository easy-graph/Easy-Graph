import math

from contextvars import ContextVar
from functools import wraps

from easygraph.classes.graph import _degree_weight
from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.utils import *
from easygraph.utils.gpu_runtime import gpu_runtime_enabled
from easygraph.utils.gpu_runtime import gpu_strict_errors


__all__ = ["effective_size", "efficiency", "constraint", "hierarchy"]


def _structural_holes_gpu_runtime_dispatch(metric, G, nodes=None, weight=None):
    if not gpu_runtime_enabled():
        return None
    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if not eggpu_backend.eggpu_backend_enabled():
            return None
        return getattr(eggpu_backend, metric)(G, nodes=nodes, weight=weight)
    except Exception:
        if gpu_strict_errors():
            raise
        return None


def mutual_weight(G, u, v, weight=None):
    try:
        a_uv = _degree_weight(G[u][v], weight)
    except KeyError:
        a_uv = 0
    try:
        a_vu = _degree_weight(G[v][u], weight)
    except KeyError:
        a_vu = 0
    return a_uv + a_vu


_tie_cache = ContextVar("easygraph_structural_hole_cache", default=None)


def _with_tie_cache(fn):
    # Local to one public call and graph. In particular, a concurrent query
    # on another graph with the same labels must never reuse these values.
    @wraps(fn)
    def compute(*args, **kwargs):
        token = _tie_cache.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _tie_cache.reset(token)

    return compute


def normalized_mutual_weight(G, u, v, norm=sum, weight=None):
    cache = _tie_cache.get()
    key = (norm, u, weight)
    if cache is None or key not in cache:
        neighbors = set(G.all_neighbors(u))
        scale = (
            norm(mutual_weight(G, u, w, weight) for w in neighbors) if neighbors else 0
        )
        if cache is not None:
            cache[key] = scale
    else:
        scale = cache[key]
    return 0 if scale == 0 else mutual_weight(G, u, v, weight) / scale


@_with_tie_cache
def effective_size_parallel(nodes, G, weight):
    ret = []
    for node in nodes:
        neighbors_of_node = set(G.all_neighbors(node))
        if len(neighbors_of_node) == 0:
            ret.append([node, float("nan")])
            continue
        ret.append(
            [node, sum(redundancy(G, node, u, weight) for u in neighbors_of_node)]
        )
    return ret


def _unweighted_size(G, v):
    # Each tie between two neighbors is counted twice. Intersect the smaller
    # mapping, so a star costs linear time and has no induced-graph copies.
    adj = G.adj
    neighbors = adj[v]
    n = len(neighbors)
    if not n:
        return float("nan")
    shared = sum(len(neighbors.keys() & adj[u].keys()) for u in neighbors)
    # Divide once so equal rational scores keep their node-ID tie.
    return (n * n - shared) / n


def _unweighted_constraint(G, v):
    # In a simple undirected graph p(v,u) = 1 / degree(v). An indirect
    # two-hop path contributes only if its middle vertex knows both ends.
    adj = G.adj
    neighbors = adj[v]
    n = len(neighbors)
    if not n:
        return float("nan")
    return math.fsum(
        (1.0 + math.fsum(1.0 / len(adj[w]) for w in neighbors.keys() & adj[u].keys()))
        ** 2
        for u in neighbors
    ) / (n * n)


def effective_size_borgatti_parallel(nodes, G, weight):
    return [[node, _unweighted_size(G, node)] for node in nodes]


def redundancy(G, u, v, weight=None):
    nmw = normalized_mutual_weight
    r = sum(
        nmw(G, u, w, weight=weight) * nmw(G, v, w, norm=max, weight=weight)
        for w in set(G.all_neighbors(u))
    )
    return 1 - r


@_check_sources
@not_implemented_for("multigraph")
@hybrid("cpp_effective_size")
@_with_tie_cache
def effective_size(G, nodes=None, weight=None, n_workers=None):
    """Burt's effective size.

    For an unweighted, undirected simple graph with degree d and t ties
    among the neighbors, the score is d - 2t/d. Four mutually unconnected
    neighbors give a score of 4. An isolate has an undefined score (NaN).

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph
    nodes : list of nodes or None, optional (default : None)
        The nodes you want to calculate. If *None*, all nodes in `G` will be calculated.
    weight : string or None, optional (default : None)
        The key for edge weight. If *None*, `G` will be regarded as unweighted graph.
    Returns
    -------
    effective_size : collections.abc.Mapping
        The Effective Size of each node in `nodes`. GPU execution may return
        an immutable dense-backed mapping; ``dict(effective_size)`` creates an
        independently mutable dictionary.
    Examples
    --------
    >>> effective_size(G,
    ...                nodes=[1,2,3], # Compute the Effective Size of some nodes. The default is None for all nodes in G.
    ...                weight='weight' # The weight key of the graph. The default is None for unweighted graph.
    ...                )
    References
    ----------
    .. [1] Burt R S. Structural holes: The social structure of competition[M].
       Harvard university press, 2009.
    """
    gpu_result = _structural_holes_gpu_runtime_dispatch(
        "effective_size", G, nodes=nodes, weight=weight
    )
    if gpu_result is not None:
        return gpu_result
    from ._rows import scores

    native = scores(G, ("effective_size",), nodes, weight, n_workers)
    if native is not None:
        return native["effective_size"]

    effective_size = {}
    if nodes is None:
        nodes = G
    # Use Borgatti's simplified formula for unweighted and undirected graphs
    if not G.is_directed() and weight is None:
        if n_workers is not None:
            import random

            from functools import partial
            from multiprocessing import Pool

            local_function = partial(
                effective_size_borgatti_parallel, G=G, weight=weight
            )
            nodes = list(nodes)
            random.shuffle(nodes)
            if len(nodes) > n_workers * 50000:
                nodes = split_len(nodes, step=50000)
            else:
                nodes = split(nodes, n_workers)
            with Pool(n_workers) as p:
                ret = p.imap(local_function, nodes)
                res = [x for i in ret for x in i]
            effective_size = dict(res)
        else:
            effective_size = {v: _unweighted_size(G, v) for v in nodes}
    else:
        if n_workers is not None:
            import random

            from functools import partial
            from multiprocessing import Pool

            local_function = partial(effective_size_parallel, G=G, weight=weight)
            nodes = list(nodes)
            random.shuffle(nodes)
            if len(nodes) > n_workers * 30000:
                nodes = split_len(nodes, step=30000)
            else:
                nodes = split(nodes, n_workers)
            with Pool(n_workers) as p:
                ret = p.imap(local_function, nodes)
                res = [x for i in ret for x in i]
            effective_size = dict(res)
        else:
            for v in nodes:
                # Effective size is not defined for isolated nodes
                neighbors = set(G.all_neighbors(v))
                if not neighbors:
                    effective_size[v] = float("nan")
                    continue
                effective_size[v] = sum(redundancy(G, v, u, weight) for u in neighbors)
    return effective_size


@_check_sources
@not_implemented_for("multigraph")
@hybrid("cpp_efficiency")
def efficiency(G, nodes=None, weight=None, n_workers=None):
    """Burt's metric - Efficiency.
    Parameters
    ----------
    G : easygraph.Graph
    nodes : list of nodes or None, optional (default : None)
        The nodes you want to calculate. If *None*, all nodes in `G` will be calculated.
    weight : string or None, optional (default : None)
        The key for edge weight. If *None*, `G` will be regarded as unweighted graph.
    Returns
    -------
    efficiency : collections.abc.Mapping or numpy.ndarray
        Python graphs return a mapping. GraphC and DiGraphC return scores in
        request order, including repetitions, on CPU and under eg.gpu.use().
        The legacy CUDA binding selected by EASYGRAPH_ENABLE_GPU=1 returns a
        mapping with one entry per label. Missing scores are NaN.
    Examples
    --------
    >>> efficiency(G,
    ...            nodes=[1,2,3], # Compute the Efficiency of some nodes. The default is None for all nodes in G.
    ...            weight='weight' # The weight key of the graph. The default is None for unweighted graph.
    ...            )
    References
    ----------
    .. [1] Burt R S. Structural holes: The social structure of competition[M].
       Harvard university press, 2009.
    """
    gpu_result = _structural_holes_gpu_runtime_dispatch(
        "efficiency", G, nodes=nodes, weight=weight
    )
    if gpu_result is not None:
        return gpu_result
    from ._rows import scores

    native = scores(G, ("efficiency",), nodes, weight, n_workers)
    if native is not None:
        return native["efficiency"]

    e_size = effective_size(G, nodes=nodes, weight=weight, n_workers=n_workers)
    degree = G.degree(weight=weight)
    efficiency = {
        n: (float("nan") if degree[n] == 0 else v / degree[n])
        for n, v in e_size.items()
    }
    return efficiency


@_with_tie_cache
def compute_constraint_of_nodes(nodes, G, weight):
    if weight is None and not G.is_directed():
        return [[node, _unweighted_constraint(G, node)] for node in nodes]
    ret = []
    for node in nodes:
        neighbors_of_node = set(G.all_neighbors(node))
        if len(neighbors_of_node) == 0:
            ret.append([node, float("nan")])
            continue
        ret.append(
            [node, sum(local_constraint(G, node, u, weight) for u in neighbors_of_node)]
        )
    return ret


@_check_sources
@not_implemented_for("multigraph")
@hybrid("cpp_constraint")
@_with_tie_cache
def constraint(G, nodes=None, weight=None, n_workers=None):
    """Burt's metric - Constraint.
    Parameters
    ----------
    G : easygraph.Graph
    nodes : list of nodes or None, optional (default : None)
        The nodes you want to calculate. If *None*, all nodes in `G` will be calculated.
    weight : string or None, optional (default : None)
        The key for edge weight. If *None*, `G` will be regarded as unweighted graph.
    workers : int or None, optional (default : None)
        The number of workers calculating (default: None).
        None if not using only one worker.
    Returns
    -------
    constraint : collections.abc.Mapping
        The Constraint of each node in `nodes`. GPU execution may return an
        immutable dense-backed mapping.
    Examples
    --------
    >>> constraint(G,
    ...            nodes=[1,2,3], # Compute the Constraint of some nodes. The default is None for all nodes in G.
    ...            weight='weight', # The weight key of the graph. The default is None for unweighted graph.
    ...            n_workers=4 # Parallel computing on four workers. The default is None for serial computing.
    ...            )
    References
    ----------
    .. [1] Burt R S. Structural holes: The social structure of competition[M].
       Harvard university press, 2009.
    """
    gpu_result = _structural_holes_gpu_runtime_dispatch(
        "constraint", G, nodes=nodes, weight=weight
    )
    if gpu_result is not None:
        return gpu_result
    from ._rows import scores

    native = scores(G, ("constraint",), nodes, weight, n_workers)
    if native is not None:
        return native["constraint"]

    if nodes is None:
        nodes = G.nodes
    if weight is None and not G.is_directed() and n_workers is None:
        return {v: _unweighted_constraint(G, v) for v in nodes}

    def compute_constraint_of_v(v):
        neighbors_of_v = set(G.all_neighbors(v))
        if not neighbors_of_v:
            constraint_of_v = float("nan")
        else:
            constraint_of_v = sum(
                local_constraint(G, v, n, weight) for n in neighbors_of_v
            )
        return v, constraint_of_v

    if n_workers is not None:
        import random

        from functools import partial
        from multiprocessing import Pool

        local_function = partial(compute_constraint_of_nodes, G=G, weight=weight)
        nodes = list(nodes)
        random.shuffle(nodes)
        if len(nodes) > n_workers * 30000:
            nodes = split_len(nodes, step=30000)
        else:
            nodes = split(nodes, n_workers)
        with Pool(n_workers) as p:
            ret = p.imap(local_function, nodes)
            constraint_results = [x for i in ret for x in i]
    else:
        constraint_results = []
        for v in nodes:
            constraint_results.append(compute_constraint_of_v(v))

    constraint = dict(constraint_results)
    return constraint


def local_constraint(G, u, v, weight=None):
    nmw = normalized_mutual_weight
    direct = nmw(G, u, v, weight=weight)
    indirect = sum(
        nmw(G, u, w, weight=weight) * nmw(G, w, v, weight=weight)
        for w in set(G.all_neighbors(u))
    )
    return (direct + indirect) ** 2


@_with_tie_cache
def hierarchy_parallel(nodes, G, weight):
    ret = []
    for v in nodes:
        neighbors_of_v = set(G.all_neighbors(v))
        n = len(neighbors_of_v)
        c = {w: local_constraint(G, v, w, weight) for w in neighbors_of_v}
        C = sum(c.values())
        if n > 1 and C > 0:
            ret.append(
                [
                    v,
                    sum(
                        c[w] / C * n * math.log(c[w] / C * n) / (n * math.log(n))
                        for w in neighbors_of_v
                        if c[w] > 0
                    ),
                ]
            )
        else:
            ret.append([v, 0])

    return ret


@_check_sources
@not_implemented_for("multigraph")
@hybrid("cpp_hierarchy")
@_with_tie_cache
def hierarchy(G, nodes=None, weight=None, n_workers=None):
    """Returns the hierarchy of nodes in the graph
    Parameters
    ----------
    G : graph
    nodes :  dict, optional (default: None)
    weight : dict, optional (default: None)
    Returns
    -------
    hierarchy : collections.abc.Mapping
        The hierarchy of nodes in the graph. GPU execution may return an
        immutable dense-backed mapping.
    Examples
    --------
    Returns the hierarchy of nodes in the graph G
    >>> hierarchy(G)
    Reference
    ---------
    https://m.book118.com/html/2019/0318/5320024122002021.shtm
    """
    gpu_result = _structural_holes_gpu_runtime_dispatch(
        "hierarchy", G, nodes=nodes, weight=weight
    )
    if gpu_result is not None:
        return gpu_result
    from ._rows import scores

    native = scores(G, ("hierarchy",), nodes, weight, n_workers)
    if native is not None:
        return native["hierarchy"]

    if nodes is None:
        nodes = G.nodes
    hierarchy = {}
    if n_workers is not None:
        import random

        from functools import partial
        from multiprocessing import Pool

        local_function = partial(hierarchy_parallel, G=G, weight=weight)
        nodes = list(nodes)
        random.shuffle(nodes)
        if len(nodes) > n_workers * 30000:
            nodes = split_len(nodes, step=30000)
        else:
            nodes = split(nodes, n_workers)
        with Pool(n_workers) as p:
            ret = p.imap(local_function, nodes)
            res = [x for i in ret for x in i]
        hierarchy = dict(res)
    else:
        for v in nodes:
            neighbors_of_v = set(G.all_neighbors(v))
            n = len(neighbors_of_v)
            c = {w: local_constraint(G, v, w, weight) for w in neighbors_of_v}
            C = sum(c.values())
            if n > 1 and C > 0:
                hierarchy[v] = sum(
                    c[w] / C * n * math.log(c[w] / C * n) / (n * math.log(n))
                    for w in neighbors_of_v
                    if c[w] > 0
                )
            if v not in hierarchy:
                hierarchy[v] = 0
    return hierarchy
