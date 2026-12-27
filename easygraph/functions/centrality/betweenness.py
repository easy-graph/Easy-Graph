from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.gpu_runtime import gpu_runtime_enabled
from easygraph.utils.gpu_runtime import gpu_strict_errors
from easygraph.utils.misc import split
from easygraph.utils.misc import split_len


__all__ = [
    "betweenness_centrality",
]


def _parallel_sources(G, sources):
    # Pickling a NaN can turn one label into several distinct dictionary keys.
    if any(node != node for node in G):
        G, index, _ = G.to_index_node_graph()
        if sources is not None:
            sources = [index[node] for node in sources]
    return G, sources


def betweenness_centrality_parallel(nodes, G, path_length, accumulate):
    betweenness = {node: 0.0 for node in G}
    for node in nodes:
        S, P, sigma = path_length(G, source=node)
        betweenness = accumulate(betweenness, S, P, sigma, node)
    return betweenness


@_check_sources
@not_implemented_for("multigraph")
def betweenness_centrality(
    G, weight=None, sources=None, normalized=True, endpoints=False, n_workers=None
):
    r"""Compute the shortest-basic betweenness centrality for nodes.

    .. math::

        c_B(v)  = \sum_{s,t \in V} \frac{\sigma(s, t|v)}{\sigma(s, t)}

    where V is the set of nodes,

    .. math::
        \sigma(s, t)

    is the number of shortest (s, t)-paths, and

    .. math::

        \sigma(s, t|v)

    is the number of those paths  passing through some node v other than s, t.

    .. math::

        If\ s\ =\ t,\ \sigma(s, t) = 1, and\ if\ v \in {s, t}, \sigma(s, t|v) = 0 [2]_.

    Parameters
    ----------
    G : graph
      A easygraph graph.

    weight : None or string, optional (default=None)
      If None, all edge weights are considered equal.
      Otherwise use this attribute as a finite nonnegative distance, default 1.
      Zero-cost ties are supported. A reachable zero-cost cycle raises
      ValueError because it admits infinitely many shortest walks.

    sources : None or nodes list, optional (default=None)
      If None, all nodes are considered.
      Otherwise, source vertices for shortest paths. Missing sources warn once
      and contribute no paths.

    normalized : bool, optional
      If True the betweenness values are normalized by `2/((n-1)(n-2))`
      for graphs, and `1/((n-1)(n-2))` for directed graphs where `n`
      is the number of nodes in G.

    endpoints : bool, optional
      If True include the endpoints in the shortest basic counts.

    Returns
    -------

    scores : list of float or numpy.ndarray
       Betweenness score for every node, ordered by the graph's internal node
       order. Native ``GraphC`` and ``DiGraphC`` return a one-dimensional
       float64 array in ``G.node_index`` order. Ordinary graphs return a list
       in ``G.index2node`` order.

    >>> betweenness_centrality(G,weight="weight")
    """

    from ._host import scores
    from ._host import worker_limit

    n_workers = worker_limit(n_workers)
    if getattr(G, "cflag", False):
        if n_workers is not None:
            import cpp_easygraph

            native = getattr(cpp_easygraph, "_graph_native_centrality", None)
            if native is not None:
                return native(
                    G, weight, None, sources, True, normalized, endpoints, n_workers
                )
            return betweenness_centrality(
                G.py(),
                weight=weight,
                sources=sources,
                normalized=normalized,
                endpoints=endpoints,
                n_workers=n_workers,
            )
        import cpp_easygraph

        # The public signature has no cutoff argument. Bind by name so
        # positional sources and the unit-weight default match Graph.
        result = cpp_easygraph.cpp_betweenness_centrality(
            G,
            weight=weight,
            sources=sources,
            normalized=normalized,
            endpoints=endpoints,
        )
        return result["values_dense"] if isinstance(result, dict) else result
    gpu_result = (
        None
        if n_workers is not None
        else _betweenness_centrality_gpu_runtime_dispatch(
            G,
            weight=weight,
            sources=sources,
            normalized=normalized,
            endpoints=endpoints,
        )
    )
    if gpu_result is not None:
        return gpu_result

    result = scores(G, weight, sources, True, normalized, endpoints, n_workers)
    if result is not None:
        return result

    import functools

    if weight is not None:
        path_length = functools.partial(_single_source_dijkstra_path, weight=weight)
    else:
        path_length = functools.partial(_single_source_bfs_path)

    if endpoints:
        accumulate = functools.partial(_accumulate_endpoints)
    else:
        accumulate = functools.partial(_accumulate_basic)

    if n_workers is not None:
        G, sources = _parallel_sources(G, sources)
    if sources is not None:
        nodes = sources
    else:
        nodes = G.nodes
    betweenness = dict.fromkeys(G, 0.0)

    if n_workers is not None:
        #  use the parallel version for large graph
        import random

        from functools import partial
        from multiprocessing import Pool

        nodes = list(nodes)
        random.shuffle(nodes)

        if len(nodes) > n_workers * 30000:
            nodes = split_len(nodes, step=30000)
        else:
            nodes = split(nodes, n_workers)
        local_function = partial(
            betweenness_centrality_parallel,
            G=G,
            path_length=path_length,
            accumulate=accumulate,
        )
        with Pool(n_workers) as p:
            ret = p.imap(local_function, nodes)
            for res in ret:
                for key in res:
                    betweenness[key] += res[key]
    else:
        # use np-parallel version for small graph
        for node in nodes:
            S, P, sigma = path_length(G, source=node)
            betweenness = accumulate(betweenness, S, P, sigma, node)

    betweenness = _rescale(
        betweenness,
        len(G),
        normalized=normalized,
        directed=G.is_directed(),
        endpoints=endpoints,
    )
    order = G.index2node
    return [betweenness[order[i]] for i in range(len(G))]


def _betweenness_centrality_gpu_runtime_dispatch(
    G,
    weight=None,
    sources=None,
    normalized=True,
    endpoints=False,
):
    if not gpu_runtime_enabled():
        return None
    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if eggpu_backend.eggpu_backend_enabled():
            values = eggpu_backend.betweenness_centrality(
                G,
                weight=weight,
                sources=sources,
                normalized=normalized,
                endpoints=endpoints,
            )
            if hasattr(values, "tolist"):
                values = values.tolist()
            if isinstance(values, dict):
                return [float(values[G.index2node[i]]) for i in range(len(G))]
            return [float(value) for value in values]
    except Exception:
        if gpu_strict_errors():
            raise
    return None


def _rescale(betweenness, n, normalized, directed=False, endpoints=False):
    if normalized:
        if endpoints:
            if n < 2:
                scale = None  # no normalization
            else:
                # Scale factor should include endpoint nodes
                scale = 1 / (n * (n - 1))
        elif n <= 2:
            scale = None  # no normalization b=0 for all nodes
        else:
            scale = 1 / ((n - 1) * (n - 2))
    else:  # rescale by 2 for undirected graphs
        if not directed:
            scale = 0.5
        else:
            scale = None
    if scale is not None:
        for v in betweenness:
            betweenness[v] *= scale
    return betweenness


def _single_source_bfs_path(G, source):
    S = []
    P = {v: [] for v in G}
    sigma = dict.fromkeys(G, 0)
    D = {}
    sigma[source] = 1
    D[source] = 0
    from collections import deque

    Q = deque([source])
    adj = G.adj
    while Q:
        v = Q.popleft()
        S.append(v)
        Dv = D[v]
        sigmav = sigma[v]
        for w in adj[v]:
            if w not in D:
                Q.append(w)
                D[w] = Dv + 1
            if D[w] == Dv + 1:
                sigma[w] += sigmav
                P[w].append(v)
    return S, P, sigma


def _weighted_search(G, source, weight, *, exact=False, predecessors=True, replay=()):
    """Replay only the affected destinations and their downstream distances."""
    from fractions import Fraction
    from heapq import heappop
    from heapq import heappush
    from itertools import count

    from numpy import floating
    from numpy import generic
    from numpy import ndarray

    def rational(value):
        # longdouble.item() can return another NumPy scalar.
        if isinstance(value, floating):
            return Fraction(*value.as_integer_ratio())
        return Fraction(value)

    # Keep a guard bit before losing the 2^-16 ticks of the native traversal.
    tick_limit = 2.0**36

    def scalar(cost):
        if isinstance(cost, generic) or (type(cost) is ndarray and cost.ndim == 0):
            return cost.item()
        return cost

    def lost_tick(dist, cost, total):
        return (type(total) is float or isinstance(total, floating)) and (
            total - dist != cost or total - cost != dist
        )

    P = {source: []}
    D = {}
    seen = {source: 0}
    check_mixed = predecessors and not (exact or replay)
    has_integer = False
    rounded, before_integer, affected = set(), set(), set()
    c = count()
    adj = G.adj
    Q = [(0, next(c), source)]
    reorder = False
    inf = float("inf")
    while Q:
        dist, _, v = heappop(Q)
        if v in D:
            continue
        D[v] = dist
        for w, data in adj[v].items():
            cost = data.get(weight, 1)
            kind = type(cost)
            if kind is not float and kind is not int:
                cost = scalar(cost)
                kind = type(cost)
            if not 0 <= cost < inf:
                raise ValueError("Shortest paths require finite nonnegative distances")
            if check_mixed and kind is int and cost:
                has_integer = True
                # Rounding can settle a tied destination before its last hop.
                if dist >= tick_limit and v != w and (w not in D or D[w] == dist):
                    before_integer.add(v)
            if not cost:
                # Even adding 0.0 can round a large integer distance.
                vw_dist = dist
            elif w in D:
                continue
            elif exact or w in replay:
                vw_dist = rational(dist) + rational(cost)
            else:
                vw_dist = dist + cost
                # A vanished positive increment can create a false tie or cycle.
                if type(vw_dist) is not int:
                    if vw_dist == inf or vw_dist <= dist or (dist and vw_dist <= cost):
                        vw_dist = rational(dist) + rational(cost)
                        if check_mixed:
                            affected.add(w)
                    elif (
                        check_mixed
                        and vw_dist >= tick_limit
                        and lost_tick(dist, cost, vw_dist)
                    ):
                        # Keep even rejected candidates. Their exact prefix may win.
                        rounded.add(w)
                        if kind is int or type(dist) is int:
                            affected.add(w)
            previous = seen.get(w)
            if previous is None or vw_dist < previous:
                if previous is not None and w in D:
                    raise OverflowError("A settled path distance decreased")
                seen[w] = vw_dist
                heappush(Q, (vw_dist, next(c), w))
                if predecessors:
                    P[w] = [v]
            elif predecessors and vw_dist == previous:
                P[w].append(v)
                if w in D:
                    reorder = True
    if reorder:
        # A zero-cost edge can add a predecessor after its target was popped.
        # Peel sinks using the predecessor lists, without copying the edges.
        children = dict.fromkeys(D, 0)
        for parents in P.values():
            for v in parents:
                children[v] += 1
        S = [w for w in D if children[w] == 0]
        for w in S:
            for v in P[w]:
                children[v] -= 1
                if children[v] == 0:
                    S.append(v)
        if len(S) != len(D):
            raise ValueError(
                "Betweenness is undefined on a zero-cost shortest-path cycle"
            )
        S.reverse()
    elif predecessors:
        S = list(D)
    else:
        S = None

    if rounded and has_integer:
        # A late zero-cost predecessor can carry an integer prefix.
        after_integer = set()
        for w in S:
            for v in P[w]:
                cost = scalar(adj[v][w].get(weight, 1))
                if v in after_integer or (type(cost) is int and cost):
                    after_integer.add(w)
                    break
        affected.update(before_integer)
        affected.update(w for w in after_integer if D[w] >= tick_limit)
    if affected and rounded:
        # Compare competing wide prefixes at the same precision, including
        # rejected alternatives. Stop at ordinary floating-point distances.
        directions = (adj, getattr(G, "pred", P)) if G.is_directed() else (adj,)
        pending = list(affected)
        for v in pending:
            for neighbors in directions:
                for w in neighbors[v]:
                    if w not in affected and D.get(w, 0) >= tick_limit:
                        affected.add(w)
                        pending.append(w)
        if not affected.isdisjoint(rounded):
            return _weighted_search(G, source, weight, replay=affected)
    return D, P, S


def _single_source_dijkstra_path(G, source, weight="weight"):
    try:
        _, P, S = _weighted_search(G, source, weight)
    except OverflowError:
        _, P, S = _weighted_search(G, source, weight, exact=True)

    sigma = {source: 1}
    for w in S:
        parents = P[w]
        if len(parents) == 1:
            sigma[w] = sigma[parents[0]]
        elif parents:
            sigma[w] = sum(sigma[v] for v in parents)
    return S, P, sigma


def _accumulate_endpoints(betweenness, S, P, sigma, s):
    betweenness[s] += len(S) - 1
    delta = dict.fromkeys(S, 0)
    while S:
        w = S.pop()
        # Divide the integer counts before conversion to a floating score.
        factor = 1 + delta[w]
        for v in P[w]:
            delta[v] += (sigma[v] / sigma[w]) * factor
        if w is not s:
            betweenness[w] += delta[w] + 1
    return betweenness


def _accumulate_basic(betweenness, S, P, sigma, s):
    delta = dict.fromkeys(S, 0)
    while S:
        w = S.pop()
        # Divide the integer counts before conversion to a floating score.
        factor = 1 + delta[w]
        for v in P[w]:
            delta[v] += (sigma[v] / sigma[w]) * factor
        if w is not s:
            betweenness[w] += delta[w]
    return betweenness
