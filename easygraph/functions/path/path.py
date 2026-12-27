from fractions import Fraction
from math import inf
from math import isfinite
from sys import float_info
from sys import modules as _modules

import easygraph as _eg

from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.functions._node_checks import warn_missing as _warn_missing
from easygraph.utils import EasyGraphError
from easygraph.utils import _utility_export
from easygraph.utils.decorators import hybrid
from easygraph.utils.decorators import not_implemented_for
from easygraph.utils.decorators import only_implemented_for_UnDirected_graph
from easygraph.utils.gpu_runtime import gpu_runtime_enabled
from easygraph.utils.gpu_runtime import gpu_strict_errors


__getattr__ = _utility_export
__all__ = [
    "BFS",
    "BellmanFord",
    "Dijkstra",
    "Floyd",
    "Kruskal",
    "Prim",
    "Spfa",
    "bfs",
    "multi_source_bellman_ford",
    "multi_source_bfs",
    "multi_source_dijkstra",
    "single_source_bellman_ford",
    "single_source_bfs",
    "single_source_dijkstra",
]


@not_implemented_for("multigraph")
def BFS(G, node, target=None):
    """Returns unweighted shortest path lengths from one source node."""
    return single_source_bfs(G, node, target=target)


def single_source_bfs(G, source, target=None):
    """Return hop distances. A missing source warns and returns an empty dict.

    A missing target warns and returns all reachable distances. GPU results
    may be immutable. Use ``dict(result)`` for a mutable copy.
    """
    return _eg.bfs(G, source) if target is None else _eg.bfs(G, source, target)


def Spfa(G, node, weight="weight"):
    """Return native SPFA distances, or warn and return [] for a missing node."""
    if not getattr(G, "cflag", False):
        raise EasyGraphError("Please input GraphC or DiGraphC.")
    if node not in G:
        _warn_missing(node, "Source node")
        return []
    import cpp_easygraph

    return cpp_easygraph.cpp_spfa(G, node, weight)


@not_implemented_for("multigraph")
def Dijkstra(G, node, weight="weight"):
    """Returns the length of paths from the certain node to remaining nodes

    Parameters
    ----------
    G : graph
        weighted graph
    node : int

    Returns
    -------
    result_dict : dict
        the length of paths from the certain node to remaining nodes

    Examples
    --------
    Returns the length of paths from node 1 to remaining nodes

    >>> Dijkstra(G,node=1,weight="weight")

    """
    return _eg.single_source_dijkstra(G, node, weight=weight)


@not_implemented_for("multigraph")
def BellmanFord(G, node, weight="weight"):
    """Returns Bellman-Ford shortest path lengths from one source node."""
    return single_source_bellman_ford(G, node, weight=weight)


def _native_weighted_path(G, weight, name, *, callbacks=False):
    """Only kernels that snapshot callback costs may accept a Python function."""
    if not getattr(G, "cflag", False) or (callable(weight) and not callbacks):
        return None
    import cpp_easygraph

    kernel = getattr(cpp_easygraph, name, None)
    if kernel is None:
        import warnings

        warnings.warn(f"{name} is unavailable. Using Python.", stacklevel=3)
    return kernel


def _scalar_cost(cost):
    """Accumulate fixed-width weights at Python precision without changing the graph."""
    numpy = _modules.get("numpy")
    if numpy is not None and (
        isinstance(cost, numpy.generic)
        or (type(cost) is numpy.ndarray and cost.ndim == 0)
    ):
        cost = cost.item()
        # longdouble.item() can still be a NumPy scalar.
        if isinstance(cost, numpy.longdouble) and cost == float(cost):
            cost = float(cost)
    return cost


class _FloatSum(Fraction):
    """An unrounded float distance, distinct from a caller's exact weights."""

    __slots__ = ()


def _rounded(a, b, total):
    return total - a != b or total - b != a


def _signed_sum(a, b):
    """Keep the low bits when rounding could hide or invent a negative cycle."""
    try:
        total = a + b
    except OverflowError:
        if not isinstance(a, float) and not isinstance(b, float):
            raise
    else:
        if not isinstance(total, float):
            # Fraction arithmetic returns the base class even for subclasses.
            if type(total) is Fraction and (
                type(a) is _FloatSum or type(b) is _FloatSum
            ):
                return _FloatSum(total)
            return total
        if not _rounded(a, b, total):
            return total
    return _FloatSum(Fraction(a) + Fraction(b))


def _restore_distances(row):
    """Round only after all signed comparisons have finished."""
    for node, value in row.items():
        if type(value) is _FloatSum:
            try:
                row[node] = float(value)
            except OverflowError:
                row[node] = (
                    value.numerator if value.denominator == 1 else Fraction(value)
                )


def _signed_total(values):
    """Keep small terms through cancellation across ordered pairs."""
    total = 0
    for value in values:
        total = _signed_sum(total, value)
    return total


def _distance_total(values):
    """Sum a reusable row. Distinguish a wide sum from a wide path."""
    try:
        total = sum(values)
    except OverflowError:
        pass
    else:
        if not isinstance(total, float) or isfinite(total) or inf in values:
            return total
    return _signed_total(values)


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def Floyd(G, weight="weight"):
    """Return all-pairs distances by Floyd–Warshall.

    Missing weights cost one. Use ``weight=None`` to count hops. Disconnected
    pairs are at positive infinity. A weight function receives (u, v, data)
    in traversal order. A negative cycle makes shortest paths undefined.
    """
    native = _native_weighted_path(G, weight, "cpp_Floyd")
    if native is not None:
        rows = native(G, weight)
        if weight is not None and G.is_directed():
            # A rounded native diagonal can hide a negative cycle. Row minima
            # are distances to a common zero-cost sink. On reversed arcs they
            # need no further relaxation unless rounding broke an inequality.
            minima = {u: min(row.values()) for u, row in rows.items()}
            if any(d < 0 for d in minima.values()):
                try:
                    _relax_distances(G.pred, minima, weight, exact=True)
                except EasyGraphError as error:
                    raise ValueError("Negative weight cycle detected") from error
        return rows
    labels, rows, check_rounding = _floyd_rows(G, weight)
    result = {u: dict(zip(labels, row)) for u, row in zip(labels, rows)}
    if check_rounding:
        for row in result.values():
            _restore_distances(row)
    return result


def _floyd_rows(G, weight):
    """Compute Python Floyd distances before rounding or building result mappings."""
    callback = callable(weight)
    needs_precision = False
    floating = False
    labels = list(G)
    max_step = float_info.max / max(1, len(labels))
    index = {node: i for i, node in enumerate(labels)}
    infinity = float("inf")
    rows = []
    adj = G.adj
    for i, node in enumerate(labels):
        row = [infinity] * len(labels)
        row[i] = 0
        for v, data in adj[node].items():
            if callback:
                cost = weight(node, v, data)
            else:
                cost = 1 if weight is None else data.get(weight, 1)
            if type(cost) not in (int, float):
                cost = _scalar_cost(cost)
            if not -infinity < cost < infinity:
                raise ValueError("Distances must be finite")
            if cost < 0 or cost > max_step:
                needs_precision = True
            if isinstance(cost, float):
                floating = True
            j = index[v]
            row[j] = min(row[j], cost)
        rows.append(row)

    # Scan each reachable suffix once per intermediate vertex. Keep the
    # original Python numbers, including integers outside the FP64 range.
    check_rounding = needs_precision and floating
    for k, via in enumerate(rows):
        if via[k] < 0:
            raise ValueError("Negative weight cycle detected")
        suffix = [(j, d) for j, d in enumerate(via) if d != infinity]
        for row in rows:
            first = row[k]
            if first == infinity or row is via:
                continue
            for j, last in suffix:
                candidate = _signed_sum(first, last) if check_rounding else first + last
                if candidate < row[j]:
                    row[j] = candidate
    return labels, rows, check_rounding


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
@hybrid("cpp_Prim")
def Prim(G, weight="weight"):
    """Returns the edges that make up the minimum spanning tree

    Parameters
    ----------
    G : graph
        weighted graph

    Returns
    -------
    result_dict : dict
        the edges that make up the minimum spanning tree

    Examples
    --------
    Returns the edges that make up the minimum spanning tree

    >>> Prim(G,weight="weight")

    """
    from heapq import heappop
    from heapq import heappush

    # Keep the historical root and tie order, even for mixed node labels.
    # As before, only the first component is grown by this entry point.
    result_dict = {u: {} for u in G}
    if not result_dict:
        return result_dict
    order = {u: i for i, u in enumerate(result_dict)}
    adjacent = G.adj
    selected = set()
    pending = []
    best = {}
    u = next(iter(result_dict))
    infinity = float("inf")
    while True:
        selected.add(u)
        for v, attrs in adjacent[u].items():
            if v in selected:
                continue
            cost = attrs.get(weight, 1)
            if cost < best.get(v, infinity):
                best[v] = cost
                heappush(pending, (cost, len(selected), order[v], u, v))
        while pending:
            cost, _, _, u, v = heappop(pending)
            if v not in selected:
                result_dict[u][v] = cost
                u = v
                break
        else:
            break
    return result_dict


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
@hybrid("cpp_Kruskal")
def Kruskal(G, weight="weight"):
    """Returns the edges that make up the minimum spanning tree

    Parameters
    ----------
    G : graph
        weighted graph

    Returns
    -------
    result_dict : dict
        the edges that make up the minimum spanning tree

    Examples
    --------
    Returns the edges that make up the minimum spanning tree

    >>> Kruskal(G,weight="weight")

    """
    from operator import itemgetter

    result_dict = {u: {} for u in G}
    # Each undirected edge has two entries sharing the same attributes.
    # Keep its first orientation so stable sorting preserves weight ties.
    edges = []
    labels = list(result_dict)
    position = {u: i for i, u in enumerate(labels)}
    adjacent = G.adj
    for i, u in enumerate(labels):
        for v, attrs in adjacent[u].items():
            j = position[v]
            if i < j:
                edges.append((i, j, attrs.get(weight, 1)))
    edges.sort(key=itemgetter(2))

    # Store parent links in dense lists so traversal never compares labels.
    parent = list(range(len(labels)))
    sizes = [1] * len(labels)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    remaining = len(labels) - 1
    for i, j, cost in edges:
        a, b = root(i), root(j)
        if a == b:
            continue
        if sizes[a] < sizes[b]:
            a, b = b, a
        sizes[a] += sizes[b]
        parent[b] = a
        result_dict[labels[i]][labels[j]] = cost
        remaining -= 1
        if remaining == 0:
            break
    return result_dict


@_check_sources
@not_implemented_for("multigraph")
def bfs(G, source, target=None):
    """Return hop distances, or warn and return {} for a missing source.

    GPU execution may return an immutable dense-backed mapping. Use
    ``dict(result)`` when an independently mutable dictionary is required.
    """
    gpu_result = _path_gpu_runtime_dispatch(
        "single_source_bfs",
        G,
        source=source,
        target=target,
    )
    if gpu_result is not None:
        return gpu_result
    return _bfs_cpu(G, source, target)


def _bfs_cpu(G, source, target):
    if getattr(G, "cflag", False):
        import cpp_easygraph

        result = cpp_easygraph.cpp_bfs_distances(G, source, target)
        # Older extensions emit the stored label even for an equal query key.
        if next(iter(result), source) is not source:
            return {source: 0, **result}
        return result
    # A vertex enters the next frontier only once. The distance mapping
    # records discovery order and doubles as the membership index.
    adj = G.adj
    distance = {source: 0}
    if target is not None and target in distance:
        return distance

    # A narrow frontier can end inside a small component. Wait longer
    # before indexing the rest of the graph. A prepared view costs less.
    size = len(adj) if target is None and type(adj) is dict else 0
    promote = size
    if size >= 256:
        from easygraph.functions._host_paths import _VIEW
        from easygraph.functions._host_paths import ordered_hops

        ready = _VIEW in (getattr(G, "cache", None) or ())
        promote = max(16, size // (128 if ready else 32))
        # A wide first row would be expanded twice before promotion.
        row = adj[source]
        if type(row) is dict and promote <= len(row) < size - 1:
            result = ordered_hops(G, source)
            if result is not None:
                return result
            promote = size
    queue = [source]
    for u in queue:
        hops = distance[u] + 1
        for v in adj[u]:
            if v not in distance:
                distance[v] = hops
                if target is not None and target in distance:
                    return distance
                queue.append(v)
        if promote and len(distance) >= promote:
            if len(distance) >= size:
                break
            if not ready and hops * 8 >= len(distance) and len(distance) < size // 8:
                promote = size // 8
                continue
            result = ordered_hops(G, source)
            if result is not None:
                return result
            promote = size
    return distance


@_check_sources
@not_implemented_for("multigraph")
def multi_source_bfs(G, sources, target=None):
    """Return a source-to-distance-mapping result.

    Missing sources warn once and keep their rows as empty mappings.
    GPU execution may return immutable dense-backed mappings.
    """
    if getattr(G, "_compact_csr", False):
        return {s: _eg.bfs(G, s, target=target) for s in dict.fromkeys(sources)}
    gpu_result = _path_gpu_runtime_dispatch(
        "multi_source_bfs",
        G,
        sources=sources,
        target=target,
    )
    if gpu_result is not None:
        return gpu_result
    return {source: _bfs_cpu(G, source, target) for source in dict.fromkeys(sources)}


@_check_sources
@not_implemented_for("multigraph")
def single_source_dijkstra(G, source, weight="weight", target=None):
    """Return weighted distances, or warn and return {} for a missing source.

    Use `weight=None` for hop counts. A missing weight attribute costs one.
    A callable weight receives (u, v, data) in traversal order.
    Use finite nonnegative weights. For signed weights use BellmanFord.
    GPU execution may return an immutable dense-backed mapping. Use
    ``dict(result)`` when an independently mutable dictionary is required.
    """
    gpu_result = _path_gpu_runtime_dispatch(
        "single_source_dijkstra",
        G,
        source=source,
        weight=weight,
        target=target,
    )
    if gpu_result is not None:
        return gpu_result
    return _dijkstra_cpu(G, source, weight, target)


def _path_weight_flags(G, adj, weight, *, costs=None, pred=None):
    """Check unit cost, nonnegativity and eligibility for the native integer queue."""
    from easygraph.classes.directed_graph import DiGraph
    from easygraph.classes.graph import Graph
    from easygraph.classes.graph import _CacheAwareEdgeAttrDict
    from easygraph.classes.graph import _plain_attr_keys

    if weight is None:
        return True, True, False
    cacheable = (
        type(G) in (Graph, DiGraph)
        and G.edge_attr_dict_factory is dict
        and type(weight) is str
    )
    flags = None
    live = None
    if cacheable:
        from easygraph.classes._native_graphs import _cpp

        key = "__eggpu_path_weights"
        generation = G._mutation_generation
        cached = G.cache.get(key)
        if cached is not None and cached[:2] == (generation, weight):
            if not cached[3]:
                return cached[2]
            # A user key can change the result of dict.get without a write.
            # Only the contribution of the other edges is stable.
            unit, nonnegative, _ = cached[2]
            for attrs in cached[3]:
                cost = attrs.get(weight, 1)
                if not -inf < cost < inf:
                    raise ValueError(
                        "Dijkstra requires finite nonnegative weights. BellmanFord"
                        " requires finite weights."
                    )
                if cost != 1:
                    unit = False
                if cost < 0:
                    nonnegative = False
            if generation != G._mutation_generation:
                raise RuntimeError("Graph changed while checking shortest path weights")
            return unit, nonnegative, False
        scan = getattr(_cpp, "_graph_path_weight_flags", None)
        if scan is not None:
            flags = scan(adj, weight, _CacheAwareEdgeAttrDict)
    if flags is None:
        from itertools import chain

        callback = callable(weight)
        numpy = _modules.get("numpy")
        unit = nonnegative = stable_unit = stable_nonnegative = True
        live = []
        for u, row in adj.items():
            edges = row.items()
            if costs is not None:
                # Use exactly the directed costs we validate, even for a
                # stateful callback. Never share them with another search.
                costs[u] = []
                if pred is not None:
                    edges = chain(edges, pred[u].items())
            for v, attrs in edges:
                cost = (
                    _scalar_cost(weight(u, v, attrs))
                    if callback
                    else attrs.get(weight, 1)
                )
                if costs is not None:
                    costs[u].append((v, cost))
                if not -inf < cost < inf:
                    raise ValueError(
                        "Dijkstra requires finite nonnegative weights. BellmanFord"
                        " requires finite weights."
                    )
                if cacheable:
                    cacheable = type(attrs) is _CacheAwareEdgeAttrDict and (
                        type(cost) in (int, float, bool)
                        or (
                            numpy is not None
                            and isinstance(cost, numpy.generic)
                            and cost.dtype.kind in "iuf"
                            and type(cost) is cost.dtype.type
                        )
                    )
                dynamic = cacheable and not _plain_attr_keys(attrs)
                if dynamic:
                    live.append(attrs)
                if cost != 1:
                    unit = False
                    if not dynamic:
                        stable_unit = False
                if cost < 0:
                    nonnegative = False
                    if not dynamic:
                        stable_nonnegative = False
        flags = unit, nonnegative, False
    if cacheable:
        if generation != G._mutation_generation:
            raise RuntimeError("Graph changed while checking shortest path weights")
        stable = (stable_unit, stable_nonnegative, False) if live else flags
        G.cache[key] = generation, weight, stable, live
    return flags


def _path_costs(G, adj, weight, pred=None):
    """Keep validated callback costs for all sources in a single query."""
    costs = {} if callable(weight) else None
    return costs, _path_weight_flags(G, adj, weight, costs=costs, pred=pred)


def _dijkstra_cpu(
    G, source, weight, target=None, *, cutoff=None, both=False, prepared=None
):
    """Visit settled nodes in order. A radius bounds expansion, including zero-cost ties.
    """
    if weight is None and cutoff is None and not both:
        return _bfs_cpu(G, source, target)
    if getattr(G, "cflag", False) and isinstance(weight, str) and not callable(weight):
        import cpp_easygraph

        return cpp_easygraph.cpp_dijkstra_distances(
            G, source, weight, target, cutoff, both
        )
    from heapq import heappop
    from heapq import heappush
    from itertools import chain
    from itertools import count

    adj = G.adj
    pred = G.pred if both and G.is_directed() else None
    costs, (unit, nonnegative, small) = prepared or _path_costs(G, adj, weight, pred)
    if not nonnegative:
        raise ValueError(
            "Dijkstra requires finite nonnegative weights. Use BellmanFord for signed"
            " weights."
        )
    promote = None
    if cutoff is None and not both:
        if unit:
            return _bfs_cpu(G, source, target)
        if small and len(G) >= 256:
            # Do not build a graph-wide index just to visit a tiny component.
            promote = 1 if len(G) < 2048 else min(128, max(16, len(G) // 512))
    dist = {}
    seen = {source: 0}
    order = count()
    queue = [(0, next(order), source)]
    while queue:
        d, _, v = heappop(queue)
        if v in dist:
            continue
        dist[v] = d
        if target is not None and target in dist:
            break
        if promote is not None and len(dist) == promote:
            from easygraph.functions._host_paths import ordered_lengths

            result = ordered_lengths(G, weight, source, target)
            if result is not None:
                return result
            promote = None
        edges = adj[v].items() if costs is None else costs[v]
        if pred is not None and costs is None:
            edges = chain(edges, pred[v].items())
        for u, data in edges:
            if costs is not None:
                cost = data
            else:
                cost = 1 if weight is None else data.get(weight, 1)
            if type(cost) not in (int, float):
                cost = _scalar_cost(cost)
            candidate = d + cost
            if cutoff is not None and candidate > cutoff:
                continue
            previous = seen.get(u)
            if previous is None or candidate < previous:
                seen[u] = candidate
                heappush(queue, (candidate, next(order), u))
    return dist


@_check_sources
@not_implemented_for("multigraph")
def multi_source_dijkstra(G, sources, weight="weight", target=None):
    """Return distances by source. Native dense rows use NaN for missing sources.

    Missing sources warn once and keep their rows as empty mappings.
    With a target, only settled distances are returned. Remaining entries
    in a native dense row stay at positive infinity.
    GPU execution may return immutable dense-backed mappings.
    """
    native = _native_weighted_path(G, weight, "cpp_dijkstra_rows")
    if native is not None:
        return native(G, sources, weight, target)
    gpu_result = _multi_source_dijkstra_gpu_runtime_dispatch(
        G,
        sources=sources,
        weight=weight,
        target=target,
    )
    if gpu_result is not None:
        return gpu_result
    if getattr(G, "cflag", False) and callable(weight):
        # Native callers keep dense rows in input order, including duplicates.
        import numpy as np

        if sources is None:
            sources = list(G)
        result = np.full((len(sources), len(G)), np.inf)
        index = G.node_index
        first = {}
        for i, source in enumerate(sources):
            if source in first:
                result[i] = result[first[source]]
                continue
            first[source] = i
            for node, distance in _dijkstra_cpu(G, source, weight, target).items():
                result[i, index[node]] = distance
        return result
    return {
        source: _dijkstra_cpu(G, source, weight, target)
        for source in dict.fromkeys(sources)
    }


@_check_sources
@not_implemented_for("multigraph")
def single_source_bellman_ford(G, source, weight="weight", target=None):
    """Return Bellman--Ford distances, or warn and return {} for a missing source.

    GPU execution may return an immutable dense-backed mapping.
    """
    if getattr(G, "_compact_csr", False):
        return _eg.multi_source_bellman_ford(G, [source], weight, target)[source]
    return _bellman_ford(G, source, weight, target)


def _bellman_ford(G, source, weight, target=None, *, total=False, prepared=None):
    """Dispatch once per source and keep unrounded CPU totals on fallback."""
    # The GPU takes an attribute name, not a snapshot of directed callback costs.
    if prepared is None:
        gpu_result = _path_gpu_runtime_dispatch(
            "single_source_bellman_ford",
            G,
            source=source,
            weight=weight,
            target=target,
        )
        if gpu_result is not None:
            return (
                _signed_total(map(float, gpu_result.values())) if total else gpu_result
            )
    return _single_source_bellman_ford_cpu(
        G, source, weight, target, total=total, prepared=prepared
    )


@_check_sources
@not_implemented_for("multigraph")
def multi_source_bellman_ford(G, sources, weight="weight", target=None):
    """Return a source-to-Bellman--Ford-distance-mapping result.

    Missing sources warn once and keep their rows as empty mappings.
    GPU execution may return immutable dense-backed mappings.
    """
    gpu_result = _path_gpu_runtime_dispatch(
        "multi_source_bellman_ford",
        G,
        sources=sources,
        weight=weight,
        target=target,
    )
    if gpu_result is not None:
        return gpu_result
    return {
        source: _single_source_bellman_ford_cpu(G, source, weight=weight, target=target)
        for source in dict.fromkeys(sources)
    }


def _single_source_bellman_ford_cpu(
    G, source, weight="weight", target=None, *, total=False, prepared=None
):
    adj = G.adj
    costs, (unit, nonnegative, _) = prepared or _path_costs(G, adj, weight)
    if unit:
        dist = _bfs_cpu(G, source, target)
    else:
        # On an undirected graph a callback can still price each direction
        # differently. Only a symmetric negative edge proves a cycle by itself.
        symmetric = costs is None and not G.is_directed()
        dist = {source: 0}
        floating = _relax_distances(
            adj, dist, weight, costs, nonnegative=nonnegative, symmetric=symmetric
        )
        if floating:
            if total:
                return _signed_total(dist.values())
            _restore_distances(dist)
    if total:
        return _distance_total(dist.values())
    if target is not None and target in dist:
        return {target: dist[target]}
    return dist


def _relax_distances(
    adj, dist, weight, costs=None, *, nonnegative=False, symmetric=False, exact=False
):
    signed = rounded = floating = False
    inf = float("inf")
    initial = current = dist.copy()
    # Round k uses the previous distances and admits paths of k edges.
    # Only vertices improved in the last round can relax another edge.
    for _ in range(len(adj)):
        changed = {}
        for u, du in current.items():
            edges = adj[u].items() if costs is None else costs[u]
            for v, attrs in edges:
                cost = attrs.get(weight, 1) if costs is None else attrs
                if type(cost) not in (int, float):
                    cost = _scalar_cost(cost)
                if not nonnegative and cost < 0:
                    if symmetric or adj[u] is adj[v]:
                        raise EasyGraphError("Negative weight cycle detected")
                    signed = True
                if exact:
                    candidate = _signed_sum(du, cost)
                else:
                    try:
                        candidate = du + cost
                    except OverflowError:
                        retry = True
                    else:
                        if not nonnegative and isinstance(candidate, float):
                            floating = True
                            rounded = rounded or _rounded(du, cost, candidate)
                        retry = (signed and rounded) or (
                            candidate == inf and v not in dist
                        )
                    if retry:
                        # Replay at most once, using the original callback costs.
                        # Overflow can hide a reachable negative edge entirely.
                        dist.clear()
                        dist.update(initial)
                        return _relax_distances(
                            adj, dist, weight, costs, symmetric=symmetric, exact=True
                        )
                if candidate < dist.get(v, inf):
                    dist[v] = changed[v] = candidate
        if not changed:
            break
        current = changed
    else:
        raise EasyGraphError("Negative weight cycle detected")
    return exact or (signed and floating)


def _multi_source_dijkstra_gpu_runtime_dispatch(
    G, sources, weight="weight", target=None
):
    return _path_gpu_runtime_dispatch(
        "multi_source_dijkstra",
        G,
        sources=sources,
        weight=weight,
        target=target,
    )


def _path_gpu_runtime_dispatch(name, G, **kwargs):
    if not gpu_runtime_enabled():
        return None
    callback = callable(kwargs.get("weight"))
    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if not eggpu_backend.eggpu_backend_enabled():
            return None
        if callback:
            raise NotImplementedError(
                "GPU paths require an edge attribute name or None."
            )
        return getattr(eggpu_backend, name)(G, **kwargs)
    except Exception:
        if callback or gpu_strict_errors() or getattr(G, "_eggpu_bulk_csr", False):
            raise
        return None
