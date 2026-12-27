"""Preserve EasyGraph's settled-node order when projecting GPU distances."""

from collections import deque
from heapq import heappop
from heapq import heappush
from itertools import count
from math import isfinite


def ordered_neighbors(graph, weight):
    """Yield (node, cost) in the graph's public neighbor order."""
    import numpy as np

    adj = graph.adj
    bulk = getattr(graph, "_eggpu_bulk_csr", False)
    if bulk and (adj.costs is None or weight != adj.key):
        weight = None

    def neighbors(u):
        row = adj[u]
        if weight is None:
            for v in row:
                yield v, 1
        elif bulk:
            # Both views share the loaded CSR order, even if the files change.
            yield from zip(row, row.weights)
        else:
            for v, attrs in row.items():
                cost = attrs.get(weight, 1)
                # Match the CPU solver and avoid narrowing a distance to float32.
                yield v, cost.item() if isinstance(cost, np.generic) else cost

    neighbors.unweighted = weight is None
    return neighbors


def settled_prefix(source, target, distance, neighbors):
    """Order equal-length arrivals using public adjacency order, up to target.

    Each vertex enters the queue once, on the first edge attaining its
    already-computed final distance. The heap's insertion ticket preserves
    the public Dijkstra order, including zero-weight edges and arbitrary
    hashable vertex labels. For unit edges discovery order is settlement
    order, so we can stop even in the middle of a high-degree row.
    """
    if getattr(neighbors, "unweighted", False):
        result = {source: 0}
        if target in result:
            return result
        queue = deque([source])
        while queue:
            u = queue.popleft()
            hops = result[u] + 1
            for v, _ in neighbors(u):
                if v in result:
                    continue
                dv = distance(v)
                if dv == hops:
                    result[v] = dv
                    if target in result:
                        return result
                    queue.append(v)
        return result

    tickets = count()
    heap = [(0, next(tickets), source)]
    discovered = {source}
    result = {}
    while heap:
        du, _, u = heappop(heap)
        result[u] = du
        if target in result:
            break
        for v, w in neighbors(u):
            if v in discovered:
                continue
            dv = distance(v)
            if isfinite(dv) and du + w == dv:
                discovered.add(v)
                heappush(heap, (dv, next(tickets), v))
    return result


def _ordered_path_mapping(
    graph, source, values, weight, *, integral=False, start=None, source_count=1
):
    """Give a cooperative result the same visit order as native dense rows."""
    import numpy as np

    orders = None
    # Custom lookups can change without a graph edit. Recompute ties for them.
    if not graph.native and (
        weight is None or (type(weight) is str and not graph._live_attrs)
    ):
        orders = getattr(graph, "_path_orders", None)
        # Only a successful native projection can populate this table.
        if not orders:
            from easygraph.gpu._prepared_graph import _native

            if not hasattr(getattr(_native(), "_CentralityRows", None), "path_order"):
                orders = None
    if orders is not None:
        generation = graph.generation
        if start is None:
            start = graph.index[source]
        if generation != graph.original._mutation_generation:
            raise RuntimeError("Graph changed during shortest path execution")
        key = generation, weight, start
        order = orders.get(key)
        limit = 0
        costs = np.asarray(values, dtype=np.float64)
        if order is None:
            from easygraph.functions._host_paths import _snapshot

            # At most eight source permutations and 4 MiB of vertex IDs.
            n = len(graph.labels)
            limit = min(8, (1 << 20) // max(1, n))
            saved = _snapshot(
                graph.original, weight, create=False, topology_only=weight is None
            )
            if saved is None and graph._attrs:
                # Limit the insertion-order layout to dense enough requests.
                reached = np.count_nonzero(np.isfinite(costs))
                # Dense real networks can have dozens of neighbors per node.
                # Bound the extra layout on such graphs to ~1M entries.
                entries = n + len(graph._attrs)
                if entries <= 16 * reached or (4 * reached >= n and entries <= 1 << 20):
                    # Sparse graphs and longer batches amortize the ordinary layout.
                    if len(graph._attrs) > 16 * n and source_count <= limit:
                        order = graph.cached_path_order(start, costs, weight)
                    if order is None:
                        saved = _snapshot(graph.original, weight)
            if saved is not None:
                order = saved.view.path_order(start, costs, weight is not None)
        if order is not None:
            result = order.apply(graph.labels, source, costs, integral)
            if generation != graph.original._mutation_generation:
                raise RuntimeError("Graph changed during shortest path execution")
            if result is not None:
                if limit:
                    if len(orders) >= limit:
                        orders.pop(next(iter(orders)))
                    orders[key] = order
                return result

    # Only the general fallback needs the legacy dense mapping.
    from easygraph.utils.gpu_eggpu_backend import _DenseDistanceDict

    row = _DenseDistanceDict(graph.labels, values.view(), graph.index)
    adj = graph.original if graph.native else graph.original.adj
    row._order(source, adj, weight)
    # Keep the exact query object and the public dict of Python scalars.
    indices = row._finite_indices()[1:]
    labels = map(graph.labels.__getitem__, memoryview(indices))
    ordered = values[indices]
    if integral:
        ordered = ordered.astype("int64", copy=False)
    result = {source: 0 if integral else 0.0}
    result.update(zip(labels, memoryview(ordered)))
    return result
