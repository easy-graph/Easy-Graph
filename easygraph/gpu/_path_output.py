"""Preserve EasyGraph's settled-node order when projecting GPU distances."""

from heapq import heappop, heappush
from itertools import count
from math import isfinite


def ordered_neighbors(graph, weight):
    """Yield (node, cost) in the graph's public neighbor order."""
    if hasattr(graph, "offsets_path") and hasattr(graph, "indices_path"):
        import numpy as np

        rows = np.memmap(graph.offsets_path, mode="r", dtype=np.int32)
        cols = (
            np.memmap(graph.indices_path, mode="r", dtype=np.int32)
            if graph.num_entries
            else ()
        )
        weights = None
        if weight is not None and graph.num_entries:
            if graph.weights_path is None or graph.weight_key != weight:
                raise NotImplementedError(
                    f"CSR input does not contain edge attribute {weight!r}"
                )
            weights = np.memmap(graph.weights_path, mode="r", dtype=np.float64)

        def neighbors(u):
            for i in range(int(rows[u]), int(rows[u + 1])):
                yield int(cols[i]), (1 if weights is None else float(weights[i]))
    else:
        adj = graph.adj

        def neighbors(u):
            for v, attrs in adj[u].items():
                yield v, (1 if weight is None else attrs.get(weight, 1))

    return neighbors


def settled_prefix(source, target, distance, neighbors):
    """Order equal-length arrivals using public adjacency order, up to target.

    Each vertex enters the queue once, on the first edge attaining its
    already-computed final distance. The heap's insertion ticket preserves
    the public Dijkstra order, including zero-weight edges and arbitrary
    hashable vertex labels. For unit edges the same order is BFS order.
    """
    tickets = count()
    heap = [(0, next(tickets), source)]
    discovered = {source}
    result = {}
    while heap:
        du, _, u = heappop(heap)
        result[u] = du
        if u == target:
            break
        for v, w in neighbors(u):
            if v in discovered:
                continue
            dv = distance(v)
            if isfinite(dv) and du + w == dv:
                discovered.add(v)
                heappush(heap, (dv, next(tickets), v))
    return result
