import easygraph as eg

from easygraph.utils import *
from easygraph.utils.gpu_runtime import *


__all__ = [
    "k_core",
]


from typing import TYPE_CHECKING
from typing import List
from typing import Union


if TYPE_CHECKING:
    from easygraph import Graph


@hybrid("cpp_k_core")
def k_core(G: "Graph") -> Union["Graph", List]:
    """Return unweighted core numbers in the graph's node-index order.

    Each value is the largest k for which its vertex belongs to a k-core.
    Edge weight attributes do not affect the degree used for decomposition.
    """
    gpu_result = _k_core_gpu_runtime_dispatch(G)
    if gpu_result is not None:
        return gpu_result

    if getattr(G, "_eggpu_bulk_csr", False):
        from cpp_easygraph import cpp_cpu_k_core

        return cpp_cpu_k_core(G.cpp()).tolist()

    from itertools import chain
    from itertools import repeat

    core = dict(G.degree(weight=None))
    if not core:
        return []
    order = tuple(G)
    # Bucket decomposition. Process each incidence once, without searching
    # and deleting neighbors in Python lists (quadratic on a star).
    bins = [0] * (max(core.values()) + 1)
    for degree in core.values():
        bins[degree] += 1
    start = 0
    for k, count in enumerate(bins):
        bins[k], start = start, start + count
    cursor = bins.copy()
    nodes = [None] * len(order)
    positions = {}
    for v in order:
        k = core[v]
        nodes[cursor[k]] = v
        positions[v] = cursor[k]
        cursor[k] += 1
    directed = G.is_directed()
    parallel = G.is_multigraph()
    adj = G.adj
    pred = G.pred if directed else None

    def neighbors(row):
        if not parallel:
            return row
        return chain.from_iterable(repeat(v, len(keys)) for v, keys in row.items())

    for v in nodes:
        # Both directions contribute independently to a directed core.
        incident = neighbors(adj[v])
        if directed:
            incident = chain(incident, neighbors(pred[v]))
        for u in incident:
            k = core[u]
            if k <= core[v]:
                continue
            i, j = positions[u], bins[k]
            old = nodes[j]
            positions[old], positions[u] = i, j
            nodes[i], nodes[j] = old, u
            bins[k] += 1
            core[u] -= 1
    return [core[v] for v in order]


def _k_core_gpu_runtime_dispatch(G):
    if not gpu_runtime_enabled():
        return None
    try:
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if eggpu_backend.eggpu_backend_enabled():
            return eggpu_backend.k_core(G)
    except Exception:
        if gpu_strict_errors() or getattr(G, "_eggpu_bulk_csr", False):
            raise
    return None
