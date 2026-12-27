"""Unweighted local clustering on the traversal CSR.

A loop-free undirected row of degree d has at most d*(d-1)/2 neighbor
pairs. Its sorted prefixes union these pairs without a per-edge weight or
an array of denominators. Weighted, directed and segmented hub queries use
the general kernels in _cooperative_topology.
"""

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import gather_rows
from ._cooperative_cuda import split_rows
from ._prepared_graph import _native
from ._prepared_graph import result_mapping
from ._transpose import forward


@lru_cache(maxsize=1)
def _kernel():
    from pathlib import Path

    import cupy as cp

    source = Path(__file__).with_name("_triangles.cuh").read_text(encoding="utf-8")
    return cp.RawKernel(source, "pairs")


def _coefficients(graph, values):
    """Materialize fresh values without allocating a float for every zero."""
    if getattr(graph, "array_output", False):
        return values
    if 256 <= graph.n <= 1 << 18 and type(graph.labels) is tuple:
        convert = getattr(_native(), "_graph_coefficients", None)
        if convert is not None:

            def template():
                # At most one extra dictionary for this bounded graph size.
                # General dense vectors cost less to convert directly.
                fraction = 0.60 if graph.n <= 2048 else 0.35
                if np.count_nonzero(values) <= fraction * graph.n:
                    return dict.fromkeys(graph.labels, 0.0)
                return None

            blank = graph.host_cache("triangles.zeros", template, dependency=None)
            if blank is not None:
                result = convert(graph.labels, values, blank)
                if result is not None:
                    return result
    return result_mapping(graph.labels, values)


def simple_rows(graph, device_count, threshold):
    def build():
        if graph.compact:
            edges = graph.original.number_of_edges()
            loops = graph.original._loop_count
        else:
            u, v, _ = graph.edges()
            edges = len(u)
            loops = np.any(u == v)
        if edges >= 1 << 27 or (device_count > 1 and edges > 1 << 22) or loops:
            return None
        ptr, col, _ = graph.csr()
        if len(col) and np.max(np.diff(ptr)) > threshold:
            return None
        return ptr, col

    return graph.host_cache(
        ("triangles.simple", device_count > 1, threshold), build, dependency=None
    )


def simple_clustering(graph, devices, threshold):
    import cupy as cp

    state = simple_rows(graph, len(devices), threshold)
    if state is None:
        return None
    pending = []
    kernel = _kernel()
    for d, lo, hi in split_rows(graph.n, devices, getattr(graph, "rates", None)):
        with cp.cuda.Device(d):
            ptr, col = forward(graph, d, topology=state)
            out = cp.empty(hi - lo, dtype=cp.float64)
            kernel(
                ((hi - lo + 3) // 4,),
                (128,),
                (ptr, col, np.int32(lo), np.int32(hi - lo), out),
            )
            pending.append((d, out))
    if getattr(graph, "device_output", False):
        from ._device_output import rows

        return rows(pending)
    return _coefficients(graph, gather_rows(pending))
