"""Keep frequently read PageRank sources adjacent in a private incoming CSR.

Only the source of each arc changes coordinate system. Destination rows,
the exchange protocol, iterations, residuals and public results all use the
original user order. A different consumer can recover ordinary IDs in one
linear gather without another graph upload or transpose.
"""

import numpy as np


def threshold(rows, l2):
    """Use at most half the L2 for a hot float vector, based on a bounded sample."""
    n = len(rows) - 1
    if not l2 or 4 * n < 2 * l2 or int(rows[-1]) < 12 * n:
        return 0
    ids = np.linspace(0, n - 1, min(n, 16384), dtype=np.int64)
    degrees = rows[ids + 1] - rows[ids]
    count = int(len(ids) * l2 / (8 * n))
    if not count:
        return 0
    cut = max(2, int(np.partition(degrees, -count)[-count]))
    hot = degrees >= cut
    # Many equal degrees can enlarge the working set. A regular graph or
    # a weakly skewed distribution cannot pay for the extra vector pass.
    if hot.sum() > count * 1.25 or degrees[hot].sum() < 0.5 * degrees.sum():
        return 0
    return cut


def select(graph, device, projection, tolerance):
    if (
        not projection
        or graph.rank_precision != "auto"
        or tolerance < 1.0e-7
        or graph.n < (1 << 20)
        or not graph.directed
    ):
        return 0
    from ._cooperative_cuda import l2_capacity
    from ._transpose import reciprocal

    l2 = l2_capacity(device)
    if not l2 or 4 * graph.n < 2 * l2:
        return 0

    def choose():
        cut = threshold(graph.csr()[0], l2)
        return 0 if not cut or reciprocal(graph, device) else cut

    return graph.host_cache(("rank.cutoff", l2), choose, dependency=None)


def order(rows, cut):
    """Stable partition and its inverse. Every slot has a single writer."""
    import cupy as cp

    degree = cp.ElementwiseKernel(
        "raw int32 row, int32 cutoff",
        "int32 hot",
        "hot = (row[i+1]-row[i] >= cutoff);",
        "easygraph_rank_group",
    )
    group = cp.ElementwiseKernel(
        "int32 group, int32 prefix, int32 count",
        "int32 slot, raw int32 inverse",
        """
        slot = group ? prefix-1 : count+(int(i)-prefix);
        inverse[slot]=int(i);
        """,
        "easygraph_rank_order",
    )
    hot = degree(rows, np.int32(cut), size=len(rows) - 1)
    prefix = cp.cumsum(hot, dtype=cp.int32)
    forward, inverse = cp.empty_like(hot), cp.empty_like(hot)
    group(hot, prefix, prefix[-1:], forward, inverse)
    return forward, inverse


def index(graph, device, lo, hi, copies, cut):
    """Apply the permutation during construction without copying the edge list."""
    from ._transpose import incoming

    original = None

    def build():
        nonlocal original
        row, src, original, inverse = incoming(graph, device, lo, hi, copies, cut=cut)
        return row, src, inverse

    result = graph.device_cache(
        device, ("rank.grouped", lo, hi), build, dependency=None
    )
    return result, original


def gather(values, inverse, target):
    """Convert to the active precision in the same pass as the permutation."""
    import cupy as cp

    lookup = cp.ElementwiseKernel(
        "raw float64 x, int32 original",
        "T out",
        "out = T(x[original]);",
        "easygraph_rank_gather",
    )
    lookup(values, inverse, target)
    return target
