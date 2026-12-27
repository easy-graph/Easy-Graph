"""A GPU-resident form of Dial's circular buckets (CACM 1969).

For strictly positive edge lengths <= 16, all tentative distances belong to
the current distance or its next 16 successors. The queues share a bounded
budget. Rebuilding an overflowing bucket from the exact distance array saves
the worst-case cost of reserving a full frontier for each distance.
"""

from functools import lru_cache
from pathlib import Path


_BINS = 17


def admits(n, arcs, bounds):
    """On small or sparse inputs grid barriers cost more than redundant visits."""
    return (
        bounds is not None
        and 0 < bounds[0] <= bounds[1] < _BINS
        and bounds[1] * n < (1 << 32) - 1
        and n >= 1 << 19
        and arcs >= max(48 << 20, 8 * n)
    )


def layout(n, arcs, devices, peak=0):
    """Select an edge tile and an optional bit per settled vertex."""
    from ._cooperative_cuda import l2_capacity

    # Avoid an extra global read on small cache-resident label vectors.
    if n >= 1 << 23 and all(0 < 2 * l2_capacity(d) <= 4 * n for d in devices):
        return 8, True
    if 1 << 27 <= arcs <= 96 * n:
        # With a large hub and otherwise short rows, give crowded
        # bins more space. Double the tile width so the spill buffer
        # still fits in queue_words. For an average row wider than a
        # tile, favor distributing the work across more warps.
        crowded = arcs <= 64 * n and 128 * int(peak) >= n
        return (7 if crowded else 6), False
    return 8, False


def _sparse_factor(edge_bits):
    return 3 if edge_bits == 7 else 2


def queue_size(n, arcs, edge_bits=8, bitmap=False):
    # Labels, per-bucket counters, sparse slots, a spill queue, and bitmap.
    full = n + (arcs >> edge_bits)
    settled = (n + 31) >> 5 if bitmap else 0
    return (
        n
        + _BINS
        + 1
        + (_sparse_factor(edge_bits) * n // _BINS) * _BINS
        + full
        + settled
    )


@lru_cache(maxsize=8)
def kernel(packed, edge_bits, bitmap):
    import cupy as cp

    kernel = cp.RawKernel(
        f"#define BINS {_BINS}\n#define PACKED {int(packed)}\n"
        f"#define SPARSE_FACTOR {_sparse_factor(edge_bits)}LL\n"
        f"#define EDGE_BITS {edge_bits}\n#define BITMAP {int(bitmap)}\n"
        + Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8"),
        "bounded",
        options=("-std=c++17",),
        enable_cooperative_groups=True,
    )
    if not packed:
        from ._bundled_paths import selected

        return selected(kernel, "sssp", edge_bits, bitmap)
    return kernel
