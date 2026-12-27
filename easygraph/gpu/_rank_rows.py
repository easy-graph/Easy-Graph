"""Stable assignment of high-degree rows to PageRank warps and tiles."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ._prefix import inclusive


_CUDA = Path(__file__).with_name("_rank_rows.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _kernel():
    import cupy as cp

    from ._bundled_paths import named

    return named(cp.RawKernel(_CUDA, "classify"), "classify")


def schedule(ptr, arcs):
    """Scan one count per block and size all outputs with one host read."""
    import cupy as cp

    n = len(ptr) - 1
    if not n or arcs <= 32:
        return cp.empty(0, dtype=cp.int32), None, None
    blocks = (n + 127) // 128
    counts = cp.zeros(blocks + 1, dtype=cp.int64)
    null = np.uint64(0)
    kernel = _kernel()
    kernel((blocks,), (128,), (ptr, np.int32(n), counts, null, null, null))
    counts = inclusive(counts)
    total = int(counts[-1])
    hubs = cp.empty(total & 0xFFFFFFFF, dtype=cp.int32)
    tiles = total >> 32
    if not len(hubs):
        return hubs, None, None
    starts = owners = null
    if tiles:
        starts = cp.empty(len(hubs) + 1, dtype=cp.int32)
        owners = cp.empty(tiles, dtype=cp.int32)
    kernel((blocks,), (128,), (ptr, np.int32(n), counts, hubs, starts, owners))
    return (hubs, starts, owners) if tiles else (hubs, None, None)
