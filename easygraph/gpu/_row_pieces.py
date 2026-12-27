"""Bounded, topology-only worklists for high-degree rows in a sorted CSR.

The first entry stores a task count. Each subsequent entry is (row,
absolute edge offset). The first chunk stays with its vertex. This bounds
the number of extra pieces by floor(number of arcs / chunk) without a
host synchronization or a prefix array of length n.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _builder():
    import cupy as cp

    from ._bundled_paths import named

    kernel = cp.RawKernel(
        Path(__file__).with_name("_row_pieces.cuh").read_text(encoding="utf-8"),
        "split_rows",
    )
    return named(kernel, "split_rows")


def build_pieces(ptr, arcs, chunk):
    """Build a worklist for a full CSR or one contiguous row partition."""
    import cupy as cp

    n = len(ptr) - 1
    result = cp.zeros((1 + arcs // chunk, 2), dtype=cp.int32)
    if n and arcs > chunk:
        _builder()(
            ((n + 255) // 256,), (256,), (ptr, result, np.int32(n), np.int32(chunk))
        )
    return result


def pieces(graph, device, ptr, arcs, chunk, *, reverse=False):
    return graph.device_cache(
        device,
        ("row.pieces", reverse, chunk),
        lambda: build_pieces(ptr, arcs, chunk),
        dependency=None,
    )
