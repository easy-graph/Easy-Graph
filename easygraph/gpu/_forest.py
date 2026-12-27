"""Exact Boruvka contraction with a deterministic, global edge order.

A strict (weight, original edge position) key means the lightest edge crossing
a cut also belongs to the minimum forest of its own edge partition. Solve
those partitions independently. Only their surviving ranks, at most one per
vertex on each GPU, are needed by the final contraction.
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid
from ._cooperative_cuda import download
from ._device_output import copy_part


@lru_cache(maxsize=1)
def _kernel():
    from pathlib import Path

    import cupy as cp

    source = Path(__file__).with_name("_forest.cuh").read_text(encoding="utf-8")

    return cp.RawKernel(
        source, "forest", options=("-std=c++17",), enable_cooperative_groups=True
    )


def _solve(uv, n, count, offset, limit, taken, rounds=None, candidates=None, work=None):
    import cupy as cp

    if work is None:
        work = cp.empty(3 * n + 2, dtype=cp.int32)
    kernel = _kernel()
    blocks = cooperative_grid(
        kernel, min(limit * 2, max(1, (max(n, count) + 255) // 256)), limit
    )
    kernel(
        (blocks,),
        (128,),
        (
            uv,
            np.int32(n),
            np.int32(count),
            np.int32(offset),
            candidates if candidates is not None else np.uint64(0),
            work,
            work[n:],
            work[2 * n :],
            work[3 * n :],
            taken,
            rounds if rounds is not None else np.uint64(0),
        ),
    )
    return work


def run(graph, devices, weight, ignore_nan, u, v, ranked, ordered, device_edges=False):
    import cupy as cp

    n, m, width = graph.n, len(ranked), len(devices)
    if not m or max(m, n * width) >= 1 << 31:
        return None
    limits = [cooperative_blocks(os.getpid(), d) for d in devices]
    if not all(limits):
        return None

    def columns(lo, hi):
        def build():
            ids = ranked[lo:hi]
            uv = np.empty((hi - lo, 2), dtype=np.int32)
            uv[:, 0], uv[:, 1] = u[ids], v[ids]
            return cp.asarray(uv)

        return build

    root = devices[0]
    buffers = []
    with cp.cuda.Device(root):
        output = cp.empty((2 if ordered else 1, n), dtype=cp.int32)
        rounds = output[1] if ordered else None
        ranks = cp.empty((width, n), dtype=cp.int32) if width > 1 else output
    try:
        for k, d in enumerate(devices):
            lo, hi = k * m // width, (k + 1) * m // width
            with cp.cuda.Device(d):
                # The root stores the full endpoint table. Each worker
                # uses only its own contiguous slice of the global order.
                end = m if not k else hi
                uv = graph.device_cache(
                    d,
                    ("forest", lo, end, weight, ignore_nan),
                    columns(lo, end),
                    dependency=weight,
                )
                picked = ranks[0] if not k else cp.empty(n, dtype=cp.int32)
                temp = _solve(
                    uv,
                    n,
                    hi - lo,
                    lo,
                    limits[k],
                    picked,
                    rounds if width == 1 else None,
                )
                buffers.append((d, uv, picked, temp))
        if width > 1:
            with cp.cuda.Device(root):
                stream = cp.cuda.get_current_stream()
                for k, (d, _, picked, _) in enumerate(buffers[1:], 1):
                    if not can_read_peers(os.getpid(), (min(root, d), max(root, d))):
                        copy_part(ranks[k], picked)
                        continue
                    with cp.cuda.Device(d):
                        cp.cuda.get_current_stream().synchronize()
                    cp.cuda.runtime.memcpyPeerAsync(
                        ranks[k].data.ptr,
                        root,
                        picked.data.ptr,
                        d,
                        picked.nbytes,
                        stream.ptr,
                    )
                _solve(
                    buffers[0][1],
                    n,
                    width * n,
                    0,
                    limits[0],
                    output[0],
                    rounds,
                    ranks,
                    buffers[0][3],
                )
        with cp.cuda.Device(root):
            if device_edges:
                # Global ranks are unique. For Boruvka group by round
                # before breaking ties by rank, as on the host.
                take = output[0] >= 0
                chosen = output[0, take]
                if ordered:
                    keys = (output[1, take].astype(cp.int64) << 32) + chosen
                    chosen = chosen[cp.argsort(keys)]
                else:
                    chosen.sort()
                edges = buffers[0][1][chosen].astype(cp.int64)
                cp.cuda.get_current_stream().synchronize()
                return edges
            rows = download(output)
    except BaseException:
        for d in devices:
            with cp.cuda.Device(d):
                cp.cuda.get_current_stream().synchronize()
        raise
    mask = rows[0] >= 0
    selected = rows[0, mask]
    if ordered:
        selected = selected[np.lexsort((selected, rows[1, mask]))]
    return selected
