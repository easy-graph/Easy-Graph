"""Bit-parallel breadth-first search for exact unweighted WF closeness.

Each word carries the reachability of 32 sources through one incoming row.
Successive words encode vertices reachable in at most k and k+1 steps. New
bits, counted at their first level, give both WF sufficient statistics. A
warp transposes its 32x32 bit matrix in registers before counting per source.
See Then et al., PVLDB 8(4), 2014, for the multi-source BFS formulation.
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid
from ._cooperative_cuda import split_rows
from ._operations import BIT_DEPTH_LIMIT
from ._prepared_graph import result_list
from ._transpose import forward
from ._transpose import inbound_index


@lru_cache(maxsize=1)
def _kernel():
    from pathlib import Path

    import cupy as cp

    source = Path(__file__).with_name("_bit_closeness.cuh").read_text(encoding="utf-8")
    return cp.RawKernel(
        source,
        "walks",
        options=("--std=c++17",),
        enable_cooperative_groups=True,
    )


def closeness(graph, devices, selected, count, base=0):
    """Return exact scores or ask the queue-based implementation to retry."""
    import cupy as cp

    n = graph.n
    parts = tuple(split_rows(count, devices, getattr(graph, "rates", None), tile=32))
    caps = [cooperative_blocks(os.getpid(), d) for d, _, _ in parts]
    # Do not speculate repeatedly on a layout with long distances. A
    # structural edit invalidates this hint with the other host layouts.
    hint = graph.host_cache("closeness.depth-limit", dict, dependency=None)
    if not all(caps) or hint:
        return None
    rows, cols, _ = graph.csr()
    pending = []
    work = []
    for (device, lo, hi), cap in zip(parts, caps):
        with cp.cuda.Device(device):
            if graph.directed:
                (ptr, col), _ = inbound_index(graph, device, 0, n)
            else:
                ptr, col = forward(graph, device, topology=(rows, cols))
            length = hi - lo
            # A pair of 32-bit masks per vertex per active group, never an
            # n by n distance matrix. Oversized inputs use the ordinary BFS.
            budget = 128 << 20
            if n * ((length + 31) >> 5) * 8 > (4 << 20):
                budget = min(budget, cp.cuda.runtime.memGetInfo()[0] // 16)
            batch = min(cap // 2, 64, max(1, budget // (8 * n)), (length + 31) >> 5)
            ids = (
                np.uint64(0)
                if selected is None
                else cp.asarray(selected[lo:hi], dtype=cp.int32)
            )
            current = cp.empty((batch, n), dtype=cp.uint32)
            following = cp.empty_like(current)
            changed = cp.empty(3, dtype=cp.uint32)
            reach = cp.empty(batch * 32, dtype=cp.uint64)
            distances = cp.empty_like(reach)
            scores = cp.empty(length + 1)
            work.append((ids, ptr, col, current, following, changed, reach, distances))
            for offset in range(0, length, batch * 32):
                size = min(batch * 32, length - offset)
                groups = (size + 31) >> 5
                maximum = cap
                if n >= 1 << 17 and len(cols) < 7 * n:
                    # More resident warps can hide gathers through short rows.
                    maximum = cooperative_grid(_kernel(), 2 * cap, cap)
                blocks = min(maximum, groups * ((n + 127) // 128))
                _kernel()(
                    (blocks,),
                    (128,),
                    (
                        ptr,
                        col,
                        ids,
                        np.int32(base + lo),
                        np.int32(n),
                        np.int32(offset),
                        np.int32(size),
                        np.int32(groups),
                        current,
                        following,
                        changed,
                        reach,
                        distances,
                        scores,
                        np.int32(length),
                        np.int32(BIT_DEPTH_LIMIT),
                    ),
                )
            pending.append((device, lo, hi, scores))
    if getattr(graph, "device_output", False):
        from ._device_output import rows

        observed = 0
        for d, _, _, scores in pending:
            with cp.cuda.Device(d):
                observed = max(observed, int(scores[-1]))
        if observed:
            graph.record_hops(observed)
        result = rows([(d, scores[:-1]) for d, _, _, scores in pending])
        with cp.cuda.Device(pending[0][0]):
            if not bool(cp.all(result >= 0)):
                hint["queue"] = True
                return None
        return result
    # Send the distance bound with the scores. Each next shard overwrites
    # the previous trailing scalar after the host has consumed it.
    values = np.empty(count + 1)
    observed = 0
    for device, lo, hi, scores in pending:
        with cp.cuda.Device(device):
            scores.get(out=values[lo : hi + 1])
        observed = max(observed, int(values[hi]))
    if observed:
        graph.record_hops(observed)
    result = values[:count]
    if not np.all(result >= 0):
        # Recompute rather than returning a truncated reachability score.
        hint["queue"] = True
        return None
    return result if getattr(graph, "array_output", False) else result_list(result)
