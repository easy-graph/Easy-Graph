"""Degree peeling without a host incidence sort or a per-level host barrier.

Each GPU computes one interval [lo, hi) of core numbers. It removes the
subgraph below lo in a single cascade, emits only levels in its interval and
stops at hi. The outputs have disjoint support and need one final reduction.
Compare Batagelj & Zaversnik (arXiv:cs/0310049) and PICO (arXiv:2402.15253).
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid


@lru_cache(maxsize=1)
def _kernel():
    from pathlib import Path

    import cupy as cp

    from ._components import union_source

    source = Path(__file__).with_name("_peeling.cuh").read_text(encoding="utf-8")
    return cp.RawKernel(
        union_source() + source,
        "eg_core_peel",
        options=("-std=c++17",),
        enable_cooperative_groups=True,
    )


def _pivot(graph, directed):
    """Estimate the spread of active levels using a bounded row sample."""
    rows, columns, _ = graph.csr()
    avg = (2 if directed else 1) * len(columns) / graph.n
    i = np.linspace(0, graph.n - 1, min(graph.n, 4096), dtype=np.int32)
    degree = rows[i + 1] - rows[i]
    # The variance of outgoing arcs is a poor proxy for total degree
    # when most vertices have no outgoing arc.
    skew = 1.0
    if np.count_nonzero(degree) > len(degree) // 2:
        skew = float(np.std(degree)) / max(1.0, float(np.mean(degree)))
    return max(2.0, avg * min(6.0, max(1.0, skew)))


def _bands(graph, directed, width):
    # A slow worker is assigned a shorter interval. A badly estimated cut
    # only changes the amount of parallelism, never a vertex's core number.
    limit = (1 << 32) - 1
    if width == 1:
        return ((1, limit),)
    pivot = graph.host_cache(
        "core.pivot", lambda: _pivot(graph, directed), dependency=None
    )
    rates = graph.rates or (1.0,) * width
    cuts = [1]
    for i in range(1, width):
        point = 1 + round(2 * pivot * sum(rates[:i]) / sum(rates))
        cuts.append(max(cuts[-1] + 2, min(point, limit - 2 * (width - i))))
    return zip(cuts, cuts[1:] + [limit])


def _peel(graph, device, outgoing, blocks, lo, hi, symmetric):
    import cupy as cp

    from ._transpose import inbound_index

    n = graph.n
    ptr, col = outgoing
    if graph.directed and not symmetric:
        (back, src), _ = inbound_index(graph, device, 0, n, outgoing=outgoing)
    else:
        back = src = np.uint64(0)
    check_loop = not graph.directed and (
        not graph.compact or graph.original._loop_count > 0
    )
    # One launch-local scratch allocation. Keep the returned vector
    # separate so device results cannot pin the four temporary arrays.
    scratch = cp.empty(4 * n + 8, dtype=cp.uint32)
    answer = cp.empty(n, dtype=cp.uint32)
    base = scratch.data.ptr
    stride = 4 * n
    kernel = _kernel()
    # See blocks_for in _peeling.cuh. Only the single-device, undirected
    # kernel can use the extra row groups. Keep every band on its usual grid.
    m = col.size
    if (
        not graph.directed
        and lo == 1
        and hi == 0xFFFFFFFF
        and 2048 <= n <= 24576
        and 5 * n <= m <= 48 * n
    ):
        cap = blocks // 2 if n <= 8192 and m >= 24 * n else blocks
        size = cooperative_grid(kernel, min(cap, (n + 15) // 16), blocks)
    else:
        size = min(blocks // 2, cooperative_grid(kernel, (n + 127) // 128, blocks))
    kernel(
        (size,),
        (128,),
        (
            ptr,
            col,
            back,
            src,
            scratch,
            answer,
            np.uint64(base + stride),
            np.uint64(base + 2 * stride),
            np.uint64(base + 3 * stride),
            np.uint64(base + 4 * stride),
            np.uint32(n),
            np.uint32(lo),
            np.uint32(hi),
            np.uint32(2 if symmetric else 1),
            np.uint8(check_loop),
        ),
    )
    return answer


def _collect(pending, dense):
    """Overlap the independent copies, or merge over peer links on-device."""
    import cupy as cp

    from ._cooperative_cuda import can_read_peers
    from ._cooperative_cuda import download
    from ._cooperative_cuda import host_parts
    from ._prepared_graph import result_list

    devices = tuple(d for d, _ in pending)
    owner, result = pending[0]
    if len(devices) == 1:
        with cp.cuda.Device(owner):
            values = download(result)
    elif can_read_peers(os.getpid(), devices):
        with cp.cuda.Device(owner):
            buffer = cp.empty_like(result)
            stream = cp.cuda.get_current_stream()
            try:
                for d, vector in pending[1:]:
                    with cp.cuda.Device(d):
                        cp.cuda.get_current_stream().synchronize()
                    cp.cuda.runtime.memcpyPeerAsync(
                        buffer.data.ptr,
                        owner,
                        vector.data.ptr,
                        d,
                        vector.nbytes,
                        stream.ptr,
                    )
                    cp.maximum(result, buffer, out=result)
                values = download(result)
            except BaseException:
                stream.synchronize()
                raise
    else:
        copies = host_parts(pending)
        values = copies[0]
        if dense and len(copies) == 2:
            return np.maximum(values, copies[1], dtype=np.int64)
        for part in copies[1:]:
            np.maximum(values, part, out=values)
    return values.astype(np.int64) if dense else result_list(values)


def core_numbers(graph, devices):
    import cupy as cp

    from ._transpose import forward
    from ._transpose import forward_copies
    from ._transpose import reciprocal

    n = graph.n
    rows, columns, _ = graph.csr()
    m = len(columns)
    if n >= 1 << 31 or m >= 1 << 31:
        return None
    limits = [cooperative_blocks(os.getpid(), d) for d in devices]
    if not all(limits):
        return None
    copies = forward_copies(graph, devices, rows, columns)
    first = devices[0]
    with cp.cuda.Device(first):
        outgoing = forward(graph, first, topology=(rows, columns), copies=copies)
    # A proven reciprocal digraph has twice the single-row degree in
    # every induced subgraph (including loops). Peel once and scale by two.
    symmetric = graph.directed and reciprocal(graph, first, outgoing=outgoing)
    bands = _bands(graph, graph.directed and not symmetric, len(devices))
    pending = []
    for device, limit, (lo, hi) in zip(devices, limits, bands):
        with cp.cuda.Device(device):
            if device != first:
                outgoing = forward(
                    graph, device, topology=(rows, columns), copies=copies
                )
            pending.append(
                (device, _peel(graph, device, outgoing, limit, lo, hi, symmetric))
            )
    if getattr(graph, "device_output", False):
        from ._device_output import reduce_scores

        return reduce_scores(pending, n, core=True)
    return _collect(pending, graph.array_output)
