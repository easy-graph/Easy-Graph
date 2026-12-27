"""Sufficient certificate for singleton SCCs on almost ordered compact inputs.

Choose either positional order as an initial integer rank r. Ignore loops:
they cannot merge different vertices. Seek r[u] >= r[v] + 1 for every arc
u -> v with u != v. A feasible assignment rules out every nontrivial cycle.
The sample below selects an attempt only. The GPU checks every row.

Sorted rows let us seed the largest violation per source in constant time.
Propagate each increase backwards. Devices may own disjoint sets of seeds:
on convergence the pointwise maximum of their ranks satisfies every edge,
since each seed covers a whole row and every increase visits all predecessors.
A full queue, an excessive rank or unfinished propagation rejects the
certificate. The ordinary SCC algorithm then handles the input unchanged.
"""

from functools import lru_cache

import numpy as np


_CUDA = r"""
#include <cooperative_groups.h>
using Count = unsigned long long;
__device__ void submit(uint2* work, Count* count, int capacity, int v, unsigned rank) {
    auto slot = atomicAdd(count, 1ULL);
    if (slot < capacity) work[slot] = make_uint2(v, rank);
}

extern "C" __global__ void seed(const int* ptr, const int* col, int n, int reversed, int lo,
                                int hi, int capacity, uint2* jobs, Count* counts) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long u = lo + tid; u < hi; u += gridDim.x * blockDim.x) {
        int start = ptr[u], end = ptr[u + 1];
        if (start == end) continue;
        int v = col[reversed ? start : end - 1];
        if (reversed ? v < u : v > u)
            submit(jobs, counts, capacity, u, reversed ? n - v : v + 1);
    }
}

extern "C" __global__ void propagate(const int* ptr, const int* src, int n, int reversed,
                                     int capacity, uint2* jobs, uint2* next, unsigned* ranks,
                                     Count* counts) {
    auto grid = cooperative_groups::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    for (unsigned pass = 0; pass < 64; ++pass) {
        Count count = counts[pass % 3];
        if (!count) {
            if (!tid) counts[3] = 1;
            return;
        }
        if (count > capacity) return;
        if (!tid) counts[(pass + 2) % 3] = 0;
        Count* following = counts + (pass + 1) % 3;
        for (int i = tid / 32; i < count; i += gridDim.x * (blockDim.x / 32)) {
            uint2 job = jobs[i];
            int v = job.x;
            // No simple path increases the initial maximum by more than n-1.
            if (job.y >= 2u * unsigned(n) - 1u) {
                if (!lane) atomicMax(following, Count(capacity) + 1);
                continue;
            }
            for (long long j = (long long)ptr[v] + lane; j < ptr[v + 1]; j += 32) {
                int u = src[j];
                unsigned initial = reversed ? n - u - 1 : u;
                if (u != v && initial <= job.y && atomicMax(ranks + u, job.y + 1) < job.y + 1)
                    submit(next, following, capacity, u, job.y + 1);
            }
        }
        grid.sync();
        uint2* tmp = jobs;
        jobs = next;
        next = tmp;
    }
}
"""


@lru_cache(maxsize=2)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(
        _CUDA,
        name,
        options=("-std=c++17",),
        enable_cooperative_groups=True,
    )


def _direction(graph):
    row, col, _ = graph.csr()
    positions = np.linspace(0, graph.n - 1, 1024, dtype=np.int32)
    nonempty = positions[row[positions] != row[positions + 1]]
    allowed = len(nonempty) // 64
    if np.count_nonzero(col[row[nonempty + 1] - 1] > nonempty) <= allowed:
        return 0
    if np.count_nonzero(col[row[nonempty]] < nonempty) <= allowed:
        return 1
    return None


def singletons(n, devices):
    """Construct the canonical labels in parallel when host writes dominate."""
    if n < (1 << 19):
        return np.arange(n, dtype=np.int32)
    import cupy as cp

    from ._cooperative_cuda import gather_rows
    from ._cooperative_cuda import split_rows

    segments = []
    for d, lo, hi in split_rows(n, devices):
        with cp.cuda.Device(d):
            segments.append((d, cp.arange(lo, hi, dtype=cp.int32)))
    return gather_rows(segments)


def certified(graph, devices, limits):
    """Check all rows on every invocation. Only the order hint is retained."""
    import cupy as cp

    from ._cooperative_cuda import cooperative_grid
    from ._transpose import forward
    from ._transpose import forward_copies
    from ._transpose import inbound_index

    direction = graph.host_cache(
        "scc.direction", lambda: _direction(graph), dependency=None
    )
    if direction is None:
        return False
    n = graph.n
    capacity = max(2048, min(1 << 18, n // 32))
    copies = forward_copies(graph, devices, *graph.csr()[:2])
    work = []
    for i, d in enumerate(devices):
        with cp.cuda.Device(d):
            data = forward(graph, d, copies=copies)
            lo, hi = n * i // len(devices), n * (i + 1) // len(devices)
            jobs = cp.empty((capacity, 2), dtype=cp.uint32)
            counts = cp.zeros(4, dtype=cp.uint64)
            seed = _kernel("seed")
            size = cooperative_grid(seed, (hi - lo + 127) // 128, limits[i])
            seed(
                (size,),
                (128,),
                (
                    *data,
                    np.int32(n),
                    np.int32(direction),
                    np.int32(lo),
                    np.int32(hi),
                    np.int32(capacity),
                    jobs,
                    counts,
                ),
            )
            work.append((d, data, jobs, counts))
    valid = True
    pending = []
    for i, (d, data, jobs, counts) in enumerate(work):
        with cp.cuda.Device(d):
            count = int(counts[0])
            if not count:
                continue
            if count > capacity:
                valid = False
                continue
            derived = cp.zeros(n, dtype=cp.uint32)
            spare = cp.empty_like(jobs)
            reverse, _ = inbound_index(graph, d, 0, n, outgoing=data)
            propagate = _kernel("propagate")
            size = cooperative_grid(propagate, limits[i], limits[i])
            propagate(
                (size,),
                (128,),
                (
                    *reverse,
                    np.int32(n),
                    np.int32(direction),
                    np.int32(capacity),
                    jobs,
                    spare,
                    derived,
                    counts,
                ),
            )
            pending.append((d, counts, derived, spare, reverse))
    for d, counts, *_ in pending:
        with cp.cuda.Device(d):
            valid &= bool(counts[3])
    return valid
