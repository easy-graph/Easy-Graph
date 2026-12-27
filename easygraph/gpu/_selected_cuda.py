"""Extract a closed structural-hole neighborhood directly from CUDA columns.

The device scans outgoing CSR in both directions without building a full
transpose. Only the bounded local CSR and its two global normalizers return
to the host. Prefer resident columns. Staging needs room for the entire input.
"""

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import UnsupportedInput
from ._cooperative_cuda import dedicated_scratch


_SOURCE = r"""
using Byte = unsigned char;
using Total = unsigned long long;
constexpr unsigned MASK = 0xffffffffU;

__device__ int actor() {
    return int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
}
__device__ int stride() {
    return int((blockDim.x * gridDim.x) >> 5);
}
__device__ unsigned amount(const Byte* costs, int p) {
    return costs ? unsigned(costs[p]) : 1;
}
__device__ int local_id(const int* prefix, int v) {
    return prefix[v] == prefix[v + 1] ? -1 : prefix[v];
}
__device__ unsigned reverse(int u, int v, const int* row,
                             const int* col, const Byte* costs) {
    int lo = row[v], end = row[v + 1], hi = end;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (col[mid] < u) lo = mid + 1;
        else hi = mid;
    }
    return (lo < end && col[lo] == u) ? amount(costs,lo) : 0;
}

// Set markers only for targets and their successors. A predecessor must
// match a target exactly, not one of the other retained vertices.
extern "C" __global__ void mark(
    int count, const int* ids, const int* row, const int* col, int* flags) {
    const int i = actor(), lane = threadIdx.x & 31;
    if (i >= count) return;
    const int u = ids[i];
    if (!lane) atomicOr(flags + u, 3);
    for (long long j = (long long)row[u]+lane; j < row[u+1]; j += 32)
        atomicOr(flags + col[j], 1);
}

extern "C" __global__ void discover(
    int n, const int* row, const int* col, const Byte* costs,
    const int* flags, int* prefix, int* invalid) {
    const int lane = threadIdx.x & 31;
    for (long long a=actor(); a<n; a+=stride()) {
        const int u = int(a);
        int hit = flags[u], bad = 0;
        for (long long p = (long long)row[u]+lane; p<row[u+1]; p+=32) {
            int v = col[p];
            hit |= flags[v] & 2;
            bad |= (u == v || (costs && !costs[p]));
        }
        unsigned used = __any_sync(MASK,hit);
        unsigned blocked = __any_sync(MASK,bad);
        if (lane == 0) {
            prefix[u+1] = int(used);
            if (blocked) atomicOr(invalid,1);
        }
    }
}

extern "C" __global__ void locate(
    int count, const int* ids, const int* prefix, int* mapping) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) mapping[i] = local_id(prefix,ids[i]);
}

// Each arc contributes once at either retained endpoint. For a retained
// destination also look up a possible reverse edge, even if its source is
// outside the induced graph. Otherwise a missing peak would change scores.
extern "C" __global__ void summarize(
    int n, const int* row, const int* col, const Byte* costs, const int* prefix,
    int* vertices, int* offsets, Total* sums, unsigned* peaks) {
    const int lane = threadIdx.x & 31;
    for (long long a=actor(); a<n; a+=stride()) {
        const int u = int(a), id = local_id(prefix,u);
        int count = 0;
        Total total = 0;
        unsigned peak = 0;
        for (long long p=(long long)row[u]+lane; p<row[u+1]; p+=32) {
            int v = col[p];
            int other = local_id(prefix,v);
            if (id < 0 && other < 0) continue;
            unsigned cost = amount(costs,int(p));
            if (id >= 0) {
                total += cost;
                peak = max(peak,cost);
                count += (other >= 0);
            }
            if (other >= 0) {
                atomicAdd(sums + other, Total(cost));
                unsigned joined = cost + reverse(u,v,row,col,costs);
                atomicMax(peaks + other, joined);
            }
        }
        if (id >= 0) {
#pragma unroll
            for (int s=16; s; s >>= 1) {
                total += __shfl_down_sync(MASK,total,s);
                count += __shfl_down_sync(MASK,count,s);
                peak = max(peak, __shfl_down_sync(MASK,peak,s));
            }
            if (lane == 0) {
                vertices[id] = u;
                offsets[id+1] = count;
                atomicAdd(sums+id,total);
                atomicMax(peaks+id,peak);
            }
        }
    }
}

// The ballot gives a stable output position for each retained arc. Thus
// strict column ordering is preserved without a second sorting pass.
extern "C" __global__ void gather(
    int k, const int* row, const int* col, const Byte* costs, const int* prefix,
    const int* vertices, const int* offsets, int* edges, Byte* values) {
    const int lane = threadIdx.x & 31;
    for (int i=actor(); i<k; i+=stride()) {
        int u = vertices[i], dst = offsets[i];
        for (long long first=row[u]; first<row[u+1]; first+=32) {
            long long p = first + lane;
            int v = p < row[u+1] ? local_id(prefix,col[p]) : -1;
            unsigned bits = __ballot_sync(MASK,v>=0);
            if (v>=0) {
                int off = dst + __popc(bits & ((1U << lane)-1));
                edges[off] = v;
                if (costs) values[off] = costs[p];
            }
            dst += __popc(bits);
        }
    }
}
"""


@lru_cache(maxsize=1)
def _module():
    import cupy as cp

    return cp.RawModule(code=_SOURCE)


def kernels_loaded():
    return _module.cache_info().currsize > 0


def extract(row, col, costs, ids, limit):
    """Use only immutable, validated, sorted, directed int32 CSR."""
    import cupy as cp

    n = len(row) - 1
    count = len(ids)
    if not 0 < count <= 4096 or row.dtype != cp.int32 or col.dtype != cp.int32:
        raise ValueError("Invalid compact topology")
    if costs is not None and (costs.dtype != cp.uint8 or len(costs) != len(col)):
        raise ValueError("Invalid cost column")
    if (
        np.any(ids < 0)
        or np.any(ids >= n)
        or ids.dtype.kind not in "iu"
        or ids.ndim != 1
    ):
        raise ValueError("Invalid neighborhood request")
    device = cp.cuda.runtime.getDevice()
    if not all(
        a.ndim == 1 and a.flags.c_contiguous and a.device.id == device
        for a in (row, col, costs)
        if a is not None
    ):
        raise ValueError("Expected local contiguous columns")
    mod = _module()

    def launch(name, units, *args):
        blocks = min(65535, (units + 7) // 8)
        mod.get_function(name)((blocks,), (256,), (np.int32(units), *args))

    selected = cp.asarray(ids, dtype=cp.int32)
    flags = cp.zeros(n, dtype=cp.int32)
    prefix = cp.zeros(n + 1, dtype=cp.int32)
    bad = cp.zeros(1, dtype=cp.int32)
    source = costs if costs is not None else np.uint64(0)
    launch("mark", count, selected, row, col, flags)
    launch("discover", n, row, col, source, flags, prefix, bad)
    if int(bad[0]):
        raise UnsupportedInput(
            "Self-loops and zero strengths require the public reference"
        )
    del flags
    cp.cumsum(prefix, out=prefix, dtype=cp.int32)
    k = int(prefix[-1])
    if k > min(1 << 19, limit):
        return None
    if k < 1:
        raise RuntimeError("Empty neighborhood")
    mapping = cp.empty(count, dtype=cp.int32)
    launch("locate", count, selected, prefix, mapping)
    vertices = cp.empty(k, dtype=cp.int32)
    offsets = cp.zeros(k + 1, dtype=cp.int32)
    sums = cp.zeros(k, dtype=cp.uint64)
    peaks = cp.zeros(k, dtype=cp.uint32)
    launch("summarize", n, row, col, source, prefix, vertices, offsets, sums, peaks)
    cp.cumsum(offsets, out=offsets, dtype=cp.int32)
    m = int(offsets[-1])
    if m > 1 << 22:
        return None
    edges = cp.empty(m, dtype=cp.int32)
    values = cp.empty(m, dtype=cp.uint8) if costs is not None else None
    launch(
        "gather",
        k,
        row,
        col,
        source,
        prefix,
        vertices,
        offsets,
        edges,
        np.uint64(0) if values is None else values,
    )
    assigned = mapping.get().astype(np.int64)
    if np.any(assigned < 0) or np.any(assigned >= k):
        raise RuntimeError("Missing selected vertex")
    return (
        offsets.get(),
        edges.get(),
        values.get() if values is not None else np.empty(0, dtype=np.uint8),
        sums.get().astype(np.float64),
        peaks.get().astype(np.float64),
        assigned,
    )


def _stage(graph, device, key, endpoints):
    """Use regular CSR cache keys only when all new columns fit without eviction."""
    import cupy as cp

    from ._cooperative_cuda import upload_vector

    g = graph.original
    amount = g._row.nbytes + g._col.nbytes if endpoints is None else 0
    if key:
        amount += g._weight.nbytes
    retain = not graph.pack_columns and graph.storage.fits((device,), amount)
    row, col = endpoints or graph.device_cache(
        device,
        "forward.i32",
        lambda: (upload_vector(g._row), upload_vector(g._col)),
        dependency=None,
        retain=retain,
    )
    if not key:
        return row, col, None

    def patch(target, positions):
        target[cp.asarray(positions)] = cp.asarray(g._weight[positions])

    cost = graph.device_cache(
        device,
        ("forward.weights", "u1", None),
        lambda: upload_vector(g._weight),
        dependency=key,
        patch=patch,
        retain=retain,
    )
    return row, col, cost


def resident(graph, devices, weight, ids):
    """Return Ellipsis when no eligible device is available, None on overflow."""
    g = graph.original
    if (
        not devices
        or not graph.directed
        or getattr(graph, "requires_neighborhood", False)
    ):
        return ...
    borrow = getattr(getattr(graph, "storage", None), "borrow_forward", None)
    if (
        borrow is None
        or not len(g._col)
        or len(g._col) >= (1 << 31)
        or graph.n >= (1 << 31)
    ):
        return ...
    key = None
    if weight is not None and g._weight is not None:
        if weight != "weight" or g._weight.dtype != np.uint8:
            return ...
        key = weight
    import cupy as cp

    # Prefer a worker that already holds all requested columns. On a
    # large cold graph, stage only missing columns if the worker has
    # enough headroom. Conditional admission always used the host above.
    large = len(g._col) >= 1 << 24 and graph.n >= 1 << 20
    for stage in [False, True] if large else [False]:
        for device in devices:
            with cp.cuda.Device(device):
                if not dedicated_scratch(cp):
                    continue
                free = cp.cuda.runtime.memGetInfo()[0]
                # Two marker vectors, bounded output and scan scratch.
                limit = 8 * (graph.n + 1) + (192 << 20) + max(256 << 20, free // 10)
                if free < limit:
                    continue
                if stage:
                    size = (
                        g._row.nbytes + g._col.nbytes + (g._weight.nbytes if key else 0)
                    )
                    if free < limit + size:
                        continue
                columns = borrow(graph.key, device, weight=key)
                if columns is None and not stage:
                    continue
                try:
                    with cp.cuda.using_allocator(None):
                        if columns is None:
                            endpoints = graph.storage.borrow_topology(
                                graph.key, device, "forward.i32"
                            )
                            columns = _stage(graph, device, key, endpoints)
                            del endpoints
                        answer = extract(*columns, ids, graph.n // 8)
                        if answer is not None:
                            graph.solver = (
                                "ego_staged_slice" if stage else "ego_resident_slice"
                            )
                        return answer
                except (MemoryError, cp.cuda.memory.OutOfMemoryError):
                    return ...
                except cp.cuda.runtime.CUDARuntimeError as exc:
                    if exc.status != 2:
                        raise
                    return ...
    return ...
