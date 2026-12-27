"""Reduce shortest paths without a host copy per source.

Closeness needs just a pair of row sums. For weighted Brandes, first
resolve the distances, then use a parallel topological order on tight
edges. The order does not depend on heap tie-breaking or adjacency order.
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import _SOURCE_ARG
from ._cooperative_cuda import centrality_source
from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid
from ._cooperative_cuda import gather_rows
from ._cooperative_cuda import host_parts
from ._frontier import _stripe
from ._frontier import traversal
from ._operations import brandes_chunk
from ._prepared_graph import result_list


@lru_cache(maxsize=2)
def _summation(narrow):
    import cupy as cp

    data = "float" if narrow else "double"
    module = cp.RawModule(code=f"using Distance={data};\n" + _SUMS)
    return module.get_function("partial_sums"), module.get_function("combine_sums")


def _tiles(graph, d, ptr, m, depth):
    """Cache only the row slices. Partial scores belong to this call."""
    import cupy as cp

    n = graph.n
    if n >= 1024:
        profile = graph.profile
        if profile is not None:
            peak = profile.max_degree
        elif graph.compact and graph.original._summary:
            peak = graph.original._summary[0]
        else:
            peak = graph.host_cache(
                "centrality.peak",
                lambda: int(np.diff(graph.csr()[0]).max(initial=0)),
                dependency=None,
            )
        chunk = brandes_chunk(m, depth, peak)
        if chunk:
            width = m // chunk

            from ._row_pieces import pieces

            tasks = pieces(graph, d, ptr, m, chunk)
            return chunk, (tasks, cp.empty(width * depth))
    return 0, (np.uint64(0), np.uint64(0))


def _blocks(kernel, cap, count, n, chunk):
    # A few irregular rows can stall an entire persistent grid. Leave
    # additional independent warps resident to cover their latency.
    factor = 4 if chunk and (count > 1 or n >= 1 << 18) else 2
    return cooperative_grid(kernel, min(factor * cap, count * ((n + 127) // 128)), cap)


@lru_cache(maxsize=48)
def _dependency(distance, storage, packed, local, unit=False, chunk=0, paired=False):
    import cupy as cp

    types = {"f": "float", "d": "double", "B": "unsigned char"}
    code = (
        f"#define CHUNK {chunk}\n#define UNIT {int(unit)}\n#define PAIRED"
        f" {int(paired)}\n#define PACKED {int(packed)}\n#define LOCAL"
        f" {int(local)}\n#define BATCH 1\nusing Distance={types[distance]};\nusing"
        f" Cost={types[storage]};\n"
    )
    return cp.RawKernel(
        code + _SOURCE_ARG + centrality_source(brandes=True) + _DEPENDENCIES,
        "dependencies",
        options=("-std=c++17",),
        enable_cooperative_groups=not local,
    )


def score_factor(n, normalized, endpoints, directed):
    factor = 1.0
    if normalized and n > (1 if endpoints else 2):
        factor = 1.0 / (n * (n - 1) if endpoints else (n - 1) * (n - 2))
    elif not normalized and not directed:
        factor = 0.5
    return factor


def _scores(
    pending,
    bc,
    normalized,
    endpoints,
    n,
    directed,
    dense,
    companion=None,
    *,
    device_output=False,
):
    if not bc:
        if device_output:
            from ._device_output import rows

            return rows(pending)
        result = gather_rows(pending)
        return result if dense else result_list(result)
    factor = score_factor(n, normalized, endpoints, directed)

    if device_output:
        from ._device_output import reduce_scores

        return reduce_scores(pending, n, factor=factor, companion=companion)

    receipt = None
    if n >= 16384 and 8 * (n + sum(data.size for _, data in pending)) <= 512 << 20:
        from ._score_output import collect

        receipt = collect(pending, n, factor)
    if receipt is not None:
        result, tails = receipt
    else:
        # Reduce into an owned copy without stacking GPU × vertex_count
        # doubles. This path also works when pinned memory is unavailable.
        shards = host_parts(pending)
        result = shards[0][:n]
        for part in shards[1:]:
            result += part[:n]
        if n >= 1024 and not np.isfinite(result).all():
            from ._cooperative_cuda import UnsupportedInput

            raise UnsupportedInput("Path counts require extended exponents on the CPU")
        if factor != 1.0:
            result *= factor
        tails = [part[n:] for part in shards] if companion is not None else ()
    if companion is not None:
        # Detach the small vector so keep='last' cannot retain an
        # entire betweenness array through a view of its backing store.
        values = np.concatenate(tails)
        companion.append(values if dense else result_list(values))
    return result if dense else result_list(result)


def grid_betweenness(graph, devices, sources, normalized, endpoints, companion=None):
    """Use multiple blocks per source when one CTA would leave SMs idle."""
    import cupy as cp

    from ._cooperative_cuda import split_rows
    from ._transpose import forward

    n = graph.n
    parts = tuple(split_rows(len(sources), devices, getattr(graph, "rates", None)))
    caps = [cooperative_blocks(os.getpid(), d) for d, _, _ in parts]
    if not all(caps):
        return None
    pending = []
    inputs = []
    # Share the scratch budget across sources on each device. A batch
    # descriptor passes at most 16 IDs by value, avoiding tiny H2D copies.
    for (d, lo, hi), cap in zip(parts, caps):
        with cp.cuda.Device(d):
            depth = min(16, cap, hi - lo, max(1, (128 << 20) // (20 * n + 24)))
            ptr, col = forward(graph, d)
            work = cp.empty(depth * (3 * n + 3), dtype=cp.int32)
            values = cp.empty(depth * n)
            flags = cp.empty(3, dtype=cp.int32)
            aggregate = cp.zeros(n + (hi - lo if companion is not None else 0))
            chunk, tiles = _tiles(graph, d, ptr, col.size, depth)
            kernel = _dependency(
                "f", "B", False, False, True, chunk, companion is not None
            )
            inputs.append((ptr, col, work, values, flags, tiles))
            for start in range(lo, hi, depth):
                subset = sources[start : min(start + depth, hi)]
                blocks = _blocks(kernel, cap, len(subset), n, chunk)
                kernel(
                    (blocks,),
                    (128,),
                    (
                        ptr,
                        col,
                        np.uint64(0),
                        np.uint64(0),
                        _stripe(subset),
                        aggregate,
                        work,
                        values,
                        flags,
                        np.int32(n),
                        np.int32(endpoints),
                        np.int32(0),
                        *tiles,
                        np.int32(start - lo),
                    ),
                )
            pending.append((d, aggregate))
    return _scores(
        pending,
        True,
        normalized,
        endpoints,
        n,
        graph.directed,
        graph.array_output,
        companion,
        device_output=getattr(graph, "device_output", False),
    )


def reduce_sources(
    graph, devices, weight, sources, bc, normalized, endpoints, companion=None
):
    """Consume each device batch before the traversal reuses its workspace."""
    import cupy as cp

    batches = traversal(
        graph, devices, weight, sources, device_rows=True, dependencies=bc
    )
    if batches is None:
        return None
    n = graph.n
    pending = []
    working = {}
    check_steps = getattr(graph, "check_steps", None)
    for view, subset, lo, hi, offset, depth, bias in batches:
        device, _, topology, costs, distances, scratch = view
        count = len(subset)
        with cp.cuda.Device(device):
            if not offset:
                score = (
                    cp.zeros(n + (hi - lo if companion is not None else 0))
                    if bc
                    else cp.empty(hi - lo)
                )
                pending.append((device, score))
                if bc:
                    # Traversal and dependency expansion run in order on the
                    # same stream. Reuse queues only if the whole batch fits.
                    words = depth * (3 * n + 3)
                    work = (
                        scratch
                        if scratch.size >= words
                        else cp.empty(words, dtype=cp.int32)
                    )
                    arrays = (
                        work,
                        cp.empty(depth * n),
                        cp.empty(depth * 3, dtype=cp.int32),
                    )
                    cap = cooperative_blocks(os.getpid(), device)
                    chunk, tiles = _tiles(
                        graph, device, topology[0], topology[1].size, depth
                    )
                    arrays = (*arrays, chunk, tiles)
                else:
                    arrays = cap = None
                # Reuse the already computed weighted distance rows before
                # the next traversal overwrites its bounded workspace.
                parts = (
                    min(256, (n + 2047) // 2048)
                    if not bc or companion is not None
                    else 0
                )
                temporary = cp.empty((depth, parts, 2)) if parts > 1 else np.uint64(0)
                working[device] = score, arrays, cap, parts, temporary
            score, arrays, cap, parts, temporary = working[device]
            if bc:
                if check_steps is not None:
                    check_steps(device, *topology[:2], costs, distances, count)
                local = n <= 512 or count > cap
                kernel = _dependency(
                    distances.dtype.char,
                    costs.dtype.char,
                    bias is not None,
                    local,
                    chunk=arrays[3],
                )
                blocks = count if local else _blocks(kernel, cap, count, n, arrays[3])
                kernel(
                    (blocks,),
                    (128,),
                    (
                        *topology[:2],
                        costs,
                        distances,
                        _stripe(subset),
                        score,
                        *arrays[:3],
                        np.int32(n),
                        np.int32(endpoints),
                        np.int32(bias or 0),
                        *arrays[4],
                        np.int32(0),
                    ),
                )
            if parts:
                partial, combine = _summation(distances.itemsize == 4)
                start = n + offset if bc else offset
                out = score[start : start + count]
                partial(
                    (parts, count), (128,), (distances, temporary, out, np.int32(n))
                )
                if parts > 1:
                    combine(
                        (count,),
                        (128,),
                        (distances, temporary, out, np.int32(n), np.int32(parts)),
                    )
    if check_steps is not None:
        graph.verify()
    return _scores(
        pending,
        bc,
        normalized,
        endpoints,
        n,
        graph.directed,
        graph.array_output,
        companion,
        device_output=getattr(graph, "device_output", False),
    )


_SUMS = r"""
__device__ double2 row_sum(double x, double y) {
    __shared__ double2 partial[4];
    int lane = threadIdx.x & 31;
    for (int b=16; b; b>>=1) {
        x+=__shfl_down_sync(0xffffffffu,x,b);
        y+=__shfl_down_sync(0xffffffffu,y,b);
    }
    if (!lane) partial[threadIdx.x>>5] = make_double2(x,y);
    __syncthreads();
    double2 v = partial[0];
    if (!threadIdx.x) {
        #pragma unroll
        for (int i=1;i<4;++i) {
            v.x+=partial[i].x;
            v.y+=partial[i].y;
        }
    }
    return v;
}

__device__ void wf(double2 total, int n, const Distance* dist, double* score) {
    double scale = 1.;
    if (sizeof(Distance)==8 && __syncthreads_or(!threadIdx.x && isinf(total.y))) {
        // Only rescale a row if its sum overflowed. With n < 2^31 this
        // leaves room for every finite distance, even at DBL_MAX.
        scale = 1. / 4294967296.;
        double sum = 0.;
        for (long long i=threadIdx.x; i<n; i+=blockDim.x)
            if (isfinite(dist[i])) sum += dist[i] * scale;
        total.y = row_sum(0.,sum).y;
    }
    if (!threadIdx.x) {
        double k = total.x-1.;
        *score = total.y > 0. && n>1 ? (k*k/(n-1.))*scale/total.y : 0.;
    }
}

extern "C" __global__ void partial_sums(const Distance* dist, double2* scratch,
                                        double* scores, int n) {
    dist+=(long long)blockIdx.y*n;
    double count=0.,sum=0.;
    for (long long i=(long long)blockIdx.x*blockDim.x + threadIdx.x; i<n; i+=blockDim.x*gridDim.x) {
        double x=dist[i];
        count+=isfinite(x);
        if (isfinite(x)) sum+=x;
    }
    double2 own=row_sum(count,sum);
    if (gridDim.x==1) wf(own,n,dist,scores+blockIdx.y);
    else if (!threadIdx.x) scratch[blockIdx.y*gridDim.x+blockIdx.x]=own;
}

extern "C" __global__ void combine_sums(const Distance* dist, const double2* scratch,
                                        double* scores, int n, int parts) {
    double count=0.,sum=0.;
    for (int i=threadIdx.x; i<parts; i+=blockDim.x) {
        double2 v = scratch[blockIdx.x*parts+i];
        count+=v.x; sum+=v.y;
    }
    double2 total=row_sum(count,sum);
    wf(total,n,dist+(long long)blockIdx.x*n,scores+blockIdx.x);
}

"""

_DEPENDENCIES = r"""
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

extern "C" __global__ void dependencies(
    const int* ptr, const int* col, const Cost* weights, const Distance* distances,
    Sources seeds, double* scores, int* work, double* values, int* flags,
    int n, int endpoints, int bias, const int2* pieces, double* partial, int begin) {
#if LOCAL
    auto group = cg::this_thread_block();
    const int slot=blockIdx.x;
    const int tid=threadIdx.x;
    const int stride=blockDim.x;
    const bool leader=!tid;
    flags+=3*slot;
#else
    auto group = cg::this_grid();
    const int slot=blockIdx.x%seeds.count;
    const int tid=blockDim.x*(blockIdx.x/seeds.count)+threadIdx.x;
    const int stride=blockDim.x*((gridDim.x+seeds.count-1-slot)/seeds.count);
    const bool leader=(!blockIdx.x && !threadIdx.x);
#endif
    int* row=work+slot*(3LL*n+3);
#if CHUNK
    partial+=(long long)slot*(ptr[n]/CHUNK);
#endif
    dependency_row<UNIT,PACKED,LOCAL,CHUNK>(group,tid,stride,leader,seeds.ids[slot],n,
        ptr,col,weights,UNIT ? distances : distances+(long long)slot*n,
        row,row+n,row+2LL*n,row+3LL*n,flags,
        values+(long long)slot*n,scores,endpoints,bias,pieces,partial,
        PAIRED ? scores+n+begin+slot : nullptr);
}
"""
