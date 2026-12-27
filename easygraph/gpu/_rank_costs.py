"""Incoming CSR and exact row strengths for compact byte-weight PageRank.

Keep one byte per arc and a double reciprocal per source. For a zero-sum
row, including a nonempty row of explicit zeros, all rank is dangling.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ._cooperative_cuda import upload_vector
from ._transpose import forward


class ByteIndex(NamedTuple):
    offsets: object
    sources: object
    costs: object
    factors: object
    dangling: object


_CUDA = r"""
extern "C" __global__ void strength(const int* row, const unsigned char* cost,
                                    int n, double* inverse, unsigned char* sink) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    for (long long u=tid>>5; u<n; u+=((long long)gridDim.x*blockDim.x)>>5) {
        // At most INT_MAX distinct arcs, each no larger than 255.
        // Even one source containing every arc fits in 39 bits.
        unsigned long long sum = 0;
        for (long long j=(long long)row[u]+lane; j<row[u+1]; j+=32)
            sum+=cost[j];
        for (int offset=16; offset>0; offset>>=1)
            sum+=__shfl_down_sync(0xffffffffu,sum,offset);
        if (!lane) {
            inverse[u] = sum ? 1.0/double(sum) : 0.0;
            sink[u] = !sum;
        }
    }
}

extern "C" __global__ void scatter_costs(
        const int* row, const int* col, const unsigned char* cost, int* starts,
        int* ids, unsigned char* values, int n, int m, int lo, int hi) {
    long long j = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    int u = source_id(row, n);
    if (j>=m) return;
    int v=col[j];
    if (v>=lo && v<hi) {
        int pos=atomicAdd(starts+v-lo,1);
        ids[pos]=u;
        values[pos]=cost[j];
    }
}

// Incoming lists need not be sorted. Visit each touched list once. Many
// edits to a single hub share its scan instead of rereading the entire row
// once per changed edge. The edits are sorted by destination and source.
extern "C" __global__ void patch_costs(
        const int* ptr, const int* ids, unsigned char* weights, const int* starts,
        const int* rows, const int* sources, const unsigned char* costs) {
    int r=rows[blockIdx.x];
    int first=starts[blockIdx.x], end=starts[blockIdx.x+1];
    for (long long j=(long long)ptr[r]+threadIdx.x; j<ptr[r+1]; j+=blockDim.x) {
        int u=ids[j], left=first, right=end;
        while (left<right) {
            int mid=left+((right-left)>>1);
            if (sources[mid]<u) left=mid+1;
            else right=mid;
        }
        if (left<end && sources[left]==u) weights[j]=costs[left];
    }
}
"""


@lru_cache(maxsize=3)
def _kernel(name):
    import cupy as cp

    from ._transpose import _SOURCE

    return cp.RawKernel(_SOURCE + _CUDA, name)


def compact(n, m, device=None):
    """Avoid a dense normalization pass when the per-arc factors fit in cache."""
    if m < 4 * n:
        return False
    if device is not None and (1 << 18) <= n < (1 << 20) and m < 6 * n:
        from ._cooperative_cuda import l2_capacity

        # A single-card folded layout needs 12m bytes of adjacency and
        # probabilities, plus 21n for offsets, two vectors and the sink
        # mask. Fitting most of it in L2 amortizes the extra arc traffic.
        # Keep projected walks and distributed shards on source factors.
        return 12 * m + 21 * n > l2_capacity(device) * 5 // 4
    return True


def index(graph, device, lo, hi, values, copies=None):
    """Keep each cost and its source in the same atomically reserved slot."""
    import cupy as cp

    from ._transpose import _kernel as transpose

    n, m = graph.n, len(values)

    def arrange(ptr, ids, weights, inverse, sink):
        if compact(n, m, device if lo == 0 and hi == n else None):
            return ByteIndex(ptr, ids, weights, inverse, sink)
        # Fold the reciprocal into each edge once. This avoids a second
        # rank vector and a separate finish pass on short sparse rows.
        factors = cp.ElementwiseKernel(
            "int32 id, uint8 cost, raw float64 inverse",
            "float64 factor",
            "factor = cost * inverse[id];",
            "easygraph_rank_factors",
        )(ids, weights, inverse)
        return ByteIndex(ptr, ids, None, factors, sink)

    def build():
        row, col = forward(graph, device, retain=graph.reuse_forward, copies=copies)
        costs = upload_vector(values, np.uint8)
        inverse = cp.empty(n, dtype=cp.float64)
        sink = cp.empty(n, dtype=cp.uint8)
        _kernel("strength")(
            (min(65536, (n + 7) // 8),),
            (256,),
            (row, costs, np.int32(n), inverse, sink),
        )
        # Matching reverse costs are proven on admission for undirected
        # compact graphs. Symmetric endpoints alone are insufficient.
        if not graph.directed:
            if lo == 0 and hi == n:
                return arrange(row, col, costs, inverse, sink)
            offsets = graph.original._row
            a, b = map(int, (offsets[lo], offsets[hi]))
            return arrange(
                row[lo : hi + 1] - a, col[a:b].copy(), costs[a:b].copy(), inverse, sink
            )
        ptr = cp.zeros(hi - lo + 1, dtype=cp.int32)
        shape = ((m + 255) // 256,)
        bounds = np.int32(m), np.int32(lo), np.int32(hi)
        transpose("histogram")(shape, (256,), (col, ptr, *bounds))
        cp.cumsum(ptr, dtype=cp.int32, out=ptr)
        length = m if lo == 0 and hi == n else int(ptr[-1])
        ids = cp.empty(length, dtype=cp.int32)
        weights = cp.empty(length, dtype=cp.uint8)
        cursor = ptr[:-1].copy()
        _kernel("scatter_costs")(
            shape, (256,), (row, col, costs, cursor, ids, weights, np.int32(n), *bounds)
        )
        return arrange(ptr, ids, weights, inverse, sink)

    def patch(target, positions):
        row, col = graph.original._row, graph.original._col
        sources = row.searchsorted(positions, side="right").astype(np.int32) - 1
        changed = np.unique(sources)
        # Every shard needs every changed strength, even when the specific
        # arc edited belongs to a different shard. Recompute from current
        # costs so a series of edits never accumulates rounding error.
        from ._prepared_graph import _native

        update = getattr(_native(), "_graph_byte_strengths", None)
        strength = update(row, values, changed) if update is not None else None
        if strength is None:
            strength = np.fromiter(
                (values[row[u] : row[u + 1]].sum(dtype=np.uint64) for u in changed),
                dtype=np.float64,
                count=len(changed),
            )
        # Each changed source appears once. Write both fields together.
        patch_rows = cp.ElementwiseKernel(
            "int32 u, float64 total",
            "raw float64 factor, raw uint8 sink",
            "factor[u] = total > 0.0 ? 1.0 / total : 0.0; sink[u] = total == 0.0;",
            "easygraph_rank_patch_strength",
        )
        patch_rows(
            cp.asarray(changed), cp.asarray(strength), target.factors, target.dangling
        )
        sent = changed.nbytes + strength.nbytes
        dest = col[positions]
        local = np.flatnonzero((dest >= lo) & (dest < hi))
        if not len(local):
            return sent
        order = local[np.lexsort((sources[local], dest[local]))]
        rows, first = np.unique(dest[order] - lo, return_index=True)
        starts = np.append(first, len(order)).astype(np.int32)
        batch = starts, rows, sources[order], values[positions[order]]
        _kernel("patch_costs")(
            (len(rows),),
            (128,),
            (target.offsets, target.sources, target.costs, *map(cp.asarray, batch)),
        )
        return sent + sum(a.nbytes for a in batch)

    return graph.device_cache(device, ("rank.byte", lo, hi), build, patch=patch)


def initial_mass(graph, transition, index):
    """One sink count suffices for every partition of the same walk."""

    def compute():
        if transition[3] is not None:
            return float(np.count_nonzero(transition[3])) / graph.n
        import cupy as cp

        with index.dangling.device:
            return int(cp.count_nonzero(index.dangling)) / graph.n

    return graph.host_cache("rank.initial-mass", compute)
