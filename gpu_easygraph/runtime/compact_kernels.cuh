// Include the same kernels used when CuPy compiles batches and multi-GPU
// work at run time. Each specialization has private C++ linkage here.
#define EASYGRAPH_NATIVE_CSR 1
#define BATCH 0
#define PACKED 0
using SourceArg = int;

#define BINS 17
#define SPARSE_FACTOR 2LL
#define EDGE_BITS 8
#define BITMAP 0
namespace dial {
#include "../../easygraph/gpu/_bounded_paths.cuh"
}
#undef BITMAP
#define BITMAP 1
namespace dial_bitmap {
#include "../../easygraph/gpu/_bounded_paths.cuh"
}
#undef BITMAP
#undef SPARSE_FACTOR
#undef EDGE_BITS
#define SPARSE_FACTOR 3LL
#define EDGE_BITS 6
#define BITMAP 0
#define EASYGRAPH_NATIVE_OUTPUT_QUEUE
namespace dial_local {
#include "../../easygraph/gpu/_bounded_paths.cuh"
}
#undef EASYGRAPH_NATIVE_OUTPUT_QUEUE
#undef BITMAP
#undef SPARSE_FACTOR
#undef EDGE_BITS
#define EDGE_BITS 8
#undef BINS

#define SHORT_ROWS 0
namespace windows {
#include "../../easygraph/gpu/_buckets.cuh"
}
#undef SHORT_ROWS
#define SHORT_ROWS 1
namespace short_windows {
#include "../../easygraph/gpu/_buckets.cuh"
#include "../../easygraph/gpu/_buckets_pack.cuh"
}
#undef SHORT_ROWS

#define WIDE 0
#define INTEGER_DISTANCE 1
#define WEIGHTED 0
#define VISITED_BITMAP 0
#define GROUP_SIZE 8
#define DIRECTION 0
using Cost = unsigned char;
namespace sparse_levels {
#include "../../easygraph/gpu/_frontier.cuh"
}
#undef EDGE_BITS
#undef GROUP_SIZE
#undef VISITED_BITMAP
#undef DIRECTION
#define VISITED_BITMAP 1
#define GROUP_SIZE 4
#define EDGE_BITS 6
#define DIRECTION 1
namespace levels {
#include "../../easygraph/gpu/_frontier.cuh"
}
#undef EDGE_BITS
#undef GROUP_SIZE
#define GROUP_SIZE 8
#define EDGE_BITS 8
namespace dense_levels {
#include "../../easygraph/gpu/_frontier.cuh"
}
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION
#define DIRECTION 0
#define GROUP_SIZE 4
#define EDGE_BITS 6
namespace push_levels {
#include "../../easygraph/gpu/_frontier.cuh"
}
#undef GROUP_SIZE
#undef EDGE_BITS
#define GROUP_SIZE 4
#define EDGE_BITS 5
namespace short_tiles {
#include "../../easygraph/gpu/_frontier.cuh"
}
#undef GROUP_SIZE
#undef EDGE_BITS
#define GROUP_SIZE 2
#define EDGE_BITS 6
namespace wide_frontier {
#include "../../easygraph/gpu/_frontier.cuh"
}
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION
#undef VISITED_BITMAP
#undef WEIGHTED
#undef WIDE
#undef INTEGER_DISTANCE
#undef BATCH
#undef PACKED
#undef EASYGRAPH_NATIVE_CSR

namespace connect {
#include "../../easygraph/gpu/_union.cuh"
#define EASYGRAPH_COMPACT_PEEL
#include "../../easygraph/gpu/_peeling.cuh"
#undef EASYGRAPH_COMPACT_PEEL
// A complete spanning tree in any subset of real edges is sufficient
// for WCC. Disconnected samples must use the complete graph. Check the
// copied endpoints before dereferencing them, even for private callers.
__global__ void certify(int n, const int2* pairs, int* parent, int* failed) {
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    auto grid = cooperative_groups::this_grid();
    if (!tid) *failed = 0;
    int invalid = 0;
    for (int u = tid; u < n; u += stride) {
        const int2 pair = pairs[u];
        invalid |= pair.x < 0 || pair.x >= n || pair.y < -1 || pair.y >= n;
        parent[u] = seed_edge(u, pair.x) ? pair.x : u;
    }
    grid.sync();
    for (int u = tid; u < n; u += stride) {
        const int2 pair = pairs[u];
        if (pair.x >= 0 && pair.x < n && !seed_edge(u, pair.x)) join(parent, u, pair.x);
        if (pair.y >= 0 && pair.y < n) join(parent, u, pair.y);
    }
    grid.sync();
    for (int u = tid; u < n; u += stride) invalid |= root_of(parent, u);
    if (__syncthreads_or(invalid) && !threadIdx.x) atomicExch(failed, 1);
}

// Sample a forest of real edges, then skip arcs internal to one of its
// components. This is valid only with a complete transpose or a symmetric
// CSR. A single direction always scans the remaining edges of every row.
__device__ __forceinline__ void visit(int* parent, int* count, int2* work, int u, const int* row,
                                      const int* col, int lane, bool reverse) {
    constexpr int chunk = 256;
    int a = row[u], b = row[u + 1];
    if (b - a > chunk) {
        if (!lane) {
            int n = (b - a - 1) / chunk;
            int base = atomicAdd(count, n);
            for (int i = 0; i < n; ++i)
                work[base + i] = make_int2(reverse ? ~u : u, a + (i + 1) * chunk);
        }
        b = a + chunk;
    }
    if (a + lane >= b) return;
    int p = parent_of(parent, u);
    for (int i = a + lane; i < b; i += 8) {
        int q = parent_of(parent, col[i]);
        if (p != q) join(parent, p, q);
    }
}

// Both replicas start with the same edges and choose the minimum vertex
// as each component root. A partial forest therefore needs to report only
// the old roots whose label decreased. Sending those edges covers every
// merge in this shard, including a root that moves to vertex zero.
template<bool Changes>
__device__ __forceinline__ void collect(int n, int* parent, int2* work) {
    int* count = parent + n;
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int lane = tid & 31;
    for (int base = tid - lane; base < n; base += stride) {
        const int u = base + lane;
        int label = 0;
        if (u < n) {
            label = root_of(parent, u);
            atomicExch(parent + u, label);
        }
        bool send = label != 0;
        if constexpr (Changes) {
            const unsigned nonzero = __ballot_sync(0xffffffffu, send);
            if (!lane && nonzero) atomicAdd(count + 3, __popc(nonzero));
            send = u < n && count[4 + n + u] && label != u;
        }
        const auto mask = __ballot_sync(0xffffffffu, send);
        if (!mask) continue;
        int start = !lane ? atomicAdd(count + 2, __popc(mask)) : 0;
        start = __shfl_sync(0xffffffffu, start, 0);
        const int pos = start + __popc(mask & ((1u << lane) - 1u));
        if (send && (Changes || pos < n / 48)) work[pos] = make_int2(u, label);
    }
}

// Input pairs or a complete vector occupy the same allocation as the
// outgoing exceptions. Every input has been consumed before the barrier.
__global__ void merge_forests(int n, int* parent, int2* work, int entries, bool dense) {
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    if (!tid) parent[n + 2] = 0;
    for (int i = tid; i < entries; i += stride) {
        if (dense) {
            const int other = reinterpret_cast<int*>(work)[i];
            if (i != other) join(parent, i, other);
        } else {
            const int2 edge = work[i];
            join(parent, edge.x, edge.y);
        }
    }
    cooperative_groups::this_grid().sync();
    collect<false>(n, parent, work);
}

template<bool Changes>
__global__ void forest(int n, const int* ptr, const int* col, const int* reverse, const int* src,
                       int* parent, int2* work, bool sample, int first, int last) {
    auto grid = cooperative_groups::this_grid();
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;
    const int stride = blockDim.x * gridDim.x;
    int* count = parent + n;
    if (!tid) count[0] = count[2] = count[3] = 0;
    for (int u = tid; u < n; u += stride) {
        int a = ptr[u];
        int v = a < ptr[u + 1] ? col[a] : u;
        parent[u] = seed_edge(u, v) ? v : u;
    }
    grid.sync();
    for (int u = tid; u < n; u += stride) {
        int a = ptr[u], b = ptr[u + 1];
        if (a < b && !seed_edge(u, col[a])) join(parent, u, col[a]);
        if (a + 1 < b) join(parent, u, col[a + 1]);
        if (a + 2 < b && (!reverse || Changes)) join(parent, u, col[b - 1]);
        if (!Changes && sample && reverse && ptr != reverse && reverse[u] < reverse[u + 1])
            join(parent, u, src[reverse[u]]);
    }
    grid.sync();
    // Compress a snapshot before any new unions start. All internal arcs
    // of the chosen component are already certified by real sample edges.
    // n/2 is just a seed. Missing a large component can cost work,
    // but the exact edge pass below always completes the forest.
    if (reverse && !tid) count[1] = root_of(parent, n / 2);
    int outside = 0;
    for (int u = tid; u < n; u += stride) {
        const int label = root_of(parent, u);
        atomicExch(parent + u, label);
        outside |= label;
    }
    // This is a certificate only when every vertex, including any
    // sink or isolate, belongs to the tree rooted at zero.
    if (__syncthreads_or(outside) && !threadIdx.x) atomicExch(count + 3, 1);
    grid.sync();
    if (!count[3]) return;
    const int pivot = reverse ? count[1] : -1;
    // Freeze the sampled membership. Even if two groups merge later,
    // both endpoints make a consistent decision about skipped arcs.
    int* sampled = count + 4;
    if (reverse || Changes) {
        // Each seed uses the same sorted outgoing neighbors even when
        // reverse rows have a different physical order on each replica.
        for (int u = tid; u < n; u += stride) {
            if (reverse) sampled[u] = parent[u] == pivot;
            if constexpr (Changes) sampled[n + u] = parent[u] == u;
        }
        grid.sync();
    }
    // All replicas sample real edges. Partition only the exhaustive
    // pass. The union of the local forests covers every missing arc.
    for (int u = first + tid / 8; u < last; u += stride / 8) {
        if (reverse && sampled[u]) continue;
        visit(parent, count, work, u, ptr, col, tid & 7, false);
        if (reverse && ptr != reverse) visit(parent, count, work, u, reverse, src, tid & 7, true);
    }
    grid.sync();
    if (Changes && !tid) count[3] = 0;
    for (int j = blockIdx.x; j < *count; j += gridDim.x) {
        int2 item = work[j];
        int u = item.x < 0 ? ~item.x : item.x;
        const int* row = item.x < 0 ? reverse : ptr;
        const int* ids = item.x < 0 ? src : col;
        int k = item.y + threadIdx.x;
        if (k < row[u + 1]) {
            int x = parent_of(parent, u), y = parent_of(parent, ids[k]);
            if (x != y) join(parent, x, y);
        }
    }
    grid.sync();
    collect<Changes>(n, parent, work);
}

}  // namespace connect
