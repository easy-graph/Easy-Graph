// Shared by the CuPy compiler and the precompiled CSR executor.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ unsigned load_relaxed(const unsigned* p) {
#if __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return atomicCAS((unsigned*)p, 0u, 0u);
#endif
}

__device__ __forceinline__ void add(int* queue, unsigned* pending, int limit, int v,
                                    int degree) {
    if (!degree) return;
    // A vertex can be inserted at most once for any distance. Each
    // additional slot accounts for a full tile of outgoing edges.
    int span = 1 + ((degree - 1) >> EDGE_BITS);
    int start = atomicAdd(pending, (unsigned)span);
    if (start + span <= limit) {
        queue[start] = v;
        for (int k = 1; k < span; ++k) queue[start + k] = ~start;
    }
}

#ifndef EASYGRAPH_NATIVE_CSR
extern "C"
#endif
__global__ void bounded(const int* row, const int* col, const unsigned char* weight,
                                   double* output, unsigned* dist, int n, int source, int piece,
                                   int pieces, unsigned bias) {
    auto grid = cg::this_grid();
    int id = threadIdx.x + blockDim.x * blockIdx.x, stride = blockDim.x * gridDim.x;
    constexpr int tile = 1 << EDGE_BITS;
    int full = n + (row[n] >> EDGE_BITS);
    int span = SPARSE_FACTOR * n / BINS;
    unsigned* sizes = dist + n;
    int* queues = (int*)(sizes + BINS + 1);
#ifdef EASYGRAPH_NATIVE_OUTPUT_QUEUE
    // This specialization has no settled bitmap. The output is not
    // live during traversal. Every block passes the final grid barrier
    // after consuming the spill and before writing any double result.
    static_assert(!BITMAP, "the spill needs the entire output region");
    int* dense = reinterpret_cast<int*>(output);
#else
    int* dense = queues + (long long)span * BINS;
#endif
    for (long long i = id; i < n; i += stride) dist[i] = i == source ? 0u : ~0u;
#if BITMAP
    unsigned* settled = (unsigned*)(dense + full);
    for (long long j = id; j < (n+31LL)/32; j += stride) settled[j] = 0;
#endif
    if (id <= BINS) sizes[id] = id == 0;
    if (!id) queues[0] = source;
    grid.sync();
    int current = 0;
    unsigned bucket = 0;
    for (;;) {
        unsigned count = sizes[current];
        const int* active = queues + current * (long long)span;
        // A crowded bin is recoverable from final labels. Positive weights
        // exclude all insertions into this distance during the round.
        if (count > span) {
            for (long long j = id; j < n; j += stride) {
                if (dist[j] == bucket) add(dense, sizes + BINS, full, j, row[j + 1] - row[j]);
            }
            grid.sync();
            active = dense;
            count = sizes[BINS];
        }
        int lanes = bucket ? 32 : stride;
        for (long long i = id / lanes; i < count; i += stride / lanes) {
            int entry = active[i];
            int anchor = entry < 0 ? ~entry : (int)i;
            int u = entry < 0 ? active[anchor] : entry;
            if (active != dense && load_relaxed(dist + u) != bucket) continue;
#if BITMAP
            // Mark only a confirmed current label, never a stale entry.
            // Positive lengths guarantee that no path discovered now
            // or later can improve a settled vertex.
            if (i == anchor && id % lanes == 0)
                atomicOr(settled + (u >> 5), 1u << (u & 31));
#endif
            long long lo = row[u], hi = row[u + 1];
            if (bucket) {
                lo += (i - anchor) * tile;
                if (hi > lo + tile) hi = lo + tile;
            } else if (pieces > 1) {
                long long degree = hi - lo;
                hi = lo + degree * (piece + 1) / pieces;
                lo += degree * piece / pieces;
            }
            for (long long j = lo + (id % lanes); j < hi; j += lanes) {
#if __CUDA_ARCH__ >= 800 && __CUDACC_VER_MAJOR__ >= 12
                // Stream one-use edge IDs before evicting reusable labels.
                int v;
                asm("{ .reg .b64 p; createpolicy.fractional.L2::evict_first.L2::evict_unchanged.b64 p, 1.0; "
                    "ld.global.L1::evict_first.L2::cache_hint.u32 %0,[%1],p; }":"=r"(v):"l"(col+j));
#else
                int v = col[j];
#endif
#if PACKED
                unsigned w = ((weight[j >> 1] >> ((j & 1) * 4)) & 15u) + bias;
#else
                unsigned w = weight[j];
#endif
                unsigned cand = bucket + w;
#if BITMAP
                if (load_relaxed(settled + (v >> 5)) & (1u << (v & 31))) continue;
#endif
                if (load_relaxed(dist + v) <= cand) continue;
                if (atomicMin(dist + v, cand) <= cand) continue;
                int next = (cand % BINS);
                add(queues + next * (long long)span, sizes + next, span, v,
                    row[v + 1] - row[v]);
            }
        }
        grid.sync();
        if (!id) sizes[current] = sizes[BINS] = 0;
        // No edge spans the full ring. All processors see the same
        // pending bins after grid.sync() and skip the cleared slot.
        int k = 1;
        for (; k < BINS; ++k) {
            int key = (current + k) % BINS;
            if (sizes[key]) {
                current = key;
                break;
            }
        }
        if (k == BINS) break;
        bucket += k;
        grid.sync();
    }
    for (long long i = id; i < n; i += stride) {
        unsigned v = dist[i];
        output[i] = v == ~0u ? (double)__int_as_float(0x7f800000) : (double)v;
    }
}
