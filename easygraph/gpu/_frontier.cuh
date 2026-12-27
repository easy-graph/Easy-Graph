// Shared by the CuPy compiler and the precompiled CSR executor.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#if INTEGER_DISTANCE
using D = unsigned int;
using Bits = unsigned int;
__device__ D decode(Bits i) { return i; }
__device__ Bits encode(D d) { return d; }
#elif WIDE
using D = double;
using Bits = unsigned long long;
__device__ D decode(Bits i) { return __longlong_as_double(i); }
__device__ Bits encode(D d) { return __double_as_longlong(d); }
#else
using D = float;
using Bits = unsigned int;
__device__ D decode(Bits i) { return __uint_as_float(i); }
__device__ Bits encode(D d) { return __float_as_uint(d); }
#endif

__device__ Bits read_distance(Bits* ptr) {
#if __CUDA_ARCH__ >= 700
    Bits val;
#if WIDE
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
#else
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#endif
    return val;
#else
    return atomicCAS(ptr, (Bits)0, (Bits)0);
#endif
}

#if VISITED_BITMAP
__device__ unsigned read_word(unsigned* p) {
#if __CUDA_ARCH__ >= 700
    unsigned value;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
#else
    return atomicCAS(p, 0u, 0u);
#endif
}
#endif

__device__ __forceinline__ void enqueue(
    int v, const int* ptr, int* next_size, int* next, int tid) {
    const int tile = 1<<EDGE_BITS;
    int out = ptr[v+1]-ptr[v];
    if (!out) return;
    if (out <= tile) {
        // Let one lane reserve space for the live lanes. No
        // full-warp assumption here: the branch diverges for
        // visited vertices, empty rows and long continuations.
        const unsigned mask = __activemask();
        const int leader = __ffs(mask) - 1;
        const int lane = tid & 31;
        int first = 0;
        if (leader == lane) first = atomicAdd(next_size, __popc(mask));
        first = __shfl_sync(mask, first, leader);
        next[first + __popc(mask & ((1u << lane) - 1u))] = v;
    } else {
        int slots = 1 + ((out-1) >> EDGE_BITS);
        int first = atomicAdd(next_size, slots);
        next[first] = v;
        // The anchor stores the vertex; a continuation
        // stores the bitwise complement of its anchor index.
        for (int k=1; k<slots; ++k) next[first+k] = ~first;
    }
}

#if DIRECTION
__device__ __forceinline__ void pull_level(
    const int* ptr, const int* incoming, const int* ids, const int* inverse,
    unsigned* visited, Bits* dist, int n, int source, int parts, int step,
    int* next_size, int* next, int tid, int stride, cg::grid_group grid) {
    const int lane = tid & 31;
    const unsigned all = 0xffffffffu;
    const long long words = (n+31LL)>>5;
    unsigned* prior = visited + words;
    // In a split traversal, only the selected first edges of the source
    // may be used. Every later expanded vertex contributed all its edges.
    if (inverse) {
        // Grouped PageRank uses slots for sources and ordinary vertex IDs
        // for destinations. Permute bits, never the O(m) edge array.
        for (long long b=tid-lane; b<n; b+=stride) {
            int u = b+lane<n ? inverse[b+lane] : -1;
            bool seen = u>=0 && (parts==1 || u!=source) &&
                        (visited[u>>5] & (1u<<(u&31)));
            unsigned bits = __ballot_sync(all,seen);
            if (!lane) prior[b>>5] = bits;
        }
    } else {
        for (long long w=tid; w<words; w+=stride) {
            unsigned bits = visited[w];
            if (parts>1 && w==(source>>5)) bits &= ~(1u<<(source&31));
            prior[w] = bits;
        }
    }
    grid.sync();

    // One warp owns exactly one output word. Start with one destination
    // per lane. Lanes then work together on any remaining long rows.
    for (long long b=tid-lane; b<n; b+=stride) {
        unsigned mask = __shfl_sync(all, lane==0 ? visited[b>>5] : 0u, 0);
        if (mask==all) continue;
        int v = (int)b+lane;
        bool want = v<n && !(mask&(1u<<lane));
        int lo = want ? incoming[v] : 0;
        int hi = want ? incoming[v+1] : 0;
        bool hit = false;
        #pragma unroll 4
        for (int c=0; c<8 && lo<hi; ++c) {
            int u = ids[lo++];
            if (prior[u>>5] & (1u<<(u&31))) { hit=true; break; }
        }
        unsigned tails = __ballot_sync(all, !hit && lo<hi);
        while (tails) {
            int leader = __ffs(tails)-1;
            long long j = __shfl_sync(all,lo,leader);
            int end = __shfl_sync(all,hi,leader);
            for (; j<end; j+=32) {
                bool yes = false;
                if (j+lane<end) {
                    int u = ids[j+lane];
                    yes = prior[u>>5] & (1u<<(u&31));
                }
                if (__any_sync(all,yes)) {
                    if (lane==leader) hit=true;
                    break;
                }
            }
            tails &= tails-1;
        }
        unsigned found = __ballot_sync(all,hit);
        if (!lane) visited[b>>5] = mask|found;
        if (hit) {
            dist[v] = encode((D)(step+1));
            enqueue(v, ptr, next_size, next, tid);
        }
    }
}
#endif

#ifndef EASYGRAPH_NATIVE_CSR
extern "C"
#endif
__global__ void frontier(
    const int* ptr, const int* col,
#if DIRECTION
    const int* incoming, const int* ids, const int* inverse,
#endif
    const Cost* costs, Bits* output, int* scratch,
    int n, SourceArg seed, int part, int parts, unsigned bias) {
    auto grid = cg::this_grid();
    const int tile = 1 << EDGE_BITS;
    const long long capacity = n + (ptr[n] >> EDGE_BITS);
#if BATCH
    // Stripe blocks over independent sources. Each stripe owns two queues,
    // the epoch column, three counters and (for byte costs) a uint32 row.
    int slot = blockIdx.x % seed.count;
    int source = seed.ids[slot];
    int tid = blockIdx.x / seed.count * blockDim.x + threadIdx.x;
    int stride = ((gridDim.x + seed.count-1-slot)/seed.count)*blockDim.x;
    long long pitch = 2*capacity + (WEIGHTED ? (1+INTEGER_DISTANCE)*(long long)n : 0) + 3;
    int* queue = scratch + slot*pitch;
    output += (INTEGER_DISTANCE && WEIGHTED ? 2LL : 1LL)*n*slot;
#else
    int source = seed;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    int* queue = scratch;
#endif
    int* epoch = queue + 2*capacity;
    int* sizes = epoch + (WEIGHTED ? n : 0);
#if INTEGER_DISTANCE && WEIGHTED
    Bits* dist = reinterpret_cast<Bits*>(sizes+3);
#else
    Bits* dist = output;
#endif
    for (long long i = tid; i < n; i += stride) {
#if INTEGER_DISTANCE
        dist[i] = i == source ? 0u : ~0u;
#else
        dist[i] = encode(i == source ? (D)0 : (D)__int_as_float(0x7f800000));
#endif
        if (WEIGHTED) epoch[i] = 0;
    }
#if VISITED_BITMAP
    // Keep the random-read working set at one bit per vertex. Only the
    // thread that flips a bit may store the final distance or enqueue it.
    unsigned* visited = reinterpret_cast<unsigned*>(sizes+3);
    for (long long w=tid; w<((n+31LL)>>5); w+=stride)
        visited[w] = w==(source>>5) ? (1u << (source&31)) : 0u;
#endif
    if (!tid) {
        queue[0] = source;
        sizes[0] = 1;
        sizes[1] = sizes[2] = 0;
    }
    grid.sync();

    // Three independent count slots let us read, accumulate and reset
    // concurrently. Two frontier arrays are sufficient. A vertex can enter
    // the next frontier only once, even with many simultaneous improvements.
    for (int step = 0; step < n-1; ++step) {
        int active = sizes[step%3];
#if BATCH
        // Every block must pass the same grid barriers, including stripes
        // whose queues have drained. Read only the current immutable counts.
        if (!active) {
            bool done = true;
            for (int k = 0; k < seed.count; ++k) {
                if (sizes[(k - slot)*pitch + step%3]) { done=false; break; }
            }
            if (done) break;
        }
#else
        if (!active) break;
#endif
        if (!tid) sizes[(step+2)%3] = 0;
        int* next_size = sizes + (step+1)%3;
        const int* current = queue + (step&1)*capacity;
        int* next = queue + ((step+1)&1)*capacity;
#if DIRECTION
        if (incoming && step && 8LL*active >= n) {
            pull_level(ptr, incoming, ids, inverse, visited, dist, n, source, parts,
                       step, next_size, next, tid, stride, grid);
            grid.sync();
            continue;
        }
#endif
        // All blocks share the source. Later, queue entries represent
        // a bounded slice of edges, even for a million-edge hub.
        const int lanes = !step ? stride : (WEIGHTED || active < 64 ? 32 : GROUP_SIZE);
        for (long long i = tid / lanes; i < active; i += stride/lanes) {
            int entry = current[i];
            int anchor = entry < 0 ? ~entry : (int)i;
            int u = entry < 0 ? current[anchor] : entry;
            // A weighted frontier may improve another member in this round.
            // All changes are monotone and the improved vertex is requeued.
            D base = WEIGHTED ? decode(read_distance(dist+u)) : (D)step;
            long long lo = ptr[u], hi = ptr[u+1];
            if (step) {
                lo += (i-anchor)*tile;
                if (lo+tile < hi) hi = lo+tile;
            } else if (parts > 1) {
                long long degree = hi - lo;
                hi = lo + degree*(part+1)/parts;
                lo += degree*part/parts;
            }
#if VISITED_BITMAP && GROUP_SIZE == 2
            #pragma unroll 16
#elif VISITED_BITMAP
            #pragma unroll 8
#endif
            for (long long j = lo + (tid % lanes); j < hi; j += lanes) {
                int v = col[j];
#if PACKED
                D edge = ((costs[j>>1] >> ((j&1)*4)) & 15u) + bias;
#else
                D edge = WEIGHTED ? costs[j] : (D)1;
#endif
                Bits candidate = encode(base + edge);
#if VISITED_BITMAP
                unsigned* word = visited+(v>>5);
                unsigned bit = 1u<<(v&31);
                if (read_word(word)&bit) continue;
                if (!(atomicOr(word,bit)&bit)) {
                    dist[v] = candidate;
#else
                // IEEE nonnegative values are ordered by their unsigned bits.
                // Only a strict improvement needs a read-modify-write.
                if (read_distance(dist+v) <= candidate) continue;
                Bits previous = atomicMin(dist+v, candidate);
                if (candidate < previous &&
                    (!WEIGHTED || atomicExch(epoch+v, step+1) != step+1)) {
#endif
                    enqueue(v, ptr, next_size, next, tid);
                }
            }
        }
        grid.sync();
    }
#if INTEGER_DISTANCE && WEIGHTED
    // The admission bound excludes overflow. Preserve the public FP64
    // distance and infinity convention without an extra host conversion.
    double* result = reinterpret_cast<double*>(output);
    for (long long i = tid; i < n; i += stride) {
        Bits x = dist[i];
        result[i] = x == ~0u ? (double)__int_as_float(0x7f800000) : (double)x;
    }
#endif
}
