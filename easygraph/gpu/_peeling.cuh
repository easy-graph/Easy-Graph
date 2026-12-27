// Shared by the C++ single-device path and the CuPy interval workers.
#include <cooperative_groups.h>

namespace eg_peeling {

#if !defined(__CUDACC_RTC__)
// Keep this launch hint aligned with _peeling.py. It cannot affect the
// answer: every path uses a grid-stride loop. A row group covers eight
// or sixteen lanes only in the bounded, single-device case.
static inline int blocks_for(unsigned n, unsigned long long arcs, int sms) {
    if (n >= 2048 && n <= 24576 && arcs >= 5 * n && arcs <= 48 * n) {
        int cap = (n <= 8192 && arcs >= 24 * n) ? sms : 2 * sms;
        int blocks = (n + 15) / 16;
        return blocks < cap ? blocks : cap;
    }
    int blocks = (n + 127) / 128;
    return blocks < sms ? blocks : sms;
}
#endif

struct Rows {
    const int *ptr, *col;
    __device__ unsigned count(int v) const { return ptr[v + 1] - ptr[v]; }
    __device__ unsigned loop(int v) const {
        unsigned extra = 0;
        for (int j = ptr[v]; j < ptr[v + 1]; ++j) extra += col[j] == v;
        return extra;
    }
};

// Reserve a single contiguous group of slots for the participating lanes.
__device__ void append(int *queue, unsigned *size, int v) {
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31, first = __ffs(mask) - 1;
    unsigned base = lane == first ? atomicAdd(size, __popc(mask)) : 0;
    base = __shfl_sync(mask, base, first);
    queue[base + __popc(mask & ((1u << lane) - 1))] = v;
}

struct Cascade {
    Rows out, in;
    unsigned *degree, *answer;
    int *queue;
    unsigned *size;
    unsigned level, value, initial;

    __device__ unsigned count(int v) const { return out.count(v) + (in.ptr ? in.count(v) : 0); }
    // One decrement per removed incidence, even after its target was
    // retired. Degree never wraps. Only the crossing from k+1 to k can
    // schedule a vertex, so no test-and-set or rollback is necessary.
    __device__ void scan(Rows rows, int v, int lane, int stride, bool follow, int &next) const {
        for (unsigned j = rows.ptr[v] + unsigned(lane); j < unsigned(rows.ptr[v + 1]);
             j += stride) {
            int u = rows.col[j];
            if (atomicSub(degree + u, 1u) == level + 1) {
                if (follow && next < 0 && count(u) <= 16)
                    next = u;
                else
                    append(queue + initial, size, u);
            }
        }
    }
    __device__ void visit(int v, int lane, int stride) const {
        // Follow one thin branch locally. This bounds the number of grid
        // barriers on long chains without duplicating the rest of the wave.
        for (int hops = 0; v >= 0; ++hops) {
            int next = -1;
            if (!lane) answer[v] = value;
            bool follow = stride == 1 && hops < 63;
            scan(out, v, lane, stride, follow, next);
            if (in.ptr) scan(in, v, lane, stride, follow, next);
            v = next;
        }
    }
    __device__ void drain(unsigned first, unsigned past) const {
        unsigned lane = threadIdx.x & 31;
        unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32,
                 warps = gridDim.x * blockDim.x / 32;
        if (past - first <= warps * 8u) {
            for (unsigned i = first + warp; i < past; i += warps) visit(queue[i], lane, 32);
            return;
        }
        for (unsigned i = first + blockIdx.x * blockDim.x + threadIdx.x - lane; i < past;
             i += blockDim.x * gridDim.x) {
            int v = i + lane < past ? queue[i + lane] : -1;
            bool hub = v >= 0 && count(v) > 24;
            unsigned hubs = __ballot_sync(0xffffffff, hub);
            if (!hub && v >= 0) visit(v, 0, 1);
            while (hubs) {
                int root = __shfl_sync(0xffffffff, v, __ffs(hubs) - 1);
                visit(root, lane, 32);
                hubs &= hubs - 1;
            }
        }
    }
};

// In a sparse graph, each connected group of vertices with degree at
// most two is a path or a cycle. If it contains a leaf, peeling from
// that leaf will remove the entire path at level one. Contract those
// paths before entering the wave loop, even when IDs are scrambled.
__device__ void peel_paths(Rows out, Rows in, unsigned n, unsigned *degree, unsigned *answer,
                           int *parent, int *leaf, unsigned scale) {
    auto grid = cooperative_groups::this_grid();
    unsigned start = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (unsigned v = start; v < n; v += stride) {
        parent[v] = v;
        leaf[v] = 0;
    }
    grid.sync();
    for (unsigned v = start; v < n; v += stride) {
        if (degree[v] > 2) continue;
        for (int j = out.ptr[v]; j < out.ptr[v + 1]; ++j) {
            int u = out.col[j];
            if (degree[u] <= 2 && (in.ptr || u < (int)v)) join(parent, v, u);
        }
    }
    grid.sync();
    for (unsigned v = start; v < n; v += stride) {
        if (degree[v] == 1u) atomicExch(leaf + root_of(parent, v), 1);
    }
    grid.sync();
    for (unsigned v = start; v < n; v += stride) {
        if (!leaf[root_of(parent, v)]) continue;
        answer[v] = scale;
        for (int j = out.ptr[v]; j < out.ptr[v + 1]; ++j) atomicSub(degree + out.col[j], 1u);
        if (in.ptr) {
            for (int j = in.ptr[v]; j < in.ptr[v + 1]; ++j) atomicSub(degree + in.col[j], 1u);
        }
    }
}

// Distributed k-core local consistency (Montresor et al., arXiv:1103.5320).
// Start from degrees and read an immutable vector on each pass. If k is
// unsupported, any feasible threshold is at most max(count, below), where
// count neighbors reach k and below is the highest smaller neighbor label.
// This bound never falls below the true core number. At a fixed point
// vertices labeled >= k induce a subgraph of minimum degree >= k. Thus
// partial scans and binary search have exactly the same stopping condition.
template <unsigned lanes, bool binary>
__device__ bool converge(Rows out, unsigned n, bool loops, unsigned* degree,
                         unsigned* answer, unsigned* status) {
    auto grid = cooperative_groups::this_grid();
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = blockDim.x * gridDim.x, lane = tid & (lanes - 1);
    unsigned mask = (0xffffffffu >> (32 - lanes)) << ((tid & 31) - lane);
    if (!tid) status[0] = 0;
    grid.sync();
    unsigned *current = degree, *next = answer;
    // Narrow chains can require linear rounds. Restart ordinary peeling
    // from degrees on exhaustion. Never return the last approximation.
    for (unsigned round = 0; round < 64; ++round) {
        unsigned slot = round % 3;
        if (!tid) status[(round + 1) % 3] = 0;
        bool changed = false;
        for (unsigned v = tid / lanes; v < n; v += stride / lanes) {
            unsigned old = current[v], high = old, low = 1;
            for (int k = 0; k < (binary ? 32 : 2) && low < high; ++k) {
                unsigned mid = (binary && k) ? low + (high - low + 1) / 2 : high;
                unsigned count = 0, below = 0;
                for (unsigned j = out.ptr[v] + lane; j < unsigned(out.ptr[v + 1]); j += lanes) {
                    unsigned u = out.col[j], value = current[u];
                    if (value >= mid)
                        count += 1 + unsigned(loops && u == v);
                    else
                        below = max(below, value);
                }
                #pragma unroll
                for (unsigned offset = lanes / 2; offset; offset >>= 1) {
                    count += __shfl_xor_sync(mask, count, offset, lanes);
                    below = max(below, __shfl_xor_sync(mask, below, offset, lanes));
                }
                if (count >= mid) {
                    low = mid;
                } else {
                    high = max(count, below);
                    low = max(low, count);
                }
            }
            if (!lane) next[v] = high;
            changed |= high < old;
        }
        if (__syncthreads_or(changed) && !threadIdx.x) atomicExch(status + slot, 1u);
        grid.sync();
        if (!status[slot]) return true;  // Both buffers are exact now.
        unsigned* tmp = current;
        current = next;
        next = tmp;
    }
    grid.sync();  // Retire all readers before the peel resets its counters.
    return false;
}

// For ordinary undirected graphs each loop contributes two incidences.
// A prefix in increasing ID order is removable at level 2 if each row
// has at most two incidences left after its predecessors are removed.
// A suffix in reverse order is removable by the same argument. Their
// union can be removed together, even if the two intervals overlap.
// We require all nonisolated vertices to have degree >= 2, so the
// certificate gives exact answers for every vertex it removes.
enum class Start { ordinary, prepared, contracted, finished };

__device__ Start initialize(Rows out, unsigned n, bool loops, unsigned* degree,
                            unsigned* answer, unsigned* status) {
    if (n < 1024 || n > 65536) return Start::ordinary;
    unsigned m = out.ptr[n];
    bool chain = 2ull * m > 5 * n && m < 5 * n;
    bool local = n >= 2048 && n <= 24576 && m >= 5 * n && m <= 48 * n;
    if (!chain && !local) return Start::ordinary;
    auto grid = cooperative_groups::this_grid();
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    if (!tid) {
        status[4] = 0;
        status[5] = n;
        status[6] = 0;
        status[7] = 0;
    }
    grid.sync();
    unsigned start = 0, stop = n, leaf = 0, largest = 0;
    unsigned lane = tid & 31;
    for (unsigned first = tid - lane; first < n; first += stride) {
        unsigned v = first + lane;
        unsigned d = v < n ? out.count(v) : 0;
        unsigned lower = 0, extra = 0;
        if (chain || loops) {
            unsigned hubs = __ballot_sync(0xffffffffu, d > 64);
            if (d && d <= 64) {
                for (int j = out.ptr[v]; j < out.ptr[v + 1]; ++j) {
                    unsigned u = out.col[j];
                    lower += u < v;
                    extra += u == v;
                }
            }
            // A single popular vertex should not serialize initialization.
            while (hubs) {
                unsigned w = first + __ffs(hubs) - 1, smaller = 0, self = 0;
                for (unsigned j = out.ptr[w] + lane; j < unsigned(out.ptr[w + 1]); j += 32) {
                    unsigned u = out.col[j];
                    smaller += u < w;
                    self += u == w;
                }
                #pragma unroll
                for (int offset = 16; offset; offset >>= 1) {
                    smaller += __shfl_xor_sync(0xffffffffu, smaller, offset);
                    self += __shfl_xor_sync(0xffffffffu, self, offset);
                }
                if (w == v) {
                    lower = smaller;
                    extra = self;
                }
                hubs &= hubs - 1;
            }
        }
        if (v < n) {
            d += extra;
            if (lower + 2 * extra > 2) start = max(start, v + 1);
            if (d - lower > 2) stop = min(stop, v);
            leaf |= d == 1;
            largest = max(largest, d);
            degree[v] = d;
            answer[v] = 0;
        }
    }
    if (chain) {
        if (start) atomicMax(status + 4, start);
        if (stop != n) atomicMin(status + 5, stop);
        if (leaf) atomicExch(status + 6, 1u);
        grid.sync();
        start = status[4];
        stop = status[5];
        if (status[6] || n - start + stop < n / 16) return Start::prepared;
        if (start <= stop) {
            for (unsigned v = tid; v < n; v += stride) answer[v] = out.count(v) ? 2u : 0u;
            return Start::finished;
        }
        for (unsigned v = tid; v < n; v += stride) {
            if ((v < start && v >= stop) || !out.count(v)) continue;
            answer[v] = 2;
            // The residual may later decrement this retired vertex.
            // m < 5*n guarantees it cannot cross an active threshold.
            degree[v] = ~0u;
            for (int j = out.ptr[v]; j < out.ptr[v + 1]; ++j) {
                unsigned u = out.col[j];
                if (u < start && u >= stop) atomicSub(degree + u, 1u);
            }
        }
        return Start::contracted;
    }
    if (largest) atomicMax(status + 7, largest);
    grid.sync();
    // Avoid repeated scans of a dominant hub and of nearly uniform
    // large inputs. These heuristics change only the work performed.
    unsigned long long peak = 1ull * status[7] * n;
    if (peak > 32 * m || (n > 4096 && peak < 4 * m)) return Start::prepared;
    bool fixed = m < 10 * n ? converge<8, false>(out, n, loops, degree, answer, status)
                            : converge<16, true>(out, n, loops, degree, answer, status);
    return fixed ? Start::finished : Start::ordinary;
}

#ifndef EASYGRAPH_COMPACT_PEEL
extern "C"
#endif
__global__ void eg_core_peel(const int *ptr, const int *col, const int *back,
                                        const int *src, unsigned *degree, unsigned *answer,
                                        int *queue, int *left, int *right, unsigned *status,
                                        unsigned n, unsigned lo, unsigned hi, unsigned scale,
                                        bool check_loop) {
    auto grid = cooperative_groups::this_grid();
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    Rows out{ptr, col}, in{back, src};
    Start phase = Start::ordinary;
    if (!back && lo == 1 && hi == ~0u && scale == 1)
        phase = initialize(out, n, check_loop, degree, answer, status);
    if (phase == Start::finished) return;
    if (phase == Start::ordinary) {
        for (unsigned v = tid; v < n; v += stride) {
            answer[v] = 0;
            degree[v] = out.count(v) + (back ? in.count(v) : (check_loop ? out.loop(v) : 0));
        }
    }
    bool contracted = phase == Start::contracted;
    bool paths = lo == 1 && n >= 1024 && (back ? 4LL : 2LL) * ptr[n] <= 5LL * n;
    if (paths) peel_paths(out, in, n, degree, answer, left, right, scale);
    unsigned count = n, level = contracted ? 2u : max(1u, lo - 1), previous = 0;
    // Alternate counters so a reset cannot race a slower reader.
    unsigned slot = 0;
    int *live = nullptr;
    int *next = left;
    if (!tid) {
        status[0] = 0;
        status[1] = 0;
        status[2] = hi;
        status[3] = 0;
    }
    grid.sync();
    while (count && level < hi) {
        unsigned *stats = status + slot;
        unsigned jump = hi;
        for (unsigned i = tid; i < count; i += stride) {
            int v = live ? live[i] : (int)i;
            unsigned d = degree[v];
            if ((paths || contracted) && !previous) {
                if (answer[v]) continue;
                // A branching vertex can lose all its neighbors in this phase.
                if (!d && (out.count(v) || (back && in.count(v)))) {
                    answer[v] = level * scale;
                    continue;
                }
            }
            if (d > level) {
                append(next, stats + 1, v);
                jump = min(jump, d);
            } else if (d > previous) {
                append(queue, stats, v);
            }
        }
        for (int shift = 16; shift; shift >>= 1)
            jump = min(jump, __shfl_down_sync(0xffffffff, jump, shift));
        if (!(threadIdx.x & 31) && jump < hi) atomicMin(stats + 2, jump);
        grid.sync();
        // Keep the initial frontier size immutable. Newly eligible vertices
        // append after it, so the first wave can start as soon as the
        // compaction barrier releases. Later waves share a growing counter.
        const unsigned initial = stats[0];
        unsigned first = 0, past = initial;
        // All blocks have finished reading the preceding slot. Clear it
        // while peeling this level. A nonempty wave already ends in a
        // grid barrier, so only an empty level needs an extra one here.
        if (!tid) {
            unsigned *other = status + (slot ^ 4);
            other[0] = 0;
            other[1] = 0;
            other[2] = hi;
            other[3] = 0;
        }
        if (!past) grid.sync();
        Cascade work{out,   in,    degree, answer,
                     queue, stats + 3, level, level >= lo ? level * scale : 0, initial};
        while (first < past) {
            constexpr unsigned small = 8;
            bool local = past - first <= small;
            if (first) grid.sync();
            if (local) {
                if (blockIdx.x == 0) {
                    // A single block can close a small wave locally until
                    // the frontier grows or the cascade reaches a fixed point.
                    do {
                        __syncthreads();
                        for (unsigned i = first + threadIdx.x / 32; i < past;
                             i += blockDim.x / 32)
                            work.visit(queue[i], threadIdx.x & 31, 32);
                        __syncthreads();
                        first = past;
                        past = initial + stats[3];
                    } while (past > first && past - first <= small);
                    // The min-degree jump is used only in an empty level.
                    if (!threadIdx.x) stats[2] = first;
                }
            } else {
                work.drain(first, past);
            }
            grid.sync();
            first = local ? stats[2] : past;
            past = initial + stats[3];
        }
        previous = level;
        level = past ? level + 1 : stats[2];
        count = stats[1];
        live = next;
        next = next == left ? right : left;
        slot ^= 4;
    }
}
}  // namespace eg_peeling
