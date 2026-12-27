#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <stdlib.h>
#include <vector>

#include "buffer_cache.h"
#include "common.h"
#include "device_graph_cache.h"

namespace gpu_easygraph {

// The host and device use the same unreachable value. Large finite distances
// must remain distinguishable from unreachable vertices after the transfer.
constexpr double unreachable_path = std::numeric_limits<double>::infinity();
constexpr double largest_path = std::numeric_limits<double>::max();

enum PathFlag { queue_overflow = 1, distance_overflow = 2 };

// Only sinks may terminate the search without checking outgoing edges.
static __device__ double path_threshold(double distance, double min_edge) {
    return min_edge == unreachable_path ? unreachable_path : fmin(largest_path, distance + min_edge);
}

// Labels only decrease during a launch. As in partitioned SSSP, avoid
// serializing readers of a popular vertex when relaxed loads are available.
static __device__ double read_distance(double* address) {
#if __CUDA_ARCH__ >= 700
    unsigned long long bits;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(bits) : "l"(address) : "memory");
    return __longlong_as_double(bits);
#else
    return __longlong_as_double(atomicCAS(
        reinterpret_cast<unsigned long long*>(address), 0ULL, 0ULL));
#endif
}

static __device__ bool atomicMinDoubleUpdate(
    _OUT_ double* address,
    _IN_ double val
)
{
    unsigned long long* address_as_ull = (unsigned long long*)address;
    unsigned long long old = __double_as_longlong(read_distance(address));
    while (val < __longlong_as_double(old)) {
        unsigned long long assumed = old;
        unsigned long long desired = __double_as_longlong(val);
        old = atomicCAS(address_as_ull, assumed, desired);
        if (old == assumed) return true;
    }
    return false;
}

static __device__ bool relax_path(double* dst, double candidate, int* flags) {
    if (candidate < unreachable_path) return atomicMinDoubleUpdate(dst, candidate);
    // A known finite alternative already dominates this overflowing path.
    if (flags && read_distance(dst) == unreachable_path) atomicOr(flags, distance_overflow);
    return false;
}

static __global__ void d_calc_min_edge (
    _IN_ int* d_V,
    _IN_ int* d_E,
    _IN_ double* d_W,
    _IN_ int len_V,
    _IN_ int len_E,
    _OUT_ double* d_min_edge
)
{
    const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t tnum = std::size_t(blockDim.x) * gridDim.x;

    for (std::size_t u = tid; u < len_V; u += tnum) {
        double curr_min = unreachable_path;
        int edge_start = d_V[u];
        int edge_end = d_V[u + 1];
        for(int v = edge_start; v < edge_end; ++v) {
            curr_min = min(curr_min, d_W[v]);
        }
        d_min_edge[u] = curr_min;
    }
}



static __global__ void d_sssp_dijkstra (
    _IN_ unsigned int* d_curr_node,
    _IN_ int* d_V,
    _IN_ int* d_E,
    _IN_ double* d_W,
    _IN_ double* d_min_edge,
    _IN_ int* d_sources,
    _OUT_ double* d_dist_2D,
    _BUFFER_ int* d_U_2D,
    _BUFFER_ int* d_F_2D,
    _IN_ int len_V,
    _IN_ int len_E,
    _IN_ int len_sources,
    _IN_ int target,
    _IN_ int warp_size,
    _OUT_ int* d_flags
)
{
    while (1) {
        // One final ticket per block may exceed INT_MAX.
        __shared__ unsigned int curr_node;
        if (threadIdx.x == 0) {
            curr_node = atomicAdd(d_curr_node, 1U);
        }
        __syncthreads();

        if (curr_node >= len_sources) {
            break;
        }

        int s = d_sources[curr_node];

        double* d_dist = d_dist_2D + static_cast<std::size_t>(curr_node) * len_V;
        int* d_U = d_U_2D + static_cast<std::size_t>(blockIdx.x) * len_V;
        int* d_F = d_F_2D + static_cast<std::size_t>(blockIdx.x) * len_V;

        __shared__ int len_F;
        __shared__ double delta;
        __shared__ int target_cnt;

        for (std::size_t i = threadIdx.x; i < len_V; i += blockDim.x) {
            d_U[i] = i != s;
            d_dist[i] = unreachable_path;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            d_dist[s] = 0.0;
            d_F[0] = s;
            len_F = 1;
            delta = 0.0;
            target_cnt = s == target;
        }
        __syncthreads();

        while (delta < unreachable_path && target_cnt == 0) {
            for (long long j = threadIdx.x; j < 1LL * len_F * warp_size; j += blockDim.x) {
                int f = d_F[j / warp_size];
                int edge_start = d_V[f];
                int edge_end = d_V[f + 1];
                double dist = read_distance(d_dist + f);
                for (std::size_t e = j % warp_size; e < edge_end - edge_start; e += warp_size) {
                    int adj = d_E[e + edge_start];
                    relax_path(d_dist + adj, dist + d_W[e + edge_start], d_flags);
                }
                __threadfence_block();
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                delta = unreachable_path;
            }
            __syncthreads();

            double local = unreachable_path;
            for (std::size_t i = threadIdx.x; i < len_V; i += blockDim.x) {
                double dist_i = d_dist[i];
                if (d_U[i] == 1 && dist_i < unreachable_path) {
                    local = fmin(local, path_threshold(dist_i, d_min_edge[i]));
                }
            }
            // Nonnegative thresholds have the same bit and value order.
            if (local < unreachable_path)
                atomicMin(reinterpret_cast<unsigned long long*>(&delta),
                          static_cast<unsigned long long>(__double_as_longlong(local)));
            __syncthreads();

            if (threadIdx.x == 0) {
                len_F = 0;
            }
            __syncthreads();

            for (std::size_t i = threadIdx.x; i < len_V; i += blockDim.x) {
                double dist_i = d_dist[i];
                if (d_U[i] && dist_i <= delta && dist_i < unreachable_path) {
                    d_U[i] = 0;
                    int f_idx = atomicAdd(&len_F, 1);
                    d_F[f_idx] = static_cast<int>(i);
                    if (i == target) target_cnt = 1;
                }
            }
            __syncthreads();
        }

        __syncthreads();
    }
}

static __global__ void d_sssp_delta_init(
    _IN_ int* d_sources,
    _OUT_ double* d_dist,
    _OUT_ int* d_U,
    _OUT_ int* d_F,
    _OUT_ int* d_len_F,
    _IN_ int len_V,
    _IN_ int source_row
)
{
    int s = d_sources[source_row];
    for (std::size_t i = threadIdx.x + std::size_t(blockIdx.x) * blockDim.x;
         i < len_V;
         i += std::size_t(blockDim.x) * gridDim.x) {
        d_U[i] = i != s;
        d_dist[i] = (i == s) ? 0.0 : unreachable_path;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_F[0] = s;
        *d_len_F = 1;
    }
}

static __global__ void d_sssp_delta_relax(
    _IN_ int* d_V,
    _IN_ int* d_E,
    _IN_ double* d_W,
    _IN_ int* d_F,
    _IN_ int len_F,
    _OUT_ double* d_dist,
    _IN_ int warp_size,
    _OUT_ int* d_flags = nullptr
)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tnum = (long long)blockDim.x * gridDim.x;
    long long work = (long long)len_F * (long long)warp_size;

    for (long long j = tid; j < work; j += tnum) {
        int f = d_F[j / warp_size];
        int edge_start = d_V[f];
        int edge_end = d_V[f + 1];
        double dist = read_distance(d_dist + f);
        if (dist >= unreachable_path) continue;
        for (std::size_t e = j % warp_size; e < edge_end - edge_start; e += warp_size) {
            const std::size_t edge_idx = e + edge_start;
            int adj = d_E[edge_idx];
            relax_path(d_dist + adj, dist + d_W[edge_idx], d_flags);
        }
    }
}

static __global__ void d_sssp_delta_reduce_partial(
    _IN_ double* d_dist,
    _IN_ int* d_U,
    _IN_ double* d_min_edge,
    _OUT_ double* d_partial,
    _IN_ int len_V
)
{
    __shared__ double s_min[256];
    double local = unreachable_path;
    const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t tnum = std::size_t(blockDim.x) * gridDim.x;

    for (std::size_t i = tid; i < len_V; i += tnum) {
        double dist_i = d_dist[i];
        if (d_U[i] == 1 && dist_i < unreachable_path) {
            double cand = path_threshold(dist_i, d_min_edge[i]);
            if (cand < local) local = cand;
        }
    }

    s_min[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            double other = s_min[threadIdx.x + stride];
            if (other < s_min[threadIdx.x]) s_min[threadIdx.x] = other;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        d_partial[blockIdx.x] = s_min[0];
    }
}

static __global__ void d_sssp_delta_build_frontier(
    _OUT_ int* d_U,
    _IN_ double* d_dist,
    _IN_ double delta,
    _OUT_ int* d_F,
    _OUT_ int* d_len_F,
    _IN_ int len_V
)
{
    const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t tnum = std::size_t(blockDim.x) * gridDim.x;

    for (std::size_t i = tid; i < len_V; i += tnum) {
        double dist_i = d_dist[i];
        if (d_U[i] == 1 && dist_i <= delta && dist_i < unreachable_path) {
            d_U[i] = 0;
            int f_idx = atomicAdd(d_len_F, 1);
            if (f_idx < len_V) {
                d_F[f_idx] = static_cast<int>(i);
            }
        }
    }
}

static __global__ void d_sssp_frontier_init(
    _IN_ int* d_sources,
    _OUT_ double* d_dist,
    _OUT_ int* d_frontier,
    _OUT_ int* d_len_F,
    _IN_ int len_V,
    _IN_ int source_row,
    _OUT_ int* d_epoch
)
{
    int s = d_sources[source_row];
    const std::size_t tid = threadIdx.x + std::size_t(blockIdx.x) * blockDim.x;
    const std::size_t tnum = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t i = tid; i < len_V; i += tnum) {
        d_dist[i] = (i == s) ? 0.0 : unreachable_path;
        if (d_epoch) d_epoch[i] = 0;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_frontier[0] = s;
        *d_len_F = 1;
    }
}

static __global__ void d_sssp_frontier_relax(
    _IN_ int* d_V,
    _IN_ int* d_E,
    _IN_ double* d_W,
    _IN_ int* d_frontier,
    _IN_ int len_F,
    _OUT_ double* d_dist,
    _OUT_ int* d_next,
    _OUT_ int* d_next_len,
    _OUT_ int* d_flags,
    _IN_ int frontier_cap,
    _IN_ int warp_size,
    _BUFFER_ int* d_epoch,
    _IN_ int epoch
)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tnum = (long long)blockDim.x * gridDim.x;
    long long work = (long long)len_F * (long long)warp_size;
    for (long long j = tid; j < work; j += tnum) {
        int u = d_frontier[j / warp_size];
        int edge_start = d_V[u];
        int edge_end = d_V[u + 1];
        double du = read_distance(d_dist + u);
        if (du >= unreachable_path) continue;
        for (std::size_t e = j % warp_size; e < edge_end - edge_start; e += warp_size) {
            const std::size_t edge_idx = edge_start + e;
            int v = d_E[edge_idx];
            if (relax_path(d_dist + v, du + d_W[edge_idx], d_flags)) {
                // All improvements count. Only the first one in this round
                // reserves a slot, even if v is also in the current queue.
                if (d_epoch && atomicExch(d_epoch + v, epoch) == epoch) continue;
                int pos = atomicAdd(d_next_len, 1);
                if (pos < frontier_cap) {
                    d_next[pos] = v;
                } else {
                    atomicOr(d_flags, queue_overflow);
                }
            }
        }
    }
}

static __global__ void d_sssp_unweighted_bfs(
    _IN_ int* d_V,
    _IN_ int* d_E,
    _IN_ int* d_sources,
    _OUT_ int* d_dist_2D,
    _IN_ int len_V,
    _IN_ int len_sources,
    _IN_ int target
)
{
    int source_row = blockIdx.x;
    if (source_row >= len_sources) return;

    int* d_dist = d_dist_2D + static_cast<std::size_t>(source_row) * len_V;
    for (std::size_t i = threadIdx.x; i < len_V; i += blockDim.x) {
        d_dist[i] = -1;
    }
    __syncthreads();

    __shared__ int level;
    __shared__ int active;
    __shared__ int target_found;
    if (threadIdx.x == 0) {
        int s = d_sources[source_row];
        d_dist[s] = 0;
        level = 0;
        active = 1;
        target_found = (target >= 0 && s == target) ? 1 : 0;
    }
    __syncthreads();

    while (active > 0 && target_found == 0) {
        __shared__ int next_active;
        if (threadIdx.x == 0) {
            next_active = 0;
        }
        __syncthreads();

        for (std::size_t u = threadIdx.x; u < len_V; u += blockDim.x) {
            if (d_dist[u] != level) continue;
            int edge_start = d_V[u];
            int edge_end = d_V[u + 1];
            for (int e = edge_start; e < edge_end; ++e) {
                int v = d_E[e];
                if (atomicCAS(d_dist + v, -1, level + 1) == -1) {
                    atomicAdd(&next_active, 1);
                    if (target >= 0 && v == target) {
                        atomicExch(&target_found, 1);
                    }
                }
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            active = next_active;
            ++level;
        }
        __syncthreads();
    }
}

static __global__ void d_bfs_frontier_init(
    _IN_ int* d_sources,
    _OUT_ int* d_dist,
    _OUT_ int* d_frontier,
    _OUT_ int* d_len_F,
    _IN_ int len_V,
    _IN_ int source_row
)
{
    int s = d_sources[source_row];
    for (std::size_t i = threadIdx.x + std::size_t(blockIdx.x) * blockDim.x;
         i < len_V;
         i += std::size_t(blockDim.x) * gridDim.x) {
        d_dist[i] = (i == s) ? 0 : -1;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_frontier[0] = s;
        *d_len_F = 1;
    }
}

static __global__ void d_bfs_expand_frontier(
    _IN_ int* d_V,
    _IN_ int* d_E,
    _IN_ int* d_frontier,
    _IN_ int len_F,
    _OUT_ int* d_dist,
    _OUT_ int* d_next,
    _OUT_ int* d_next_len,
    _OUT_ int* d_target_found,
    _IN_ int target,
    _IN_ int level,
    _IN_ int warp_size
)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tnum = (long long)blockDim.x * gridDim.x;
    long long work = (long long)len_F * (long long)warp_size;
    for (long long j = tid; j < work; j += tnum) {
        int u = d_frontier[j / warp_size];
        int edge_start = d_V[u];
        int edge_end = d_V[u + 1];
        for (std::size_t e = j % warp_size; e < edge_end - edge_start; e += warp_size) {
            int v = d_E[edge_start + e];
            if (atomicCAS(d_dist + v, -1, level + 1) == -1) {
                int pos = atomicAdd(d_next_len, 1);
                d_next[pos] = v;
                if (target >= 0 && v == target) {
                    atomicExch(d_target_found, 1);
                }
            }
        }
    }
}

static __global__ void d_bfs_int_to_double(
    _IN_ int* d_dist_int,
    _OUT_ double* d_dist_double,
    _IN_ std::size_t total
)
{
    const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t tnum = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t i = tid; i < total; i += tnum) {
        int d = d_dist_int[i];
        d_dist_double[i] = (d < 0) ? unreachable_path : (double)d;
    }
}

static __global__ void d_bellman_build_edge_src(
    _IN_ int* d_V,
    _OUT_ int* d_edge_src,
    _IN_ int len_V
)
{
    const std::size_t tid = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t tnum = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t u = tid; u < len_V; u += tnum) {
        int begin = d_V[u];
        int end = d_V[u + 1];
        for (int e = begin; e < end; ++e) {
            d_edge_src[e] = static_cast<int>(u);
        }
    }
}

static __global__ void d_bellman_init(
    _IN_ int* d_sources,
    _OUT_ double* d_dist,
    _OUT_ int* d_row_flags,
    _IN_ int len_V,
    _IN_ int len_sources
)
{
    long long total = (long long)len_sources * (long long)len_V;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tnum = (long long)blockDim.x * gridDim.x;
    for (long long idx = tid; idx < total; idx += tnum) {
        if (idx < len_sources) d_row_flags[idx] = 0;
        int row = (int)(idx / len_V);
        int col = (int)(idx - (long long)row * len_V);
        int source = d_sources[row];
        d_dist[idx] = (col == source) ? 0.0 : unreachable_path;
    }
}

enum BellmanFlag {
    bellman_changed = 1, bellman_negative_edge = 2, bellman_negative_loop = 4,
    bellman_overflow = 8, bellman_residual = 16, bellman_review = 32
};

static __host__ __device__ bool needs_exact_row(int flags) {
    return (flags & bellman_overflow) ||
           ((flags & bellman_negative_edge) && (flags & bellman_residual));
}

static __global__ void d_bellman_relax_edges(
    _IN_ int* d_edge_src,
    _IN_ int* d_E,
    _IN_ double* d_W,
    _OUT_ double* d_dist,
    _OUT_ int* d_changed,
    _IN_ int len_V,
    _IN_ int len_E,
    _IN_ int len_sources,
    _IN_ bool probe
)
{
    int flags = 0;
    long long total = (long long)len_sources * (long long)len_E;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tnum = (long long)blockDim.x * gridDim.x;
    for (long long idx = tid; idx < total; idx += tnum) {
        int row = (int)(idx / len_E);
        int edge = (int)(idx - (long long)row * len_E);
        long long row_base = (long long)row * (long long)len_V;
        int u = d_edge_src[edge];
        int v = d_E[edge];
        double du = probe ? d_dist[row_base + u] : read_distance(d_dist + row_base + u);
        if (du >= unreachable_path) continue;
        const double w = d_W ? d_W[edge] : 1.0;
        if (u == v && w < 0.) {
            flags |= bellman_negative_loop;
            continue;
        }
        const double nd = du + w;
        int check = 0;
        if (probe) {
            const double dv = d_dist[row_base + v];
            if (w < 0.) check |= bellman_negative_edge;
            if (!isfinite(nd) && (nd < 0. || dv == unreachable_path))
                check |= bellman_overflow;
            // Feasible potentials certify every cycle by telescoping. Rounding
            // down catches strict violations even when round-to-nearest ties.
            if (__dadd_rd(du, w) < dv) check |= bellman_residual;
        } else if (isfinite(nd) && atomicMinDoubleUpdate(d_dist + row_base + v, nd)) {
            flags |= bellman_changed;
            // A rounded label may later cancel, leaving a feasible but
            // incorrect row. Preserve either rounding direction across passes.
            if (__dadd_rd(du, w) != __dadd_ru(du, w)) check |= bellman_residual;
        }
        if (check) {
            // Only slot zero is reset between passes. Combine evidence
            // from the same source, even when different edges report it.
            const int prior = atomicOr(d_changed + 1 + row, check);
            if (needs_exact_row(prior | check)) flags |= bellman_review;
        }
    }
    if (flags) atomicOr(d_changed, flags);
}

static inline int ensure_device_buffer(PersistentDeviceBuffer& buf, std::size_t bytes, int* eg_ret) {
    int rc = buf.ensure_bytes(bytes);
    if (rc != EG_GPU_SUCC && eg_ret != nullptr) {
        *eg_ret = rc;
    }
    return rc;
}

static int path_blocks(std::size_t work, int block) {
    const std::size_t blocks = work ? 1 + (work - 1) / block : 1;
    return static_cast<int>(std::min<std::size_t>(65535, blocks));
}

static std::size_t distance_count(int vertices, int sources) {
    if (std::size_t(sources) > std::numeric_limits<std::size_t>::max() / sizeof(double) / vertices)
        throw std::overflow_error("Distance matrix is too large");
    return std::size_t(sources) * vertices;
}

// Only an overflow that leaves a reachable vertex unlabeled is an error.
// A cheaper path may have reached the same destination in a later round.
static void check_path_range(const int* V, const int* E, const double* distances,
                             int n, int sources, int target) {
    for (int row = 0; row < sources; ++row, distances += n) {
        if (target >= 0 && distances[target] != unreachable_path) continue;
        for (int u = 0; u < n; ++u) {
            if (distances[u] == unreachable_path) continue;
            for (int e = V[u]; e < V[u + 1]; ++e) {
                if (distances[E[e]] == unreachable_path)
                    throw std::overflow_error("Dijkstra distance exceeds the float64 range");
            }
        }
    }
}

static inline bool env_flag_enabled(const char* name, bool default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return default_value;
    return raw[0] == '1' || raw[0] == 'T' || raw[0] == 't' ||
           raw[0] == 'Y' || raw[0] == 'y' || raw[0] == 'O' || raw[0] == 'o';
}

static inline int env_int_value(const char* name, int default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return default_value;
    long parsed = std::strtol(raw, nullptr, 10);
    if (parsed <= 0) return default_value;
    return (int)parsed;
}

static inline bool use_parallel_delta_sssp(int len_V, int len_E) {
    if (env_flag_enabled("EASYGRAPH_GPU_SSSP_LEGACY_DENSE", false)) {
        return false;
    }
    int min_edges = env_int_value("EASYGRAPH_GPU_SSSP_PARALLEL_DELTA_MIN_EDGES", 300000);
    int min_vertices = env_int_value("EASYGRAPH_GPU_SSSP_PARALLEL_DELTA_MIN_VERTICES", 50000);
    return len_E >= min_edges || len_V >= min_vertices;
}

static inline bool use_frontier_weighted_sssp(
    const HostCsrStats& stats,
    int len_V,
    int len_E,
    int len_sources
) {
    return should_use_weighted_frontier_sssp(
        stats, len_V, len_E, len_sources);
}

static inline bool use_small_scan_bfs(int len_V, int len_E, int len_sources) {
    if (!env_flag_enabled("EASYGRAPH_GPU_BFS_SCAN_SMALL", true)) {
        return false;
    }
    if (len_sources <= 0 || len_sources > 65535) {
        return false;
    }
    int max_vertices = env_int_value("EASYGRAPH_GPU_BFS_SCAN_SMALL_MAX_VERTICES", 20000);
    int max_edges = env_int_value("EASYGRAPH_GPU_BFS_SCAN_SMALL_MAX_EDGE_SLOTS", 250000);
    return len_V <= max_vertices && len_E <= max_edges;
}

// we here use CSR to represent a graph
int cuda_sssp_dijkstra(
    _IN_ const int* V,
    _IN_ const int* E,
    _IN_ const double* W,
    _IN_ const int* sources,
    _IN_ int len_V,
    _IN_ int len_E,
    _IN_ int len_sources,
    _IN_ int target,
    _IN_ int warp_size,
    _OUT_ double* res,
    _OUT_ double* kernel_seconds
)
{
    int cuda_ret = cudaSuccess;
    int EG_ret = EG_GPU_SUCC;
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;

    if (len_sources <= 0 || len_V <= 0) return EG_GPU_SUCC;
    const std::size_t total = distance_count(len_V, len_sources);
    int min_edge_block_size = 0, min_edge_grid_size = 0;
    int dijkstra_block_size = 0, dijkstra_grid_size = 1;

    thread_local PersistentDeviceBuffer b_control;
    thread_local PersistentDeviceBuffer b_sources;
    thread_local PersistentDeviceBuffer b_U_2D;
    thread_local PersistentDeviceBuffer b_F_2D;
    thread_local PersistentDeviceBuffer b_partial_min;
    thread_local PersistentDeviceBuffer b_min_edge_or_epoch;
    thread_local std::uint64_t min_edge_csr_id = 0;
    thread_local PersistentDeviceBuffer b_dist_2D;
    thread_local PersistentPinnedBuffer h_sources_stage;
    thread_local KernelEvents runtime;
    int control[2] = {};
    int* d_flags = nullptr;
    int* d_epoch = nullptr;
    int *d_V = NULL, *d_E = NULL, *d_sources= NULL;
    int *d_U_2D = NULL, *d_F_2D = NULL, *d_len_F = NULL;
    double *d_W = NULL, *d_min_edge = NULL, *d_dist_2D = NULL;
    double *d_partial_min = NULL;
    bool reg_sources = false;
    const int* h_sources = nullptr;
    bool frontier_sssp = false;
    bool parallel_delta = false;
    int parallel_block_size = 256;
    int parallel_grid_size = path_blocks(len_V, parallel_block_size);
    int reduce_grid_size = std::min(4096, parallel_grid_size);
    const int frontier_cap = std::max(1, std::min(len_V, len_E));
    constexpr int host_weight_limit = 4096;  // At most 32 KiB per query.
    std::size_t queue_size = 0;
    std::vector<double> h_partial_min;
    DeviceCsrView graph_view;

    EG_ret = acquire_device_csr(V, E, W, len_V, len_E, true, &graph_view);
    if (EG_ret != EG_GPU_SUCC) goto exit;
    frontier_sssp = use_frontier_weighted_sssp(
        graph_view.stats, len_V, len_E, len_sources);
    parallel_delta = !frontier_sssp && use_parallel_delta_sssp(len_V, len_E);
    if (!frontier_sssp && !parallel_delta) {
        EXIT_IF_CUDA_FAILED(cudaOccupancyMaxPotentialBlockSize(
            &dijkstra_grid_size, &dijkstra_block_size, d_sssp_dijkstra, 0, 0));
        dijkstra_grid_size = std::max(1, std::min(len_sources, dijkstra_grid_size));
    }
    if (ensure_device_buffer(b_control, sizeof(control), &EG_ret) != EG_GPU_SUCC) goto exit;
    d_len_F = b_control.as<int>();
    d_flags = d_len_F + 1;
    if (ensure_device_buffer(b_sources, sizeof(int) * len_sources, &EG_ret) != EG_GPU_SUCC) goto exit;
    queue_size = frontier_sssp ? frontier_cap : std::size_t(dijkstra_grid_size) * len_V;
    if (ensure_device_buffer(b_U_2D, sizeof(int) * queue_size, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_F_2D, sizeof(int) * queue_size, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (parallel_delta && ensure_device_buffer(b_partial_min, sizeof(double) * reduce_grid_size, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (!frontier_sssp) {
        // Several cached CSRs share this one slot. Invalidate before any
        // allocation can replace its contents, including on a device switch.
        const std::size_t bytes = sizeof(double) * len_V;
        if (!min_edge_csr_id || min_edge_csr_id != graph_view.weighted_csr_id ||
            b_min_edge_or_epoch.capacity_bytes() < bytes) {
            min_edge_csr_id = 0;
            if (ensure_device_buffer(b_min_edge_or_epoch, bytes, &EG_ret) != EG_GPU_SUCC) goto exit;
            EXIT_IF_CUDA_FAILED(cudaOccupancyMaxPotentialBlockSize(
                &min_edge_grid_size, &min_edge_block_size, d_calc_min_edge, 0, 0));
        }
        d_min_edge = b_min_edge_or_epoch.as<double>();
        // Avoid a separate flag transfer when even a simple path plus one
        // more edge fits with ample rounding headroom.
        if (!len_E || (len_E <= host_weight_limit &&
            *std::max_element(W, W + len_E) <= largest_path / (2 * host_weight_limit)))
            d_flags = nullptr;
    } else {
        // Equal weights give every arrival in a round the same cost, so
        // only one can improve a label.
        const bool uniform = len_E <= 1 || (len_E <= host_weight_limit &&
            std::all_of(W + 1, W + len_E, [W](double w) { return w == W[0]; }));
        if (!uniform) {
            min_edge_csr_id = 0;
            if (ensure_device_buffer(b_min_edge_or_epoch, sizeof(int) * len_V, &EG_ret) != EG_GPU_SUCC) goto exit;
            d_epoch = b_min_edge_or_epoch.as<int>();
        }
    }
    if (ensure_device_buffer(b_dist_2D, sizeof(double) * total, &EG_ret) != EG_GPU_SUCC) goto exit;

    d_V = graph_view.d_V;
    d_E = graph_view.d_E;
    d_sources = b_sources.as<int>();
    d_U_2D = b_U_2D.as<int>();
    d_F_2D = b_F_2D.as<int>();
    d_partial_min = b_partial_min.as<double>();
    d_W = graph_view.d_W;
    d_dist_2D = b_dist_2D.as<double>();

    EXIT_IF_CUDA_FAILED(cudaMemset(d_len_F, 0, sizeof(control)));
    h_sources = prepare_h2d_source(sources, len_sources, h_sources_stage, &reg_sources);
    EXIT_IF_CUDA_FAILED(cudaMemcpy(d_sources, h_sources, sizeof(int) * len_sources, cudaMemcpyHostToDevice));

    EXIT_IF_CUDA_FAILED(runtime.prepare());
    EXIT_IF_CUDA_FAILED(cudaEventRecord(runtime.start_event));

    if (!frontier_sssp && !min_edge_csr_id) {
        d_calc_min_edge<<<min_edge_grid_size, min_edge_block_size>>>(d_V, d_E, d_W, len_V, len_E, d_min_edge);
        EXIT_IF_CUDA_FAILED(cudaGetLastError());
    }

    if (frontier_sssp) {
        int* d_frontier = d_U_2D;
        int* d_next = d_F_2D;
        for (int row = 0; row < len_sources; ++row) {
            double* d_dist = d_dist_2D + (std::size_t)row * (std::size_t)len_V;
            d_sssp_frontier_init<<<parallel_grid_size, parallel_block_size>>>(
                d_sources, d_dist, d_frontier, d_len_F, len_V, row, d_epoch);
            EXIT_IF_CUDA_FAILED(cudaGetLastError());

            int h_len_F = 1;
            int iter = 0;
            int* curr_frontier = d_frontier;
            int* next_frontier = d_next;
            while (h_len_F > 0) {
                if (iter == len_V) {
                    EG_ret = EG_GPU_DEVICE_ERR;
                    goto exit;
                }
                EXIT_IF_CUDA_FAILED(cudaMemset(d_len_F, 0, sizeof(int)));
                int relax_grid = path_blocks(std::size_t(h_len_F) * warp_size, parallel_block_size);
                d_sssp_frontier_relax<<<relax_grid, parallel_block_size>>>(
                    d_V, d_E, d_W, curr_frontier, h_len_F, d_dist,
                    next_frontier, d_len_F, d_flags, frontier_cap, warp_size, d_epoch, iter + 1);
                EXIT_IF_CUDA_FAILED(cudaGetLastError());
                EXIT_IF_CUDA_FAILED(cudaMemcpy(control, d_len_F, sizeof(control), cudaMemcpyDeviceToHost));
                h_len_F = control[0];
                if ((control[1] & queue_overflow) || h_len_F < 0 || h_len_F > frontier_cap) {
                    EG_ret = EG_GPU_DEVICE_ERR;
                    goto exit;
                }
                std::swap(curr_frontier, next_frontier);
                ++iter;
            }
        }
    } else if (parallel_delta) {
        h_partial_min.assign(reduce_grid_size, unreachable_path);
        for (int row = 0; row < len_sources; ++row) {
            double* d_dist = d_dist_2D + (std::size_t)row * (std::size_t)len_V;
            d_sssp_delta_init<<<parallel_grid_size, parallel_block_size>>>(
                d_sources, d_dist, d_U_2D, d_F_2D, d_len_F, len_V, row);
            EXIT_IF_CUDA_FAILED(cudaGetLastError());

            int h_len_F = 1;
            int iter = 0;
            while (h_len_F > 0) {
                int relax_grid = path_blocks(std::size_t(h_len_F) * warp_size, parallel_block_size);
                d_sssp_delta_relax<<<relax_grid, parallel_block_size>>>(
                    d_V, d_E, d_W, d_F_2D, h_len_F, d_dist, warp_size, d_flags);
                EXIT_IF_CUDA_FAILED(cudaGetLastError());

                d_sssp_delta_reduce_partial<<<reduce_grid_size, parallel_block_size>>>(
                    d_dist, d_U_2D, d_min_edge, d_partial_min, len_V);
                EXIT_IF_CUDA_FAILED(cudaGetLastError());
                EXIT_IF_CUDA_FAILED(cudaMemcpy(
                    h_partial_min.data(), d_partial_min, sizeof(double) * reduce_grid_size,
                    cudaMemcpyDeviceToHost));

                double h_delta = unreachable_path;
                for (double v : h_partial_min) {
                    if (v < h_delta) h_delta = v;
                }
                if (h_delta >= unreachable_path) {
                    break;
                }

                EXIT_IF_CUDA_FAILED(cudaMemset(d_len_F, 0, sizeof(int)));
                d_sssp_delta_build_frontier<<<parallel_grid_size, parallel_block_size>>>(
                    d_U_2D, d_dist, h_delta, d_F_2D, d_len_F, len_V);
                EXIT_IF_CUDA_FAILED(cudaGetLastError());
                EXIT_IF_CUDA_FAILED(cudaMemcpy(&h_len_F, d_len_F, sizeof(int), cudaMemcpyDeviceToHost));

                ++iter;
                if (iter > len_V) {
                    EG_ret = EG_GPU_DEVICE_ERR;
                    goto exit;
                }
            }
        }
    } else {
        // Keep ties for the caller's projection. The query target only
        // limits which overflows are observable, even on the legacy path.
        d_sssp_dijkstra<<<dijkstra_grid_size, dijkstra_block_size>>>(
            b_control.as<unsigned int>(), d_V, d_E, d_W, d_min_edge, d_sources,
            d_dist_2D, d_U_2D, d_F_2D, len_V, len_E, len_sources, -1, warp_size, d_flags);
        EXIT_IF_CUDA_FAILED(cudaGetLastError());
    }
    EXIT_IF_CUDA_FAILED(cudaEventRecord(runtime.stop_event));
    EXIT_IF_CUDA_FAILED(cudaEventSynchronize(runtime.stop_event));
    if (kernel_seconds != nullptr) {
        float elapsed_ms = 0.0f;
        EXIT_IF_CUDA_FAILED(cudaEventElapsedTime(&elapsed_ms, runtime.start_event, runtime.stop_event));
        *kernel_seconds = (double)elapsed_ms * 1e-3;
    }

    if (!frontier_sssp && d_flags) {
        EXIT_IF_CUDA_FAILED(cudaMemcpy(control + 1, d_flags, sizeof(int), cudaMemcpyDeviceToHost));
    }
    EXIT_IF_CUDA_FAILED(cudaMemcpy(res, d_dist_2D, sizeof(double) * total, cudaMemcpyDeviceToHost));
    if (!frontier_sssp) min_edge_csr_id = graph_view.weighted_csr_id;

exit:
    release_h2d_source(h_sources, reg_sources);
    if (cuda_ret == cudaSuccess && EG_ret == EG_GPU_SUCC && (control[1] & distance_overflow))
        check_path_range(V, E, res, len_V, len_sources, target);

    if (cuda_ret != cudaSuccess) {
        switch (cuda_ret) {
            case cudaErrorMemoryAllocation:
                EG_ret = EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
                break;
            default:
                EG_ret = EG_GPU_DEVICE_ERR;
                break;
        }
    }

    return EG_ret;
}

} // namespace gpu_easygraph

// Keep the host-only verifier outside the arena's kernel prefix.
#include "bellman_cycle.h"

namespace gpu_easygraph {

int cuda_sssp_bellman_ford(
    _IN_ const int* V,
    _IN_ const int* E,
    _IN_ const double* W,
    _IN_ const int* sources,
    _IN_ int len_V,
    _IN_ int len_E,
    _IN_ int len_sources,
    _IN_ int target,
    _OUT_ double* res,
    _OUT_ double* kernel_seconds
)
{
    (void)target;
    int cuda_ret = cudaSuccess;
    int EG_ret = EG_GPU_SUCC;
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;

    if (len_sources <= 0 || len_V <= 0) {
        return EG_GPU_SUCC;
    }

    thread_local PersistentDeviceBuffer b_sources;
    thread_local PersistentDeviceBuffer b_edge_src;
    thread_local PersistentDeviceBuffer b_dist_2D;
    thread_local PersistentDeviceBuffer b_changed;
    thread_local PersistentPinnedBuffer h_sources_stage;
    thread_local KernelEvents runtime;

    int* d_V = nullptr;
    int* d_E = nullptr;
    double* d_W = nullptr;
    int* d_sources = nullptr;
    int* d_edge_src = nullptr;
    double* d_dist_2D = nullptr;
    int* d_changed = nullptr;
    const int* h_sources = nullptr;
    bool reg_sources = false;
    DeviceCsrView graph_view;

    int flags = 0;
    const std::size_t flag_bytes = sizeof(int) * (std::size_t(len_sources) + 1);
    const std::size_t total_dist = distance_count(len_V, len_sources);
    const int block = 256;
    const int init_grid = path_blocks(total_dist, block);
    const int edge_grid = path_blocks(len_V, block);
    const int relax_grid = path_blocks(std::size_t(len_sources) * len_E, block);

    EG_ret = acquire_device_csr(V, E, W, len_V, len_E, W != nullptr, &graph_view);
    if (EG_ret != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_sources, sizeof(int) * len_sources, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_edge_src, sizeof(int) * std::max(1, len_E), &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_dist_2D, sizeof(double) * total_dist, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_changed, flag_bytes, &EG_ret) != EG_GPU_SUCC) goto exit;

    d_V = graph_view.d_V;
    d_E = graph_view.d_E;
    d_W = graph_view.d_W;
    d_sources = b_sources.as<int>();
    d_edge_src = b_edge_src.as<int>();
    d_dist_2D = b_dist_2D.as<double>();
    d_changed = b_changed.as<int>();

    h_sources = prepare_h2d_source(sources, len_sources, h_sources_stage, &reg_sources);
    EXIT_IF_CUDA_FAILED(cudaMemcpy(d_sources, h_sources, sizeof(int) * len_sources, cudaMemcpyHostToDevice));

    EXIT_IF_CUDA_FAILED(runtime.prepare());
    EXIT_IF_CUDA_FAILED(cudaEventRecord(runtime.start_event));

    if (len_E > 0) {
        d_bellman_build_edge_src<<<edge_grid, block>>>(d_V, d_edge_src, len_V);
        EXIT_IF_CUDA_FAILED(cudaGetLastError());
    }
    d_bellman_init<<<init_grid, block>>>(d_sources, d_dist_2D, d_changed + 1, len_V, len_sources);
    EXIT_IF_CUDA_FAILED(cudaGetLastError());

    if (len_E > 0) {
        for (int iter = 0; iter < len_V - 1; ++iter) {
            EXIT_IF_CUDA_FAILED(cudaMemset(d_changed, 0, sizeof(int)));
            d_bellman_relax_edges<<<relax_grid, block>>>(
                d_edge_src, d_E, d_W, d_dist_2D, d_changed,
                len_V, len_E, len_sources, false);
            EXIT_IF_CUDA_FAILED(cudaGetLastError());
            EXIT_IF_CUDA_FAILED(cudaMemcpy(&flags, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            if (flags & bellman_negative_loop) {
                EG_ret = EG_GPU_NEGATIVE_CYCLE;
                goto timed_exit;
            }
            if (!flags) break;
        }

        EXIT_IF_CUDA_FAILED(cudaMemset(d_changed, 0, sizeof(int)));
        d_bellman_relax_edges<<<relax_grid, block>>>(
            d_edge_src, d_E, d_W, d_dist_2D, d_changed,
            len_V, len_E, len_sources, true);
        EXIT_IF_CUDA_FAILED(cudaGetLastError());
        EXIT_IF_CUDA_FAILED(cudaMemcpy(&flags, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        if (flags & bellman_negative_loop) EG_ret = EG_GPU_NEGATIVE_CYCLE;
    }

timed_exit:
    EXIT_IF_CUDA_FAILED(cudaEventRecord(runtime.stop_event));
    EXIT_IF_CUDA_FAILED(cudaEventSynchronize(runtime.stop_event));
    if (kernel_seconds != nullptr) {
        float elapsed_ms = 0.0f;
        EXIT_IF_CUDA_FAILED(cudaEventElapsedTime(&elapsed_ms, runtime.start_event, runtime.stop_event));
        *kernel_seconds = (double)elapsed_ms * 1e-3;
    }

    if (EG_ret == EG_GPU_SUCC && (len_sources > 1 || !(flags & bellman_review))) {
        EXIT_IF_CUDA_FAILED(cudaMemcpy(res, d_dist_2D, sizeof(double) * total_dist, cudaMemcpyDeviceToHost));
    }
    if (EG_ret == EG_GPU_SUCC && (flags & bellman_review)) {
        release_h2d_source(h_sources, reg_sources);
        reg_sources = false;
        std::vector<int> rows(len_sources);
        EXIT_IF_CUDA_FAILED(cudaMemcpy(rows.data(), d_changed + 1, sizeof(int) * len_sources,
                                       cudaMemcpyDeviceToHost));
        bool overflow = false;
        for (int row = 0; row < len_sources; ++row) {
            if (needs_exact_row(rows[row]) && bellman::correct_row(
                    V, E, W, len_V, sources[row], res + std::size_t(row) * len_V, overflow))
                return EG_GPU_NEGATIVE_CYCLE;
        }
        // A reachable negative cycle in any row takes precedence.
        if (overflow)
            throw std::overflow_error("Bellman-Ford distance exceeds the float64 range");
    }

exit:
    release_h2d_source(h_sources, reg_sources);

    if (cuda_ret != cudaSuccess) {
        switch (cuda_ret) {
            case cudaErrorMemoryAllocation:
                EG_ret = EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
                break;
            default:
                EG_ret = EG_GPU_DEVICE_ERR;
                break;
        }
    }

    return EG_ret;
}

int cuda_sssp_unweighted_bfs(
    _IN_ const int* V,
    _IN_ const int* E,
    _IN_ const int* sources,
    _IN_ int len_V,
    _IN_ int len_E,
    _IN_ int len_sources,
    _IN_ int target,
    _OUT_ double* res,
    _OUT_ double* kernel_seconds
)
{
    int cuda_ret = cudaSuccess;
    int EG_ret = EG_GPU_SUCC;
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;

    if (len_sources <= 0 || len_V <= 0) {
        return EG_GPU_SUCC;
    }

    thread_local PersistentDeviceBuffer b_sources;
    thread_local PersistentDeviceBuffer b_dist;
    thread_local PersistentDeviceBuffer b_frontier_a;
    thread_local PersistentDeviceBuffer b_frontier_b;
    thread_local PersistentDeviceBuffer b_len_F;
    thread_local PersistentDeviceBuffer b_next_len;
    thread_local PersistentDeviceBuffer b_target_found;
    thread_local PersistentPinnedBuffer h_sources_stage;
    thread_local KernelEvents runtime;

    int* d_V = nullptr;
    int* d_E = nullptr;
    int* d_sources = nullptr;
    int* d_dist_int = nullptr;
    double* d_dist_double = nullptr;
    int* d_frontier_a = nullptr;
    int* d_frontier_b = nullptr;
    int* d_len_F = nullptr;
    int* d_next_len = nullptr;
    int* d_target_found = nullptr;
    const int* h_sources = nullptr;
    bool reg_sources = false;
    const int bfs_block = 256;
    const int bfs_grid = path_blocks(len_V, bfs_block);
    int warp_size = 32;
    bool scan_bfs = use_small_scan_bfs(len_V, len_E, len_sources);
    DeviceCsrView graph_view;

    // Keep whole rows in one 192 MiB workspace. Free before growing so
    // there is no overlap, and never retain an oversized single row.
    constexpr std::size_t max_batch = std::size_t(1) << 24;
    const std::size_t total = distance_count(len_V, len_sources);
    const std::size_t batch = std::min(total, std::max<std::size_t>(1, max_batch / len_V) * len_V);
    const std::size_t bytes = (sizeof(int) + sizeof(double)) * batch;
    const int frontier_cap = scan_bfs ? 0 : std::max(1, std::min(len_V, len_E));
    if (bytes > b_dist.capacity_bytes()) b_dist.reset();
    EG_ret = acquire_device_csr(V, E, nullptr, len_V, len_E, false, &graph_view);
    if (EG_ret != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_sources, sizeof(int) * len_sources, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_dist, bytes, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_frontier_a, sizeof(int) * frontier_cap, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_frontier_b, sizeof(int) * frontier_cap, &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_len_F, sizeof(int), &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_next_len, sizeof(int), &EG_ret) != EG_GPU_SUCC) goto exit;
    if (ensure_device_buffer(b_target_found, sizeof(int), &EG_ret) != EG_GPU_SUCC) goto exit;

    d_V = graph_view.d_V;
    d_E = graph_view.d_E;
    d_sources = b_sources.as<int>();
    d_dist_double = b_dist.as<double>();
    d_dist_int = reinterpret_cast<int*>(d_dist_double + batch);
    d_frontier_a = b_frontier_a.as<int>();
    d_frontier_b = b_frontier_b.as<int>();
    d_len_F = b_len_F.as<int>();
    d_next_len = b_next_len.as<int>();
    d_target_found = b_target_found.as<int>();

    h_sources = prepare_h2d_source(sources, len_sources, h_sources_stage, &reg_sources);
    EXIT_IF_CUDA_FAILED(cudaMemcpy(d_sources, h_sources, sizeof(int) * len_sources, cudaMemcpyHostToDevice));

    EXIT_IF_CUDA_FAILED(runtime.prepare());
    for (std::size_t offset = 0; offset < total; offset += batch) {
        const std::size_t count = std::min(batch, total - offset);
        const int rows = static_cast<int>(count / len_V);
        int* batch_sources = d_sources + offset / len_V;
        EXIT_IF_CUDA_FAILED(cudaEventRecord(runtime.start_event));
        if (scan_bfs) {
            d_sssp_unweighted_bfs<<<rows, bfs_block>>>(
                d_V, d_E, batch_sources, d_dist_int, len_V, rows, target);
            EXIT_IF_CUDA_FAILED(cudaGetLastError());
        }
        for (int row = 0; !scan_bfs && row < rows; ++row) {
            int* d_dist = d_dist_int + (std::size_t)row * (std::size_t)len_V;
            d_bfs_frontier_init<<<bfs_grid, bfs_block>>>(
                batch_sources, d_dist, d_frontier_a, d_len_F, len_V, row);
            EXIT_IF_CUDA_FAILED(cudaGetLastError());

            int h_len_F = 1;
            int h_target_found = 0;
            int level = 0;
            int iter = 0;
            int* curr_frontier = d_frontier_a;
            int* next_frontier = d_frontier_b;
            while (h_len_F > 0 && h_target_found == 0) {
                EXIT_IF_CUDA_FAILED(cudaMemset(d_next_len, 0, sizeof(int)));
                EXIT_IF_CUDA_FAILED(cudaMemset(d_target_found, 0, sizeof(int)));
                int expand_grid = path_blocks(std::size_t(h_len_F) * warp_size, bfs_block);
                d_bfs_expand_frontier<<<expand_grid, bfs_block>>>(
                    d_V, d_E, curr_frontier, h_len_F, d_dist,
                    next_frontier, d_next_len, d_target_found,
                    target, level, warp_size);
                EXIT_IF_CUDA_FAILED(cudaGetLastError());
                EXIT_IF_CUDA_FAILED(cudaMemcpy(&h_len_F, d_next_len, sizeof(int), cudaMemcpyDeviceToHost));
                if (target >= 0) {
                    EXIT_IF_CUDA_FAILED(cudaMemcpy(&h_target_found, d_target_found, sizeof(int), cudaMemcpyDeviceToHost));
                }
                std::swap(curr_frontier, next_frontier);
                ++level;
                ++iter;
                if (iter > len_V) {
                    EG_ret = EG_GPU_DEVICE_ERR;
                    goto exit;
                }
            }
        }

        d_bfs_int_to_double<<<path_blocks(count, bfs_block), bfs_block>>>(
            d_dist_int, d_dist_double, count);
        EXIT_IF_CUDA_FAILED(cudaGetLastError());
        EXIT_IF_CUDA_FAILED(cudaEventRecord(runtime.stop_event));
        EXIT_IF_CUDA_FAILED(cudaEventSynchronize(runtime.stop_event));
        if (kernel_seconds != nullptr) {
            float elapsed_ms = 0.0f;
            EXIT_IF_CUDA_FAILED(cudaEventElapsedTime(&elapsed_ms, runtime.start_event, runtime.stop_event));
            *kernel_seconds += (double)elapsed_ms * 1e-3;
        }
        EXIT_IF_CUDA_FAILED(cudaMemcpy(res + offset, d_dist_double, sizeof(double) * count, cudaMemcpyDeviceToHost));
    }

exit:
    if (batch > max_batch) b_dist.reset();
    release_h2d_source(h_sources, reg_sources);

    if (cuda_ret != cudaSuccess) {
        switch (cuda_ret) {
            case cudaErrorMemoryAllocation:
                EG_ret = EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
                break;
            default:
                EG_ret = EG_GPU_DEVICE_ERR;
                break;
        }
    }

    return EG_ret;
}

} // namespace gpu_easygraph
