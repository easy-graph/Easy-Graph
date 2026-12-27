#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace gpu_easygraph {

constexpr int BLOCK = 256;
constexpr double NATIVE_INF = 1e100;
constexpr double IEEE_INF = std::numeric_limits<double>::infinity();

inline std::size_t padded(std::size_t bytes) {
    return (bytes + 255u) & ~std::size_t(255u);
}

inline int blocks_for(std::int64_t work, int cap = 65535) {
    const auto blocks = (work + BLOCK - 1) / BLOCK;
    return int(std::min<std::int64_t>(cap, std::max<std::int64_t>(1, blocks)));
}

// CSR offsets and vertex IDs fit int32. A lane offset or the final grid
// stride can take a loop index past INT32_MAX even for a valid CSR.
__device__ inline std::int64_t thread_index() {
    return std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ inline std::int64_t grid_stride() {
    return std::int64_t(gridDim.x) * blockDim.x;
}

struct DeltaControl {
    int active, done;
    std::int64_t rounds;
    double delta;
};

// Both libraries borrow the same arena allocation reserved by NativeSSSP.
struct DeltaWorkspace {
    int *unsettled, *frontier;
    double *edge_min, *partial;
    DeltaControl* control;

    static std::size_t required_bytes(int n, int sources) {
        if (n < 0 || sources < 0 || std::int64_t(n) * sources > INT32_MAX) return 0;
        return 2 * padded(std::size_t(n) * sizeof(int)) +
               padded(std::size_t(n) * sizeof(double)) +
               padded(blocks_for(n, 4096) * sizeof(double)) + 256;
    }

    DeltaWorkspace(void* workspace, int n) {
        auto* bytes = static_cast<unsigned char*>(workspace);
        unsettled = reinterpret_cast<int*>(bytes);
        bytes += padded(std::size_t(n) * sizeof(int));
        frontier = reinterpret_cast<int*>(bytes);
        bytes += padded(std::size_t(n) * sizeof(int));
        edge_min = reinterpret_cast<double*>(bytes);
        bytes += padded(std::size_t(n) * sizeof(double));
        partial = reinterpret_cast<double*>(bytes);
        bytes += padded(blocks_for(n, 4096) * sizeof(double));
        control = reinterpret_cast<DeltaControl*>(bytes);
    }
};

__device__ inline double atomic_read(const double* p) {
    return __longlong_as_double(atomicCAS((unsigned long long*)p, 0ULL, 0ULL));
}

__device__ inline void nonnegative_min(double* p, double value) {
    // Unsigned IEEE ordering agrees with nonnegative distances, including +inf.
    atomicMin((unsigned long long*)p, (unsigned long long)__double_as_longlong(value));
}

__device__ inline double block_min(double value) {
    __shared__ double values[BLOCK];
    values[threadIdx.x] = value;
    __syncthreads();
    for (int s = BLOCK / 2; s; s >>= 1) {
        if (threadIdx.x < s)
            values[threadIdx.x] = fmin(values[threadIdx.x], values[threadIdx.x + s]);
        __syncthreads();
    }
    return values[0];
}

// The host-controlled prepared ABI uses its original finite sentinel.
// Device-controlled SSSP retains every finite double and stops at IEEE +inf.
template<bool DeviceControl>
__device__ constexpr double delta_inf() {
    return DeviceControl ? IEEE_INF : NATIVE_INF;
}

template<bool DeviceControl>
static __global__ void d_calc_min_edge(const int* row, const double* weight,
                                       int n, double* edge_min) {
    for (auto u = thread_index(); u < n; u += grid_stride()) {
        double value = delta_inf<DeviceControl>();
        for (std::int64_t e = row[u]; e < row[u + 1]; ++e)
            value = fmin(value, weight[e]);
        edge_min[u] = value;
    }
}

template<bool DeviceControl>
static __global__ void d_sssp_delta_init(int n, const int* sources, int source_index,
                                        double* distance, int* unsettled, int* frontier,
                                        DeltaControl* ctl) {
    const int source = sources[source_index];
    for (auto u = thread_index(); u < n; u += grid_stride()) {
        // The source is already in the first frontier at its final distance.
        unsettled[u] = (u != source);
        distance[u] = (u == source) ? 0. : delta_inf<DeviceControl>();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        frontier[0] = source;
        ctl->active = 1;
        ctl->done = 0;
        ctl->rounds = 0;
        ctl->delta = delta_inf<DeviceControl>();
    }
}

template<bool DeviceControl>
static __global__ void d_sssp_delta_relax(const int* row, const int* col, const double* weight,
                                         const int* frontier, double* distance,
                                         const DeltaControl* ctl, int width) {
    if (DeviceControl && ctl->done) return;
    const std::int64_t total = std::int64_t(ctl->active) * width;
    for (auto i = thread_index(); i < total; i += grid_stride()) {
        const int u = frontier[i / width];
        const double du = atomic_read(distance + u);
        if (du >= delta_inf<DeviceControl>()) continue;
        for (std::int64_t e = std::int64_t(row[u]) + i % width; e < row[u + 1]; e += width)
            nonnegative_min(distance + col[e], du + weight[e]);
    }
}

template<bool DeviceControl>
static __global__ void d_sssp_delta_reduce_partial(const double* distance, const int* unsettled,
                                                  const double* edge_min, double* partial,
                                                  int n, const DeltaControl* ctl) {
    if (DeviceControl && ctl->done) return;
    double value = delta_inf<DeviceControl>();
    for (auto u = thread_index(); u < n; u += grid_stride()) {
        if (unsettled[u] && distance[u] < delta_inf<DeviceControl>())
            value = fmin(value, distance[u] + edge_min[u]);
    }
    value = block_min(value);
    if (threadIdx.x == 0) partial[blockIdx.x] = value;
}

template<bool DeviceControl>
static __global__ void d_sssp_delta_build_frontier(const double* distance, int* unsettled,
                                                  int* frontier, int n, DeltaControl* ctl,
                                                  double host_delta) {
    if (DeviceControl && ctl->done) return;
    const double delta = DeviceControl ? ctl->delta : host_delta;
    const int lane = threadIdx.x & 31;
    for (auto u = thread_index(); u < n; u += grid_stride()) {
        const bool add = unsettled[u] && distance[u] <= delta && distance[u] < delta_inf<DeviceControl>();
        const unsigned mask = __ballot_sync(__activemask(), add);
        if (add) {
            const int leader = __ffs(mask) - 1;
            int first = 0;
            if (lane == leader) first = atomicAdd(&ctl->active, __popc(mask));
            first = __shfl_sync(mask, first, leader);
            frontier[first + __popc(mask & ((1U << lane) - 1))] = int(u);
            unsettled[u] = 0;
        }
    }
}

#ifdef EGGPU_ARENA_BFS
// Match atomicCAS's device scope. The barriers between levels provide ordering.
__device__ inline int atomic_read(int* p) {
#if __CUDA_ARCH__ >= 700
    int value;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
#else
    return atomicAdd(p, 0);  // Older PTX targets lack scoped loads.
#endif
}

// Only the prepared bridge launches BFS.
static __global__ void d_sssp_unweighted_bfs(const int* row, const int* col, const int* sources,
                                            int* distances, int n, int count, int target) {
    const int r = blockIdx.x;
    if (r >= count) return;
    int* distance = distances + std::int64_t(r) * n;
    for (std::int64_t i = threadIdx.x; i < n; i += blockDim.x)
        distance[i] = -1;
    __syncthreads();

    __shared__ int level, active, target_found, next_active;
    if (threadIdx.x == 0) {
        const int source = sources[r];
        distance[source] = 0;
        level = 0;
        active = 1;
        target_found = (source == target);
    }
    __syncthreads();
    while (active > 0 && !target_found) {
        if (threadIdx.x == 0) next_active = 0;
        __syncthreads();
        for (std::int64_t u = threadIdx.x; u < n; u += blockDim.x) {
            if (atomic_read(distance + u) != level) continue;
            for (std::int64_t e = row[u]; e < row[u + 1]; ++e) {
                const int v = col[e];
                if (atomicCAS(distance + v, -1, level + 1) == -1) {
                    atomicAdd(&next_active, 1);
                    if (v == target) atomicExch(&target_found, 1);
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

static __global__ void d_bfs_frontier_init(const int* sources, int* distance, int* frontier,
                                          int* length, int n, int source_index) {
    const int source = sources[source_index];
    for (auto u = thread_index(); u < n; u += grid_stride())
        distance[u] = (u == source) ? 0 : -1;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        frontier[0] = source;
        *length = 1;
    }
}

static __global__ void d_bfs_expand_frontier(const int* row, const int* col, const int* frontier,
                                            int active, int* distance, int* next, int* next_length,
                                            int* target_found, int target, int level, int width) {
    const std::int64_t total = std::int64_t(active) * width;
    for (auto i = thread_index(); i < total; i += grid_stride()) {
        const int u = frontier[i / width];
        for (std::int64_t e = std::int64_t(row[u]) + i % width; e < row[u + 1]; e += width) {
            const int v = col[e];
            if (atomicCAS(distance + v, -1, level + 1) == -1) {
                next[atomicAdd(next_length, 1)] = v;
                if (v == target) atomicExch(target_found, 1);
            }
        }
    }
}

static __global__ void d_bfs_int_to_double(const int* distance, double* output, std::int64_t total) {
    for (auto i = thread_index(); i < total; i += grid_stride()) {
        const int d = distance[i];
        output[i] = d < 0 ? NATIVE_INF : double(d);
    }
}
#endif

} // namespace gpu_easygraph
