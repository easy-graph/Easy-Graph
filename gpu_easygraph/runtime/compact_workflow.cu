#include <thread>
#include <type_traits>
#include <cstring>
#include <atomic>
#include <system_error>
#include "compact_workflow.h"
#include "compact_output.h"

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cub/device/device_select.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <math_constants.h>
#include <cooperative_groups.h>
#if __CUDACC_VER_MAJOR__ >= 12
#include <cuda/atomic>
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpu_easygraph {
namespace compact {
namespace {
// In a native snapshot the optional row spill follows three queues and
// their counters. The encoder and the device reader share this offset.
__host__ __device__ constexpr std::size_t window_queue_words(std::size_t n) {
    return 3 * n + 8;
}

#include "compact_kernels.cuh"
constexpr int indexed_degree = 256;
namespace metrics {
#define EASYGRAPH_COMPILED_CSR
#include "../../easygraph/gpu/_centrality.cuh"
#include "../../easygraph/gpu/_centrality_frontier.cuh"
#include "../../easygraph/gpu/_bit_closeness.cuh"
#include "../../easygraph/gpu/_triangles.cuh"
namespace scc {
#define PACK 0
#define CHUNK 0
#define ONE_DIRECTION 0
#include "../../easygraph/gpu/_strong.cuh"
#undef ONE_DIRECTION
#undef CHUNK
#undef PACK
}
namespace trees {
#include "../../easygraph/gpu/_forest.cuh"
}
namespace ties {
#define EGO_INT32 1
#define EGO_UNIT 1
#define EGO_BINARY 0
#define EGO_SHORT 0
#define EGO_TILED 0
#include "../../easygraph/gpu/_ego.cuh"
#undef EGO_TILED
namespace tiles {
#define EGO_TILED 1
#include "../../easygraph/gpu/_ego.cuh"
#undef EGO_TILED

// The offset v + floor(row[v] / 32) reserves at least ceil(degree / 32)
// groups per row. Empty final groups add zero. No scan or host round trip.
__global__ void schedule(const int* row, int n, int* starts, int* centers) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v > n) return;
    const int offset = v + row[v] / 32;
    starts[v] = offset;
    if (v == n) return;
    const int end = v + 1 + row[v + 1] / 32;
    for (int j = offset; j < end; ++j) centers[j] = v;
}
}  // namespace tiles
#undef EGO_SHORT
#undef EGO_BINARY
#undef EGO_UNIT
#undef EGO_INT32
}
#undef EASYGRAPH_COMPILED_CSR
}  // namespace metrics
namespace cg = cooperative_groups;
constexpr int threads = 256;
constexpr int long_row = 64;

// Many edges share one endpoint. Unlike a fetch-add of zero a relaxed
// atomic load can observe its label without serializing a write there.
__device__ int label_at(int* p) {
#if __CUDACC_VER_MAJOR__ >= 12
    return cuda::atomic_ref<int, cuda::thread_scope_device>(*p).load(cuda::memory_order_relaxed);
#else
    return atomicAdd(p, 0);
#endif
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Compact workflow: ") + cudaGetErrorString(status));
}

#include "compact_transfer.h"

#include "compact_validation.cuh"

inline void check_sparse(cusparseStatus_t status) {
    if (status != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string("PageRank input conversion: ") +
                                 cusparseGetErrorString(status));
}

struct Projection {
    cusparseHandle_t handle = nullptr;
    void* scratch = nullptr;
    ~Projection() {
        if (scratch) cudaFree(scratch);
        if (handle) cusparseDestroy(handle);
    }
};

struct HeavyRow {
    const int* ptr;
    __device__ bool operator()(int i) const { return ptr[i + 1] - ptr[i] > long_row; }
};

// Reuse verified symmetric input. Otherwise transpose only the topology.
// A stable select preserves the order used in the PageRank reductions.
int prepare_incoming(int n, int m, int* row, int* col, int* ptr, int* src, int* heavy, int* total,
                     cudaStream_t stream) {
    Projection temp;
    std::size_t bytes = 0;
    if (row != ptr) {
        check_sparse(cusparseCreate(&temp.handle));
        check_sparse(cusparseSetStream(temp.handle, stream));
        check_sparse(cusparseCsr2cscEx2_bufferSize(
            temp.handle, n, n, m, nullptr, row, col, nullptr, ptr, src, CUDA_R_32F,
            CUSPARSE_ACTION_SYMBOLIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &bytes));
    }
    auto start = thrust::make_counting_iterator(0);
    std::size_t selection = 0;
    if (m > long_row)
        check(cub::DeviceSelect::If(nullptr, selection, start, heavy, total, n, HeavyRow{ptr},
                                    stream));
    const auto required = std::max<std::size_t>(1, std::max(bytes, selection));
    check(cudaMalloc(&temp.scratch, required));
    if (row != ptr) {
        check_sparse(cusparseCsr2cscEx2(temp.handle, n, n, m, nullptr, row, col, nullptr, ptr, src,
                                        CUDA_R_32F, CUSPARSE_ACTION_SYMBOLIC,
                                        CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1,
                                        temp.scratch));
    }
    int count = 0;
    if (m > long_row) {
        check(cub::DeviceSelect::If(temp.scratch, selection, start, heavy, total, n, HeavyRow{ptr},
                                    stream));
        check(cudaMemcpyAsync(&count, total, sizeof(int), cudaMemcpyDeviceToHost, stream));
    }
    check(cudaStreamSynchronize(stream));
    if (count < 0 || count > std::min(n, m / (long_row + 1)))
        throw std::runtime_error("Invalid number of high-degree PageRank rows");
    return count;
}

struct Device {
    int before = 0;
    bool changed = false;
    explicit Device(int id) {
        check(cudaGetDevice(&before));
        changed = id != before;
        if (changed) check(cudaSetDevice(id));
    }
    ~Device() {
        if (changed) cudaSetDevice(before);
    }
};

struct View {
    int n;
    const int *row, *col;
    unsigned char* weights;
    int* data;
    const int* hubs;
    int hub_count;
};

// Patches apply only to a private, idle session layout. Indices have
// already been checked and deduplicated before either transfer.
__global__ void patch_costs(int count, unsigned char* dst, const int* positions,
                            const unsigned char* costs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (; i < count; i += stride) dst[positions[i]] = costs[i];
}

__global__ void cost_bound(int count, const unsigned char* costs, int* bound) {
    const long long start = blockIdx.x * blockDim.x + threadIdx.x;
    int largest = 0, zeros = 0;
    for (long long i = start; i < count; i += blockDim.x * gridDim.x) {
        largest = max(largest, int(costs[i]));
        zeros |= costs[i] == 0;
    }
    if (__any_sync(0xffffffffu, zeros) && !(threadIdx.x & 31)) atomicOr(bound + 1, 1);
    for (int step = 16; step; step >>= 1)
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, step));
    if (!(threadIdx.x & 31)) atomicMax(bound, largest);
}

// A wave visits one queue entry per active vertex. Stamp the next queue
// once even when multiple edges lower a label concurrently. Labels only
// decrease. A strictly better label has a simple path of at most n-1 edges.
template <bool Weighted>
__global__ void traverse(View g, int source, int* dist, double* result, int side) {
    auto grid = cg::this_grid();
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    int* stamp = g.data + g.n;
    int* queues = stamp + g.n;
    int* sizes = queues + 2 * g.n;
    for (int v = t; v < g.n; v += stride) {
        dist[v] = v == source ? 0 : INT_MAX;
        if (Weighted) stamp[v] = -1;
    }
    if (!t) {
        queues[0] = source;
        sizes[0] = 1;
        sizes[1] = 0;
    }
    grid.sync();
    for (int step = 0; step < g.n; ++step) {
        const int current = step & 1;
        const int count = sizes[current];
        if (!count) break;
        const int* active = queues + current * g.n;
        int* next = queues + (1 - current) * g.n;
        for (int k = t / 32; k < count; k += stride / 32) {
            const int u = active[k];
            const int label = Weighted ? label_at(dist + u) : step;
            int lo = g.row[u], hi = g.row[u + 1];
            if (!step && side >= 0) {
                const int mid = lo + (hi - lo) / 2;
                if (side) lo = mid;
                else hi = mid;
            }
            for (int j = lo + (t & 31); j < hi; j += 32) {
                const int v = g.col[j];
                const int value = label + (Weighted ? int(g.weights[j]) : 1);
                // Labels only decrease. A stale upper bound can lead to
                // another atomic attempt but never misses an improvement.
                if (label_at(dist + v) <= value) continue;
                const bool improved = Weighted ? value < atomicMin(dist + v, value)
                                               : atomicCAS(dist + v, INT_MAX, value) == INT_MAX;
                if (improved && (!Weighted || atomicExch(stamp + v, step) != step))
                    next[atomicAdd(sizes + (1 - current), 1)] = v;
            }
        }
        grid.sync();
        if (!t) sizes[current] = 0;
        grid.sync();
    }
    for (int v = t; v < g.n; v += stride) {
        if (result)
            result[v] = dist[v] == INT_MAX ? CUDART_INF : double(dist[v]);
        else if (dist[v] == INT_MAX)
            dist[v] = -1;
    }
}

__global__ void components_kernel(View g, int lo, int hi) {
    auto grid = cg::this_grid();
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    int* parent = g.data;
    for (int i = t; i < g.n; i += stride) parent[i] = i;
    grid.sync();
    for (int u = t / 32; u < g.n; u += stride / 32) {
        const int begin = max(lo, g.row[u]), end = min(hi, g.row[u + 1]);
        for (int j = begin + (t & 31); j < end; j += 32)
            connect::join(parent, u, g.col[j]);
    }
    grid.sync();
    // Every parent decreases, so the canonical label is the minimum ID.
    for (int i = t; i < g.n; i += stride) parent[g.n + i] = connect::root_of(parent, i);
}

// This path has no patch table or extra sampling barriers. On short
// rows a few lanes per vertex suffice. Split the tail of a long row
// across the grid so even a single high-degree vertex stays balanced.
__global__ void compact_components(View g, int2* work) {
    auto grid = cg::this_grid();
    int* parent = g.data;
    int* count = parent + g.n;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    if (!t) *count = 0;
    for (int u = t; u < g.n; u += stride) {
        const int a = g.row[u];
        const int v = a < g.row[u + 1] ? g.col[a] : u;
        parent[u] = connect::seed_edge(u, v) ? v : u;
    }
    grid.sync();
    for (int u = t / 8; u < g.n; u += stride / 8)
        connect::visit(parent, count, work, u, g.row, g.col, t & 7, false);
    grid.sync();
    for (int i = blockIdx.x; i < *count; i += gridDim.x) {
        const auto item = work[i];
        const int k = item.y + threadIdx.x;
        if (k < g.row[item.x + 1])
            connect::join(parent, item.x, g.col[k]);
    }
    grid.sync();
    for (int i = t; i < g.n; i += stride)
        parent[g.n + i] = connect::root_of(parent, i);
}

__device__ double warp_total(double x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

// Deterministic two-stage FP64 reductions. The grid stays resident across
// sweeps and writes the final vector only to private device storage.
__device__ void reduce_rank(double sinks, double error, double* summary) {
    __shared__ double partial[2][threads / 32];
    const int tid = threadIdx.x, lane = tid & 31;
    sinks = warp_total(sinks);
    error = warp_total(error);
    if (!lane) {
        partial[0][tid / 32] = sinks;
        partial[1][tid / 32] = error;
    }
    __syncthreads();
    if (tid < 32) {
        sinks = warp_total(lane < threads / 32 ? partial[0][lane] : 0.);
        error = warp_total(lane < threads / 32 ? partial[1][lane] : 0.);
        if (!lane) {
            summary[2 + 2 * blockIdx.x] = sinks;
            summary[3 + 2 * blockIdx.x] = error;
        }
    }
    cg::this_grid().sync();
    if (!blockIdx.x && tid < 32) {
        sinks = error = 0.;
        for (int i = lane; i < gridDim.x; i += 32) {
            sinks += summary[2 + 2 * i];
            error += summary[3 + 2 * i];
        }
        sinks = warp_total(sinks);
        error = warp_total(error);
        if (!lane) {
            summary[0] = sinks;
            summary[1] = error;
        }
    }
    cg::this_grid().sync();
}

__global__ void walk(View g, const int* ptr, const int* src, double* x, double* current,
                     double* next, double* summary, double alpha, double tolerance, int limit) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    double sinks = 0.;
    for (int i = t; i < g.n; i += stride) {
        const int degree = g.row[i + 1] - g.row[i];
        x[i] = 1. / g.n;
        current[i] = degree ? x[i] / degree : 0.;
        if (!degree) sinks += x[i];
    }
    reduce_rank(sinks, 0., summary);
    constexpr int group = 4;
    const int lane = t % group;
    const unsigned mask = 0x0fu << ((t & 31) - lane);
    for (int step = 1; step <= limit; ++step) {
        const double base = (1. - alpha + alpha * summary[0]) / g.n;
        double error = 0.;
        sinks = 0.;
        // Whole warps cover high fan-in rows. The remaining rows share
        // lanes in small groups. Both phases read only the prior iterate.
        for (int k = t / 32; k < g.hub_count; k += stride / 32) {
            const int i = g.hubs[k];
            double value = 0.;
            for (int j = ptr[i] + (t & 31); j < ptr[i + 1]; j += 32) value += current[src[j]];
            value = warp_total(value);
            if (!(t & 31)) {
                const int degree = g.row[i + 1] - g.row[i];
                const double y = base + alpha * value;
                error += fabs(y - x[i]);
                x[i] = y;
                next[i] = degree ? y / degree : 0.;
                if (!degree) sinks += y;
            }
        }
        for (int i = t / group; i < g.n; i += stride / group) {
            if (ptr[i + 1] - ptr[i] > long_row) continue;
            double value = 0.;
            for (int j = ptr[i] + lane; j < ptr[i + 1]; j += group) value += current[src[j]];
#pragma unroll
            for (int d = group / 2; d; d >>= 1) value += __shfl_down_sync(mask, value, d, group);
            if (!lane) {
                const int degree = g.row[i + 1] - g.row[i];
                const double y = base + alpha * value;
                error += fabs(y - x[i]);
                x[i] = y;
                next[i] = degree ? y / degree : 0.;
                if (!degree) sinks += y;
            }
        }
        reduce_rank(sinks, error, summary);
        if (summary[1] < tolerance || step == limit) {
            if (!t) g.data[0] = step;
            break;
        }
        double* tmp = current;
        current = next;
        next = tmp;
    }
}

#include "compact_projection.cuh"

// Store the rank per outgoing arc, or the full mass at a sink. The output
// can hold temporary tile reductions until the last sweep completes.

template <int Group, bool Project = false, class Scalar = double>
__global__ void split_walk(View g, const int* ptr, const int* src, double* x, Scalar* current,
                           Scalar* next, double* summary, double alpha, double tolerance, int limit,
                           Scalar* history, int window) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int warp_lane = t & 31;
    const int lane = t % Group;
    const unsigned mask = (0xffffffffu >> (32 - Group)) << (warp_lane - lane);
    auto grid = cg::this_grid();
    int* offsets = g.data + 1;
    int* low = offsets + g.n;
    int* high = low + g.n;
    constexpr int Tile = 512;
    constexpr int threshold = 2048;
    if (g.hub_count) {
        if (!t) g.data[0] = 0;
        grid.sync();
        // This only assigns scratch addresses. The final reduction
        // always combines tiles in the original order of each row.
        for (int k = t; k < g.hub_count; k += stride) {
            const int row = g.hubs[k], begin = ptr[row], end = ptr[row + 1];
            if (end - begin <= threshold) continue;
            const int tiles = 1 + (end - begin - 1) / Tile;
            const int first = atomicAdd(g.data, tiles);
            offsets[k] = first;
            for (int j = 0; j < tiles; ++j) {
                const int a = begin + j * Tile;
                low[first + j] = a;
                high[first + j] = a + min(Tile, end - a);
            }
        }
    }
    double sinks = 0.;
    double scale = 1.;
    if (!Project && window < 0) {
        double mass = 0.;
        for (int i = t; i < g.n; i += stride) mass += x[i];
        reduce_rank(0., mass, summary);
        scale = 1. / summary[1];
    }
    for (int i = t; i < g.n; i += stride) {
        const int degree = g.row[i + 1] - g.row[i];
        const double initial = !Project && window < 0 ? x[i] * scale : 1. / g.n;
        current[i] = initial / max(1, degree);
        if (!degree) sinks += initial;
    }
    reduce_rank(sinks, 0., summary);
    for (int step = 1; step <= limit; ++step) {
        const double base = (1. - alpha + alpha * summary[0]) / g.n;
        double error = 0.;
        sinks = 0.;
        if (g.hub_count && g.data[0]) {
            for (int k = t / 32; k < g.data[0]; k += stride / 32) {
                double part = 0.;
                for (int j = low[k] + warp_lane; j < high[k]; j += 32) part += current[src[j]];
                part = warp_total(part);
                if (!warp_lane) x[k] = part;
            }
            grid.sync();
        }
        for (int k = t / 32; k < g.hub_count; k += stride / 32) {
            const int i = g.hubs[k], begin = ptr[i], end = ptr[i + 1];
            double value = 0.;
            if (end - begin > threshold) {
                const int tiles = 1 + (end - begin - 1) / Tile;
                for (int j = warp_lane; j < tiles; j += 32) value += x[offsets[k] + j];
            } else {
                for (int j = begin + warp_lane; j < end; j += 32) value += current[src[j]];
            }
            value = warp_total(value);
            if (!warp_lane) {
                const int degree = g.row[i + 1] - g.row[i];
                const double y = base + alpha * value;
                error += fabs(y - double(current[i]) * max(1, degree));
                next[i] = y / max(1, degree);
                if (!degree) sinks += y;
            }
        }
        for (int i = t / Group; i < g.n; i += stride / Group) {
            if (ptr[i + 1] - ptr[i] > long_row) continue;
            double value = 0.;
            for (int j = ptr[i] + lane; j < ptr[i + 1]; j += Group) value += current[src[j]];
#pragma unroll
            for (int d = Group / 2; d; d >>= 1) value += __shfl_down_sync(mask, value, d, Group);
            if (!lane) {
                const int degree = g.row[i + 1] - g.row[i];
                const double y = base + alpha * value;
                error += fabs(y - double(current[i]) * max(1, degree));
                next[i] = y / max(1, degree);
                if (!degree) sinks += y;
            }
        }
        reduce_rank(sinks, error, summary);
        if (summary[1] < tolerance || step == limit) {
            for (int i = t; i < g.n; i += stride)
                x[i] = double(next[i]) * max(1, g.row[i + 1] - g.row[i]);
            if (!t) g.data[0] = Project && !(summary[1] < tolerance) ? -1 : step;
            return;
        }
        Scalar* tmp = current;
        current = next;
        next = tmp;
        if (Project && window) {
            const long long n = g.n;
            if (step == 3) next = history;
            if (step < 4) continue;
            const int pos = (step - 4) % window;
            if (step > 4 && pos == 0) {
                const double old_sinks = summary[0];
                if (!project(g, history, window, summary)) {
                    if (!t) summary[0] = old_sinks;
                    grid.sync();
                    window = 0;
                    continue;
                }
                current = history;
            }
            next = history + (pos + 1) * n;
        }
    }
}

// On a validated symmetric graph without sinks the normalized walk is
// similar to D^(-1/2) A D^(-1/2). Use Chebyshev semi-iteration and accept
// only an iterate certified by the unaccelerated fixed-point residual.
template <int Group>
__device__ __forceinline__ void extrapolate(const View& g, int i, int lane, unsigned mask,
                                            double alpha, double beta, double base,
                                            const double* current, double* older, double& mass,
                                            double& error) {
    const int begin = g.row[i], end = g.row[i + 1], degree = end - begin;
    double sum = 0.;
    if (Group == 32 && degree >= 8192) {
        // Long rows can dominate the residual of a star or a power-law graph.
        double lost = 0.;
        for (int j = begin + lane; j < end; j += Group) {
            const double term = current[g.col[j]] - lost;
            const double value = sum + term;
            lost = (value - sum) - term;
            sum = value;
        }
    } else {
        for (int j = begin + lane; j < end; j += Group) sum += current[g.col[j]];
    }
#pragma unroll
    for (int d = Group / 2; d; d >>= 1) sum += __shfl_down_sync(mask, sum, d, Group);
    if (!lane) {
        const double x = current[i] * degree;
        const double y = base + alpha * sum;
        mass += x;
        error += x >= 0. ? fabs(y - x) : 1.;
        // Only this vertex reads its own older slot. All neighbor
        // reads use current until the grid-wide reduction completes.
        older[i] = (y + beta * (y - older[i] * degree)) / degree;
    }
}

template <int Group, bool Separate>
__global__ void reversible_walk(View g, double* answer, double* current, double* older,
                                double* summary, double alpha, double tolerance, int limit) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    const int lane = t % Group;
    const unsigned mask = (0xffffffffu >> (32 - Group)) << ((t & 31) - lane);
    const double uniform = 1. / g.n;
    for (int i = t; i < g.n; i += stride) {
        const int degree = g.row[i + 1] - g.row[i];
        current[i] = uniform / degree;
        older[i] = current[i];
    }
    cg::this_grid().sync();
    const double base = (1. - alpha) / g.n;
    double beta = 0., ratio = alpha;
    for (int step = 1; step <= limit; ++step) {
        double mass = 0., error = 0.;
        if (Separate) {
            for (int k = t / 32; k < g.hub_count; k += stride / 32)
                extrapolate<32>(g, g.hubs[k], t & 31, 0xffffffffu, alpha, beta, base, current,
                                older, mass, error);
        }
        for (int i = t / Group; i < g.n; i += stride / Group) {
            if (Separate && g.row[i + 1] - g.row[i] > long_row) continue;
            extrapolate<Group>(g, i, lane, mask, alpha, beta, base, current, older, mass, error);
        }
        reduce_rank(mass, error, summary);
        // Bound the residual after normalization, including the change
        // in the teleportation term. Negative entries cannot pass.
        const double norm = summary[0];
        if (isfinite(norm) && norm > 0. &&
            summary[1] + (1. - alpha) * fabs(norm - 1.) < norm * tolerance) {
            for (int i = t; i < g.n; i += stride)
                answer[i] = current[i] * (g.row[i + 1] - g.row[i]) / norm;
            if (!t) g.data[0] = step;
            return;
        }
        const double following = alpha / (2. - alpha * ratio);
        beta = following * ratio;
        ratio = following;
        double* tmp = current;
        current = older;
        older = tmp;
    }
    if (!t) g.data[0] = -limit;
}

// Scratch columns never overlap between operations. Guard capacities
// independently of the chosen kernel so byte patches need no reallocation.
// Both layout constructors reserve two more words per vertex for
// FP64 output. Core peeling reuses that space. For n below six,
// frontier scratch alone leaves too few words for the eight counters.
std::size_t traversal_words(std::size_t n) {
    return std::max(4 * n + 2, window_queue_words(n));
}

bool short_rows(int n, int m) {
    return n >= (1 << 18) && n < (1 << 27) && m >= n && m <= 4 * n;
}

std::size_t path_storage(int n, int m, bool weighted) {
    std::size_t words = traversal_words(n);
    if (n >= 65536) {
        // Two tiled queues, three counters and one or two visit masks.
        const int bits = (n + 31) / 32;
        if (m <= 128LL * n)
            words = std::max<std::size_t>(words, 3LL * n + 2 * (m / 64) + 3 + 2 * bits);
        if (weighted && n >= (1 << 19) && m >= (48 << 20) && m >= 8 * n)
            words = std::max<std::size_t>(words, 4LL * n + 18 + m / 256 + bits);
    }
    return words * sizeof(int);
}

// Optional storage belongs to one weighted query, including both stream
// drains on a pair. Never retain a packed copy across weight updates.
struct PathScratch {
    PathScratch() = default;
    PathScratch(const PathScratch&) = delete;
    PathScratch& operator=(const PathScratch&) = delete;
    unsigned* queue = nullptr;
    uint4* packed = nullptr;
    int device = -1;
    void* data = nullptr;

    void* allocate(int id, std::size_t bytes, std::size_t layout) {
        Device guard(id);
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        // Leave the same headroom as snapshot admission.
        const auto reserve = std::max<std::size_t>(256u << 20, (free + layout) / 8);
        if (bytes > free || free - bytes < reserve) return nullptr;
        device = id;
        const auto status = cudaMalloc(&data, bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            data = nullptr;
        } else {
            check(status);
        }
        return data;
    }

    ~PathScratch() noexcept {
        if (!data) return;
        int old = -1;
        if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        cudaFree(data);
        if (old != device) cudaSetDevice(old);
    }
};

__global__ void widen_levels(int n, const int* dist, double* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        out[i] = dist[i] == -1 ? CUDART_INF : double(dist[i]);
}

template <int Width = threads, class Kernel>
int occupancy(Kernel kernel, int sm) {
    int result = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&result, kernel, Width, 0));
    if (result < 1) throw std::runtime_error("Cannot launch cooperative work group");
    return std::min(1024, result * sm);
}
}  // namespace

bool available(int device) {
    int count = 0;
    if (device < 0 || cudaGetDeviceCount(&count) != cudaSuccess || device >= count) return false;
    Device guard(device);
    int enabled = 0, timeout = 0;
    if (cudaDeviceGetAttribute(&enabled, cudaDevAttrCooperativeLaunch, device) != cudaSuccess ||
        !enabled ||
        cudaDeviceGetAttribute(&timeout, cudaDevAttrKernelExecTimeout, device) != cudaSuccess ||
        timeout)
        return false;
    // Querying the function also checks binary/PTX compatibility. A device
    // without a suitable code image can still use the regular JIT backend.
    cudaFuncAttributes attr{};
    for (auto kernel :
         {reinterpret_cast<const void*>(traverse<true>),
          reinterpret_cast<const void*>(traverse<false>),
          reinterpret_cast<const void*>(components_kernel), reinterpret_cast<const void*>(walk)}) {
        auto result = cudaFuncGetAttributes(&attr, kernel);
        if (result == cudaErrorInvalidDeviceFunction || result == cudaErrorNoKernelImageForDevice ||
            result == cudaErrorInvalidPtx || result == cudaErrorUnsupportedPtxVersion) {
            cudaGetLastError();
            return false;
        }
        check(result);
        if (attr.maxThreadsPerBlock < threads) return false;
    }
    return true;
}

struct Layout::Impl {
    int device = 0;
    cudaStream_t stream = nullptr;
    void* storage = nullptr;
    std::size_t capacity = 0;
    int sm = 0;
    int max_weight = 255;
    bool reversible = false;
    int nnz = 0;
    bool snapshot = false, reciprocal = false;
    bool distributed = false, symmetric = false, positive = false;
    int peak = 0, indexed = 0, l2 = 0;
    View graph{};
    int *ptr = nullptr, *src = nullptr;
    double* values = nullptr;
    double* rank_staging = nullptr;
    std::size_t rank_words = 0;
    // Only two short-lived snapshots can opt in. Grant peer access to a
    // private pool, never to the process default allocator or other buffers.
    int mapped_for = -1;
#if CUDART_VERSION >= 11020
    cudaMemPool_t exchange_pool = nullptr;

    static bool supported(cudaError_t result) {
        if (result == cudaSuccess) return true;
        if (result == cudaErrorPeerAccessUnsupported || result == cudaErrorTooManyPeers ||
            result == cudaErrorNotSupported || result == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
        check(result);
        return false;
    }

    bool map_snapshot(int remote) {
        if (remote < 0 || device == remote) return false;
        int capable = 0;
        check(cudaDeviceCanAccessPeer(&capable, remote, device));
        if (!capable) return false;
        int driver = 0, pools = 0;
        check(cudaDriverGetVersion(&driver));
        if (driver < 11020) return false;
        check(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device));
        if (!pools) return false;
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;
        cudaMemPool_t pool = nullptr;
        if (!supported(cudaMemPoolCreate(&pool, &props))) return false;
        exchange_pool = pool;
        cudaMemAccessDesc desc{};
        desc.location.type = cudaMemLocationTypeDevice;
        desc.location.id = remote;
        desc.flags = cudaMemAccessFlagsProtReadWrite;
        if (!supported(cudaMemPoolSetAccess(exchange_pool, &desc, 1))) return false;
        cudaMemAccessFlags access = cudaMemAccessFlagsProtNone;
        if (!supported(cudaMemPoolGetAccess(&access, exchange_pool, &desc.location)) ||
            access != cudaMemAccessFlagsProtReadWrite)
            return false;
        void* block = nullptr;
        if (!supported(cudaMallocFromPoolAsync(&block, capacity, exchange_pool, stream)))
            return false;
        storage = block;
        mapped_for = remote;
        return true;
    }
#endif

    void reserve_snapshot(int remote) {
#if CUDART_VERSION >= 11020
        if (map_snapshot(remote)) return;
        // A constrained peer table or a full pool can still use the usual
        // host route. Free any empty private pool before the second attempt.
        if (exchange_pool) {
            check(cudaMemPoolDestroy(exchange_pool));
            exchange_pool = nullptr;
        }
#else
        (void)remote;
#endif
        check(cudaMalloc(&storage, capacity));
    }

    ~Impl() {
        if (!stream && !storage) return;
        int old = -1;
        if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (stream) cudaStreamSynchronize(stream);
        if (rank_staging) cudaFreeHost(rank_staging);
        // cudaFree can release pool allocations once their streams have
        // completed. Paired queries also drain the remote consumer.
        if (storage) cudaFree(storage);
#if CUDART_VERSION >= 11020
        if (exchange_pool) cudaMemPoolDestroy(exchange_pool);
#endif
        if (stream) cudaStreamDestroy(stream);
        if (old != device) cudaSetDevice(old);
    }

    int rank_blocks(int n) const { return std::min(2 * sm, (n + 31) / 32); }

    template <int Width = threads, class Kernel, class... Args>
    void launch(Kernel kernel, int blocks, Args... args) {
        const int grid = std::min(occupancy<Width>(kernel, sm), blocks);
        void* argv[] = {static_cast<void*>(&args)...};
        check(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(grid),
                                          dim3(Width), argv, 0, stream));
    }
    template <class T>
    void read(T* host, const T* source, std::size_t count) {
        check(cudaMemcpyAsync(host, source, sizeof(T) * count, cudaMemcpyDeviceToHost, stream));
    }
    bool sampled_forest() const {
        return snapshot && graph.n >= (1 << 16) && nnz <= 128LL * graph.n;
    }

    template<bool Changes = false>
    void launch_forest(int first, int last) {
        // At most floor(2*m/256) tiles need the idle n-double output.
        // Labels, four controls, sampled membership and initial root
        // flags use at most 3*n+4 of the preallocated traversal words.
        const int* reverse = snapshot ? (symmetric ? graph.row : ptr) : nullptr;
        const int* ids = symmetric ? graph.col : src;
        const int blocks = snapshot ? 6 * sm : std::min(4 * sm, (graph.n + 31) / 32);
        launch(connect::forest<Changes>, blocks, graph.n, graph.row, graph.col, reverse, ids,
               graph.data, reinterpret_cast<int2*>(values), nnz < 32LL * graph.n, first, last);
    }

    void read_forest_size(int* count) {
        read(count, graph.data + graph.n + 2, 1);
    }

    void download_patch(std::vector<int2>& patch, int count) {
        if (!count) return;
        patch.resize(count);
        read(patch.data(), reinterpret_cast<int2*>(values), count);
    }

    void prepare_paths(int source, bool weighted, PathScratch& work) const {
        if (source < 0 || source >= graph.n || (weighted && !graph.weights))
            throw std::invalid_argument("Invalid compact path request");
        if (weighted && std::int64_t(graph.n) * max_weight >= INT_MAX)
            throw std::overflow_error("Use a wider shortest-path solver for these edge costs");
        const int n = graph.n;
        work.queue = reinterpret_cast<unsigned*>(graph.data);
        if (!weighted || !snapshot || !short_rows(n, nnz) || peak > 256 ||
            max_weight > 15 + int(positive))
            return;
        // Incoming snapshots have two idle n-double vectors. Even with
        // the spill, 3*n + 8 + 1 + floor(n/16) words fit in their 4*n.
        // Otherwise reserve both parts together or stay on plain CSR.
        const auto spill = peak > 4 ? 1 + (n >> 4) : 0;
        const auto bytes = (window_queue_words(n) + spill) * sizeof(unsigned);
        auto* queue = ptr ? reinterpret_cast<unsigned*>(values + n)
                          : static_cast<unsigned*>(work.allocate(device, bytes, capacity));
        if (!queue) return;
        work.queue = queue;
        // Aligning the FP64 output address down costs at most two of
        // the 4*n+2 traversal words. Only the n row heads live here.
        const auto end = reinterpret_cast<std::uintptr_t>(values);
        work.packed = reinterpret_cast<uint4*>(end & ~std::uintptr_t(15)) - n;
    }

    void paths(int source, bool weighted, double* out, const PathScratch& work, int side = -1) {
        const int part = std::max(0, side), parts = side < 0 ? 1 : 2;
        const int n = graph.n;
        auto* scratch = work.queue;
        if (snapshot && weighted && n >= 65536 && nnz <= 5LL * n && peak <= 256) {
            // Sparse rows with bounded width profit more from distance
            // windows than a grid barrier after every edge on a long path.
            const unsigned bias = positive ? 1u : 0u;
            auto* packed = work.packed;
            if (packed) {
                auto* tail = peak > 4 ? scratch + window_queue_words(n) : nullptr;
                if (tail) check(cudaMemsetAsync(tail, 0, sizeof(unsigned), stream));
                short_windows::pack_rows<<<(n + 255) / 256, 256, 0, stream>>>(
                    graph.row, graph.col, graph.weights, n, bias, tail, packed);
                check(cudaGetLastError());
            }
            const unsigned delta = (packed ? 16u : 24u) * std::max(1, max_weight);
            auto kernel = packed ? short_windows::buckets : windows::buckets;
            launch(kernel, std::min(128, sm), graph.row, graph.col, packed, graph.weights,
                   reinterpret_cast<unsigned long long*>(values), scratch, n, source, part, parts,
                   delta, bias);
            return;
        }
        if (snapshot && weighted && positive && max_weight <= 16 && n >= (1 << 19) &&
            nnz >= (48 << 20) && nnz >= 8 * n) {
            const bool bitmap = n >= (1 << 23) && l2 > 0 && 2LL * l2 <= 4LL * n;
            // Local edges and moderate degrees benefit from shorter
            // tiles. With m <= 32n the spill needs at most 1.5n words
            // and fits in the unused n-double destination. The sparse
            // queues and counters fit in the existing 4n + 18 words.
            const bool local = !bitmap && !distributed && nnz >= (1 << 27)
                && nnz <= 32LL * n;
            auto kernel = bitmap ? dial_bitmap::bounded
                                 : local ? dial_local::bounded : dial::bounded;
            launch(kernel, 4 * sm, graph.row, graph.col, graph.weights, values, scratch, n, source,
                   part, parts, 0u);
            return;
        }
        if (snapshot && !weighted && n >= 65536 && nnz <= 128LL * n) {
            // Distances use the same all-one bit pattern as the signed
            // host sentinel -1. Double outputs require an infinity pass.
            if (n >= (1 << 19) && nnz >= 4 * n) {
                const bool pull = distributed && nnz >= 8 * n;
                const auto* incoming = symmetric ? graph.row : ptr;
                const auto* ids = symmetric ? graph.col : src;
                if (pull && incoming) {
                    // A wider group handles dense pull rows. The 256-edge
                    // queues fit within the 64-edge queue budget.
                    const bool dense = n >= (1 << 20)
                        && n < (1 << 25) && nnz >= 48LL * n;
                    auto kernel = dense ? dense_levels::frontier : levels::frontier;
                    launch(kernel, 4 * sm, graph.row, graph.col, incoming,
                           ids, static_cast<const int*>(nullptr), graph.weights, scratch,
                           graph.data + n, n, source, part, parts, 0u);
                } else {
                    // Compile out the pull path when there is no incoming index.
                    auto kernel = push_levels::frontier;
                    if (n >= (1 << 25)) kernel = wide_frontier::frontier;
                    // Tiling at 32 edges bounds the tail of high-degree rows.
                    // With m <= 46n, 3n + 2 floor(m/32) + 3 + ceil(n/32)
                    // fits in the scratch and the unused double output (6n).
                    if (n >= (1 << 20) && n < (1 << 25) && nnz >= 20LL * n && nnz <= 46LL * n)
                        kernel = short_tiles::frontier;
                    launch(kernel, 4 * sm, graph.row, graph.col, graph.weights, scratch,
                           graph.data + n, n, source, part, parts, 0u);
                }
            } else {
                // Road-like graphs have thin, long-lived frontiers. Two
                // blocks per SM overlap their scattered row reads.
                const int blocks = n >= (1 << 19) ? 2 * sm : sm;
                launch(sparse_levels::frontier, blocks, graph.row, graph.col, graph.weights, scratch,
                       graph.data + n, n, source, part, parts, 0u);
            }
            if (out) {
                widen_levels<<<std::min(4096, (n + threads - 1) / threads), threads, 0, stream>>>(
                    n, graph.data, values);
                check(cudaGetLastError());
            }
            return;
        }
        const int blocks = std::max(1, std::min(sm, (graph.n + 31) / 32));
        if (weighted)
            launch(traverse<true>, blocks, graph, source, graph.data, out ? values : nullptr, side);
        else
            launch(traverse<false>, blocks, graph, source, graph.data, out ? values : nullptr, side);
    }
};

Topology::Topology(std::vector<int> rows, std::vector<int> columns, bool incoming)
    : rows_(std::move(rows)), columns_(std::move(columns)) {
    if (rows_.size() < 2 || rows_.size() > (1 << 18) + 1 || columns_.size() > (1 << 21))
        throw std::invalid_argument("Unsupported compact layout geometry");
    const int n = static_cast<int>(rows_.size()) - 1;
    const int m = static_cast<int>(columns_.size());
    const auto* row = rows_.data();
    const auto* col = columns_.data();
    if (row[0] || row[n] != m) throw std::invalid_argument("Invalid compact offsets");
    auto& offsets = offsets_;
    auto& indices = indices_;
    if (incoming) {
        offsets.resize(n + 1);
        indices.resize(m);
    }
    for (int i = 0; i < n; ++i) {
        if (row[i] < 0 || row[i + 1] < row[i] || row[i + 1] > m)
            throw std::invalid_argument("Invalid compact offsets");
        const int degree = row[i + 1] - row[i];
        peak_ = std::max(peak_, degree);
        if (degree >= indexed_degree) ++indexed_;
        for (int j = row[i]; j < row[i + 1]; ++j) {
            if (col[j] < 0 || col[j] >= n || (j != row[i] && col[j] <= col[j - 1]))
                throw std::invalid_argument("Invalid compact columns");
            if (incoming) ++offsets[col[j] + 1];
        }
    }
    if (incoming) {
        for (int i = 0; i < n; ++i)
            if (offsets[i + 1] > long_row) hubs_.push_back(i);
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        for (int u = 0; u < n; ++u)
            for (int j = row[u]; j < row[u + 1]; ++j) indices[cursor[col[j]]++] = u;
    }
}

Layout::Layout(int device, const Topology& topology, const std::uint8_t* cost) : impl_(new Impl()) {
    const int n = static_cast<int>(topology.rows_.size()) - 1;
    const int m = static_cast<int>(topology.columns_.size());
    const auto* row = topology.rows_.data();
    const auto* col = topology.columns_.data();
    const bool incoming = topology.incoming();
    const auto& offsets = topology.offsets_;
    const auto& indices = topology.indices_;
    const auto& hubs = topology.hubs_;
    auto& g = *impl_;
    g.device = device;
    Device guard(device);
    int enabled = 0;
    check(cudaDeviceGetAttribute(&enabled, cudaDevAttrCooperativeLaunch, device));
    if (!enabled) throw std::runtime_error("Compact workflow requires cooperative launch");
    check(cudaDeviceGetAttribute(&g.sm, cudaDevAttrMultiProcessorCount, device));
    check(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
    g.nnz = m;
    // Compare every arc in the sorted transpose before reducing SCC to WCC.
    if (n <= 32768)
        g.reciprocal = incoming && offsets == topology.rows_ && indices == topology.columns_;
    g.peak = topology.peak_;
    g.indexed = topology.indexed_;
    const auto layout = topology.bytes();
    const auto bytes = (cost ? m + 7 : 0) / 8 * 8;
    const auto work = traversal_words(n) * sizeof(int);
    // Two totals and two partial sums per launched block. Keep the
    // workspace bound tied to this device and this graph.
    const auto extra = incoming ? (3 * n + 2 + 2 * g.rank_blocks(n)) : n;
    g.capacity = (layout + bytes + work + 7) / 8 * 8 + sizeof(double) * extra;
    check(cudaMalloc(&g.storage, g.capacity));
    auto* r = static_cast<int*>(g.storage);
    auto* c = r + n + 1;
    int* cursor = c + m;
    auto send = [&](void* dst, const void* source, std::size_t size) {
        if (size) check(cudaMemcpyAsync(dst, source, size, cudaMemcpyHostToDevice, g.stream));
    };
    send(r, row, (n + 1) * sizeof(int));
    send(c, col, m * sizeof(int));
    if (incoming) {
        g.ptr = cursor;
        g.src = cursor + n + 1;
        cursor = g.src + m;
        send(g.ptr, offsets.data(), (n + 1) * sizeof(int));
        send(g.src, indices.data(), m * sizeof(int));
    }
    auto* heavy = cursor;
    send(heavy, hubs.data(), hubs.size() * sizeof(int));
    cursor += hubs.size();
    auto* w = reinterpret_cast<unsigned char*>(cursor);
    if (cost) send(w, cost, m);
    g.graph = {n,
               r,
               c,
               cost ? w : nullptr,
               reinterpret_cast<int*>(w + bytes),
               heavy,
               static_cast<int>(hubs.size())};
    g.values = reinterpret_cast<double*>(static_cast<unsigned char*>(g.storage) + g.capacity -
                                         extra * sizeof(double));
    check(cudaStreamSynchronize(g.stream));
}

Layout::Layout(int device, int n, int m, const int* row, const int* col, const std::uint8_t* cost,
               bool incoming, bool directed, int remote)
    : impl_(new Impl()) {
    if (device < 0 || n <= 0 || n > (1 << 27) || m <= 0 || m > INT_MAX - 256)
        throw std::invalid_argument("Invalid compact device snapshot");
    auto& g = *impl_;
    g.device = device;
    Device guard(device);
    int enabled = 0;
    check(cudaDeviceGetAttribute(&enabled, cudaDevAttrCooperativeLaunch, device));
    if (!enabled) throw std::runtime_error("Compact workflow requires cooperative launch");
    check(cudaDeviceGetAttribute(&g.sm, cudaDevAttrMultiProcessorCount, device));
    check(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
    const std::size_t hub_capacity = incoming ? std::min(n, m / (long_row + 1)) : 0;
    const std::size_t elements = std::size_t(n) + 1 + m;
    const auto layout = ((incoming && directed ? 2 : 1) * elements + hub_capacity) * sizeof(int);
    const auto bytes = cost ? (std::size_t(m) + 7) / 8 * 8 : 0;
    const auto work = path_storage(n, m, cost != nullptr);
    const auto extra = incoming ? 3 * n + 2 + 12 * g.sm : n;
    g.capacity = (layout + bytes + work + 7) / 8 * 8 + sizeof(double) * extra;
    g.reserve_snapshot(remote);
    auto* r = static_cast<int*>(g.storage);
    auto* c = r + n + 1;
    auto* cursor = c + m;
    if (incoming) {
        g.ptr = directed ? cursor : r;
        g.src = directed ? cursor + n + 1 : c;
        if (directed) cursor += elements;
    }
    auto* heavy = cursor;
    auto* w = reinterpret_cast<unsigned char*>(cursor + hub_capacity);
    const Segment columns[] = {{r, row, (n + 1) * sizeof(int)},
                               {c, col, std::size_t(m) * sizeof(int)},
                               {w, cost, std::size_t(m)}};
    transfer(device, g.stream, columns, cost ? 3 : 2);
    g.graph = {n, r, c, cost ? w : nullptr, reinterpret_cast<int*>(w + bytes), heavy, 0};
    g.values = reinterpret_cast<double*>(static_cast<unsigned char*>(g.storage) + g.capacity -
                                         sizeof(double) * extra);
    g.nnz = m;
    g.snapshot = true;
    g.symmetric = !directed;
    if (n >= (1 << 23)) check(cudaDeviceGetAttribute(&g.l2, cudaDevAttrL2CacheSize, device));
    g.max_weight = verify_device(n, m, r, c, g.graph.weights, directed, g.graph.data, g.stream,
                                 g.reversible, g.peak, g.distributed, g.positive);
    if (incoming) {
        g.graph.hub_count =
            prepare_incoming(n, m, r, c, g.ptr, g.src, heavy, g.graph.data, g.stream);
    }
}

Layout::~Layout() = default;
std::size_t Layout::bytes() const { return impl_->capacity; }
std::uintptr_t Layout::address() const { return reinterpret_cast<std::uintptr_t>(impl_->storage); }
int Layout::size() const { return impl_->graph.n; }

int Layout::entries() const { return impl_->nnz; }

void Layout::update(int count, const int* positions, const std::uint8_t* costs) {
    auto& g = *impl_;
    if (!g.graph.weights || count < 1 || !costs || count > g.nnz)
        throw std::invalid_argument("Invalid compact weight update");
    Device guard(g.device);
    auto* scratch = g.graph.data;
    auto* weights = g.graph.weights;
    const int blocks = std::min(4096, 1 + (count - 1) / threads);
    if (positions) {
        if (count > g.graph.n)
            throw std::invalid_argument("Update exceeds the compact patch buffer");
        int maximum = g.max_weight;
        bool positive = g.positive;
        for (int i = 0; i < count; ++i) {
            if (positions[i] < 0 || positions[i] >= g.nnz ||
                (i && positions[i] <= positions[i - 1]))
                throw std::invalid_argument("Compact patches need increasing arc positions");
            maximum = std::max(maximum, int(costs[i]));
            positive = positive && costs[i];
        }
        // One int plus one byte per touched arc fits the idle traversal
        // queues. A larger edit replaces the column, never the topology.
        auto* values = reinterpret_cast<unsigned char*>(scratch + count);
        check(cudaMemcpyAsync(scratch, positions, sizeof(int) * count, cudaMemcpyHostToDevice,
                              g.stream));
        check(cudaMemcpyAsync(values, costs, count, cudaMemcpyHostToDevice, g.stream));
        patch_costs<<<blocks, threads, 0, g.stream>>>(count, weights, scratch, values);
        check(cudaGetLastError());
        g.max_weight = maximum;
        g.positive = positive;
    } else {
        if (count != g.nnz) throw std::invalid_argument("Incomplete compact weight column");
        const Segment column{weights, costs, std::size_t(count)};
        transfer(g.device, g.stream, &column, 1);
        check(cudaMemsetAsync(scratch, 0, 2 * sizeof(int), g.stream));
        cost_bound<<<blocks, threads, 0, g.stream>>>(count, weights, scratch);
        check(cudaGetLastError());
        int range[2];
        g.read(range, scratch, 2);
        check(cudaStreamSynchronize(g.stream));
        g.max_weight = range[0];
        g.positive = !range[1];
        return;
    }
    check(cudaStreamSynchronize(g.stream));
}

void Layout::bfs(int source, int* out) {
    auto& g = *impl_;
    Device guard(g.device);
    PathScratch work;
    g.prepare_paths(source, false, work);
    g.paths(source, false, nullptr, work);
    PathStorage::prepare(out, sizeof(*out) * g.graph.n);
    g.read(out, g.graph.data, g.graph.n);
    check(cudaStreamSynchronize(g.stream));
}
void Layout::paths(int source, bool weighted, double* out) {
    auto& g = *impl_;
    Device guard(g.device);
    PathScratch work;
    g.prepare_paths(source, weighted, work);
    g.paths(source, weighted, out, work);
    PathStorage::prepare(out, sizeof(*out) * g.graph.n);
    g.read(out, g.values, g.graph.n);
    check(cudaStreamSynchronize(g.stream));
}
void Layout::core_numbers(bool directed, int* out) {
    auto& g = *impl_;
    const auto n = static_cast<unsigned>(g.graph.n);
    if (directed && !g.ptr)
        throw std::invalid_argument("Directed core numbers require the incoming CSR");
    // Reuse traversal scratch and the inactive FP64 result. traversal_words
    // reserves at least 5*n+8 words across these two regions.
    Device guard(g.device);
    auto* scratch = g.graph.data;
    const auto used = reinterpret_cast<std::uintptr_t>(scratch) -
                      reinterpret_cast<std::uintptr_t>(g.storage);
    if (used > g.capacity || (g.capacity - used) / sizeof(int) < 5ULL * n + 8)
        throw std::logic_error("Insufficient compact core scratch");
    auto* degree = reinterpret_cast<unsigned*>(scratch);
    auto* answer = degree + n;
    const int* ptr = directed ? g.ptr : nullptr;
    const int* src = directed ? g.src : nullptr;
    g.launch<128>(connect::eg_peeling::eg_core_peel,
             connect::eg_peeling::blocks_for(n, directed ? 0 : g.nnz, g.sm),
             g.graph.row, g.graph.col, ptr, src, degree, answer, scratch + 2U * n,
             scratch + 3U * n, scratch + 4U * n, degree + 5U * n, n, 1U, ~0U, 1U, !directed);
    g.read(out, scratch + n, n);
    check(cudaStreamSynchronize(g.stream));
}

#include "compact_metrics.cuh"

bool Layout::connected_sample(int device, int n, const int* pairs) {
    if (n <= 0 || n > (1 << 27) || !pairs || device < 0)
        throw std::invalid_argument("Expected two neighbors per sampled row");
    Device guard(device);
    Impl g;
    g.device = device;
    check(cudaDeviceGetAttribute(&g.sm, cudaDevAttrMultiProcessorCount, device));
    check(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
    g.capacity = (3 * std::size_t(n) + 1) * sizeof(int);
    g.reserve_snapshot(-1);
    auto* samples = static_cast<int2*>(g.storage);
    auto* parent = reinterpret_cast<int*>(samples + n);
    int* failed = parent + n;
    const Segment segment{samples, pairs, sizeof(int2) * n};
    transfer(device, g.stream, &segment, 1);
    g.launch(connect::certify, 6 * g.sm, n, samples, parent, failed);
    int flag = 1;
    g.read(&flag, failed, 1);
    check(cudaStreamSynchronize(g.stream));
    return flag == 0;
}

void Layout::components(int* out, bool cleared) {
    auto& g = *impl_;
    Device guard(g.device);
    const int n = g.graph.n;
    if (g.sampled_forest()) {
        int count = 0;
        g.launch_forest(0, n);
        g.read_forest_size(&count);
        check(cudaStreamSynchronize(g.stream));
        if (count < 0 || count > n) throw std::runtime_error("Invalid WCC exception count");
        if (count <= n / 48) {
            std::vector<int2> patch;
            g.download_patch(patch, count);
            if (!cleared) std::fill_n(out, n, 0);
            if (count) check(cudaStreamSynchronize(g.stream));
            for (const auto item : patch) out[item.x] = item.y;
            return;
        }
        g.read(out, g.graph.data, n);
    } else if (!g.snapshot && n >= 32768 && g.nnz >= n && g.nnz <= 128LL * n) {
        // The sampled forest writes exact, dense labels even when a component
        // is incomplete. A short vector needs only one stream synchronization.
        g.launch_forest(0, n);
        g.read(out, g.graph.data, n);
    } else if (!g.snapshot && g.nnz <= 128LL * n && (n >= 4096 || g.nnz >= 2LL * n)) {
        // At most floor(nnz/256) tiles fit in the n spare double words.
        // For very short, nearly empty rows keep the two-barrier kernel.
        g.launch(compact_components, std::min(4 * g.sm, (n + 31) / 32), g.graph,
                 reinterpret_cast<int2*>(g.values));
        g.read(out, g.graph.data + n, n);
    } else {
        g.launch(components_kernel, std::min(2 * g.sm, (n + 7) / 8), g.graph, 0, g.nnz);
        g.read(out, g.graph.data + n, n);
    }
    check(cudaStreamSynchronize(g.stream));
}
#include "compact_pair.cuh"

int Layout::pagerank(double alpha, double epsilon, int limit, double* out, int* float_steps) {
    if (float_steps) *float_steps = 0;
    auto& g = *impl_;
    if (!g.ptr || !(alpha >= 0 && alpha < 1) || !std::isfinite(epsilon) || epsilon < 0 ||
        limit < 1 || limit > 20000)
        throw std::invalid_argument("Unsupported compact PageRank parameters");
    Device guard(g.device);
    const int n = g.graph.n;
    if (g.reversible && n >= (1 << 17) && alpha >= 0.4 && alpha <= 0.95 && limit >= 64 &&
        epsilon >= 5.e-14 && epsilon <= 1.e-5 &&
        2. * std::pow(alpha, limit) <= (1. - alpha) * epsilon) {
        // A short row rarely needs an entire warp. Concentrate full
        // warps on high-degree rows, where they also bound roundoff.
        const int blocks = std::min(1024, 6 * g.sm);
        const double target = (1. - alpha) * epsilon;
        // Bound the cost of unsuccessful acceleration on a rounding
        // plateau. Exhaustion falls back to the requested power iteration.
        const int cap = std::min(
            limit, 4 + static_cast<int>(std::ceil(std::log(8. * std::sqrt(double(n)) / target) /
                                                  std::acosh(1. / alpha))));
        auto run = [&](auto kernel) {
            g.launch(kernel, blocks, g.graph, g.values, g.values + n, g.values + 2 * n,
                     g.values + 3 * n, alpha, target, cap);
        };
        if (g.nnz / n < 8) {
            if (g.graph.hub_count)
                run(reversible_walk<1, true>);
            else
                run(reversible_walk<1, false>);
        } else {
            run(reversible_walk<2, true>);
        }
        int sweeps = 0;
        g.read(&sweeps, g.graph.data, 1);
        check(cudaStreamSynchronize(g.stream));
        if (sweeps > 0) {
            g.read(out, g.values, n);
            check(cudaStreamSynchronize(g.stream));
            return sweeps;
        }
    }
    // At most m/512 + m/2049 tiles are live. The n output slots
    // and the 4n+2 traversal integers cover them without extra storage.
    // Keep the ordinary iteration for explicit short/strict requests.
    // Widely distributed graphs make every gather expensive. Never
    // extrapolate a short request, a tight finite-step experiment or a
    // reversible walk. Budget the entire optional history up front.
    if (g.snapshot && g.distributed && !g.symmetric && n >= (1 << 20) && g.nnz >= (1 << 24) &&
        g.nnz >= 6LL * n && g.nnz / 512 + g.nnz / 2049 <= n && alpha >= .6 && alpha <= .9 &&
        epsilon >= 1.e-7 && epsilon <= 1.e-5 && limit >= 64 &&
        2. * std::pow(alpha, limit) <= epsilon) {
        constexpr int depth = 6;
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        const bool mixed = float_steps && g.l2 && 4LL * n >= g.l2;
        const auto width = mixed ? sizeof(float) : sizeof(double);
        const auto required = std::size_t(n) * (depth + 1) * width +
                              (depth * samples + depth * depth + depth + 2) * sizeof(double);
        void* buffer = nullptr;
        if (required <= free / 4) {
            const auto allocation = cudaMalloc(&buffer, required);
            if (allocation == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                buffer = nullptr;
            } else
                check(allocation);
        }
        if (buffer) {
            std::unique_ptr<void, decltype(&cudaFree)> release(buffer, &cudaFree);
            const int cap = std::min(1024, 6 * g.sm);
            int warm = 0;
            auto launch = [&](auto kernel, auto* history, int steps, int window) {
                using Pointer = decltype(history);
                g.launch(kernel, cap, g.graph, g.ptr, g.src, g.values,
                         reinterpret_cast<Pointer>(g.values + n),
                         reinterpret_cast<Pointer>(g.values + 2 * n), g.values + 3 * n, alpha,
                         epsilon, steps, history, window);
                int count = 0;
                g.read(&count, g.graph.data, 1);
                check(cudaStreamSynchronize(g.stream));
                return count;
            };
            int steps = 0;
            if (mixed) {
                auto proposal =
                    g.nnz / n < 32 ? split_walk<1, true, float> : split_walk<2, true, float>;
                warm =
                    launch(proposal, static_cast<float*>(buffer), std::min(limit / 2, 128), depth);
                if (warm > 0) {
                    auto verify = g.nnz / n < 32 ? split_walk<1> : split_walk<2>;
                    // Normalize the proposal and take at least one full
                    // FP64 power step. Finite-step exhaustion never certifies.
                    steps = launch(verify, static_cast<double*>(nullptr), limit - warm, -1);
                }
            } else {
                auto kernel = g.nnz / n < 32 ? split_walk<1, true> : split_walk<2, true>;
                steps = launch(kernel, static_cast<double*>(buffer), limit, depth);
            }
            if (steps > 0 && steps + warm < limit) {
                if (float_steps) *float_steps = warm;
                g.read(out, g.values, n);
                check(cudaStreamSynchronize(g.stream));
                return steps + warm;
            }
        }
    }
    if (g.snapshot && n >= (1 << 15) && limit >= 16 && epsilon >= 5.e-14 &&
        g.nnz / 512 + g.nnz / 2049 <= n) {
        auto kernel = g.nnz / n < 32 ? split_walk<1> : split_walk<2>;
        g.launch(kernel, std::min(1024, 6 * g.sm), g.graph, g.ptr, g.src, g.values, g.values + n,
                 g.values + 2 * n, g.values + 3 * n, alpha, epsilon, limit,
                 static_cast<double*>(nullptr), 0);
    } else {
        g.launch(walk, g.rank_blocks(n), g.graph, g.ptr, g.src, g.values, g.values + n,
                 g.values + 2 * n, g.values + 3 * n, alpha, epsilon, limit);
    }
    int steps = 0;
    g.read(&steps, g.graph.data, 1);
    g.read(out, g.values, n);
    check(cudaStreamSynchronize(g.stream));
    return steps;
}

}  // namespace compact
}  // namespace gpu_easygraph
