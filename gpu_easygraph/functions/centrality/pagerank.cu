#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "centrality/pagerank.cuh"
#include "buffer_cache.h"
#include "csr_h2d_source.h"
#include "device_graph_cache.h"
#include "err.h"

namespace gpu_easygraph {

namespace {

using pr_real = double;
constexpr cudaDataType CUDA_R_PR_REAL = CUDA_R_64F;

__device__ __forceinline__ double atomic_add_double_compat(double* address, double val) {
#if __CUDA_ARCH__ >= 600
    return atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull =
        reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(
            address_as_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

struct PagerankWorkspace {
    PersistentDeviceBuffer d_in_row;
    PersistentDeviceBuffer d_in_col;
    PersistentDeviceBuffer d_in_val;
    PersistentDeviceBuffer d_x;
    PersistentDeviceBuffer d_y;
    PersistentDeviceBuffer d_dmask;
    PersistentDeviceBuffer d_totals;
    PersistentDeviceBuffer d_spmv_buf;

    PersistentPinnedBuffer h_scalars;

    // Only the device transition and its signature survive an upload.
    int sink_count = 0;

    const int* sig_V = nullptr;
    const int* sig_E = nullptr;
    const double* sig_W = nullptr;
    int sig_n = -1;
    int sig_m = -1;
    int sig_v0 = 0;
    int sig_vn = 0;
    int sig_e0 = 0;
    int sig_em = 0;
    std::uint64_t sig_w0 = 0;
    std::uint64_t sig_wm = 0;
    std::uint64_t sig_graph_id = 0;
    int owner_device_id = -1;
    bool graph_cached = false;

    // Reusable CUDA runtime objects.
    cusparseHandle_t h_sp = nullptr;
    cudaStream_t s_spmv = nullptr;
    cudaEvent_t ev_begin = nullptr;
    cudaEvent_t ev_end = nullptr;
    bool runtime_ready = false;

    ~PagerankWorkspace() { release_runtime(); }

    void release_runtime() {
        if (h_sp != nullptr) {
            cusparseDestroy(h_sp);
            h_sp = nullptr;
        }
        if (ev_begin != nullptr) {
            cudaEventDestroy(ev_begin);
            ev_begin = nullptr;
        }
        if (ev_end != nullptr) {
            cudaEventDestroy(ev_end);
            ev_end = nullptr;
        }
        if (s_spmv != nullptr) {
            cudaStreamDestroy(s_spmv);
            s_spmv = nullptr;
        }
        runtime_ready = false;
    }
};

static thread_local PagerankWorkspace g_pr_ws;

static inline std::uint64_t bitcast_u64(double x) {
    std::uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(double));
    return u;
}

static bool graph_signature_matches(
    const PagerankWorkspace& ws,
    const int* V,
    const int* E,
    const double* W,
    int n,
    int m,
    std::uint64_t graph_id,
    int device_id
) {
    if (!graph_id || !ws.graph_cached) return false;
    if (ws.sig_graph_id != graph_id || ws.owner_device_id != device_id) return false;
    if (ws.sig_V != V || ws.sig_E != E || ws.sig_W != W) return false;
    if (ws.sig_n != n || ws.sig_m != m) return false;
    if (n <= 0) return true;
    if (ws.sig_v0 != V[0] || ws.sig_vn != V[n]) return false;
    if (m > 0) {
        if (ws.sig_e0 != E[0] || ws.sig_em != E[m - 1]) return false;
        if (W != nullptr) {
            if (ws.sig_w0 != bitcast_u64(W[0]) || ws.sig_wm != bitcast_u64(W[m - 1])) return false;
        } else if (ws.sig_w0 != 0 || ws.sig_wm != 0) {
            return false;
        }
    }
    return true;
}

static void update_graph_signature(
    PagerankWorkspace& ws,
    const int* V,
    const int* E,
    const double* W,
    int n,
    int m,
    std::uint64_t graph_id,
    int device_id
) {
    ws.sig_V = V;
    ws.sig_E = E;
    ws.sig_W = W;
    ws.sig_n = n;
    ws.sig_m = m;
    ws.sig_v0 = (n > 0) ? V[0] : 0;
    ws.sig_vn = (n > 0) ? V[n] : 0;
    ws.sig_e0 = (m > 0) ? E[0] : 0;
    ws.sig_em = (m > 0) ? E[m - 1] : 0;
    ws.sig_w0 = (W != nullptr && m > 0) ? bitcast_u64(W[0]) : 0;
    ws.sig_wm = (W != nullptr && m > 0) ? bitcast_u64(W[m - 1]) : 0;
    ws.sig_graph_id = graph_id;
    ws.owner_device_id = device_id;
    ws.graph_cached = true;
}

static int ensure_runtime(PagerankWorkspace& ws) {
    if (ws.runtime_ready) return EG_GPU_SUCC;

    if (cusparseCreate(&ws.h_sp) != CUSPARSE_STATUS_SUCCESS) goto fail;
    if (cudaStreamCreate(&ws.s_spmv) != cudaSuccess) goto fail;
    if (cudaEventCreate(&ws.ev_begin) != cudaSuccess) goto fail;
    if (cudaEventCreate(&ws.ev_end) != cudaSuccess) goto fail;
    if (cusparseSetStream(ws.h_sp, ws.s_spmv) != CUSPARSE_STATUS_SUCCESS) goto fail;

    ws.runtime_ready = true;
    return EG_GPU_SUCC;
fail:
    ws.release_runtime();
    return EG_GPU_DEVICE_ERR;
}

__global__ void init_uniform(pr_real* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.0 / n;
}

// Apply damping after SpMV. The transition is independent of alpha.
// Fixed budgets need only the sink mass. The last sweep needs neither sum.
template <bool Measure, bool SumSinks>
__global__ void add_base_and_reduce(
    pr_real* __restrict__ y,
    const pr_real* __restrict__ x,
    unsigned n,
    pr_real alpha,
    pr_real base,
    const double* __restrict__ previous_mass,
    const unsigned char* __restrict__ sinks,
    double* __restrict__ totals
) {
    constexpr unsigned Warp = 32;
    constexpr unsigned Warps = 256 / Warp;
    __shared__ double diff[Warps], dangling[Warps];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % Warp;
    const unsigned warp = tid / Warp;
    const unsigned stride = blockDim.x * gridDim.x;
    if (!Measure && previous_mass) base *= 1.0 - alpha + alpha * previous_mass[0];
    double d = 0, h = 0;
    for (unsigned i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const pr_real v = alpha * y[i] + base;
        y[i] = v;
        if (Measure) d += fabs(v - x[i]);
        if (SumSinks && sinks[i]) h += v;
    }
    if (!Measure && !SumSinks) return;
    for (unsigned step = Warp / 2; step; step >>= 1) {
        if (Measure) d += __shfl_down_sync(0xffffffffu, d, step);
        if (SumSinks) h += __shfl_down_sync(0xffffffffu, h, step);
    }
    if (lane == 0) {
        if (Measure) diff[warp] = d;
        if (SumSinks) dangling[warp] = h;
    }
    __syncthreads();
    if (warp == 0) {
        if (Measure) d = lane < Warps ? diff[lane] : 0;
        if (SumSinks) h = lane < Warps ? dangling[lane] : 0;
        for (unsigned step = Warps / 2; step; step >>= 1) {
            if (Measure) d += __shfl_down_sync(0xffffffffu, d, step);
            if (SumSinks) h += __shfl_down_sync(0xffffffffu, h, step);
        }
        if (lane == 0) {
            if (Measure) atomic_add_double_compat(totals, d);
            if (SumSinks) atomic_add_double_compat(Measure ? totals + 1 : totals, h);
        }
    }
}

static bool build_inbound_from_csr(
    const int* V,
    const int* E,
    const double* W,
    int n,
    int m,
    std::vector<int>& in_row,
    std::vector<int>& in_col,
    std::vector<pr_real>& in_val,
    std::vector<unsigned char>& dangling01,
    int& sink_count
) {
    if (m < 0 || !V || V[0] != 0 || V[n] != m || (m && !E)) return false;
    // A topology-only call needs no |E| unit column or |V| weight sums.
    // Turn the in-degree counters into scatter cursors in place.
    std::vector<double> sums(W ? n : 0);
    std::vector<int> cursor(n, 0);
    sink_count = 0;
    dangling01.clear();
    for (int u = 0; u < n; ++u) {
        const int begin = V[u], end = V[u + 1];
        if (end < begin || end > m) return false;
        double sum = 0;
        for (int p = begin; p < end; ++p) {
            const int v = E[p];
            if (v < 0 || v >= n) return false;
            ++cursor[v];
            if (W) {
                const double w = W[p];
                if (!(w >= 0.) || !std::isfinite(w)) return false;
                sum += w;
            }
        }
        if (W) sums[u] = sum;
        if (W ? sum == 0 : end == begin) {
            if (!sink_count) dangling01.assign(n, 0);
            dangling01[u] = 1;
            ++sink_count;
        }
    }

    in_row.resize(static_cast<std::size_t>(n) + 1);
    in_row[0] = 0;
    for (int u = 0; u < n; ++u) {
        in_row[u + 1] = in_row[u] + cursor[u];
        cursor[u] = in_row[u];
    }
    in_col.resize(m);
    in_val.resize(m);
    for (int u = 0; u < n; ++u) {
        const int begin = V[u], end = V[u + 1];
        if (begin == end) continue;
        if (!W) {
            const pr_real mass = 1.0 / (end - begin);
            for (int p = begin; p < end; ++p) {
                const int pos = cursor[E[p]]++;
                in_col[pos] = u;
                in_val[pos] = mass;
            }
            continue;
        }
        double denom = sums[u];
        double scale = 1.;
        if (!std::isfinite(denom)) {
            // Finite inputs can overflow a row sum. Preserve their ratios
            // instead of losing the entire row of the transition matrix.
            scale = *std::max_element(W + begin, W + end);
            denom = 0.;
            for (int p = begin; p < end; ++p) denom += W[p] / scale;
        }
        for (int p = begin; p < end; ++p) {
            const int pos = cursor[E[p]]++;
            in_col[pos] = u;
            const double w = scale == 1. ? W[p] : W[p] / scale;
            in_val[pos] = denom > 0. ? w / denom : 0.;
        }
    }
    return true;
}

// Synchronous copies let all columns share one temporary staging buffer.
template <typename T>
static int upload_column(PersistentDeviceBuffer& device, const std::vector<T>& values,
                         PersistentPinnedBuffer& staging) {
    if (values.empty()) return EG_GPU_SUCC;
    const auto bytes = values.size() * sizeof(T);
    int status = device.ensure_bytes(bytes);
    if (status != EG_GPU_SUCC) return status;
    const T* source = nullptr;
    bool registered = false;
    status = prepare_csr_h2d_source(values.data(), values.size(), staging, &source, &registered);
    if (status == EG_GPU_FAILED_TO_ALLOCATE_HOST_MEM) {
        // A pageable copy is still possible when pinning is unavailable.
        const auto error = cudaGetLastError();
        if (error != cudaSuccess && error != cudaErrorMemoryAllocation) return EG_GPU_DEVICE_ERR;
        source = values.data();
    } else if (status != EG_GPU_SUCC) {
        return status;
    }
    const auto copied = cudaMemcpy(device.data(), source, bytes, cudaMemcpyHostToDevice);
    const int released = release_csr_h2d_source(source, registered);
    return copied == cudaSuccess ? released : EG_GPU_DEVICE_ERR;
}

} // namespace


int cuda_pagerank(
    const int* V,
    const int* E,
    const double* W,
    int len_V,
    int len_E,
    double alpha,
    int max_iter_num,
    double threshold,
    std::vector<double>& PR,
    double* kernel_seconds
) {
    const int n = len_V;
    const int m = len_E;
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
    PR.clear();
    if (!(alpha >= 0 && alpha <= 1) || !std::isfinite(threshold) || threshold < 0)
        return EG_UNSUPPORTED_GRAPH;
    if (n < 0 || m < 0 || (m && (!n || !E))) return EG_UNSUPPORTED_GRAPH;
    if (n == 0) return EG_GPU_SUCC;
    int device_id = -1;
    if (cudaGetDevice(&device_id) != cudaSuccess || device_id < 0) {
        return EG_GPU_DEVICE_ERR;
    }
    if (!V) return EG_UNSUPPORTED_GRAPH;
    if (!m) {
        if (!std::all_of(V, V + std::size_t(n) + 1, [](int offset) { return offset == 0; }))
            return EG_UNSUPPORTED_GRAPH;
        PR.assign(n, 1.0 / n);
        return EG_GPU_SUCC;
    }
    if (g_pr_ws.owner_device_id >= 0 && g_pr_ws.owner_device_id != device_id) {
        // A direct native caller may change device on the same Python
        // thread. Destroy device-owned handles with the previous context
        // active. PersistentDeviceBuffer also checks its owning device.
        if (cudaSetDevice(g_pr_ws.owner_device_id) != cudaSuccess) return EG_GPU_DEVICE_ERR;
        g_pr_ws.graph_cached = false;
        g_pr_ws.release_runtime();
        g_pr_ws.d_in_row.reset();
        g_pr_ws.d_in_col.reset();
        g_pr_ws.d_in_val.reset();
        g_pr_ws.d_x.reset();
        g_pr_ws.d_y.reset();
        g_pr_ws.d_dmask.reset();
        g_pr_ws.d_totals.reset();
        g_pr_ws.d_spmv_buf.reset();
        if (cudaSetDevice(device_id) != cudaSuccess) return EG_GPU_DEVICE_ERR;
    }
    g_pr_ws.owner_device_id = device_id;
    const std::uint64_t graph_id = active_device_graph_id();
    const bool graph_changed = !graph_signature_matches(
        g_pr_ws, V, E, W, n, m, graph_id, device_id);

    pr_real* d_x = nullptr;
    pr_real* d_y = nullptr;
    unsigned char* d_dmask = nullptr;
    double* d_totals = nullptr;
    const double* previous_mass = nullptr;
    void* d_buf = nullptr;
    double* h_scalars = nullptr;

    cusparseSpMatDescr_t A_in = nullptr;
    cusparseDnVecDescr_t vx = nullptr;
    cusparseDnVecDescr_t vy = nullptr;

    int status = EG_GPU_SUCC;
    cudaError_t cuda_ret = cudaSuccess;
    cusparseStatus_t cusparse_ret = CUSPARSE_STATUS_SUCCESS;
    constexpr int block = 256;
    const int iterations = std::max(1, max_iter_num);
    int grid = 1;
    int blocks = 1;
    size_t buf_size = 0;
    size_t scalar_bytes = 0;
    pr_real spmv_alpha = 1.;
    pr_real zero = 0.;
    pr_real dangling = 0;
    const pr_real uniform = 1.0 / n;
    const bool measure = threshold > 0;
    const double stop_eps = threshold * n;
    double sum = 0.0;

    auto fail_if_cuda = [&](cudaError_t err, int fail_code) {
        cuda_ret = err;
        if (cuda_ret != cudaSuccess) status = fail_code;
    };
    auto fail_if_status = [&](int rc) {
        if (rc != EG_GPU_SUCC) status = rc;
    };
    auto fail_if_cusparse = [&](cusparseStatus_t s) {
        cusparse_ret = s;
        if (cusparse_ret != CUSPARSE_STATUS_SUCCESS) status = EG_GPU_DEVICE_ERR;
    };

    fail_if_status(ensure_runtime(g_pr_ws));
    if (status != EG_GPU_SUCC) goto cleanup;

    fail_if_status(g_pr_ws.d_x.ensure_bytes((size_t)n * sizeof(pr_real)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_pr_ws.d_y.ensure_bytes((size_t)n * sizeof(pr_real)));
    if (status != EG_GPU_SUCC) goto cleanup;
    d_x = g_pr_ws.d_x.as<pr_real>();
    d_y = g_pr_ws.d_y.as<pr_real>();

    if (graph_changed) {
        // Partial uploads cannot be reused under a previous graph signature.
        g_pr_ws.graph_cached = false;
        std::vector<int> in_row, in_col;
        std::vector<pr_real> in_val;
        std::vector<unsigned char> sinks;
        if (!build_inbound_from_csr(V, E, W, n, m, in_row, in_col, in_val,
                                    sinks, g_pr_ws.sink_count)) {
            status = EG_UNSUPPORTED_GRAPH;
            goto cleanup;
        }

        PersistentPinnedBuffer staging;
        fail_if_status(upload_column(g_pr_ws.d_in_row, in_row, staging));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload_column(g_pr_ws.d_in_col, in_col, staging));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload_column(g_pr_ws.d_in_val, in_val, staging));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload_column(g_pr_ws.d_dmask, sinks, staging));
        if (status != EG_GPU_SUCC) goto cleanup;
        update_graph_signature(g_pr_ws, V, E, W, n, m, graph_id, device_id);
    }

    grid = 1 + (n - 1) / block;
    d_dmask = g_pr_ws.d_dmask.as<unsigned char>();
    dangling = double(g_pr_ws.sink_count) / n;
    // With sinks, use two device scalars for either residual and mass
    // or consecutive sink masses on a fixed-budget walk.
    if (iterations > 1)
        scalar_bytes = (g_pr_ws.sink_count ? 2 : (measure ? 1 : 0)) * sizeof(double);
    if (scalar_bytes) {
        fail_if_status(g_pr_ws.d_totals.ensure_bytes(scalar_bytes));
        if (status != EG_GPU_SUCC) goto cleanup;
        d_totals = g_pr_ws.d_totals.as<double>();
        if (measure) {
            fail_if_status(g_pr_ws.h_scalars.ensure_bytes(scalar_bytes));
            if (status != EG_GPU_SUCC) goto cleanup;
            h_scalars = g_pr_ws.h_scalars.as<double>();
        }
    }

    init_uniform<<<grid, block, 0, g_pr_ws.s_spmv>>>(d_x, n);
    fail_if_cuda(cudaGetLastError(), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;

    fail_if_cusparse(cusparseCreateCsr(
        &A_in,
        (int64_t)n,
        (int64_t)n,
        m,
        g_pr_ws.d_in_row.data(),
        g_pr_ws.d_in_col.data(),
        g_pr_ws.d_in_val.data(),
        CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO,
        CUDA_R_PR_REAL
    ));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_cusparse(cusparseCreateDnVec(&vx, n, d_x, CUDA_R_PR_REAL));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_cusparse(cusparseCreateDnVec(&vy, n, d_y, CUDA_R_PR_REAL));
    if (status != EG_GPU_SUCC) goto cleanup;

    fail_if_cusparse(cusparseSpMV_bufferSize(
        g_pr_ws.h_sp,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &spmv_alpha,
        A_in,
        vx,
        &zero,
        vy,
        CUDA_R_PR_REAL,
        CUSPARSE_SPMV_CSR_ALG2,
        &buf_size
    ));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_pr_ws.d_spmv_buf.ensure_bytes(buf_size));
    if (status != EG_GPU_SUCC) goto cleanup;
    d_buf = g_pr_ws.d_spmv_buf.data();

    fail_if_cuda(cudaEventRecord(g_pr_ws.ev_begin, g_pr_ws.s_spmv), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;

    blocks = std::max(1, std::min(grid, 4096));

    for (int iter = 0; iter < iterations; ++iter) {
        fail_if_cusparse(cusparseSpMV(
            g_pr_ws.h_sp,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &spmv_alpha,
            A_in,
            vx,
            &zero,
            vy,
            CUDA_R_PR_REAL,
            CUSPARSE_SPMV_CSR_ALG2,
            d_buf
        ));
        if (status != EG_GPU_SUCC) goto cleanup;

        // No subsequent sweep consumes the final residual or sink mass.
        auto* totals = iter + 1 < iterations ? d_totals : nullptr;
        if (totals) {
            // Clear only the output slot. The same stream orders the previous reduction.
            if (!measure) totals += iter & 1;
            const auto bytes = measure ? scalar_bytes : sizeof(double);
            fail_if_cuda(cudaMemsetAsync(totals, 0, bytes, g_pr_ws.s_spmv), EG_GPU_DEVICE_ERR);
            if (status != EG_GPU_SUCC) goto cleanup;
        }
        // When mass stays on the device, pass 1/n to avoid a division per thread.
        const pr_real base = previous_mass ? uniform : (1.0 - alpha + alpha * dangling) / n;
        if (!totals) {
            add_base_and_reduce<false, false><<<blocks, block, 0, g_pr_ws.s_spmv>>>(
                d_y, nullptr, n, alpha, base, previous_mass, nullptr, nullptr);
        } else if (!measure) {
            add_base_and_reduce<false, true><<<blocks, block, 0, g_pr_ws.s_spmv>>>(
                d_y, nullptr, n, alpha, base, previous_mass, d_dmask, totals);
            previous_mass = totals;
        } else if (g_pr_ws.sink_count) {
            add_base_and_reduce<true, true><<<blocks, block, 0, g_pr_ws.s_spmv>>>(
                d_y, d_x, n, alpha, base, nullptr, d_dmask, totals);
        } else {
            add_base_and_reduce<true, false><<<blocks, block, 0, g_pr_ws.s_spmv>>>(
                d_y, d_x, n, alpha, base, nullptr, nullptr, totals);
        }
        fail_if_cuda(cudaGetLastError(), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        std::swap(d_x, d_y);
        std::swap(vx, vy);
        if (!measure || !totals) continue;
        fail_if_cuda(cudaMemcpyAsync(h_scalars, d_totals, scalar_bytes,
                                     cudaMemcpyDeviceToHost, g_pr_ws.s_spmv), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_cuda(cudaStreamSynchronize(g_pr_ws.s_spmv), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        if (h_scalars[0] < stop_eps) break;
        if (g_pr_ws.sink_count) dangling = h_scalars[1];
    }

    fail_if_cuda(cudaEventRecord(g_pr_ws.ev_end, g_pr_ws.s_spmv), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_cuda(cudaEventSynchronize(g_pr_ws.ev_end), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;

    if (kernel_seconds != nullptr) {
        float elapsed_ms = 0.0f;
        fail_if_cuda(cudaEventElapsedTime(&elapsed_ms, g_pr_ws.ev_begin, g_pr_ws.ev_end), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        *kernel_seconds = (double)elapsed_ms * 1e-3;
    }

    PR.resize(n);
    fail_if_cuda(cudaMemcpy(PR.data(), d_x, (size_t)n * sizeof(pr_real), cudaMemcpyDeviceToHost), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    // Bound rounding error on long, nearly uniform vectors.
    for (std::size_t i = 0; i < PR.size(); i += 512) {
        double partial = 0.;
        const auto end = std::min(i + 512, PR.size());
        for (auto j = i; j < end; ++j) partial += PR[j];
        sum += partial;
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        double inv = 1.0 / sum;
        for (double& x : PR) x *= inv;
    } else {
        status = EG_GPU_DEVICE_ERR;
    }

cleanup:
    if (A_in != nullptr) fail_if_cusparse(cusparseDestroySpMat(A_in));
    if (vx != nullptr) fail_if_cusparse(cusparseDestroyDnVec(vx));
    if (vy != nullptr) fail_if_cusparse(cusparseDestroyDnVec(vy));

    if (status != EG_GPU_SUCC) {
        // Runtime objects may be in a partial/bad state after CUDA failures.
        g_pr_ws.graph_cached = false;
        g_pr_ws.release_runtime();
        PR.clear();
        return status;
    }
    return EG_GPU_SUCC;
}

} // namespace gpu_easygraph
