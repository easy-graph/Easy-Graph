#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <vector>

#include "basic/cluster.cuh"
#include "buffer_cache.h"
#include "csr_h2d_source.h"
#include "device_graph_cache.h"
#include "err.h"

namespace gpu_easygraph {

namespace {

using tri_t = unsigned long long;
static_assert(sizeof(tri_t) == sizeof(double), "LCC reuses the triangle count for its score");

struct ClusteringWorkspace {
    PersistentDeviceBuffer d_rpF;
    PersistentDeviceBuffer d_coF;
    PersistentDeviceBuffer d_srcF;
    PersistentDeviceBuffer d_deg;
    PersistentDeviceBuffer d_tri;

    PersistentPinnedBuffer h_rpF;
    PersistentPinnedBuffer h_coF;
    PersistentPinnedBuffer h_srcF;
    PersistentPinnedBuffer h_deg;

    std::vector<int> cached_deg;
    std::vector<int> cached_rpF;
    std::vector<int> cached_coF;
    std::vector<int> cached_srcF;
    int cached_mF = 0;

    const int* sig_V = nullptr;
    const int* sig_E = nullptr;
    const int* sig_degree = nullptr;
    int sig_n = -1;
    int sig_m = -1;
    int sig_v0 = 0;
    int sig_vn = 0;
    int sig_e0 = 0;
    int sig_em = 0;
    std::uint64_t sig_sample_hash = 0;
    std::uint64_t sig_graph_id = 0;

    cudaEvent_t ev_begin = nullptr;
    cudaEvent_t ev_end = nullptr;
    bool runtime_ready = false;

    void clear_runtime() {
        sig_graph_id = 0;
        if (ev_begin != nullptr) cudaEventDestroy(ev_begin);
        if (ev_end != nullptr) cudaEventDestroy(ev_end);
        ev_begin = ev_end = nullptr;
        runtime_ready = false;
    }

    ~ClusteringWorkspace() { clear_runtime(); }
};

// Keep each device's buffers, events and signature together. A failed upload
// on a new device leaves the previous device's workspace intact.
static thread_local std::map<int, ClusteringWorkspace> g_cc_workspaces;

static std::uint64_t graph_sample_hash(
    const int* V, const int* E, std::size_t n, std::size_t m
) {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&](int value) {
        h ^= (std::uint64_t)(std::uint32_t)value;
        h *= 1099511628211ULL;
    };
    const auto v_step = std::max<std::size_t>(1, n / 16);
    const auto e_step = std::max<std::size_t>(1, m / 64);
    for (std::size_t i = 0; i <= n; i += v_step) mix(V[i]);
    for (std::size_t i = 0; i < m; i += e_step) mix(E[i]);
    if (m) mix(E[m - 1]);
    return h;
}

static bool graph_signature_matches(
    const ClusteringWorkspace& ws,
    const int* V,
    const int* E,
    const int* degree,
    int n,
    int m,
    std::uint64_t graph_id
) {
    if (!graph_id || ws.sig_graph_id != graph_id) return false;
    if (ws.sig_V != V || ws.sig_E != E || ws.sig_degree != degree) return false;
    if (ws.sig_n != n || ws.sig_m != m) return false;
    if (n <= 0) return true;
    if (ws.sig_v0 != V[0] || ws.sig_vn != V[n]) return false;
    if (m > 0 && (ws.sig_e0 != E[0] || ws.sig_em != E[m - 1])) return false;
    return ws.sig_sample_hash == graph_sample_hash(V, E, n, m);
}

static void update_graph_signature(
    ClusteringWorkspace& ws,
    const int* V,
    const int* E,
    const int* degree,
    int n,
    int m,
    std::uint64_t graph_id
) {
    ws.sig_V = V;
    ws.sig_E = E;
    ws.sig_degree = degree;
    ws.sig_n = n;
    ws.sig_m = m;
    ws.sig_v0 = (n > 0) ? V[0] : 0;
    ws.sig_vn = (n > 0) ? V[n] : 0;
    ws.sig_e0 = (m > 0) ? E[0] : 0;
    ws.sig_em = (m > 0) ? E[m - 1] : 0;
    ws.sig_sample_hash = graph_sample_hash(V, E, n, m);
    ws.sig_graph_id = graph_id;
}

static int upload(int* dst, const std::vector<int>& values, PersistentPinnedBuffer& staging) {
    const int* src = nullptr;
    bool registered = false;
    const int rc = prepare_csr_h2d_source(
        values.data(), values.size(), staging, &src, &registered);
    if (rc != EG_GPU_SUCC) return rc;
    const auto copy = cudaMemcpy(dst, src, values.size() * sizeof(int), cudaMemcpyHostToDevice);
    const int released = release_csr_h2d_source(src, registered);
    return copy == cudaSuccess ? released : EG_GPU_DEVICE_ERR;
}

__device__ __forceinline__ void twop_intersect_emit_uvagg(
    const int* __restrict__ col,
    int as,
    int ae,
    int bs,
    int be,
    int u,
    int v,
    tri_t* __restrict__ tri
) {
    int i = as;
    int j = bs;
    int c_uv = 0;
    while (i < ae && j < be) {
        int x = col[i];
        int y = col[j];
        if (x == y) {
            atomicAdd(&tri[x], 1ULL);
            ++c_uv;
            ++i;
            ++j;
        } else if (x < y) {
            ++i;
        } else {
            ++j;
        }
    }
    if (c_uv > 0) {
        atomicAdd(&tri[u], (tri_t)c_uv);
        atomicAdd(&tri[v], (tri_t)c_uv);
    }
}

__global__ void triangles_forward_edge_kernel(
    const int* __restrict__ rpF,
    const int* __restrict__ coF,
    const int* __restrict__ srcF,
    tri_t* __restrict__ tri,
    int mF
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (long long e = tid; e < mF; e += stride) {
        int u = srcF[e];
        int v = coF[e];
        twop_intersect_emit_uvagg(coF, rpF[u], rpF[u + 1], rpF[v], rpF[v + 1], u, v, tri);
    }
}

__global__ void triangles_forward_vertex_kernel(
    const int* __restrict__ rpF,
    const int* __restrict__ coF,
    tri_t* __restrict__ tri,
    int n
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = tid >> 5;
    const int warp_count = (blockDim.x * gridDim.x) >> 5;
    if (warp_count <= 0) return;
    for (long long u = warp_id; u < n; u += warp_count) {
        for (long long edge = static_cast<long long>(rpF[u]) + lane;
             edge < rpF[u + 1]; edge += 32) {
            const int v = coF[edge];
            twop_intersect_emit_uvagg(
                coF,
                rpF[u],
                rpF[u + 1],
                rpF[v],
                rpF[v + 1],
                static_cast<int>(u),
                v,
                tri
            );
        }
    }
}

// After counting, each thread owns one slot. Reuse its 64 bits for
// the FP64 answer so neither path needs a second score buffer.
__global__ void cc_from_tri_kernel(const int* deg, tri_t* tri, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (long long u = tid; u < n; u += stride) {
        const int d = deg[u];
        const double cc = d < 2 ? 0.0 : double(tri[u]) / (0.5 * d * (d - 1));
        tri[u] = __double_as_longlong(cc);
    }
}

static inline int grid_for(int n, int block_size) {
    if (n <= 0) return 1;
    int g = 1 + (n - 1) / block_size;
    return std::max(1, std::min(g, 65535));
}

static inline bool valid_pos(int x, int bound) {
    return (0 <= x) && (x < bound);
}

static int copy_scores(const ClusteringWorkspace& ws, const tri_t* scores,
                       const ClusteringOutput& out, double* kernel_seconds) {
    if (cudaEventRecord(ws.ev_end) != cudaSuccess ||
        cudaEventSynchronize(ws.ev_end) != cudaSuccess) {
        return EG_GPU_DEVICE_ERR;
    }
    if (kernel_seconds) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ws.ev_begin, ws.ev_end) != cudaSuccess) {
            return EG_GPU_DEVICE_ERR;
        }
        *kernel_seconds = ms / 1000.0;
    }
    const auto copy = cudaMemcpy(out.data, scores, out.count * sizeof(double), cudaMemcpyDeviceToHost);
    return copy == cudaSuccess ? EG_GPU_SUCC : EG_GPU_DEVICE_ERR;
}

} // namespace

bool ClusteringOutput::prepare(int n) {
    if (storage) {
        storage->assign(std::max(n, 0), 0.0);
        data = storage->data();
        count = storage->size();
        return true;
    }
    return n >= 0 && count == static_cast<std::size_t>(n) && (n == 0 || data != nullptr);
}

int ClusteringOutput::zeros() const {
    // Only the vector has already been zero-initialized by prepare().
    if (!storage) std::fill_n(data, count, 0.0);
    return EG_GPU_SUCC;
}

int cuda_clustering(
    const int* V, const int* E, int len_V, int len_E,
    std::vector<double>& CC, double* kernel_seconds
) {
    return cuda_clustering_into(V, E, len_V, len_E, CC, kernel_seconds);
}

int cuda_clustering_into(
    const int* V, const int* E, int len_V, int len_E,
    ClusteringOutput CC, double* kernel_seconds
) {
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
    if (!CC.prepare(len_V)) return EG_GPU_DEVICE_ERR;
    if (len_V <= 0) return EG_GPU_SUCC;

    const int n = len_V;
    const int m = len_E;
    if (m <= 0) return CC.zeros();
    int device_id = -1;
    if (cudaGetDevice(&device_id) != cudaSuccess || device_id < 0) {
        return EG_GPU_DEVICE_ERR;
    }
    auto& g_cc_ws = g_cc_workspaces[device_id];
    const std::uint64_t graph_id = active_device_graph_id();
    const bool graph_changed = !graph_signature_matches(
        g_cc_ws, V, E, nullptr, n, m, graph_id);
    if (graph_changed) {
        // The host and device arrays are replaced in place. Publish the new
        // generation only after the kernels and result copy have completed.
        g_cc_ws.sig_graph_id = 0;
        g_cc_ws.cached_deg.assign(n, 0);
        for (int u = 0; u < n; ++u) {
            int begin = V[u];
            int end = V[u + 1];
            if (begin < 0) begin = 0;
            if (end > m) end = m;
            if (begin > end) begin = end;
            int degree = 0;
            for (int p = begin; p < end; ++p) {
                const int v = E[p];
                degree += valid_pos(v, n) && v != u;
            }
            g_cc_ws.cached_deg[u] = degree;
        }

        g_cc_ws.cached_rpF.assign(static_cast<std::size_t>(n) + 1, 0);
        for (int u = 0; u < n; ++u) {
            int begin = V[u];
            int end = V[u + 1];
            if (begin < 0) begin = 0;
            if (end > m) end = m;
            if (begin > end) begin = end;
                int du = g_cc_ws.cached_deg[u];
                int cnt = 0;
                for (int p = begin; p < end; ++p) {
                    int v = E[p];
                    if (!valid_pos(v, n) || v == u) continue;
                    int dv = g_cc_ws.cached_deg[v];
                    if (du > dv || (du == dv && u > v)) continue;
                    ++cnt;
                }
                g_cc_ws.cached_rpF[u + 1] = cnt;
        }
        for (std::size_t i = 1; i < g_cc_ws.cached_rpF.size(); ++i) {
            g_cc_ws.cached_rpF[i] += g_cc_ws.cached_rpF[i - 1];
        }

        g_cc_ws.cached_mF = g_cc_ws.cached_rpF[n];
        g_cc_ws.cached_coF.assign(g_cc_ws.cached_mF, 0);
        g_cc_ws.cached_srcF.assign(g_cc_ws.cached_mF, 0);
        if (g_cc_ws.cached_mF > 0) {
            std::vector<int> cur = g_cc_ws.cached_rpF;
            for (int u = 0; u < n; ++u) {
                int begin = V[u];
                int end = V[u + 1];
                if (begin < 0) begin = 0;
                if (end > m) end = m;
                if (begin > end) begin = end;
                int du = g_cc_ws.cached_deg[u];
                for (int p = begin; p < end; ++p) {
                    int v = E[p];
                    if (!valid_pos(v, n) || v == u) continue;
                    int dv = g_cc_ws.cached_deg[v];
                    if (du > dv || (du == dv && u > v)) continue;
                    int idx = cur[u]++;
                    g_cc_ws.cached_coF[idx] = v;
                    g_cc_ws.cached_srcF[idx] = u;
                }
            }
            for (int u = 0; u < n; ++u) {
                int begin = g_cc_ws.cached_rpF[u];
                int end = g_cc_ws.cached_rpF[u + 1];
                if (begin < end) {
                    std::sort(g_cc_ws.cached_coF.begin() + begin, g_cc_ws.cached_coF.begin() + end);
                }
            }
        }
    }

    const int mF = g_cc_ws.cached_mF;
    if (mF <= 0) return CC.zeros();

    int* d_rpF = nullptr;
    int* d_coF = nullptr;
    int* d_srcF = nullptr;
    int* d_deg = nullptr;
    tri_t* d_tri = nullptr;
    int status = EG_GPU_SUCC;
    const int block = 256;
    int grid_edges = grid_for(mF, block);
    int grid_nodes = grid_for(n, block);

    auto fail = [&](cudaError_t err, int code) {
        if (err != cudaSuccess) status = code;
    };
    auto fail_if_status = [&](int rc) {
        if (rc != EG_GPU_SUCC) status = rc;
    };

    fail_if_status(g_cc_ws.d_rpF.ensure_bytes(g_cc_ws.cached_rpF.size() * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_coF.ensure_bytes((size_t)mF * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_srcF.ensure_bytes((size_t)mF * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_deg.ensure_bytes((size_t)n * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_tri.ensure_bytes((size_t)n * sizeof(tri_t)));
    if (status != EG_GPU_SUCC) goto cleanup;

    d_rpF = g_cc_ws.d_rpF.as<int>();
    d_coF = g_cc_ws.d_coF.as<int>();
    d_srcF = g_cc_ws.d_srcF.as<int>();
    d_deg = g_cc_ws.d_deg.as<int>();
    d_tri = g_cc_ws.d_tri.as<tri_t>();

    if (graph_changed) {
        fail_if_status(upload(d_rpF, g_cc_ws.cached_rpF, g_cc_ws.h_rpF));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload(d_coF, g_cc_ws.cached_coF, g_cc_ws.h_coF));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload(d_srcF, g_cc_ws.cached_srcF, g_cc_ws.h_srcF));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload(d_deg, g_cc_ws.cached_deg, g_cc_ws.h_deg));
        if (status != EG_GPU_SUCC) goto cleanup;
    }
    fail(cudaMemset(d_tri, 0, (size_t)n * sizeof(tri_t)), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;

    if (!g_cc_ws.runtime_ready) {
        fail(cudaEventCreate(&g_cc_ws.ev_begin), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        fail(cudaEventCreate(&g_cc_ws.ev_end), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        g_cc_ws.runtime_ready = true;
    }

    fail(cudaEventRecord(g_cc_ws.ev_begin), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    triangles_forward_edge_kernel<<<grid_edges, block>>>(d_rpF, d_coF, d_srcF, d_tri, mF);
    fail(cudaGetLastError(), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    cc_from_tri_kernel<<<grid_nodes, block>>>(d_deg, d_tri, n);
    fail(cudaGetLastError(), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    status = copy_scores(g_cc_ws, d_tri, CC, kernel_seconds);

cleanup:
    if (status != EG_GPU_SUCC) {
        g_cc_ws.clear_runtime();
        (void)cudaGetLastError();
    } else if (graph_changed && graph_id) {
        update_graph_signature(g_cc_ws, V, E, nullptr, n, m, graph_id);
    }
    return status;
}

int cuda_clustering_forward(
    const int* forward_V, const int* forward_E, const int* degree, int len_V, int len_E,
    std::vector<double>& CC, double* kernel_seconds
) {
    return cuda_clustering_forward_into(
        forward_V, forward_E, degree, len_V, len_E, CC, kernel_seconds);
}

int cuda_clustering_forward_into(
    const int* forward_V, const int* forward_E, const int* degree, int len_V, int len_E,
    ClusteringOutput CC, double* kernel_seconds
) {
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
    if (len_V > 0 && (forward_V == nullptr || degree == nullptr ||
                      (len_E > 0 && forward_E == nullptr))) {
        return EG_GPU_DEVICE_ERR;
    }
    if (!CC.prepare(len_V)) return EG_GPU_DEVICE_ERR;
    if (len_V <= 0) return EG_GPU_SUCC;

    const int n = len_V;
    const int mF = len_E;
    if (mF <= 0) return CC.zeros();
    int device_id = -1;
    if (cudaGetDevice(&device_id) != cudaSuccess || device_id < 0) {
        return EG_GPU_DEVICE_ERR;
    }
    auto& g_cc_ws = g_cc_workspaces[device_id];
    const std::uint64_t graph_id = active_device_graph_id();
    const bool graph_changed = !graph_signature_matches(
        g_cc_ws, forward_V, forward_E, degree, n, mF, graph_id);
    if (graph_changed) {
        g_cc_ws.sig_graph_id = 0;
        g_cc_ws.cached_deg.assign(degree, degree + n);
        g_cc_ws.cached_rpF.assign(forward_V, forward_V + n + 1);
        g_cc_ws.cached_coF.assign(forward_E, forward_E + mF);
        g_cc_ws.cached_srcF.clear();
        g_cc_ws.cached_mF = mF;
    }

    int status = EG_GPU_SUCC;
    int* d_rpF = nullptr;
    int* d_coF = nullptr;
    int* d_deg = nullptr;
    tri_t* d_tri = nullptr;
    const int block = 256;
    const int grid_nodes = grid_for(n, block);

    auto fail = [&](cudaError_t err, int code) {
        if (err != cudaSuccess) status = code;
    };
    auto fail_if_status = [&](int rc) {
        if (rc != EG_GPU_SUCC) status = rc;
    };

    fail_if_status(g_cc_ws.d_rpF.ensure_bytes(g_cc_ws.cached_rpF.size() * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_coF.ensure_bytes((size_t)mF * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_deg.ensure_bytes((size_t)n * sizeof(int)));
    if (status != EG_GPU_SUCC) goto cleanup;
    fail_if_status(g_cc_ws.d_tri.ensure_bytes((size_t)n * sizeof(tri_t)));
    if (status != EG_GPU_SUCC) goto cleanup;

    d_rpF = g_cc_ws.d_rpF.as<int>();
    d_coF = g_cc_ws.d_coF.as<int>();
    d_deg = g_cc_ws.d_deg.as<int>();
    d_tri = g_cc_ws.d_tri.as<tri_t>();

    if (graph_changed) {
        fail_if_status(upload(d_rpF, g_cc_ws.cached_rpF, g_cc_ws.h_rpF));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload(d_coF, g_cc_ws.cached_coF, g_cc_ws.h_coF));
        if (status != EG_GPU_SUCC) goto cleanup;
        fail_if_status(upload(d_deg, g_cc_ws.cached_deg, g_cc_ws.h_deg));
        if (status != EG_GPU_SUCC) goto cleanup;
    }
    fail(cudaMemset(d_tri, 0, (size_t)n * sizeof(tri_t)), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;

    if (!g_cc_ws.runtime_ready) {
        fail(cudaEventCreate(&g_cc_ws.ev_begin), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        fail(cudaEventCreate(&g_cc_ws.ev_end), EG_GPU_DEVICE_ERR);
        if (status != EG_GPU_SUCC) goto cleanup;
        g_cc_ws.runtime_ready = true;
    }

    fail(cudaEventRecord(g_cc_ws.ev_begin), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    triangles_forward_vertex_kernel<<<grid_nodes, block>>>(
        d_rpF, d_coF, d_tri, n);
    fail(cudaGetLastError(), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    cc_from_tri_kernel<<<grid_nodes, block>>>(d_deg, d_tri, n);
    fail(cudaGetLastError(), EG_GPU_DEVICE_ERR);
    if (status != EG_GPU_SUCC) goto cleanup;
    status = copy_scores(g_cc_ws, d_tri, CC, kernel_seconds);

cleanup:
    if (status != EG_GPU_SUCC) {
        g_cc_ws.clear_runtime();
        (void)cudaGetLastError();
    } else if (graph_changed && graph_id) {
        update_graph_signature(
            g_cc_ws, forward_V, forward_E, degree, n, mF, graph_id);
    }
    return status;
}

} // namespace gpu_easygraph
