#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "buffer_cache.h"
#include "device_graph_cache.h"
#include "err.h"
#include "projection.cuh"

namespace gpu_easygraph {
namespace {

enum class EgoMetric {
    EffectiveSize,
    Constraint,
    Hierarchy,
};

struct EgoEdgeWorkspace {
    PersistentDeviceBuffer d_degree;
    PersistentDeviceBuffer d_mutual;
    PersistentDeviceBuffer d_sum_scale;
    PersistentDeviceBuffer d_max_scale;
    PersistentDeviceBuffer d_common_product;
    PersistentDeviceBuffer d_indirect;
    PersistentDeviceBuffer d_aux;
    PersistentDeviceBuffer d_result;
    PersistentDeviceBuffer d_lower_edge_index;
    PersistentDeviceBuffer d_upper_edge_index;
    PersistentDeviceBuffer d_selected_nodes;
    PersistentDeviceBuffer d_mapping_error;
    PersistentPinnedBuffer h_result;
    KernelEvents events;

    std::uint64_t graph_id = 0;
    const int* host_V = nullptr;
    const int* host_E = nullptr;
    const int* host_forward_V = nullptr;
    const int* host_forward_E = nullptr;
    const int* host_lower_V = nullptr;
    const int* host_lower_E = nullptr;
    const int* host_upper_V = nullptr;
    const int* host_upper_E = nullptr;
    int num_nodes = -1;
    int num_entries = -1;
    int num_undirected_edges = -1;
    int device_id = -1;
    bool statistics_ready = false;
    bool incidence_index_ready = false;

    void reset() {
        d_degree.reset();
        d_mutual.reset();
        d_sum_scale.reset();
        d_max_scale.reset();
        d_common_product.reset();
        d_indirect.reset();
        d_aux.reset();
        d_result.reset();
        d_lower_edge_index.reset();
        d_upper_edge_index.reset();
        d_selected_nodes.reset();
        d_mapping_error.reset();
        h_result.reset();
        graph_id = 0;
        host_V = nullptr;
        host_E = nullptr;
        host_forward_V = nullptr;
        host_forward_E = nullptr;
        host_lower_V = nullptr;
        host_lower_E = nullptr;
        host_upper_V = nullptr;
        host_upper_E = nullptr;
        num_nodes = -1;
        num_entries = -1;
        num_undirected_edges = -1;
        statistics_ready = false;
        incidence_index_ready = false;
    }

    bool matches(
        std::uint64_t candidate_graph_id,
        const int* candidate_V,
        const int* candidate_E,
        const int* candidate_forward_V,
        const int* candidate_forward_E,
        int candidate_num_nodes,
        int candidate_num_entries,
        int candidate_num_undirected_edges,
        int candidate_device
    ) const {
        return statistics_ready && candidate_graph_id != 0 &&
            graph_id == candidate_graph_id &&
            host_V == candidate_V &&
            host_E == candidate_E &&
            host_forward_V == candidate_forward_V &&
            host_forward_E == candidate_forward_E &&
            num_nodes == candidate_num_nodes &&
            num_entries == candidate_num_entries &&
            num_undirected_edges == candidate_num_undirected_edges &&
            device_id == candidate_device;
    }

    bool incidence_matches(
        const int* candidate_lower_V,
        const int* candidate_lower_E,
        const int* candidate_upper_V,
        const int* candidate_upper_E
    ) const {
        return incidence_index_ready &&
            host_lower_V == candidate_lower_V &&
            host_lower_E == candidate_lower_E &&
            host_upper_V == candidate_upper_V &&
            host_upper_E == candidate_upper_E;
    }
};

static thread_local EgoEdgeWorkspace g_ego_workspace;

static int status_from_cuda(cudaError_t status) {
    if (status == cudaSuccess) return EG_GPU_SUCC;
    if (status == cudaErrorMemoryAllocation) {
        return EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
    }
    return EG_GPU_DEVICE_ERR;
}

static int ensure_buffer(PersistentDeviceBuffer& buffer, std::size_t bytes) {
    return buffer.ensure_bytes(std::max<std::size_t>(bytes, 1));
}

__device__ __forceinline__ bool row_contains_sorted(
    const int* __restrict__ offsets,
    const int* __restrict__ indices,
    int row,
    int target
) {
    int lo = offsets[row];
    int hi = offsets[row + 1] - 1;
    while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int value = indices[mid];
        if (value == target) return true;
        if (value < target) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return false;
}

__global__ void initialize_edge_statistics(
    const int* __restrict__ offsets,
    const int* __restrict__ indices,
    const int* __restrict__ forward_offsets,
    const int* __restrict__ forward_indices,
    std::uint8_t* __restrict__ mutual,
    int* __restrict__ sum_scale,
    int* __restrict__ max_scale,
    int num_nodes
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (unsigned u = tid; u < static_cast<unsigned>(num_nodes); u += stride) {
        for (int edge = forward_offsets[u];
             edge < forward_offsets[u + 1];
             ++edge) {
            const int v = forward_indices[edge];
            const int value =
                static_cast<int>(row_contains_sorted(offsets, indices, u, v)) +
                static_cast<int>(row_contains_sorted(offsets, indices, v, u));
            mutual[edge] = static_cast<std::uint8_t>(value);
            atomicAdd(sum_scale + u, value);
            atomicAdd(sum_scale + v, value);
            atomicMax(max_scale + u, value);
            atomicMax(max_scale + v, value);
        }
    }
}

__global__ void accumulate_triangle_statistics(
    const int* __restrict__ forward_offsets,
    const int* __restrict__ forward_indices,
    const std::uint8_t* __restrict__ mutual,
    const int* __restrict__ sum_scale,
    unsigned long long* __restrict__ common_product,
    double* __restrict__ indirect,
    int num_nodes
) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = global_thread >> 5;
    const int warp_count = (blockDim.x * gridDim.x) >> 5;
    if (warp_count <= 0) return;

    // CSR offsets fit int, the last lane or the next stride may not.
    for (unsigned u = warp_id; u < static_cast<unsigned>(num_nodes); u += warp_count) {
        for (unsigned uv = static_cast<unsigned>(forward_offsets[u]) + lane;
             uv < static_cast<unsigned>(forward_offsets[u + 1]);
             uv += 32) {
            const int v = forward_indices[uv];
            int uw = forward_offsets[u];
            int vw = forward_offsets[v];
            const int uw_end = forward_offsets[u + 1];
            const int vw_end = forward_offsets[v + 1];
            const int mutual_uv = static_cast<int>(mutual[uv]);

            while (uw < uw_end && vw < vw_end) {
                const int u_neighbor = forward_indices[uw];
                const int v_neighbor = forward_indices[vw];
                if (u_neighbor == v_neighbor) {
                    const int w = u_neighbor;
                    const int mutual_uw = static_cast<int>(mutual[uw]);
                    const int mutual_vw = static_cast<int>(mutual[vw]);

                    atomicAdd(
                        common_product + uv,
                        static_cast<unsigned long long>(mutual_uw * mutual_vw));
                    atomicAdd(
                        common_product + uw,
                        static_cast<unsigned long long>(mutual_uv * mutual_vw));
                    atomicAdd(
                        common_product + vw,
                        static_cast<unsigned long long>(mutual_uv * mutual_uw));

                    if (sum_scale[w] > 0) {
                        atomicAdd(
                            indirect + uv,
                            static_cast<double>(mutual_uw * mutual_vw) /
                                static_cast<double>(sum_scale[w]));
                    }
                    if (sum_scale[v] > 0) {
                        atomicAdd(
                            indirect + uw,
                            static_cast<double>(mutual_uv * mutual_vw) /
                                static_cast<double>(sum_scale[v]));
                    }
                    if (sum_scale[u] > 0) {
                        atomicAdd(
                            indirect + vw,
                            static_cast<double>(mutual_uv * mutual_uw) /
                                static_cast<double>(sum_scale[u]));
                    }
                    ++uw;
                    ++vw;
                } else if (u_neighbor < v_neighbor) {
                    ++uw;
                } else {
                    ++vw;
                }
            }
        }
    }
}

using projection::warp_sum;
using projection::size_numerator;

__device__ __forceinline__ bool projection_rank_less(
    int source,
    int target,
    const int* __restrict__ degree
) {
    return degree[source] < degree[target] ||
        (degree[source] == degree[target] && source < target);
}

__device__ __forceinline__ int find_forward_edge(
    const int* __restrict__ offsets,
    const int* __restrict__ indices,
    const int* __restrict__ degree,
    int first,
    int second
) {
    const bool first_is_source = projection_rank_less(first, second, degree);
    const int source = first_is_source ? first : second;
    const int target = first_is_source ? second : first;
    int lo = offsets[source];
    int hi = offsets[source + 1] - 1;
    while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int value = indices[mid];
        if (value == target) return mid;
        if (value < target) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return -1;
}

__global__ void index_projection_incidence(
    const int* __restrict__ incidence_offsets,
    const int* __restrict__ incidence_indices,
    const int* __restrict__ forward_offsets,
    const int* __restrict__ forward_indices,
    const int* __restrict__ degree,
    int* __restrict__ forward_edge_index,
    int* __restrict__ mapping_error,
    int num_nodes
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (unsigned u = tid; u < static_cast<unsigned>(num_nodes); u += stride) {
        for (int edge = incidence_offsets[u];
             edge < incidence_offsets[u + 1];
             ++edge) {
            const int mapped = find_forward_edge(
                forward_offsets,
                forward_indices,
                degree,
                u,
                incidence_indices[edge]);
            forward_edge_index[edge] = mapped;
            if (mapped < 0) atomicExch(mapping_error, 1);
        }
    }
}

__global__ void reduce_selected_effective_size(
    const int* __restrict__ lower_offsets,
    const int* __restrict__ lower_indices,
    const int* __restrict__ lower_edge_index,
    const int* __restrict__ upper_offsets,
    const int* __restrict__ upper_indices,
    const int* __restrict__ upper_edge_index,
    const int* __restrict__ selected_nodes,
    const int* __restrict__ degree,
    const int* __restrict__ sum_scale,
    const int* __restrict__ max_scale,
    const unsigned long long* __restrict__ common_product,
    double* __restrict__ result,
    int selected_count
) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = global_thread >> 5;
    const int warp_count = (blockDim.x * gridDim.x) >> 5;
    if (warp_count <= 0) return;

    for (unsigned selected = warp_id;
         selected < static_cast<unsigned>(selected_count);
         selected += warp_count) {
        const int u = selected_nodes[selected];
        double local = 0.0;
        for (unsigned edge = static_cast<unsigned>(lower_offsets[u]) + lane;
             edge < static_cast<unsigned>(lower_offsets[u + 1]);
             edge += 32) {
            local += size_numerator(
                sum_scale[u], max_scale[lower_indices[edge]],
                common_product[lower_edge_index[edge]]);
        }
        for (unsigned edge = static_cast<unsigned>(upper_offsets[u]) + lane;
             edge < static_cast<unsigned>(upper_offsets[u + 1]);
             edge += 32) {
            local += size_numerator(
                sum_scale[u], max_scale[upper_indices[edge]],
                common_product[upper_edge_index[edge]]);
        }
        local = warp_sum(local);
        if (lane == 0) {
            result[selected] = degree[u] == 0 ? nan("") : local / (2.0 * sum_scale[u]);
        }
    }
}

__global__ void reduce_selected_constraint(
    const int* __restrict__ lower_offsets,
    const int* __restrict__ lower_edge_index,
    const int* __restrict__ upper_offsets,
    const int* __restrict__ upper_edge_index,
    const int* __restrict__ selected_nodes,
    const int* __restrict__ degree,
    const std::uint8_t* __restrict__ mutual,
    const int* __restrict__ sum_scale,
    const double* __restrict__ indirect,
    bool hierarchy,
    double* __restrict__ result,
    int selected_count
) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = global_thread >> 5;
    const int warp_count = (blockDim.x * gridDim.x) >> 5;
    if (warp_count <= 0) return;

    for (unsigned selected = warp_id;
         selected < static_cast<unsigned>(selected_count);
         selected += warp_count) {
        const int u = selected_nodes[selected];
        double total = 0.0, weighted_log = 0.0;
        // Each requested row is independent, including repeated vertices.
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int* offsets = side ? upper_offsets : lower_offsets;
            const int* indices = side ? upper_edge_index : lower_edge_index;
            const unsigned begin = offsets[u], end = offsets[u + 1];
            for (unsigned edge = begin + lane; edge < end; edge += 32) {
                const int k = indices[edge];
                const double w = projection::weight(mutual[k], indirect[k]);
                total += w;
                if (hierarchy) weighted_log += projection::entropy_term(w);
            }
        }
        total = warp_sum(total);
        if (hierarchy) weighted_log = warp_sum(weighted_log);
        if (lane != 0) continue;
        result[selected] = hierarchy
            ? projection::hierarchy(total, weighted_log, degree[u])
            : projection::constraint(total, sum_scale[u]);
    }
}

__global__ void reduce_effective_size(
    const int* __restrict__ forward_offsets,
    const int* __restrict__ forward_indices,
    const int* __restrict__ sum_scale,
    const int* __restrict__ max_scale,
    const unsigned long long* __restrict__ common_product,
    double* __restrict__ result,
    int num_nodes
) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = global_thread >> 5;
    const int warp_count = (blockDim.x * gridDim.x) >> 5;
    if (warp_count <= 0) return;

    for (unsigned u = warp_id; u < static_cast<unsigned>(num_nodes); u += warp_count) {
        double local_u = 0.0;
        for (unsigned edge = static_cast<unsigned>(forward_offsets[u]) + lane;
             edge < static_cast<unsigned>(forward_offsets[u + 1]);
             edge += 32) {
            const int v = forward_indices[edge];
            const auto common = common_product[edge];
            const double term_u = size_numerator(sum_scale[u], max_scale[v], common);
            const double term_v = size_numerator(sum_scale[v], max_scale[u], common);
            local_u += term_u;
            atomicAdd(result + v, term_v);
        }
        local_u = warp_sum(local_u);
        if (lane == 0 && local_u != 0.0) {
            atomicAdd(result + u, local_u);
        }
    }
}

__global__ void reduce_constraint(
    const int* __restrict__ forward_offsets,
    const int* __restrict__ forward_indices,
    const std::uint8_t* __restrict__ mutual,
    const double* __restrict__ indirect,
    double* __restrict__ sums,
    double* __restrict__ logs,
    int num_nodes
) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned stride = (blockDim.x * gridDim.x) >> 5;
    for (unsigned u = warp; u < static_cast<unsigned>(num_nodes); u += stride) {
        const unsigned begin = forward_offsets[u], end = forward_offsets[u + 1];
        double sum = 0.0, log_sum = 0.0;
        for (unsigned edge = begin + lane; edge < end; edge += 32) {
            const int v = forward_indices[edge];
            const double w = projection::weight(mutual[edge], indirect[edge]);
            sum += w;
            atomicAdd(sums + v, w);
            if (logs) {
                const double term = projection::entropy_term(w);
                log_sum += term;
                if (term != 0.0) atomicAdd(logs + v, term);
            }
        }
        sum = warp_sum(sum);
        if (logs) log_sum = warp_sum(log_sum);
        if (lane == 0) {
            if (sum != 0.0) atomicAdd(sums + u, sum);
            if (logs && log_sum != 0.0) atomicAdd(logs + u, log_sum);
        }
    }
}

__global__ void finalize_result(
    const int* __restrict__ degree,
    const int* __restrict__ sum_scale,
    const double* __restrict__ logs,
    double* __restrict__ result,
    int num_nodes,
    int metric
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (unsigned u = tid; u < static_cast<unsigned>(num_nodes); u += stride) {
        if (metric == static_cast<int>(EgoMetric::Hierarchy)) {
            result[u] = projection::hierarchy(result[u], logs[u], degree[u]);
        } else if (metric == static_cast<int>(EgoMetric::Constraint)) {
            result[u] = projection::constraint(result[u], sum_scale[u]);
        } else if (degree[u] == 0) {
            result[u] = nan("");
        } else if (metric == static_cast<int>(EgoMetric::EffectiveSize)) {
            result[u] /= 2.0 * sum_scale[u];
        }
    }
}

static int run_ego_metric(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    EgoMetric metric,
    std::vector<double>& result,
    double* kernel_seconds,
    const std::vector<int>* lower_V,
    const std::vector<int>* lower_E,
    const std::vector<int>* upper_V,
    const std::vector<int>* upper_E,
    const std::vector<int>* selected_nodes
) {
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
    if (V.empty() || forward_V.empty()) return EG_GPU_DEVICE_ERR;

    const std::size_t n_size = V.size() - 1;
    if (n_size > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        E.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        forward_E.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        forward_V.size() != V.size() ||
        degree.size() != n_size ||
        V.back() != static_cast<int>(E.size()) ||
        forward_V.back() != static_cast<int>(forward_E.size())) {
        return EG_GPU_DEVICE_ERR;
    }

    const int num_nodes = static_cast<int>(n_size);
    const int num_entries = static_cast<int>(E.size());
    const int num_undirected_edges = static_cast<int>(forward_E.size());
    const bool selected_mode = selected_nodes != nullptr;
    if (selected_mode) {
        if (lower_V == nullptr || lower_E == nullptr ||
            upper_V == nullptr || upper_E == nullptr ||
            lower_V->size() != V.size() || upper_V->size() != V.size() ||
            lower_E->size() != forward_E.size() ||
            upper_E->size() != forward_E.size() ||
            lower_V->empty() || upper_V->empty() ||
            lower_V->front() != 0 || upper_V->front() != 0 ||
            lower_V->back() != num_undirected_edges ||
            upper_V->back() != num_undirected_edges ||
            selected_nodes->size() >
                static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return EG_GPU_DEVICE_ERR;
        }
        for (std::size_t i = 0; i < selected_nodes->size(); ++i) {
            if ((*selected_nodes)[i] < 0 ||
                (*selected_nodes)[i] >= num_nodes) {
                return EG_GPU_DEVICE_ERR;
            }
        }
        if (selected_nodes->empty()) {
            result.clear();
            return EG_GPU_SUCC;
        }
    }
    if (num_undirected_edges == 0) {
        const std::size_t output_size = selected_mode
            ? selected_nodes->size()
            : static_cast<std::size_t>(num_nodes);
        result.assign(
            output_size,
            metric == EgoMetric::Hierarchy
                ? 0.0
                : std::numeric_limits<double>::quiet_NaN());
        return EG_GPU_SUCC;
    }
    int device_id = -1;
    int rc = status_from_cuda(cudaGetDevice(&device_id));
    if (rc != EG_GPU_SUCC) return rc;

    EgoEdgeWorkspace& ws = g_ego_workspace;
    const bool cache_hit = ws.matches(
        graph_id,
        V.data(),
        E.data(),
        forward_V.data(),
        forward_E.data(),
        num_nodes,
        num_entries,
        num_undirected_edges,
        device_id);
    if (!cache_hit) {
        ws.reset();
        ws.graph_id = graph_id;
        ws.host_V = V.data();
        ws.host_E = E.data();
        ws.host_forward_V = forward_V.data();
        ws.host_forward_E = forward_E.data();
        ws.num_nodes = num_nodes;
        ws.num_entries = num_entries;
        ws.num_undirected_edges = num_undirected_edges;
        ws.device_id = device_id;
    }

    // Native clients may enter without an outer graph call. Key both
    // registries by the same immutable identity, including nested calls.
    DeviceCsrCacheScope scope(graph_id);
    const bool incidence_cache_hit = selected_mode && ws.incidence_matches(
        lower_V->data(), lower_E->data(), upper_V->data(), upper_E->data());
    DeviceCsrView directed_view;
    DeviceCsrView forward_view;
    DeviceCsrView lower_view;
    DeviceCsrView upper_view;
    if (!cache_hit) {
        rc = acquire_device_csr(
            V.data(), E.data(), nullptr, num_nodes, num_entries, false,
            &directed_view);
        if (rc != EG_GPU_SUCC) return rc;
    }
    if (!incidence_cache_hit) {
        rc = acquire_device_csr(
            forward_V.data(), forward_E.data(), nullptr, num_nodes,
            num_undirected_edges, false, &forward_view);
        if (rc != EG_GPU_SUCC) return rc;
    }
    if (selected_mode) {
        rc = acquire_device_csr(
            lower_V->data(), lower_E->data(), nullptr, num_nodes,
            num_undirected_edges, false, &lower_view);
        if (rc != EG_GPU_SUCC) return rc;
        rc = acquire_device_csr(
            upper_V->data(), upper_E->data(), nullptr, num_nodes,
            num_undirected_edges, false, &upper_view);
        if (rc != EG_GPU_SUCC) return rc;
    }

    const std::size_t node_int_bytes =
        static_cast<std::size_t>(num_nodes) * sizeof(int);
    const std::size_t node_double_bytes =
        static_cast<std::size_t>(num_nodes) * sizeof(double);
    const std::size_t edge_byte_bytes =
        static_cast<std::size_t>(num_undirected_edges) *
        sizeof(std::uint8_t);
    const std::size_t edge_u64_bytes =
        static_cast<std::size_t>(num_undirected_edges) *
        sizeof(unsigned long long);
    const std::size_t edge_double_bytes =
        static_cast<std::size_t>(num_undirected_edges) * sizeof(double);

    const int selected_count = selected_mode
        ? static_cast<int>(selected_nodes->size())
        : num_nodes;
    const std::size_t output_bytes =
        static_cast<std::size_t>(selected_count) * sizeof(double);
    for (const int status : {
             ensure_buffer(ws.d_degree, node_int_bytes),
             ensure_buffer(ws.d_mutual, edge_byte_bytes),
             ensure_buffer(ws.d_sum_scale, node_int_bytes),
             ensure_buffer(ws.d_max_scale, node_int_bytes),
             ensure_buffer(ws.d_common_product, edge_u64_bytes),
             ensure_buffer(ws.d_indirect, edge_double_bytes),
             ensure_buffer(ws.d_result, output_bytes)}) {
        if (status != EG_GPU_SUCC) return status;
    }
    if (!selected_mode && metric == EgoMetric::Hierarchy) {
        rc = ensure_buffer(ws.d_aux, node_double_bytes);
        if (rc != EG_GPU_SUCC) return rc;
    }
    const std::size_t selected_int_bytes =
        static_cast<std::size_t>(selected_count) * sizeof(int);
    if (selected_mode) {
        for (const int status : {
                 ensure_buffer(
                     ws.d_lower_edge_index,
                     static_cast<std::size_t>(num_undirected_edges) *
                         sizeof(int)),
                 ensure_buffer(
                     ws.d_upper_edge_index,
                     static_cast<std::size_t>(num_undirected_edges) *
                         sizeof(int)),
                 ensure_buffer(ws.d_selected_nodes, selected_int_bytes),
                 ensure_buffer(ws.d_mapping_error, sizeof(int))}) {
            if (status != EG_GPU_SUCC) return status;
        }
        rc = status_from_cuda(cudaMemcpy(
            ws.d_selected_nodes.data(),
            selected_nodes->data(),
            selected_int_bytes,
            cudaMemcpyHostToDevice));
        if (rc != EG_GPU_SUCC) return rc;
    }

    if (!cache_hit) {
        rc = status_from_cuda(cudaMemcpy(
            ws.d_degree.data(),
            degree.data(),
            node_int_bytes,
            cudaMemcpyHostToDevice));
        if (rc != EG_GPU_SUCC) return rc;
    }

    rc = status_from_cuda(ws.events.prepare());
    if (rc != EG_GPU_SUCC) return rc;
    const auto start = ws.events.start_event, stop = ws.events.stop_event;
    auto fail = [&](cudaError_t status) {
        ws.statistics_ready = false;
        return status_from_cuda(status);
    };

    cudaError_t status = cudaEventRecord(start, 0);
    if (status != cudaSuccess) return fail(status);

    const int block = 256;
    const int node_grid = static_cast<int>(
        std::min<std::size_t>(65535, (n_size + block - 1) / block));
    const long long requested_warp_grid =
        (static_cast<long long>(num_nodes) * 32LL + block - 1) / block;
    const int warp_grid = static_cast<int>(
        std::max(1LL, std::min(65535LL, requested_warp_grid)));

    if (!cache_hit) {
        status = cudaMemset(
            ws.d_sum_scale.data(), 0, node_int_bytes);
        if (status != cudaSuccess) return fail(status);
        status = cudaMemset(ws.d_max_scale.data(), 0, node_int_bytes);
        if (status != cudaSuccess) return fail(status);
        status = cudaMemset(
            ws.d_common_product.data(), 0, edge_u64_bytes);
        if (status != cudaSuccess) return fail(status);
        status = cudaMemset(ws.d_indirect.data(), 0, edge_double_bytes);
        if (status != cudaSuccess) return fail(status);

        initialize_edge_statistics<<<node_grid, block>>>(
            directed_view.d_V,
            directed_view.d_E,
            forward_view.d_V,
            forward_view.d_E,
            ws.d_mutual.as<std::uint8_t>(),
            ws.d_sum_scale.as<int>(),
            ws.d_max_scale.as<int>(),
            num_nodes);
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);

        accumulate_triangle_statistics<<<warp_grid, block>>>(
            forward_view.d_V,
            forward_view.d_E,
            ws.d_mutual.as<std::uint8_t>(),
            ws.d_sum_scale.as<int>(),
            ws.d_common_product.as<unsigned long long>(),
            ws.d_indirect.as<double>(),
            num_nodes);
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);
    }

    if (selected_mode && !incidence_cache_hit) {
        ws.incidence_index_ready = false;
        status = cudaMemset(ws.d_mapping_error.data(), 0, sizeof(int));
        if (status != cudaSuccess) return fail(status);
        index_projection_incidence<<<node_grid, block>>>(
            lower_view.d_V,
            lower_view.d_E,
            forward_view.d_V,
            forward_view.d_E,
            ws.d_degree.as<int>(),
            ws.d_lower_edge_index.as<int>(),
            ws.d_mapping_error.as<int>(),
            num_nodes);
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);
        index_projection_incidence<<<node_grid, block>>>(
            upper_view.d_V,
            upper_view.d_E,
            forward_view.d_V,
            forward_view.d_E,
            ws.d_degree.as<int>(),
            ws.d_upper_edge_index.as<int>(),
            ws.d_mapping_error.as<int>(),
            num_nodes);
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);
        int mapping_error = 0;
        status = cudaMemcpy(
            &mapping_error,
            ws.d_mapping_error.data(),
            sizeof(int),
            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return fail(status);
        if (mapping_error != 0) return EG_GPU_DEVICE_ERR;
    }

    if (selected_mode) {
        const long long requested_selected_warp_grid =
            (static_cast<long long>(selected_count) * 32LL + block - 1) /
            block;
        const int selected_warp_grid = static_cast<int>(
            std::max(
                1LL,
                std::min(65535LL, requested_selected_warp_grid)));
        if (metric == EgoMetric::EffectiveSize) {
            reduce_selected_effective_size<<<selected_warp_grid, block>>>(
                lower_view.d_V,
                lower_view.d_E,
                ws.d_lower_edge_index.as<int>(),
                upper_view.d_V,
                upper_view.d_E,
                ws.d_upper_edge_index.as<int>(),
                ws.d_selected_nodes.as<int>(),
                ws.d_degree.as<int>(),
                ws.d_sum_scale.as<int>(),
                ws.d_max_scale.as<int>(),
                ws.d_common_product.as<unsigned long long>(),
                ws.d_result.as<double>(),
                selected_count);
        } else {
            reduce_selected_constraint<<<selected_warp_grid, block>>>(
                lower_view.d_V,
                ws.d_lower_edge_index.as<int>(),
                upper_view.d_V,
                ws.d_upper_edge_index.as<int>(),
                ws.d_selected_nodes.as<int>(),
                ws.d_degree.as<int>(),
                ws.d_mutual.as<std::uint8_t>(),
                ws.d_sum_scale.as<int>(),
                ws.d_indirect.as<double>(),
                metric == EgoMetric::Hierarchy,
                ws.d_result.as<double>(),
                selected_count);
        }
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);
    } else {
        status = cudaMemset(ws.d_result.data(), 0, node_double_bytes);
        if (status != cudaSuccess) return fail(status);

        if (metric == EgoMetric::EffectiveSize) {
            reduce_effective_size<<<warp_grid, block>>>(
                forward_view.d_V,
                forward_view.d_E,
                ws.d_sum_scale.as<int>(),
                ws.d_max_scale.as<int>(),
                ws.d_common_product.as<unsigned long long>(),
                ws.d_result.as<double>(),
                num_nodes);
        } else {
            if (metric == EgoMetric::Hierarchy) {
                status = cudaMemset(ws.d_aux.data(), 0, node_double_bytes);
                if (status != cudaSuccess) return fail(status);
            }
            reduce_constraint<<<warp_grid, block>>>(
                forward_view.d_V,
                forward_view.d_E,
                ws.d_mutual.as<std::uint8_t>(),
                ws.d_indirect.as<double>(),
                ws.d_result.as<double>(),
                metric == EgoMetric::Hierarchy ? ws.d_aux.as<double>() : nullptr,
                num_nodes);
        }
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);

        finalize_result<<<node_grid, block>>>(
            ws.d_degree.as<int>(),
            ws.d_sum_scale.as<int>(),
            metric == EgoMetric::Hierarchy ? ws.d_aux.as<double>() : nullptr,
            ws.d_result.as<double>(),
            num_nodes,
            static_cast<int>(metric));
        status = cudaGetLastError();
        if (status != cudaSuccess) return fail(status);
    }

    status = cudaEventRecord(stop, 0);
    if (status != cudaSuccess) return fail(status);
    status = cudaEventSynchronize(stop);
    if (status != cudaSuccess) return fail(status);

    float elapsed_ms = 0.0f;
    status = cudaEventElapsedTime(&elapsed_ms, start, stop);
    if (status != cudaSuccess) return fail(status);
    if (kernel_seconds != nullptr) {
        *kernel_seconds = static_cast<double>(elapsed_ms) * 1e-3;
    }
    if (!cache_hit) ws.statistics_ready = true;
    if (selected_mode && !incidence_cache_hit) {
        ws.host_lower_V = lower_V->data();
        ws.host_lower_E = lower_E->data();
        ws.host_upper_V = upper_V->data();
        ws.host_upper_E = upper_E->data();
        ws.incidence_index_ready = true;
    }

    const std::size_t output_size = static_cast<std::size_t>(selected_count);
    const void* device_result = ws.d_result.data();
    result.resize(output_size);
    const int pinned_rc = ws.h_result.ensure_bytes(output_bytes);
    if (pinned_rc == EG_GPU_SUCC) {
        status = cudaMemcpy(
            ws.h_result.data(),
            device_result,
            output_bytes,
            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return status_from_cuda(status);
        std::copy(
            ws.h_result.as<double>(),
            ws.h_result.as<double>() + output_size,
            result.begin());
    } else {
        status = cudaMemcpy(
            result.data(),
            device_result,
            output_bytes,
            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return status_from_cuda(status);
    }
    return EG_GPU_SUCC;
}

} // namespace

int effective_size_ego_edge_statistics(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    std::vector<double>& result,
    double* kernel_seconds
) {
    return run_ego_metric(
        V, E, forward_V, forward_E, degree, graph_id,
        EgoMetric::EffectiveSize, result, kernel_seconds,
        nullptr, nullptr, nullptr, nullptr, nullptr);
}

int constraint_ego_edge_statistics(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    std::vector<double>& result,
    double* kernel_seconds
) {
    return run_ego_metric(
        V, E, forward_V, forward_E, degree, graph_id,
        EgoMetric::Constraint, result, kernel_seconds,
        nullptr, nullptr, nullptr, nullptr, nullptr);
}

int hierarchy_ego_edge_statistics(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    std::vector<double>& result,
    double* kernel_seconds
) {
    return run_ego_metric(
        V, E, forward_V, forward_E, degree, graph_id,
        EgoMetric::Hierarchy, result, kernel_seconds,
        nullptr, nullptr, nullptr, nullptr, nullptr);
}

int effective_size_ego_edge_statistics_subset(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& lower_V,
    const std::vector<int>& lower_E,
    const std::vector<int>& upper_V,
    const std::vector<int>& upper_E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    const std::vector<int>& selected_nodes,
    std::vector<double>& result,
    double* kernel_seconds
) {
    return run_ego_metric(
        V, E, forward_V, forward_E, degree, graph_id,
        EgoMetric::EffectiveSize, result, kernel_seconds,
        &lower_V, &lower_E, &upper_V, &upper_E, &selected_nodes);
}

int constraint_ego_edge_statistics_subset(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& lower_V,
    const std::vector<int>& lower_E,
    const std::vector<int>& upper_V,
    const std::vector<int>& upper_E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    const std::vector<int>& selected_nodes,
    std::vector<double>& result,
    double* kernel_seconds
) {
    return run_ego_metric(
        V, E, forward_V, forward_E, degree, graph_id,
        EgoMetric::Constraint, result, kernel_seconds,
        &lower_V, &lower_E, &upper_V, &upper_E, &selected_nodes);
}

int hierarchy_ego_edge_statistics_subset(
    const std::vector<int>& V,
    const std::vector<int>& E,
    const std::vector<int>& lower_V,
    const std::vector<int>& lower_E,
    const std::vector<int>& upper_V,
    const std::vector<int>& upper_E,
    const std::vector<int>& forward_V,
    const std::vector<int>& forward_E,
    const std::vector<int>& degree,
    std::uint64_t graph_id,
    const std::vector<int>& selected_nodes,
    std::vector<double>& result,
    double* kernel_seconds
) {
    return run_ego_metric(
        V, E, forward_V, forward_E, degree, graph_id,
        EgoMetric::Hierarchy, result, kernel_seconds,
        &lower_V, &lower_E, &upper_V, &upper_E, &selected_nodes);
}

} // namespace gpu_easygraph
