#include "partitioned/structural_holes_partitioned.cuh"
#include "structural_holes/projection.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gpu_easygraph {
namespace partitioned {
namespace {

template <bool all>
__global__ void evaluate_ego_kernel(
    const int* __restrict__ offsets,
    const std::uint8_t* __restrict__ mutual,
    const std::uint8_t* __restrict__ neighbor_max_scale,
    const std::uint64_t* __restrict__ common_product,
    const double* __restrict__ indirect,
    const int* __restrict__ degree,
    const int* __restrict__ sum_scale,
    const int* __restrict__ selected_nodes,
    std::size_t selected_count,
    EgoMetric metric,
    double* __restrict__ result) {
    const int lane = threadIdx.x & 31;
    const std::size_t global_thread =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t warp = global_thread >> 5U;
    const std::size_t warp_count =
        (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5U;
    for (std::size_t selected = warp; selected < selected_count;
         selected += warp_count) {
        const unsigned node = selected_nodes[selected];
        const int count = degree[node], scale = sum_scale[node];
        const bool size = all || metric == EgoMetric::EffectiveSize ||
                          metric == EgoMetric::Efficiency;
        const bool constraint = all || !size;
        const bool hierarchy = all || metric == EgoMetric::Hierarchy;
        double effective = 0.0, total = 0.0, logs = 0.0;
        // The last lane and the final +32 may pass INT_MAX.
        const unsigned begin = offsets[node], end = offsets[node + 1];
        for (unsigned edge = begin + lane; edge < end; edge += 32) {
            if (size) {
                effective += projection::size_numerator(
                    scale, neighbor_max_scale[edge], common_product[edge]);
            }
            if (constraint) {
                const double w = projection::weight(mutual[edge], indirect[edge]);
                total += w;
                if (hierarchy) logs += projection::entropy_term(w);
            }
        }
        if (size) effective = projection::warp_sum(effective);
        if (constraint) total = projection::warp_sum(total);
        if (hierarchy) logs = projection::warp_sum(logs);
        if (lane != 0) continue;
        if (size) {
            effective = count ? effective / (2.0 * scale) : nan("");
            result[selected] = metric == EgoMetric::Efficiency ? effective / scale : effective;
            if (all) result[selected_count + selected] = effective / scale;
        }
        if (all || metric == EgoMetric::Constraint)
            result[(all ? 2 * selected_count : 0) + selected] =
                projection::constraint(total, scale);
        if (hierarchy)
            result[(all ? 3 * selected_count : 0) + selected] =
                projection::hierarchy(total, logs, count);
    }
}

void check_launch(const char* operation) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

}  // namespace

void evaluate_partitioned_ego_metric(
    const int* offsets,
    const std::uint8_t* mutual,
    const std::uint8_t* neighbor_max_scale,
    const std::uint64_t* common_product,
    const double* indirect,
    const int* degree,
    const int* sum_scale,
    const int* selected_nodes,
    std::size_t selected_count,
    std::size_t owned_vertex_count,
    EgoMetric metric,
    double* result,
    cudaStream_t stream) {
    if (selected_count == 0U) return;
    if (!offsets || !degree || !sum_scale || !selected_nodes || !result) {
        throw std::invalid_argument("invalid partitioned ego kernel state");
    }
    (void)owned_vertex_count;
    const int metric_value = static_cast<int>(metric);
    if (metric_value < static_cast<int>(EgoMetric::EffectiveSize) ||
        metric_value > static_cast<int>(EgoMetric::Hierarchy)) {
        throw std::invalid_argument("unknown partitioned ego metric");
    }
    const auto blocks = std::min<std::size_t>(65535, 1 + (selected_count - 1) / 8);
    evaluate_ego_kernel<false><<<blocks, 256, 0, stream>>>(
        offsets, mutual, neighbor_max_scale, common_product, indirect,
        degree, sum_scale, selected_nodes, selected_count, metric, result);
    check_launch("partitioned structural-hole reduction");
}

void evaluate_partitioned_ego_metrics(
    const int* offsets,
    const std::uint8_t* mutual,
    const std::uint8_t* neighbor_max_scale,
    const std::uint64_t* common_product,
    const double* indirect,
    const int* degree,
    const int* sum_scale,
    const int* selected_nodes,
    std::size_t selected_count,
    std::size_t owned_vertex_count,
    double* result,
    cudaStream_t stream) {
    if (selected_count == 0U) return;
    if (!offsets || !degree || !sum_scale || !selected_nodes || !result) {
        throw std::invalid_argument("invalid partitioned ego fused kernel state");
    }
    (void)owned_vertex_count;
    const auto blocks = std::min<std::size_t>(65535, 1 + (selected_count - 1) / 8);
    evaluate_ego_kernel<true><<<blocks, 256, 0, stream>>>(
        offsets, mutual, neighbor_max_scale, common_product, indirect,
        degree, sum_scale, selected_nodes, selected_count, EgoMetric::EffectiveSize, result);
    check_launch("partitioned structural-hole fused reduction");
}

}  // namespace partitioned
}  // namespace gpu_easygraph
