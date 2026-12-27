#include <climits>
#include <cstddef>
#include <vector>

#include "basic/cluster.cuh"
#include "common.h"

namespace gpu_easygraph {

static int clustering_impl(
    const std::vector<int>& V, const std::vector<int>& E, bool directed,
    ClusteringOutput CC, double* kernel_seconds
) {
    if (directed || V.size() > static_cast<std::size_t>(INT_MAX) + 1 || E.size() > INT_MAX) {
        if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
        return EG_UNSUPPORTED_GRAPH;
    }
    const int n = V.empty() ? 0 : static_cast<int>(V.size() - 1);
    return cuda_clustering_into(V.data(), E.data(), n, static_cast<int>(E.size()),
                                CC, kernel_seconds);
}

static int clustering_forward_impl(
    const std::vector<int>& forward_V, const std::vector<int>& forward_E,
    const std::vector<int>& degree, ClusteringOutput CC, double* kernel_seconds
) {
    if (forward_V.empty() || degree.size() != forward_V.size() - 1 ||
        degree.size() > INT_MAX || forward_E.size() > INT_MAX) {
        if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
        return EG_GPU_DEVICE_ERR;
    }
    return cuda_clustering_forward_into(
        forward_V.data(), forward_E.data(), degree.data(), static_cast<int>(degree.size()),
        static_cast<int>(forward_E.size()), CC, kernel_seconds);
}

int clustering(
    const std::vector<int>& V, const std::vector<int>& E, bool directed,
    std::vector<double>& CC, double* kernel_seconds
) {
    return clustering_impl(V, E, directed, CC, kernel_seconds);
}

int clustering_into(
    const std::vector<int>& V, const std::vector<int>& E, bool directed,
    double* CC, std::size_t count, double* kernel_seconds
) {
    return clustering_impl(V, E, directed, {CC, count}, kernel_seconds);
}

int clustering_forward(
    const std::vector<int>& forward_V, const std::vector<int>& forward_E,
    const std::vector<int>& degree, std::vector<double>& CC, double* kernel_seconds
) {
    return clustering_forward_impl(forward_V, forward_E, degree, CC, kernel_seconds);
}

int clustering_forward_into(
    const std::vector<int>& forward_V, const std::vector<int>& forward_E,
    const std::vector<int>& degree, double* CC, std::size_t count, double* kernel_seconds
) {
    return clustering_forward_impl(forward_V, forward_E, degree, {CC, count}, kernel_seconds);
}

} // namespace gpu_easygraph
