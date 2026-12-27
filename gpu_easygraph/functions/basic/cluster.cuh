#pragma once

#include <cstddef>
#include <vector>

namespace gpu_easygraph {

struct ClusteringOutput {
    std::vector<double>* storage = nullptr;
    double* data = nullptr;
    std::size_t count = 0;

    ClusteringOutput(std::vector<double>& v) : storage(&v) { v.clear(); }
    ClusteringOutput(double* p, std::size_t n) : data(p), count(n) {}

    bool prepare(int n);
    int zeros() const;
};

int cuda_clustering_into(
    const int* V, const int* E, int len_V, int len_E,
    ClusteringOutput CC, double* kernel_seconds
);

int cuda_clustering_forward_into(
    const int* forward_V, const int* forward_E, const int* degree, int len_V, int len_E,
    ClusteringOutput CC, double* kernel_seconds
);

int cuda_clustering(
    const int* V,
    const int* E,
    int len_V,
    int len_E,
    std::vector<double>& CC,
    double* kernel_seconds
);

int cuda_clustering_forward(
    const int* forward_V,
    const int* forward_E,
    const int* degree,
    int len_V,
    int len_E,
    std::vector<double>& CC,
    double* kernel_seconds
);

} // namespace gpu_easygraph
