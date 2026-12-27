#pragma once

#include "../../classes/csr_graph.h"
#include "../../../gpu_easygraph/functions/structural_holes/mutual_layout.h"

namespace eg_ego {

using Weights = std::shared_ptr<const std::vector<double>>;

inline Weights named_weights(CSRGraph& graph, const std::string& key) {
    std::lock_guard<std::mutex> guard(graph.weights_mutex);
    return graph.W_map.at(key);
}

inline std::shared_ptr<const Rows> prepare(CSRGraph& csr, Weights weights,
                                            bool retain = true) {
    std::lock_guard<std::mutex> guard(csr.mutual_mutex);
    if (retain && csr.mutual && csr.mutual->source == weights) return csr.mutual;
    auto layout = build_mutual(csr.V, csr.E, weights.get(), csr.simple_sorted_topology, true);
    layout->generation = CSRGraph::next_cache_id();
    if (retain) {
        layout->source = weights;
        csr.mutual = layout;
    }
    return layout;
}

inline double degree(const Rows& rows, int vertex, bool directed) {
    const double total = rows.scale[vertex].sum;
    if (directed) return total;
    // The two orientations cancel the factor two except for a self-loop.
    const auto lo = rows.neighbors.begin() + rows.offsets[vertex];
    const auto hi = rows.neighbors.begin() + rows.offsets[vertex + 1];
    const auto found = std::lower_bound(lo, hi, vertex);
    const double loop = found != hi && *found == vertex
                      ? rows.ties[found - rows.neighbors.begin()] : 0.;
    return .5 * (total + loop);
}

#ifdef EASYGRAPH_ENABLE_GPU
inline int run_graph_cuda(CSRGraph& csr, Weights weights, bool directed,
                          Metric metric, const std::vector<int>& ids,
                          std::vector<double>& values, double* seconds, bool efficiency) {
    // Native Graph stores both orientations with the same weight. The factor
    // two cancels in all normalized ratios. A bulk artifact may be asymmetric
    // even if declared undirected, so keep it on the general mutual-tie path.
    if (!directed && !csr.contiguous_zero_based && csr.simple_sorted_topology)
        return run_cuda_csr(csr.V, csr.E, weights.get(), csr.cache_id, metric, ids,
                            values, seconds, efficiency);
    auto rows = prepare(csr, weights);
    const int status = run_cuda(*rows, metric, ids, values, seconds);
    if (status == 0 && efficiency) {
        for (size_t i = 0; i < values.size(); ++i) {
            const auto v = ids.empty() ? static_cast<int>(i) : ids[i];
            const double d = degree(*rows, v, directed);
            values[i] = d == 0. ? std::numeric_limits<double>::quiet_NaN() : values[i] / d;
        }
    }
    return status;
}
#endif

template <Metric metric>
inline void run_host(const Rows& rows, const std::vector<int>& ids,
                     std::vector<double>& out, int workers) {
    const View view{rows.offsets.data(), rows.neighbors.data(),
                    rows.ties.data(), rows.scale.data()};
    out.resize(ids.size());
    const auto count = static_cast<std::int64_t>(ids.size());
    #pragma omp parallel for schedule(dynamic, 32) if(count >= 512 && workers > 1) num_threads(workers)
    for (std::int64_t i = 0; i < count; ++i) {
        const int v = ids[i];
        const auto partial = accumulate<metric>(view, v, 0, 1);
        out[i] = finish<metric>(rows.offsets[v + 1] - rows.offsets[v], partial);
    }
}

}  // namespace eg_ego
