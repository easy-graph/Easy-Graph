#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "centrality/closeness_centrality.cuh"
#include "centrality/betweenness_centrality.cuh"
#include "centrality/pagerank.cuh"
#include "common.h"
#include "device_graph_cache.h"

namespace gpu_easygraph {

using std::pair;
using std::string;
using std::vector;

static int decide_warp_size (
    _IN_ int len_V,
    _IN_ int len_E
)
{
    vector<int> warp_size_cand{1, 2, 4, 8, 16, 32};

    if (len_E / len_V < warp_size_cand.front()) {
        return warp_size_cand.front();
    }

    for (int i = 0; i + 1 < warp_size_cand.size(); ++i) {
        if (warp_size_cand[i] <= len_E / len_V
                && len_E / len_V < warp_size_cand[i + 1]) {
            return warp_size_cand[i + 1];
        }
    }
    return warp_size_cand.back();
}

static std::size_t bc_source_chunk_limit()
{
    const char* v = std::getenv("EASYGRAPH_GPU_BC_SOURCE_CHUNK");
    if (v == nullptr) return 0;
    unsigned long long parsed = std::strtoull(v, nullptr, 10);
    return (std::size_t)parsed;
}

static int bc_warp_size_override(int fallback)
{
    const char* v = std::getenv("EASYGRAPH_GPU_BC_WARP_SIZE");
    if (v == nullptr) return fallback;
    char* end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return fallback;
    if (parsed == 1 || parsed == 2 || parsed == 4 ||
        parsed == 8 || parsed == 16 || parsed == 32) {
        return (int)parsed;
    }
    return fallback;
}

static int decide_bc_warp_size(int len_V, int len_E, bool is_directed)
{
    int fallback = decide_warp_size(len_V, len_E);
    if (is_directed && len_V >= 300000) {
        double avg_degree = len_V > 0 ? (double)len_E / (double)len_V : 0.0;
        if (avg_degree <= 8.0) return 2;
        if (avg_degree <= 16.0) return std::min(fallback, 4);
    }
    return fallback;
}



namespace {
// Verify the full column before changing units. A vanished increment can
// create a false tight edge and invalidate a Brandes dependency order.
enum class Distances { regular, unit, wide, invalid };

Distances scan_costs(const vector<int>& offsets, const vector<double>& weights) {
    double low = std::numeric_limits<double>::infinity();
    double high = 0.;
    for (double cost : weights) {
        if (!std::isfinite(cost) || cost < 0.) return Distances::invalid;
        low = std::min(low, cost);
        high = std::max(high, cost);
    }
    if (low == 1. && high == 1.) return Distances::unit;
    if (low <= std::numeric_limits<double>::epsilon() * offsets.size() * high)
        return Distances::invalid;
    return high >= EG_DOUBLE_INF / offsets.size() ? Distances::wide : Distances::regular;
}

Distances classify(const vector<int>& offsets, const vector<int>& edges,
                   const vector<double>& weights, bool unweighted) {
    if (unweighted) return Distances::unit;
    if (weights.size() != edges.size()) return Distances::invalid;
    // A live immutable generation can contain several named columns. Raw
    // caller-owned buffers have no graph identity and must always be scanned.
    const auto id = active_device_graph_id();
    if (!id) return scan_costs(offsets,weights);
    struct Check {
        std::uint64_t generation;
        const double* column;
        Distances result;
    };
    static thread_local Check memo = {};
    if (id != memo.generation || weights.data() != memo.column)
        memo = Check{id,weights.data(),scan_costs(offsets,weights)};
    return memo.result;
}

struct DeviceCosts {
    DeviceCsrCacheScope cache;
    vector<double> scaled;
    const double* data;
    double factor = 1.;

    DeviceCosts(const vector<double>& weights, Distances mode)
        : cache(mode == Distances::wide ? 0 : active_device_graph_id()),
          data(weights.empty() ? nullptr : weights.data()) {
        if (mode != Distances::wide) return;
        // scan_costs bounds every cost above epsilon * EG_DOUBLE_INF.
        // 2^-768 keeps the full column normal and even INT_MAX hops below
        // the distance sentinel. A temporary column cannot reuse an upload.
        factor = std::ldexp(1., -768);
        scaled.reserve(weights.size());
        for (double w : weights) scaled.push_back(w * factor);
        data = scaled.data();
    }
};

// The graph wrapper recovers with the host worker's extended path counts.
// A CUDA-only caller must not receive a host result as a successful launch.
bool overflowed(const vector<double>& scores) {
    return scores.size() >= 1024 &&
        std::any_of(scores.begin(),scores.end(),[](double x){return !std::isfinite(x);});
}
}

int closeness_centrality(
    _IN_ const std::vector<int>& V,
    _IN_ const std::vector<int>& E,
    _IN_ const std::vector<double>& W,
    _IN_ const std::vector<int>& sources,
    _IN_ bool unweighted,
    _OUT_ std::vector<double>& CC,
    _IN_ double* kernel_seconds
) {
    int len_V = V.size() - 1;
    int len_E = E.size();

    CC.assign(sources.size(), 0.);
    if (kernel_seconds) *kernel_seconds = 0.;
    if (len_V < 2 || !len_E || sources.empty()) return EG_GPU_SUCC;
    const auto mode = classify(V, E, W, unweighted);
    if (mode == Distances::invalid) return EG_UNSUPPORTED_GRAPH;
    const DeviceCosts costs(W, mode);
    unweighted = mode == Distances::unit;
    int warp_size = decide_warp_size(len_V, len_E);
    int r = cuda_closeness_centrality(V.data(), E.data(), costs.data,
            sources.data(), len_V, len_E, sources.size(), 
            warp_size, unweighted, CC.data(), kernel_seconds);
    if (r == EG_GPU_SUCC && costs.factor != 1.)
        for (double& value : CC) value *= costs.factor;
    return r;
}



int betweenness_centrality(
    _IN_ const std::vector<int>& V,
    _IN_ const std::vector<int>& E,
    _IN_ const std::vector<double>& W,
    _IN_ const std::vector<int>& sources,
    _IN_ bool is_directed,
    _IN_ bool normalized,
    _IN_ bool endpoints,
    _IN_ bool unweighted,
    _OUT_ std::vector<double>& BC,
    _IN_ double* kernel_seconds
) {
    int len_V = V.size() - 1;
    int len_E = E.size();

    BC.assign(std::max(0,len_V), 0.);
    if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
    if (len_V < 2 || !len_E || sources.empty()) return EG_GPU_SUCC;
    const auto mode = classify(V, E, W, unweighted);
    if (mode == Distances::invalid) return EG_UNSUPPORTED_GRAPH;
    const DeviceCosts costs(W, mode);
    unweighted = mode == Distances::unit;
    int warp_size = bc_warp_size_override(decide_bc_warp_size(len_V, len_E, is_directed));

    std::size_t chunk_limit = bc_source_chunk_limit();
    if (chunk_limit > 0 && sources.size() > chunk_limit) {
        vector<double> acc(len_V, 0.0);
        for (std::size_t off = 0; off < sources.size(); off += chunk_limit) {
            std::size_t end = std::min(off + chunk_limit, sources.size());
            vector<int> chunk_sources(sources.begin() + off, sources.begin() + end);
            vector<double> part(len_V, 0.0);
            double chunk_kernel_seconds = 0.0;
            int r = cuda_betweenness_centrality(V.data(), E.data(), costs.data,
                    chunk_sources.data(), len_V, len_E, chunk_sources.size(),
                    warp_size, is_directed, normalized, endpoints, unweighted, part.data(),
                    &chunk_kernel_seconds);
            if (r != EG_GPU_SUCC) return r;
            if (overflowed(part)) return EG_UNSUPPORTED_GRAPH;
            for (int i = 0; i < len_V; ++i) {
                acc[i] += part[i];
            }
            if (kernel_seconds != nullptr) {
                *kernel_seconds += chunk_kernel_seconds;
            }
        }
        BC.swap(acc);
        return EG_GPU_SUCC;
    }

    int r = cuda_betweenness_centrality(V.data(), E.data(), costs.data,
            sources.data(), len_V, len_E, sources.size(),
            warp_size, is_directed, normalized, endpoints, unweighted, BC.data(),
            kernel_seconds);

    if (r == EG_GPU_SUCC && overflowed(BC)) return EG_UNSUPPORTED_GRAPH;
    return r;
}


int pagerank(
    _IN_ const std::vector<int>& V,
    _IN_ const std::vector<int>& E,
    _IN_ const std::vector<double>& W,
    _IN_ double alpha,
    _IN_ int max_iter_num,
    _IN_ double threshold,
    _OUT_ std::vector<double>& PR,
    _IN_ double* kernel_seconds
) {
    int len_V = V.size() - 1;
    int len_E = E.size();
    if (len_V <= 0) {
        PR.clear();
        if (kernel_seconds != nullptr) *kernel_seconds = 0.0;
        return EG_GPU_SUCC;
    }
    if (!W.empty() && W.size() != E.size()) return EG_UNSUPPORTED_GRAPH;
    return cuda_pagerank(
        V.data(),
        E.data(),
        W.empty() ? nullptr : W.data(),
        len_V,
        len_E,
        alpha,
        max_iter_num,
        threshold,
        PR,
        kernel_seconds
    );
}

} // namespace gpu_easygraph
