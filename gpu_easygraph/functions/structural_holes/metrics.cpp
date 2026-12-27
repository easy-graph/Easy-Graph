#include "../../gpu_easygraph.h"
#include "mutual_layout.h"

namespace gpu_easygraph {
using std::vector;

namespace {
// The public vector interface predates Graph's immutable CSR snapshots.
// Incoming rows and COO arrays are redundant. Derive all ties from the
// outgoing rows, including reciprocal arcs, zero ties and self-loops.
int evaluate(const vector<int>& offsets, const vector<int>& columns,
             int n, const vector<double>& weights, bool directed,
             const vector<int>& mask, eg_ego::Metric metric,
             vector<double>& result, double* seconds) try {
    if (seconds) *seconds = 0.0;
    const auto limit = static_cast<size_t>(std::numeric_limits<int>::max());
    if (n < 0 || static_cast<size_t>(n) >= limit || columns.size() >= limit ||
        offsets.size() != static_cast<size_t>(n) + 1 || offsets.front() != 0 ||
        offsets.back() != static_cast<int>(columns.size()) ||
        mask.size() != static_cast<size_t>(n) ||
        (!weights.empty() && weights.size() != columns.size()) ||
        !std::is_sorted(offsets.begin(), offsets.end()))
        return EG_UNSUPPORTED_GRAPH;

    int count = 0;
    bool sorted = true;
    for (int u = 0; u < n; ++u) {
        count += mask[u] != 0;
        int previous = -1;
        for (int j = offsets[u]; j < offsets[u + 1]; ++j) {
            const int v = columns[j];
            if (v < 0 || v >= n) return EG_UNSUPPORTED_GRAPH;
            if (v <= previous) sorted = false;
            previous = v;
        }
    }
    if (!count) {
        result.assign(n, 0.0);
        return EG_GPU_SUCC;
    }
    vector<int> subset;
    if (count != n) {
        subset.reserve(count);
        for (int u = 0; u < n; ++u)
            if (mask[u]) subset.push_back(u);
    }
    const bool unit = std::all_of(weights.begin(), weights.end(),
                                  [](double x) { return x == 1.0; });
    const auto* costs = unit ? nullptr : &weights;
    vector<double> values;
    int status;
    // Identity 0 disables reuse: a caller can mutate these vectors in place.
    // For an undirected simple graph the common factor of two cancels.
    if (!directed && sorted) {
        status = eg_ego::run_cuda_csr(offsets, columns, costs, 0, metric,
                                      subset, values, seconds);
    } else {
        const auto rows = eg_ego::build_mutual(offsets, columns, costs, sorted, false);
        status = eg_ego::run_cuda(*rows, metric, subset, values, seconds);
    }
    if (status != EG_GPU_SUCC) return status;
    if (count == n) {
        result.swap(values);
    } else {
        result.assign(n, 0.0);
        for (int i = 0; i < count; ++i) result[subset[i]] = values[i];
    }
    return EG_GPU_SUCC;
} catch (const std::bad_alloc&) {
    return EG_GPU_FAILED_TO_ALLOCATE_HOST_MEM;
} catch (const std::overflow_error&) {
    return EG_UNSUPPORTED_GRAPH;
}
}  // namespace

int effective_size(
    const vector<int>& offsets, const vector<int>& columns,
    const vector<int>&, const vector<int>&, const vector<int>&, const vector<int>&,
    int n, const vector<double>& weights, bool directed, vector<int>& mask,
    vector<double>& result, double* seconds) {
    return evaluate(offsets, columns, n, weights, directed, mask,
                    eg_ego::Size, result, seconds);
}

int constraint(
    const vector<int>& offsets, const vector<int>& columns,
    const vector<int>&, const vector<int>&, const vector<int>&, const vector<int>&,
    int n, const vector<double>& weights, bool directed, vector<int>& mask,
    vector<double>& result, double* seconds) {
    return evaluate(offsets, columns, n, weights, directed, mask,
                    eg_ego::Constraint, result, seconds);
}

int hierarchy(
    const vector<int>& offsets, const vector<int>& columns,
    const vector<int>&, const vector<int>&, const vector<int>&, const vector<int>&,
    int n, const vector<double>& weights, bool directed, vector<int>& mask,
    vector<double>& result, double* seconds) {
    return evaluate(offsets, columns, n, weights, directed, mask,
                    eg_ego::Hierarchy, result, seconds);
}

}  // namespace gpu_easygraph
