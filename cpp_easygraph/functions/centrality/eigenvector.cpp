#include "centrality.h"
#include "../../common/csr_results.h"
#include "../cores/core_rows.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

namespace {

[[noreturn]] void centrality_error(const char* type, const std::string& message) {
    py::object exception = py::module_::import("easygraph.exception").attr(type);
    PyErr_SetString(exception.ptr(), message.c_str());
    throw py::error_already_set();
}

// A zero product is terminal on a DAG. On a cycle it can instead mean
// that the start missed a component or signed contributions cancelled.
bool acyclic(const CSRGraph& csr, const std::vector<double>* weights, int n) {
    std::vector<int> degree(n), ready;
    for (int j = 0; j < csr.V[n]; ++j) {
        if (!weights || (*weights)[j] != 0.) ++degree[csr.E[j]];
    }
    for (int i = 0; i < n; ++i) {
        if (!degree[i]) ready.push_back(i);
    }
    for (std::size_t k = 0; k < ready.size(); ++k) {
        const int i = ready[k];
        for (int j = csr.V[i]; j < csr.V[i + 1]; ++j) {
            if (weights && (*weights)[j] == 0.) continue;
            if (--degree[csr.E[j]] == 0) ready.push_back(csr.E[j]);
        }
    }
    return ready.size() == degree.size();
}

bool power_iteration(CSRGraph& csr, bool directed, const std::vector<double>* weights,
                     bool custom, int max_iter, double tol, std::vector<double>& x) {
    py::gil_scoped_release release;
    const int n = static_cast<int>(x.size());
    if (directed) eg_core::transpose(csr);
    const auto& row = directed ? csr.reverse_V : csr.V;
    const auto& col = directed ? csr.reverse_E : csr.E;

    double peak = 0.;
    if (weights) {
        bool unit = true;
        for (double w : *weights) {
            unit &= w == 1.;
            peak = std::max(peak, std::abs(w));
        }
        if (unit) weights = nullptr;
    }

    // Reuse the incoming topology and its source order for the weights.
    std::vector<double> incoming;
    if (directed && weights) {
        auto cursor = row;
        incoming.resize(col.size());
        for (int u = 0; u < n; ++u) {
            for (int j = csr.V[u]; j < csr.V[u + 1]; ++j) {
                incoming[cursor[csr.E[j]]++] = (*weights)[j];
            }
        }
    }
    // Uniform scaling leaves the direction and its stopping test unchanged.
    if (weights && peak > 0. &&
        (peak > std::sqrt(std::numeric_limits<double>::max()) / n ||
         peak < std::sqrt(std::numeric_limits<double>::min()) * n)) {
        if (!directed) incoming = *weights;
        for (auto& value : incoming) value /= peak;
    }
    const auto* values = incoming.empty() ? weights : &incoming;
    const auto nonzero = [](double w) { return w != 0.; };
    int active = 0;
    double initial = 0.;
    for (int i = 0; i < n; ++i) {
        // Signed edges can sum to zero without isolating either endpoint.
        const bool isolated = values
            ? std::none_of(values->begin() + row[i], values->begin() + row[i+1], nonzero) &&
              (!directed || std::none_of(weights->begin() + csr.V[i],
                                          weights->begin() + csr.V[i+1], nonzero))
            : row[i] == row[i+1] && csr.V[i] == csr.V[i+1];
        if (isolated) {
            x[i] = 0.;
            continue;
        }
        ++active;
        if (custom) initial = std::hypot(initial, x[i]);
    }
    if (!active) return true;
    if (!custom) {
        initial = std::sqrt(active);
        if (tol == 0.) tol = std::numeric_limits<double>::epsilon();
    }
    if (!initial || !std::isfinite(initial)) return false;
    for (auto& value : x) value /= initial;

    std::vector<double> x_next(n), previous_delta(custom ? 0 : n);
    double previous_sq = 0.;
    bool checking = false;
    for (int iter = 0; ; ++iter) {
        if (iter >= max_iter && !checking) return false;
        double norm_sq = 0.;
        #pragma omp parallel for reduction(+:norm_sq) schedule(dynamic, 64) if(n >= 1024)
        for (int i = 0; i < n; ++i) {
            double sum = 0.;
            if (values) {
                for (int j = row[i]; j < row[i+1]; ++j) sum += (*values)[j] * x[col[j]];
            } else {
                for (int j = row[i]; j < row[i+1]; ++j) sum += x[col[j]];
            }
            x_next[i] = sum;
            norm_sq += sum * sum;
        }

        double norm = std::sqrt(norm_sq);
        if (norm_sq < std::numeric_limits<double>::min()) {
            // A small component can survive after larger transient terms vanish.
            norm = 0.;
            for (double value : x_next) norm = std::hypot(norm, value);
        }
        if (!std::isfinite(norm)) return false;
        if (norm == 0.) {
            if (!directed || !acyclic(csr, weights, n)) return false;
            break;
        }

        double delta_sq = 0., alignment = 0., shifted_sq = 0.;
        int vanished = 0;
        #pragma omp parallel for reduction(+:delta_sq,alignment,shifted_sq,vanished) schedule(static) if(n >= 1024)
        for (int i = 0; i < n; ++i) {
            x_next[i] /= norm;
            const double diff = x_next[i] - x[i];
            delta_sq += diff * diff;
            if (!custom) {
                alignment += diff * previous_delta[i];
                previous_delta[i] = diff;
                const double sum = x_next[i] + x[i];
                shifted_sq += sum * sum;
                vanished += directed && x[i] != 0. && x_next[i] == 0.;
            }
        }
        // Verify a default candidate by applying A to it once more. The
        // verification may confirm the last allowed step, never replace it.
        const bool stable = std::sqrt(delta_sq) < tol;
        // A long path can keep feeding a sink while its sources disappear.
        if (checking && stable && !vanished) break;
        if (iter >= max_iter) return false;
        checking = !custom && stable;

        // Compare the dot product to the harmonic mean of the squared
        // lengths. This catches alternating and rotating updates, but
        // never damps a change in length alone along the same direction.
        const bool turning = alignment * (previous_sq + delta_sq) < 2. * previous_sq * delta_sq;
        if (!custom && !stable && !vanished && turning) {
            if (shifted_sq == 0.) return false;
            const double scale = 1. / std::sqrt(shifted_sq);
            #pragma omp parallel for schedule(static) if(n >= 1024)
            for (int i = 0; i < n; ++i) x_next[i] = (x_next[i] + x[i]) * scale;
        }
        x.swap(x_next);
        if (custom && stable) break;
        previous_sq = delta_sq;
    }

    if (std::accumulate(x.begin(), x.end(), 0.) < 0.) {
        for (auto& value : x) value = -value;
    }
    return true;
}

}  // namespace

py::object cpp_eigenvector_centrality(
    py::object G,
    py::object py_max_iter,
    py::object py_tol,
    py::object py_nstart,
    py::object py_weight
) {
    Graph& graph = G.cast<Graph&>();
    const bool directed = G.attr("is_directed")().cast<bool>();
    const std::string key = py_weight.is_none() ? "" : py_weight.cast<std::string>();
    const auto csr = key.empty() ? graph.gen_CSR() : graph.gen_CSR(key);
    const int n = eg_result::rows(*csr);
    if (n < 2) {
        centrality_error("EasyGraphPointlessConcept", n == 0
            ? "cannot compute centrality for the null graph"
            : "cannot compute eigenvector centrality for a single node graph");
    }

    const int max_iter = py_max_iter.cast<int>();
    const double tol = py_tol.cast<double>();
    const bool custom = !py_nstart.is_none();
    std::vector<double> x(n, 1.);
    if (custom) {
        const auto nstart = py_nstart.cast<py::dict>();
        for (int i = 0; i < n; ++i) {
            const auto node = eg_result::label(graph, *csr, i);
            if (nstart.contains(node)) x[i] = nstart[node].cast<double>();
        }
    }
    std::shared_ptr<const std::vector<double>> weights;
    if (!key.empty()) {
        std::lock_guard<std::mutex> guard(csr->weights_mutex);
        weights = csr->W_map.at(key);
    }
    if (!power_iteration(*csr, directed, weights.get(), custom, max_iter, tol, x)) {
        centrality_error("EasyGraphError", "Eigenvector calculation did not converge in " +
                         std::to_string(max_iter) + " iterations");
    }

    py::dict result;
    for (int i = 0; i < n; ++i) result[eg_result::label(graph, *csr, i)] = x[i];
    return result;
}
