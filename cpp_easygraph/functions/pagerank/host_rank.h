#pragma once

#include "../../classes/csr_graph.h"
#include <limits>
#include <mutex>
#include <numeric>

// A CPU walk owns an immutable topology, never a computed answer. A probability
// vector is needed only for non-unit weights. Zero-strength rows redistribute
// their mass uniformly, just like a node with no outgoing edges.
namespace eg_rank {
// Tight tolerances need more accurate sums at high-degree destinations.
// Keep the usual inner loop and accumulate partial results outside it.
inline bool tight(std::size_t n, double tol) {
    return n >= 256 && tol > 0. && tol <= std::numeric_limits<double>::epsilon();
}

inline void compensated_add(double& sum, double& error, double term) {
    const double delta = term - error;
    const double result = sum + delta;
    error = (result - sum) - delta;
    sum = result;
}

// Even a short row can lose many weights below one ulp of its largest
// edge. Use independent sums on longer rows and fold their errors too.
inline double row_sum(const double* w, int count, double peak = 1.) {
    if (count <= 2 && peak == 1.) return std::accumulate(w, w + count, 0.);
    double sum = 0., correction = 0.;
    int i = 0;
    if (count >= 16) {
        double part[4] = {}, error[4] = {};
        for (; count - i >= 4; i += 4) {
            for (int k = 0; k < 4; ++k) {
                const double value = peak == 1. ? w[i+k] : w[i+k] / peak;
                compensated_add(part[k], error[k], value);
            }
        }
        for (int k = 0; k < 4; ++k) {
            compensated_add(sum, correction, part[k]);
            compensated_add(sum, correction, -error[k]);
        }
    }
    for (; i < count; ++i)
        compensated_add(sum, correction, peak == 1. ? w[i] : w[i] / peak);
    return sum;
}

// Fold long incoming rows at recorded source boundaries. A row in a
// simple graph contributes at most once to a given destination. Each
// checkpoint therefore names the exact end of a batch of contributions.
struct Folds {
    struct Cut { int end, hub; };
    std::vector<int> vertices;
    std::vector<Cut> cuts;

    Folds(const CSRGraph& graph, const std::vector<int>& senders) {
        const auto n = graph.V.size() - 1;
        const int end = static_cast<int>(senders.empty() ? n : senders.size());
        std::vector<int> seen(n);
        std::vector<unsigned char> pending;
        for (int i = 0; i < end; ++i) {
            const int u = senders.empty() ? i : senders[i];
            for (int j = graph.V[u]; j < graph.V[u+1]; ++j) {
                const int v = graph.E[j];
                int& entry = seen[v];
                // A negative entry identifies an existing partial sum.
                if (entry >= 0) {
                    if (++entry != 128) continue;
                    vertices.push_back(v);
                    pending.push_back(0);
                    entry = -static_cast<int>(vertices.size());
                } else {
                    auto& count = pending[-entry - 1];
                    if (++count != 64) continue;
                    count = 0;
                }
                cuts.push_back({i + 1, -entry - 1});
            }
        }
    }
};

struct Scatter {
    struct Partial { double total = 0., error = 0.; };
    const std::shared_ptr<const CSRGraph> graph;
    std::vector<int> senders;
    mutable std::once_flag ready;
    mutable std::unique_ptr<const Folds> folds;

    Scatter(const std::shared_ptr<const CSRGraph>& rows, std::size_t sinks)
        : graph(rows) {
        const auto n = graph->V.size() - 1;
        // On sink-heavy inputs skip empty rows instead of checking each
        // of them on every sweep. A zero-strength row may still have edges.
        if (n > 128 && sinks > n / 4) {
            for (std::size_t u = 0; u < n; ++u)
                if (graph->V[u] != graph->V[u+1]) senders.push_back(static_cast<int>(u));
        }
    }

    // Only structural information is shared. All accumulators belong
    // to a single call, including when two readers use different tolerances.
    std::vector<Partial> workspace(double tol) const {
        if (!tight(graph->V.size() - 1, tol) || graph->E.size() < 256) return {};
        std::call_once(ready, [&] { folds.reset(new Folds(*graph, senders)); });
        return std::vector<Partial>(folds->vertices.size());
    }

    template<bool weighted, bool indexed>
    void distribute(const double* x, double* y, const double* factor,
                    std::vector<Partial>& sums) const {
        const auto& offsets = graph->V;
        const auto& column = graph->E;
        const int end = static_cast<int>(indexed ? senders.size() : offsets.size() - 1);
        // A uniform scatter over consecutive sources only adds a scalar.
        // Keep its short loop when there are no checkpoints to visit.
        if (!weighted && !indexed && sums.empty()) {
            for (int u = 0; u < end; ++u) {
                const double share = x[u] * factor[u];
                int j = offsets[u];
                const int stop = offsets[u + 1];
                for (; stop - j >= 2; j += 2) {
                    const double a = y[column[j]] + share;
                    const double b = y[column[j+1]] + share;
                    y[column[j]] = a;
                    y[column[j+1]] = b;
                }
                if (j < stop) y[column[j]] += share;
            }
            return;
        }
        auto emit = [&](int first, int last) {
            for (int i = first; i < last; ++i) {
                const int u = indexed ? senders[i] : i;
                const double value = weighted ? x[u] : x[u] * factor[u];
                int j = offsets[u];
                const int stop = offsets[u + 1];
                // The columns of a simple CSR row are distinct. Read
                // several independent destinations before writing back.
                for (; stop - j >= 4; j += 4) {
                    const double a = y[column[j]]   + (weighted ? value * factor[j] : value);
                    const double b = y[column[j+1]] + (weighted ? value * factor[j+1] : value);
                    const double c = y[column[j+2]] + (weighted ? value * factor[j+2] : value);
                    const double d = y[column[j+3]] + (weighted ? value * factor[j+3] : value);
                    y[column[j]] = a;
                    y[column[j+1]] = b;
                    y[column[j+2]] = c;
                    y[column[j+3]] = d;
                }
                for (; j < stop; ++j)
                    y[column[j]] += weighted ? value * factor[j] : value;
            }
        };
        if (sums.empty()) {
            emit(0, end);
            return;
        }
        int first = 0;
        for (const auto& cut : folds->cuts) {
            emit(first, cut.end);
            first = cut.end;
            auto& s = sums[cut.hub];
            auto& value = y[folds->vertices[cut.hub]];
            compensated_add(s.total, s.error, value);
            value = 0.;
        }
        emit(first, end);
        for (std::size_t i = 0; i < sums.size(); ++i) {
            auto& s = sums[i];
            auto& value = y[folds->vertices[i]];
            compensated_add(s.total, s.error, value);
            value = s.total;
            s.total = s.error = 0.;
        }
    }

    void apply(const double* x, double* y, const std::vector<double>& inverse,
               const std::vector<double>& probability, std::vector<Partial>& sums) const {
        if (senders.empty()) {
            if (probability.empty()) distribute<false, false>(x, y, inverse.data(), sums);
            else distribute<true, false>(x, y, probability.data(), sums);
        } else {
            if (probability.empty()) distribute<false, true>(x, y, inverse.data(), sums);
            else distribute<true, true>(x, y, probability.data(), sums);
        }
    }
};

inline double sink_mass(const std::vector<int>& sinks, const double* x) {
    double lost = 0.;
    for (std::size_t b = 0; b < sinks.size(); b += 512) {
        double local = 0.;
        const auto end = std::min(sinks.size(), b + 512);
        for (auto k = b; k < end; ++k) local += x[sinks[k]];
        lost += local;
    }
    return lost;
}

// Independent accumulators shorten the reduction chain, keep roundoff
// small, and let the compiler vectorize damping and workspace reset.
template<bool strict, bool measure>
inline double advance(double* x, double* y, std::size_t n, double alpha,
                      double mass, bool lazy) {
    const double uniform = 1. / n;
    const double lost = mass * uniform;
    const double jump = (1. - alpha) * uniform;
    const double base = (1. - alpha + alpha * mass) / n;
    if (!measure && !lazy && !strict) {
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = base + alpha * y[i];
            y[i] = 0.;
        }
        return 0.;
    }
    double change[8] = {};
    std::size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        for (std::size_t j = 0; j < 8; ++j) {
            const auto i = k + j;
            const double value = strict ? (y[i] + lost) * alpha + jump : base + alpha * y[i];
            if (measure) change[j] += std::abs(x[i] - value);
            x[i] = lazy ? .5 * (x[i] + value) : value;
            y[i] = 0.;
        }
    }
    double diff = 0.;
    if (measure) for (double d : change) diff += d;
    for (; k < n; ++k) {
        const double value = strict ? (y[k] + lost) * alpha + jump : base + alpha * y[k];
        if (measure) diff += std::abs(x[k] - value);
        x[k] = lazy ? .5 * (x[k] + value) : value;
        y[k] = 0.;
    }
    return diff;
}

inline void normalize_output(const double* x, double* out, std::size_t n) {
    double total = 0.;
    for (std::size_t b = 0; b < n; b += 512) {
        const auto end = std::min(b + 512, n);
        double parts[8] = {};
        std::size_t i = b;
        for (; i + 8 <= end; i += 8)
            for (std::size_t j = 0; j < 8; ++j) parts[j] += x[i+j];
        double sum = std::accumulate(parts, parts + 8, 0.);
        for (; i < end; ++i) sum += x[i];
        total += sum;
    }
    for (std::size_t v = 0; v < n; ++v) out[v] = x[v] / total;
}

template<bool strict, bool measure>
bool scatter_rank(const Scatter& plan, const std::vector<int>& sinks,
                  const std::vector<double>& inverse, const std::vector<double>& probability,
                  double* x, std::size_t n, double alpha, int limit, double tol, bool lazy) {
    std::vector<double> y(n);
    auto sums = plan.workspace(tol);
    for (int step = 0; step < limit; ++step) {
        const double mass = sink_mass(sinks, x);
        plan.apply(x, y.data(), inverse, probability, sums);
        const double diff = advance<strict, measure>(x, y.data(), n, alpha, mass, lazy);
        if (measure && diff < tol * n) return true;
    }
    return false;
}

struct Transition {
    std::unique_ptr<const Scatter> outgoing;
    std::vector<int> sinks;
    std::vector<double> reciprocal;
    std::vector<double> probabilities;

    void normalize(const std::shared_ptr<CSRGraph>& csr, std::vector<double> weights) {
        auto& row = csr->V;
        if (row.empty() || static_cast<std::size_t>(row.back()) != csr->E.size() ||
            (!weights.empty() && weights.size() != csr->E.size()))
            throw std::invalid_argument("Inconsistent PageRank CSR");
        const std::size_t n = row.size() - 1;
        reciprocal.resize(n);
        bool weighted = false;
        for (double value : weights) {
            if (!std::isfinite(value) || value < 0)
                throw std::invalid_argument("PageRank needs finite nonnegative strengths");
            weighted |= value != 1.;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const int start = row[i], end = row[i + 1];
            if (start == end) continue;
            if (!weighted) {
                reciprocal[i] = 1. / (end - start);
                continue;
            }
            // Scale before dividing. The sum can overflow even for valid
            // inputs, and 1 / sum can overflow for a subnormal strength.
            const double peak = *std::max_element(weights.begin() + start, weights.begin() + end);
            if (peak == 0) continue;
            if (peak != 1.)
                for (int j = start; j < end; ++j) weights[j] /= peak;
            const double sum = row_sum(weights.data() + start, end - start);
            for (int j = start; j < end; ++j) weights[j] /= sum;
            reciprocal[i] = 1.;
        }
        if (weighted) probabilities.swap(weights);
        for (std::size_t u = 0; u < n; ++u)
            if (!reciprocal[u]) sinks.push_back(static_cast<int>(u));
        outgoing.reset(new Scatter(csr, sinks.size()));
    }

    // The ordinary EasyGraph API returns the last normalized iterate. The
    // sparse API promises convergence and returns the unscaled iterate, so
    // it must distinguish a spent budget from a successful final step.
    template<bool strict = false>
    std::vector<double> run(double alpha, int limit, double tol, bool lazy) const {
        if (!(alpha >= 0 && alpha <= 1) || !std::isfinite(tol) || tol < 0)
            throw std::invalid_argument("Invalid PageRank parameters");
        py::gil_scoped_release unlocked;
        const auto n = reciprocal.size();
        if (!n) return {};
        std::vector<double> scores(n, 1. / n);
        const bool done = tol > 0.
            ? scatter_rank<strict, true>(*outgoing, sinks, reciprocal, probabilities,
                                         scores.data(), n, alpha, limit, tol, lazy)
            : scatter_rank<strict, false>(*outgoing, sinks, reciprocal, probabilities,
                                          scores.data(), n, alpha, limit, tol, lazy);
        if (strict && !done) return {};
        if (!strict) normalize_output(scores.data(), scores.data(), n);
        return scores;
    }
};

py::object native(const py::object& graph, double alpha, int limit,
                  double tol, const py::object& weight, bool lazy);
}  // namespace eg_rank
