#pragma once

#include "../functions/centrality/host_centrality.h"
#include "../functions/pagerank/host_rank.h"
#include "egmgpu_host_partitions.h"
#include <condition_variable>
#include <thread>
#include <mutex>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>
#include <pybind11/numpy.h>

namespace eg_walk {
namespace py = pybind11;

// Interleave complete groups of eight short incoming rows with identical
// lengths. This is a padding-free variant of sliced ELLPACK. Unmatched
// rows and hubs stay in CSR. The order within each row never changes.
struct Slices {
    enum : int { lanes = 8, cutoff = 48 };
    std::array<int, cutoff + 1> finish{};
    std::vector<int> vertex;

    static bool suitable(const eg_centrality::Rows& view, bool incoming) {
        const auto& row = view.csr->V;
        const auto n = row.size() - 1, m = view.csr->E.size();
        // Reuse the transpose when the earlier destination sample
        // already favors incoming rows. Limit extra transposes to
        // symmetric, moderately populated graphs with irregular rows.
        // Their out-degrees also describe the incoming lengths.
        if (n < 1024 || m < n || m > 32 * n) return false;
        if (incoming) return true;
        if (view.directed || m < 3 * n || m > 12 * n) return false;
        std::size_t changes = 0, small = 0;
        for (std::size_t i = 0; i < 512; ++i) {
            const auto v = i * ((n - 1) / 512);
            const int d = row[v + 1] - row[v];
            changes += d != row[v + 2] - row[v + 1];
            small += d < cutoff;
        }
        return changes >= 128 && small >= 384;
    }

    // Count complete slices for each degree. Prefix sums locate the
    // first slice in both the vertex array and the incoming arc array.
    // A write cursor advances by eight inside a slice, by one in the
    // scalar tail. Only the tail needs explicit row offsets.
    // Signed CSR offsets never exceed INT_MAX. The temporary unsigned
    // cursor may end up to lanes-1 positions past the last stored item.
    Slices(std::vector<int>& row, std::vector<unsigned>& cursor,
           std::vector<unsigned char>& step) : vertex(row.size() - 1) {
        const auto n = vertex.size();
        std::array<int, cutoff> next{}, base{};
        for (std::size_t v = 0; v < n; ++v) {
            const int d = row[v+1];
            if (d < cutoff) ++finish[d+1];
        }
        int flat = 0;
        for (int d = 0; d < cutoff; ++d) {
            const int block = finish[d+1] / lanes * lanes;
            base[d] = flat;
            flat += d * block;
            next[d] = finish[d];
            finish[d+1] = finish[d] + block;
        }
        cursor.resize(n);
        step.resize(n, 1);
        int tail = finish.back();
        std::vector<int> offsets(n + 1);
        for (std::size_t v = 0; v < n; ++v) {
            const int d = row[v+1];
            if (d < cutoff && next[d] < finish[d+1]) {
                const int k = next[d]++;
                vertex[k] = static_cast<int>(v);
                const int group = (k - finish[d]) / lanes;
                cursor[v] = d ? base[d] + d * (group * lanes) + k % lanes : 0;
                step[v] = lanes;
            } else {
                vertex[tail] = static_cast<int>(v);
                cursor[v] = flat;
                offsets[tail++] = flat;
                flat += d;
            }
        }
        offsets[n] = flat;
        row.swap(offsets);
    }

    template <bool measure, bool split = false, bool rounded = false>
    void apply(const double* x, double* y, const int* src, const double* prob,
               double alpha, double base, bool lazy, double* delta,
               std::size_t slot = 0, std::size_t width = 1) const {
        std::size_t arc = 0;
        for (int d = 0; d < cutoff; ++d) {
            const int first = finish[d], count = finish[d+1] - first;
            const std::size_t blocks = count / lanes;
            const int begin = split ? static_cast<int>(blocks * slot / width) * lanes : 0;
            const int end = split ? static_cast<int>(blocks * (slot+1) / width) * lanes : count;
            if (split) arc += d * begin;
            for (int k = first + begin; k < first + end; k += lanes) {
                double sums[lanes] = {};
                for (int j = 0; j < d; ++j, arc += lanes) {
                    for (int t = 0; t < lanes; ++t) {
                        if (rounded) {
                            const double part = x[src[arc+t]] * prob[arc+t];
                            sums[t] += part;
                        } else sums[t] += x[src[arc+t]] * prob[arc+t];
                    }
                }
                for (int t = 0; t < lanes; ++t) {
                    const int v = vertex[k+t];
                    const double value = base + alpha * sums[t];
                    if (measure) delta[t] += std::abs(value - x[v]);
                    y[v] = lazy ? 0.5 * (x[v] + value) : value;
                }
            }
            if (split) arc += d * (count - end);
        }
    }
};

// One local team per PageRank request. A worker never holds the Python
// lock. The last arriving worker computes the convergence decision and
// publishes the next pair of vectors before it wakes the other workers.
// No iteration can finish until all helpers and the caller have arrived.
template<class Work, class Finish>
bool rank_rounds(std::size_t width, Work work, Finish finish) {
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t waiting = width;
    bool phase = false, done = false;
    auto run = [&](std::size_t slot) {
        for (;;) {
            work(slot);
            std::unique_lock<std::mutex> hold(mutex);
            if (done) break;
            const bool entered = phase;
            if (!--waiting) {
                done = finish();
                waiting = width;
                phase = !phase;
                changed.notify_all();
            } else {
                changed.wait(hold, [&] { return done || entered != phase; });
            }
            if (done) break;
        }
    };
    std::vector<std::future<void>> workers;
    bool ready = false;
    try {
        workers.reserve(width - 1);
        for (std::size_t i = 1; i < width; ++i)
            workers.emplace_back(std::async(std::launch::async, run, i));
        ready = true;
    } catch (const std::system_error&) {
    } catch (const std::bad_alloc&) {
    }
    if (ready) {
        run(0);
    } else {
        // The first iteration cannot have completed. The input vector
        // is intact, and serial execution overwrites all scratch values.
        std::lock_guard<std::mutex> hold(mutex);
        done = true;
        changed.notify_all();
    }
    for (auto& worker : workers) worker.get();
    return ready;
}

// A compact CPU transition contains probabilities, never user scores. A short
// sample estimates re-use of destination entries within the original CSR. When
// successive rows repeatedly write the same targets, gather once per vertex.
// A second check can also select the sliced layout on undirected graphs.
// All layouts sum contributions in ascending source order per destination.
struct HostRank {
    const std::size_t n;
    int regular = 0;
    bool has_hubs = false, one_to_one = false;
    // Reproduce the original scatter checkpoints and rounded shares
    // when using incoming rows to parallelize an outgoing layout.
    bool converted = false, round_share = false;
    std::unique_ptr<const Slices> slices;
    std::unique_ptr<const eg_rank::Scatter> outgoing;
    std::vector<int> row, source, sinks;
    std::vector<double> probability, reciprocal;

    static bool prefer_incoming(const eg_centrality::Rows& view) {
        const auto& dst = view.csr->E;
        if (dst.empty()) return false;
        if (view.single_successor) return true;
        // Bound planning independent of graph size. Count exact target
        // matches. Hash collisions can only lower the measured re-use.
        std::array<int, 2048> seen{};
        const auto width = std::min<std::size_t>(dst.size(), 512);
        const auto blocks = dst.size() < 4 * width ? 1 : 4;
        std::size_t hits = 0;
        for (int b = 0; b < blocks; ++b) {
            const auto first = b * (dst.size() / blocks);
            seen.fill(-1);
            for (std::size_t j = first; j < first + width; ++j) {
                const int v = dst[j];
                auto& entry = seen[static_cast<unsigned>(v) % seen.size()];
                hits += entry == v;
                entry = v;
            }
        }
        return 8 * hits >= width * blocks;
    }

    // A regular, unweighted transition maps a uniform vector to another
    // uniform vector. Verify both directions exactly. If no destination
    // exceeds d, the n*d arcs force every in-degree to equal d.
    static int regular_degree(const CSRGraph& graph) {
        const auto n = graph.V.size() - 1;
        const auto m = graph.E.size();
        if (n < 1024 || m < n || m > 32 * n || m % n != 0) return 0;
        const int degree = static_cast<int>(m / n);
        for (std::size_t i = 0; i < n; ++i)
            if (graph.V[i+1] - graph.V[i] != degree) return 0;
        std::vector<unsigned char> count(n);
        for (int v : graph.E)
            if (++count[v] > degree) return 0;
        return degree;
    }

    void uniform_rank(double* out, double alpha, int limit, double tol, bool lazy) const {
        // Advance a single coordinate with the usual row arithmetic.
        // Reproduce the original residual order only at a close boundary.
        double x = 1. / n;
        const double base = (1. - alpha) / n;
        const double factor = 1. / regular;
        for (int i = 0; i < limit; ++i) {
            double sum = 0.;
            if (round_share) {
                const double share = x * factor;
                for (int j = 0; j < regular; ++j) sum += share;
            } else {
                for (int j = 0; j < regular; ++j) sum += x * factor;
            }
            const double value = base + alpha * sum;
            const double next = lazy ? 0.5 * (x + value) : value;
            if (x == next) break;
            const double diff = std::abs(value - x);
            x = next;
            if (tol <= 0.) continue;
            double change = diff * n;
            if (ambiguous(change, tol * n, n)) {
                double block = 0.;
                for (std::size_t k = 0; k < n / 8; ++k) block += diff;
                change = 0.;
                if (round_share) {
                    for (int k = 0; k < 8; ++k) change += block;
                    for (std::size_t k = 0; k < n % 8; ++k) change += diff;
                } else {
                    for (std::size_t k = 0; k < 8; ++k)
                        change += k < n % 8 ? block + diff : block;
                }
            }
            if (change < tol * n) break;
        }
        std::fill_n(out, n, x);
        eg_rank::normalize_output(out, out, n);
    }

    HostRank(const eg_centrality::Rows& view, bool weighted) : n(view.csr->V.size() - 1) {
        const auto& offsets = view.csr->V;
        const auto& dst = view.csr->E;
        const auto* w = weighted && view.weights ? view.weights->data() : nullptr;
        const bool incoming = prefer_incoming(view);
        if (!w && (regular = regular_degree(*view.csr))) {
            round_share = !incoming;
            return;
        }
        const auto arcs = dst.size();
        // Large, irregular directed scans can also gather in parallel.
        // Keep the lower setup cost of scatter for serial-only use.
        converted = view.directed && !incoming && n >= 32768
                 && arcs >= n && arcs <= 12 * n && n + arcs >= (1u << 17)
                 && can_parallel();
        round_share = converted && !w;
        const bool pack = Slices::suitable(view, incoming || converted);
        const bool gather = incoming || pack || converted;
        std::vector<unsigned> cursor;
        std::vector<unsigned char> step;
        sinks.reserve(n);
        if (gather) {
            row.resize(n + 1);
            for (std::size_t j = 0; j < dst.size(); ++j)
                if (converted || !w || w[j] != 0.) ++row[dst[j] + 1];
            const int peak = *std::max_element(row.begin(), row.end());
            has_hubs = peak >= 128;
            if (view.single_successor && peak <= 1) {
                // A nonempty row has exactly one positive probability, 1.
                // Store just the incoming source, with -1 for an empty column.
                one_to_one = true;
                row.assign(n, -1);
                for (std::size_t u = 0; u < n; ++u) {
                    const int j = offsets[u];
                    if (j == offsets[u + 1] || (w && !w[j])) {
                        sinks.push_back(static_cast<int>(u));
                    } else {
                        row[dst[j]] = static_cast<int>(u);
                    }
                }
                return;
            }
            if (pack) slices.reset(new Slices(row, cursor, step));
            else std::partial_sum(row.begin(), row.end(), row.begin());
            source.resize(row.back());
            probability.resize(row.back());
        } else {
            if (w) probability.resize(dst.size());
            else reciprocal.resize(n);
        }
        // Rows validates finite, nonnegative costs. Form a probability once
        // per edge. Divide subnormals directly and scale overflowed row sums.
        for (std::size_t u = 0; u < n; ++u) {
            const int a = offsets[u], b = offsets[u+1];
            double sum = w ? eg_rank::row_sum(w + a, b - a) : double(b - a);
            if (sum == 0.) {
                sinks.push_back(static_cast<int>(u));
                if (!converted) continue;
                sum = 1.;  // Preserve zero positions at scatter checkpoints.
            }
            double peak = 1.;
            if (!std::isfinite(sum)) {
                peak = *std::max_element(w + a, w + b);
                sum = eg_rank::row_sum(w + a, b - a, peak);
            }
            const double unit = w ? 0. : 1. / sum;
            if (!gather && !w) {
                reciprocal[u] = unit;
                continue;
            }
            if (!gather && peak == 1.) {
                for (int j = a; j < b; ++j) probability[j] = w[j] / sum;
                continue;
            }
            for (int j = a; j < b; ++j) {
                if (!converted && w && !w[j]) continue;
                const double value = w ? (w[j] / peak) / sum : unit;
                if (gather) {
                    const int v = dst[j];
                    const int k = pack ? static_cast<int>(cursor[v]) : row[v]++;
                    if (pack) cursor[v] += step[v];
                    source[k] = static_cast<int>(u);
                    probability[k] = value;
                } else probability[j] = value;
            }
        }
        if (pack) return;  // Cursor writes left the scalar offsets intact.
        if (gather) {
            std::move_backward(row.begin(), row.end() - 1, row.end());
            row[0] = 0;
        } else {
            outgoing.reset(new eg_rank::Scatter(view.csr, sinks.size()));
        }
    }

    template <bool measure>
    void iterate(double* out, double alpha, int limit, double tol, bool lazy) const {
        if (!n) return;
        if (regular) {
            uniform_rank(out, alpha, limit, tol, lazy);
            return;
        }
        std::fill_n(out, n, 1. / n);
        if (sinks.size() == n) return;
        if (outgoing) {
            eg_rank::scatter_rank<false, measure>(*outgoing, sinks, reciprocal,
                probability, out, n, alpha, limit, tol, lazy);
            eg_rank::normalize_output(out, out, n);
            return;
        }
        if (one_to_one) gather<measure, false, false, true>(out, alpha, limit, tol, lazy);
        else if (slices) reduce<measure, true>(out, alpha, limit, tol, lazy);
        else reduce<measure, false>(out, alpha, limit, tol, lazy);
    }

    template <bool measure, bool pack>
    void reduce(double* out, double alpha, int limit, double tol, bool lazy) const {
        if (has_hubs && eg_rank::tight(n, tol))
            gather<measure, true, pack>(out, alpha, limit, tol, lazy);
        else
            gather<measure, false, pack>(out, alpha, limit, tol, lazy);
    }

    template <bool measure, bool split = false>
    void gather_slices(const double* x, double* y, double alpha, double base,
                       bool lazy, double* delta, std::size_t slot = 0, std::size_t width = 1) const {
        if (round_share) slices->apply<measure, split, true>(
            x, y, source.data(), probability.data(), alpha, base, lazy, delta, slot, width);
        else slices->apply<measure, split>(
            x, y, source.data(), probability.data(), alpha, base, lazy, delta, slot, width);
    }

    template <bool measure, bool precise, bool pack, bool single>
    void scalar(const double* x, double* y, double alpha, double base, bool lazy,
                double* delta, std::size_t first, std::size_t last) const {
        for (std::size_t v = first; v < last; ++v) {
            double acc = 0.;
            if (single) {
                if (row[v] >= 0) acc = x[row[v]];
            } else if (precise && row[v+1] - row[v] >= 128 && !converted) {
                double error = 0.;
                const std::size_t end = row[v+1];
                std::size_t start = row[v];
                // Four independent chains expose more of a hub's
                // incoming reads. Fold partial sums in row order.
                for (; start + 256 <= end; start += 256) {
                    double part[4] = {};
                    for (auto j = start; j < start + 64; ++j) {
                        for (int b = 0; b < 4; ++b) {
                            const auto k = j + 64 * b;
                            part[b] += x[source[k]] * probability[k];
                        }
                    }
                    for (double sum : part) eg_rank::compensated_add(acc, error, sum);
                }
                for (; start < end; start += 64) {
                    const auto stop = std::min(end, start + 64);
                    double part = 0.;
                    for (auto j = start; j < stop; ++j)
                        part += x[source[j]] * probability[j];
                    eg_rank::compensated_add(acc, error, part);
                }
            } else if (precise && row[v+1] - row[v] >= 128) {
                double error = 0.;
                const std::size_t end = row[v+1];
                const auto fold = [&](std::size_t begin, std::size_t stop) {
                    double part = 0.;
                    if (round_share) {
                        for (auto j = begin; j < stop; ++j) {
                            const double share = x[source[j]] * probability[j];
                            part += share;
                        }
                    } else for (auto j = begin; j < stop; ++j)
                        part += x[source[j]] * probability[j];
                    eg_rank::compensated_add(acc, error, part);
                };
                auto start = static_cast<std::size_t>(row[v]);
                fold(start, start + 128);
                start += 128;
                for (; start < end; start += 64) fold(start, std::min(end, start + 64));
                if (start == end) fold(end, end);
            } else if (round_share) {
                for (int j = row[v]; j < row[v+1]; ++j) {
                    const double share = x[source[j]] * probability[j];
                    acc += share;
                }
            } else {
                for (int j = row[v]; j < row[v+1]; ++j)
                    acc += x[source[j]] * probability[j];
            }
            const double value = base + alpha * acc;
            const auto dest = pack ? static_cast<std::size_t>(slices->vertex[v]) : v;
            if (measure) delta[v % 8] += std::abs(value - x[dest]);
            y[dest] = lazy ? 0.5 * (x[dest] + value) : value;
        }
    }

    static bool can_parallel() {
#ifdef _OPENMP
        if (omp_in_parallel()) return false;
#endif
        return easygraph::egmgpu::host_worker_cap(4) > 1 && std::thread::hardware_concurrency() > 1;
    }

    static bool ambiguous(double change, double target, std::size_t count) {
        // Nonnegative residuals. Both sums have at most count additions
        // plus the partial lanes. Only repeat when the rounding intervals
        // could overlap the requested stopping tolerance.
        const double margin = (count + 64) * 4 * std::numeric_limits<double>::epsilon();
        return std::abs(change - target) <= (change + target) * margin;
    }

    template <bool precise, bool pack>
    double ordered_change(const double* x, double* y, double alpha, double base,
                          bool lazy) const {
        // A transition converted from scatter must test convergence in
        // original vertex order. Read raw scores before any lazy average.
        // Ordinary gather uses the same lane order as a single worker.
        double lane[8] = {};
        if (!converted || lazy) {
            const bool average = lazy && !converted;
            if (pack) gather_slices<true>(x, y, alpha, base, average, lane);
            const auto start = pack ? static_cast<std::size_t>(slices->finish.back()) : 0;
            scalar<true, precise, pack, false>(x, y, alpha, base, average, lane, start, n);
            if (!converted) return std::accumulate(lane, lane + 8, 0.);
            std::fill_n(lane, 8, 0.);
        }
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            for (std::size_t j = 0; j < 8; ++j)
                lane[j] += std::abs(x[i+j] - y[i+j]);
        }
        double change = std::accumulate(lane, lane + 8, 0.);
        for (; i < n; ++i) change += std::abs(x[i] - y[i]);
        if (lazy) {
            for (std::size_t j = 0; j < n; ++j) y[j] = .5 * (x[j] + y[j]);
        }
        return change;
    }

    std::size_t rank_width(int limit) const {
        if (limit < 3 || n < 32768 || n + source.size() < (1u << 17)) return 1;
#ifdef _OPENMP
        if (omp_in_parallel()) return 1;
#endif
        const auto cap = easygraph::egmgpu::host_worker_cap(4);
        if (cap <= 1) return 1;
        const auto work = std::min<std::size_t>(cap, (n + source.size()) >> 16);
        return std::min<std::size_t>(work, std::thread::hardware_concurrency());
    }

    template <bool measure, bool precise, bool pack>
    bool parallel(double*& x, double*& y, double alpha, int limit, double tol,
                  bool lazy, std::size_t width) const {
        // Divide each sliced degree class equally, then split the tail by
        // arc and vertex counts. Each output coordinate has a single writer.
        std::size_t cuts[9] = {};
        cuts[0] = pack ? slices->finish.back() : 0;
        cuts[width] = n;
        const auto cost = [&](std::size_t v) { return 2*v + row[v]; };
        const auto total = cost(n) - cost(cuts[0]);
        for (std::size_t slot = 1; slot < width; ++slot) {
            const auto target = cost(cuts[0]) + total * slot / width;
            auto lo = cuts[slot-1], hi = n;
            while (lo < hi) {
                const auto mid = (hi + lo) / 2;
                if (cost(mid) < target) lo = mid + 1;
                else hi = mid;
            }
            cuts[slot] = lo;
        }
        struct alignas(64) Residual { double lane[8]; };
        Residual residuals[8];
        double base = (1. - alpha + alpha * eg_rank::sink_mass(sinks, x)) / n;
        int remaining = limit;
        auto work = [&](std::size_t slot) {
            auto* delta = residuals[slot].lane;
            if (measure) std::fill_n(delta, 8, 0.);
            if (pack) gather_slices<measure, true>(
                x, y, alpha, base, lazy, delta, slot, width);
            scalar<measure, precise, pack, false>(
                x, y, alpha, base, lazy, delta, cuts[slot], cuts[slot+1]);
        };
        auto finish = [&] {
            if (measure) {
                const double target = tol * n;
                double change = 0.;
                for (std::size_t j = 0; j < width; ++j)
                    change = std::accumulate(residuals[j].lane, residuals[j].lane + 8, change);
                if (ambiguous(change, target, n))
                    change = ordered_change<precise, pack>(x, y, alpha, base, lazy);
                if (change < target) remaining = 1;
            }
            std::swap(x, y);
            if (--remaining == 0) return true;
            base = (1. - alpha + alpha * eg_rank::sink_mass(sinks, x)) / n;
            return false;
        };
        return rank_rounds(width, work, finish);
    }

    template <bool measure, bool precise, bool pack, bool single = false>
    void gather(double* out, double alpha, int limit, double tol, bool lazy) const {
        // On paths the two consecutive score vectors can stream through
        // matching page offsets. Leave room to separate those offsets when
        // they get close, including after swapping the vectors.
        std::vector<double> buffer(n + (single ? 64 : 0));
        auto* x = out;
        auto* y = buffer.data();
        if (single) {
            const auto gap = reinterpret_cast<std::uintptr_t>(y)
                           - reinterpret_cast<std::uintptr_t>(x);
            if (((gap + 256u) & 4095u) < 512u) y += 64;
        }
        const auto width = single ? 1 : rank_width(limit);
        if (width > 1 && parallel<measure, precise, pack>(x, y, alpha, limit, tol, lazy, width)) {
            eg_rank::normalize_output(x, out, n);
            return;
        }
        for (int iter = 0; iter < limit; ++iter) {
            const double lost = eg_rank::sink_mass(sinks, x);
            double delta[8] = {};
            const double base = (1. - alpha + alpha * lost) / n;
            if (pack)
                gather_slices<measure>(x, y, alpha, base, lazy, delta);
            const std::size_t tail = pack ? slices->finish.back() : 0;
            scalar<measure, precise, pack, single>(x, y, alpha, base, lazy, delta, tail, n);
            double change = measure ? std::accumulate(delta, delta + 8, 0.) : 0.;
            if (measure && converted && ambiguous(change, tol * n, n))
                change = ordered_change<precise, pack>(x, y, alpha, base, lazy);
            std::swap(x, y);
            if (measure && change < tol * n) break;
        }
        eg_rank::normalize_output(x, out, n);
    }

    py::array_t<double> dense(double alpha, int limit, double tolerance, bool lazy) const {
        if (!(alpha >= 0 && alpha <= 1) || !std::isfinite(tolerance) || tolerance < 0 || limit < 1)
            throw py::value_error("Invalid PageRank parameters");
        py::array_t<double> result(n);
        auto* out = result.mutable_data();
        {
            py::gil_scoped_release unlocked;
            if (tolerance > 0) iterate<true>(out, alpha, limit, tolerance, lazy);
            else iterate<false>(out, alpha, limit, tolerance, lazy);
        }
        return result;
    }
};

inline std::shared_ptr<HostRank> transition(const eg_centrality::Rows& view, bool weighted) {
    py::gil_scoped_release unlocked;
    return std::make_shared<HostRank>(view, weighted);
}
}  // namespace eg_walk
