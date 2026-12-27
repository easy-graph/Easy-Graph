#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

// Standalone host traversal for graph snapshots and range recovery after
// an overflowing CUDA path count. Workers share immutable adjacency arrays.
namespace eg_centrality {
// Multiplicity can be exponential in the number of vertices. Keep the common
// case in one FP64 number, moving powers of two out only near overflow.
// Brandes needs ratios, never the integer converted to a standalone double.
struct Paths {
    double value = 1.;
    int exponent = 0;

    void add(const Paths& other) {
        if (exponent == other.exponent) {
            value += other.value;
        } else if (exponent < other.exponent) {
            value = other.value + std::ldexp(value, exponent - other.exponent);
            exponent = other.exponent;
        } else {
            value += std::ldexp(other.value, other.exponent - exponent);
        }
        if (value >= 1.e270) {
            value = std::ldexp(value, -512);
            exponent += 512;
        }
    }

    double fraction(const Paths& other) const {
        const double ratio = value / other.value;
        return exponent == other.exponent ? ratio : std::ldexp(ratio, exponent - other.exponent);
    }
};

// A circular list per tick. A sentinel is both a bucket's first
// predecessor and its last successor, so decreases and removals do
// not branch on which end of the list a vertex occupies.
struct TickQueue {
    // Vertex IDs fit in signed int. Use the next 256 unsigned IDs
    // for sentinels even when the vertex count approaches INT_MAX.
    struct Node { std::uint32_t next, prev; };
    const std::uint32_t n;
    std::unique_ptr<Node[]> links;
    std::uint64_t active[4] = {};
    int cursor = 0, queued = 0;

    explicit TickQueue(int vertices)
        : n(vertices), links(n ? new Node[std::size_t(n)+256] : nullptr) {
        if (!n) return;
        for (std::uint32_t i=0; i<256; ++i) links[n+i] = {n+i,n+i};
    }

    void insert(std::uint32_t v, int slot) {
        const auto root = n+slot, next = links[root].next;
        links[v] = {next,root};
        links[root].next = links[next].prev = v;
        active[slot >> 6] |= std::uint64_t(1) << (slot & 63);
    }

    void remove(int v) {
        const auto entry = links[v];
        links[entry.prev].next = entry.next;
        links[entry.next].prev = entry.prev;
        // Only the final entry has the sentinel on both sides.
        if (entry.next == entry.prev) {
            const auto slot = entry.next - n;
            active[slot >> 6] &= ~(std::uint64_t(1) << (slot & 63));
        }
    }

    int first() const {
        int at = cursor;
        if (links[n+at].next != n+at) return at;
        auto bits = active[at >> 6] & (~std::uint64_t(0) << (at & 63));
        while (!bits) {
            at = (at + 64) & 192;
            bits = active[at >> 6];
        }
#if defined(__clang__) || defined(__GNUC__)
        return (at & 192) + __builtin_ctzll(bits);
#else
        while (links[n+at].next == n+at) ++at;
        return at;
#endif
    }

    void start(int v) {
        cursor = 0;
        queued = 1;
        insert(v, 0);
    }

    // Nonnegative edges keep every improved finite label in the queue.
    // All live labels are exact ticks in [current,current+255], so distinct
    // priorities never coincide modulo 256. A simple path and one more
    // edge at 255 ticks per edge remain exact in FP64 even at INT_MAX vertices.
    void improve(int v, double candidate, double old, double scale) {
        if (old == std::numeric_limits<double>::infinity()) ++queued;
        else remove(v);
        insert(v, static_cast<std::int64_t>(candidate * scale) & 255);
    }

    int pop_oldest() {
        cursor = first();
        const int v = static_cast<int>(links[n+cursor].prev);
        remove(v);
        --queued;
        return v;
    }

    int pop() {
        cursor = first();
        const auto root = n+cursor;
        const auto v = links[root].next, next = links[v].next;
        links[root].next = next;
        links[next].prev = root;
        active[cursor >> 6] &= ~(std::uint64_t(next == root) << (cursor & 63));
        --queued;
        return static_cast<int>(v);
    }
};

// Small frontiers need few comparisons with binary branching. Once
// several levels are live, compare sibling pairs in parallel to reduce
// dependent reads. Unweighted centrality reuses the index for BFS levels.
struct Frontier {
    std::vector<int> heap;
    const std::size_t size;
    std::unique_ptr<int[]> position;
    bool wide = false;

    Frontier(int n, bool weighted) : size(n), position(n ? new int[n] : nullptr) {
        if (weighted) heap.reserve(n);
        else if (n) std::fill_n(position.get(), size, -1);
    }

    void put(int v, const double* distance,
             double old = std::numeric_limits<double>::infinity()) {
        // Read an index only for a decrease of a still-pending label.
        // This also avoids touching n entries for a small component.
        int at;
        if (old == std::numeric_limits<double>::infinity()) {
            at = static_cast<int>(heap.size());
            heap.push_back(v);
        } else {
            at = position[v];
        }
        if (wide) place<4>(v, at, distance);
        else if (at < 127) place<2>(v, at, distance);
        else {
            // Promote a full seven-level tree once per worker. Each
            // insertion writes only to the prefix already visited.
            wide = true;
            for (int i = 1; i <= at; ++i) place<4>(heap[i], i, distance);
        }
    }

    template<int degree>
    void place(int v, int at, const double* distance) {
        while (at) {
            const int parent = (at-1)/degree;
            const int w = heap[parent];
            if (distance[w] <= distance[v]) break;
            heap[at] = w;
            position[w] = at;
            at = parent;
        }
        heap[at] = v;
        position[v] = at;
    }

    int take(const double* distance) {
        const int top = heap.front(), last = heap.back();
        heap.pop_back();
        if (!heap.empty() && !wide) {
            std::size_t at = 0;
            while (2*at+1 < heap.size()) {
                auto child = 2*at+1;
                if (child+1 < heap.size() && distance[heap[child+1]] < distance[heap[child]])
                    ++child;
                const int w = heap[child];
                if (distance[last] <= distance[w]) break;
                heap[at] = w;
                position[w] = static_cast<int>(at);
                at = child;
            }
            heap[at] = last;
            position[last] = static_cast<int>(at);
        } else if (!heap.empty()) {
            std::size_t at = 0;
            // Compare sibling pairs independently to shorten the chain
            // of dependent distance lookups on each downward step.
            while (4*at+1 < heap.size()) {
                const auto first = 4*at+1;
                auto child = first;
                if (first+3 < heap.size()) {
                    const auto a = first + (distance[heap[first+1]] < distance[heap[first]]);
                    const auto b = first+2 + (distance[heap[first+3]] < distance[heap[first+2]]);
                    child = distance[heap[b]] < distance[heap[a]] ? b : a;
                } else {
                    for (auto c = first+1; c < heap.size(); ++c)
                        if (distance[heap[c]] < distance[heap[child]]) child = c;
                }
                const int w = heap[child];
                if (distance[last] <= distance[w]) break;
                heap[at] = w;
                position[w] = static_cast<int>(at);
                at = child;
            }
            heap[at] = last;
            position[last] = static_cast<int>(at);
        }
        return top;
    }
};

// Change units only when a settled distance is huge. Until then even adding
// DBL_MAX to it rounds to a finite double. Afterwards 2^-64 leaves room to
// sum INT_MAX paths of up to INT_MAX edges each, including tentative paths.
struct DistanceSum {
    static constexpr double factor = 1. / (1ULL << 32) / (1ULL << 32);
    static constexpr double limit = std::numeric_limits<double>::max() * factor;
    double total = 0., scale = 1.;

    void rescale(double& cutoff) {
        scale = factor;
        total *= scale;
        cutoff *= scale;
    }

    double closeness(double reached, std::size_t n) const {
        if (total == 0.) return 0.;
        if (scale != 1.) return (reached * reached / (n - 1.)) * scale / total;
        return reached * reached / ((n - 1.) * total);
    }
};

struct Worker : Frontier {
    std::vector<double> distance, delta, scores;
    std::vector<Paths> sigma;
    std::vector<int> order;
    std::vector<unsigned char> seen;
    TickQueue ticks;
    double tick_scale;
    bool needs_reference = false;

    Worker(int n, bool bc, bool weighted, std::uint32_t scale = 0, bool path = false)
        : Frontier(path || (weighted && scale) ? 0 : n, weighted && !path),
          distance(path || !weighted ? 0 : n, std::numeric_limits<double>::infinity()),
          delta(bc && !path ? n : 0), scores(bc ? n : 0), sigma(bc && !path ? n : 0),
          seen(path ? n : 0, 0), ticks(weighted && scale && !path ? n : 0),
          tick_scale(scale) {
        order.reserve(n);
    }

    // Keep the ordinary loop free of scaling. Switch units at most once
    // and resume at the first large distance without replaying the prefix.
    template <bool large, class GraphRows>
    void follow(const GraphRows& csr, const double* costs, int u, double d,
                double cutoff, DistanceSum& sum) {
        while (!seen[u]) {
            if (!large && d > DistanceSum::limit) {
                sum.rescale(cutoff);
                return follow<true>(csr, costs, u, d * sum.scale, cutoff, sum);
            }
            seen[u] = 1;
            order.push_back(u);
            sum.total += d;
            const int j = csr.V[u];
            if (j == csr.V[u+1]) break;
            const double cost = costs ? costs[j] : 1.;
            d += large ? cost * DistanceSum::factor : cost;
            if (d > cutoff) break;
            u = csr.E[j];
        }
    }

    // An out-degree bound of one implies a single simple path per source.
    // Stop before the first repeated vertex. Every later vertex contributes
    // exactly one dependency to an internal vertex on that path.
    template <class GraphRows>
    double walk(const GraphRows& csr, const double* costs, int source, bool endpoints,
                double cutoff) {
        order.clear();
        DistanceSum sum;
        follow<false>(csr, costs, source, 0., cutoff, sum);
        const double reached = static_cast<double>(order.size()-1);
        if (!scores.empty()) {
            if (endpoints) scores[source] += reached;
            for (std::size_t i = 1; i < order.size(); ++i)
                scores[order[i]] += reached - i + endpoints;
        }
        for (int v : order) seen[v] = 0;
        return sum.closeness(reached, seen.size());
    }

    template <bool weighted, bool bc, bool paired = false, class GraphRows>
    DistanceSum traverse(const GraphRows& csr, const double* costs, int source, double cutoff,
                         bool& scaled) {
        const auto& ptr = csr.V;
        const auto& cols = csr.E;
        order.clear();
        if (bc) sigma[source] = Paths();
        DistanceSum sum;
        scaled = false;
        if (!weighted) {
            // Level-synchronous BFS needs a signed 32-bit level per vertex.
            // Reuse the index storage of the weighted queue. Layer boundaries
            // also make the cutoff and distance sum one operation per level.
            position[source] = 0;
            order.push_back(source);
            std::size_t first = 0;
            for (int level = 0; first < order.size(); ++level) {
                const auto stop = order.size();
                if (!bc || paired) sum.total += double(level) * double(stop-first);
                if (level+1 > cutoff) break;
                for (; first < stop; ++first) {
                    const int v = order[first];
                    for (int j=ptr[v]; j<ptr[v+1]; ++j) {
                        const int w = cols[j];
                        if (position[w] == -1) {
                            position[w] = level+1;
                            if (bc) sigma[w] = sigma[v];
                            order.push_back(w);
                        } else if (bc && position[w] == level+1) {
                            sigma[w].add(sigma[v]);
                            scaled |= sigma[w].exponent != 0;
                        }
                    }
                }
            }
        } else {
            distance[source] = 0.;
            const bool bounded = tick_scale != 0.;
            if (bounded) ticks.start(source);
            else put(source, distance.data());
            while (bounded ? ticks.queued != 0 : !heap.empty()) {
                const int v = bounded ? ticks.pop() : take(distance.data());
                order.push_back(v);
                if (!bounded && distance[v] > DistanceSum::limit && sum.scale == 1.) {
                    sum.rescale(cutoff);
                    // All shorter paths are final. The heap keys are at least
                    // as large as this one, so scaling preserves their order.
                    for (int u : order) distance[u] *= sum.scale;
                    for (int u : heap) distance[u] *= sum.scale;
                }
                const double d = distance[v];
                if (!bc || paired) sum.total += d;
                for (int j=ptr[v]; j<ptr[v+1]; ++j) {
                    const int w = cols[j];
                    const double candidate = d + costs[j] * sum.scale;
                    if (candidate > cutoff) continue;
                    const double old = distance[w];
                    if (candidate < old) {
                        distance[w] = candidate;
                        if (bc) sigma[w] = sigma[v];
                        if (bounded) ticks.improve(w, candidate, old, tick_scale);
                        else put(w, distance.data(), old);
                    } else if (bc && candidate == distance[w]) {
                        sigma[w].add(sigma[v]);
                        scaled |= sigma[w].exponent != 0;
                    }
                }
            }
        }
        return sum;
    }

    // Only mixed-range columns need this check. A vanished positive increment
    // can add a spurious shortest path, and a zero-cost tie may need reordering.
    template <class GraphRows>
    bool distinguishable(const GraphRows& csr, const double* costs, double scale) const {
        for (int v : order) {
            const double d = distance[v];
            for (int j = csr.V[v]; j < csr.V[v+1]; ++j) {
                const double target = distance[csr.E[j]];
                if (!std::isfinite(target)) continue;
                const double step = costs[j] * scale;
                if (scale != 1. && step / scale != costs[j]) return false;
                const double next = d + step;
                if (next <= target && (next <= d || (d > 0. && next <= step))) return false;
            }
        }
        return true;
    }

    template <bool weighted, bool bc, bool paired = false, class GraphRows>
    double run(const GraphRows& csr, const double* costs, int source, bool endpoints,
               double cutoff, bool check = false) {
        const auto& ptr = csr.V;
        const auto& cols = csr.E;
        bool scaled;
        const auto sum = traverse<weighted,bc,paired>(csr, costs, source, cutoff, scaled);
        if (weighted && bc && check && !distinguishable(csr, costs, sum.scale)) {
            needs_reference = true;
            return 0.;
        }
        const double reached = static_cast<double>(order.size()-1);
        if (bc) {
            if (endpoints) scores[source] += reached;
            // Walk outgoing rows again to recover tight edges. A second
            // O(m) predecessor graph per worker is unnecessary.
            for (auto it=order.rbegin(); it!=order.rend(); ++it) {
                const int v = *it;
                if (v == source) break;
                double part = 0.;
                // Vertices in the last level cannot have tight successors.
                const int next = weighted ? 0 : position[v]+1;
                const int end = !weighted && next > position[order.back()] ? ptr[v] : ptr[v+1];
                for (int j = ptr[v]; j < end; ++j) {
                    const int w = cols[j];
                    if (weighted ? (distance[v] + costs[j] * sum.scale == distance[w] &&
                                    std::isfinite(distance[w]))
                                 : next == position[w])
                        part += scaled ? sigma[v].fraction(sigma[w]) * (1. + delta[w])
                                       : delta[w];
                }
                if (scaled) {
                    delta[v] = part;
                } else {
                    part *= sigma[v].value;
                    delta[v] = (1. + part) / sigma[v].value;
                }
                scores[v] += part + endpoints;
            }
        }
        // Clear sparse traversals in proportion to the visited set. On a
        // dense traversal a single sequential clear avoids random stores.
        const auto n = weighted ? distance.size() : size;
        if (weighted) {
            const auto inf = std::numeric_limits<double>::infinity();
            if (order.size() > n / 8) std::fill(distance.begin(),distance.end(),inf);
            else for (int v : order) distance[v] = inf;
        } else {
            if (order.size() > n / 8) std::fill_n(position.get(),n,-1);
            else for (int v : order) position[v] = -1;
        }
        return sum.closeness(reached, n);
    }
};

} // namespace eg_centrality
