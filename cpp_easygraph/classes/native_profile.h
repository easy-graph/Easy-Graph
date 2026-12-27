#pragma once

#include "directed_graph.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace native_views {
// Planning must not create the public adjacency and its attribute proxies.
// Borrow an existing _gpu_csr topology, but leave a cold graph free to build
// its first requested weight column in the same pass as the topology.
inline std::uint64_t native_arc_count(const Graph& graph) {
    if (graph.csr_graph) return graph.csr_graph->E.size();
    std::uint64_t arcs = 0;
    for (const auto& row : graph.adj) arcs += row.second.size();
    return arcs;
}

inline py::object native_profile(const Graph& graph, std::uint64_t budget) {
    const auto& csr = graph.csr_graph;
    if (csr && csr->contiguous_zero_based) return py::none();
    const auto n = graph.node.size();
    if (n != static_cast<size_t>(graph.id) || n != graph.adj.size())
        return py::none();
    const bool directed = dynamic_cast<const DiGraph*>(&graph) != nullptr;
    const bool loops = !directed && (!csr || !csr->simple_sorted_topology);
    std::vector<int> rank(directed || !budget ? 0 : n + 1);
    std::uint64_t arcs = 0, total = 0, peak = 0, squares = 0;
    int start = 0;
    if (csr && rank.empty() && !loops) {
        // The sum of squared degrees fits since the CSR uses int32 offsets.
        total = arcs = csr->E.size();
        for (size_t u = 1; u <= n; ++u) {
            const std::uint64_t degree = csr->V[u] - csr->V[u - 1];
            if (!start && degree) start = static_cast<int>(u);
            peak = std::max(peak, degree);
            squares += degree * degree;
        }
    } else {
        int position = 0;
        for (const auto& row : graph.adj) {
            const int u = row.first;
            if (!rank.empty()) rank.at(u) = position++;
            const auto size = row.second.size();
            const std::uint64_t degree = size + (loops && row.second.count(u));
            if (size && (!start || u < start)) start = u;
            arcs += size;
            total += degree;
            peak = std::max(peak, degree);
            if (std::numeric_limits<std::uint64_t>::max() - squares < degree * degree)
                return py::none();  // Python can accumulate arbitrary-size integers.
            squares += degree * degree;
        }
    }

    // Graph::get_adj inserts undirected mirrors from earlier rows first,
    // followed by the remaining neighbors in native row order. A sorted CSR
    // would change the last vertex reached when a sweep exhausts its budget.
    std::uint64_t inspected = 0;
    std::vector<int> earlier;
    auto before = [&](int a, int b) { return rank.at(a) < rank.at(b); };
    auto sweep = [&](int source, std::uint64_t limit) {
        std::vector<std::pair<int, int>> queue{{source, 0}};
        std::unordered_set<int> seen{source};
        for (size_t i = 0; i < queue.size() && inspected < limit; ++i) {
            const int u = queue[i].first;
            const int depth = queue[i].second + 1;
            const auto& row = graph.adj.at(u);
            auto visit = [&](int v) {
                ++inspected;
                if (seen.insert(v).second) queue.emplace_back(v, depth);
            };
            if (!directed) {
                earlier.clear();
                for (const auto& edge : row) {
                    if (!before(edge.first, u)) continue;
                    // Keep only the needed prefix, even for a very large hub.
                    if (earlier.size() == limit - inspected) {
                        if (!before(edge.first, earlier.front())) continue;
                        std::pop_heap(earlier.begin(), earlier.end(), before);
                        earlier.pop_back();
                    }
                    earlier.push_back(edge.first);
                    std::push_heap(earlier.begin(), earlier.end(), before);
                }
                std::sort_heap(earlier.begin(), earlier.end(), before);
                for (int v : earlier) visit(v);
            }
            for (const auto& edge : row) {
                if (inspected == limit) break;
                if (directed || !before(edge.first, u)) visit(edge.first);
            }
        }
        return queue.back();
    };
    int diameter = 0;
    if (start && budget) {
        const auto far = sweep(start, budget / 2 + budget % 2);
        diameter = std::max(far.second, sweep(far.first, budget).second);
    }

    // Match _sample_rows' stride and its rows[1::2] reduction. Count a
    // self-loop just once here, even though it adds two to undirected degree.
    py::object sample = py::none();
    if (n >= 2 && budget) {
        const double mean = static_cast<double>(total) / n;
        const auto target = std::min(n, static_cast<size_t>(
            std::min(512., std::max(1., budget / std::max(1., mean)))));
        size_t stride = (n + target - 1) / target;
        auto size = [&](size_t i) -> size_t {
            return csr ? csr->V[i + 1] - csr->V[i] : graph.adj.at(i + 1).size();
        };
        for (size_t first = 0; first < n; first += stride, stride *= 2) {
            std::uint64_t used = 0;
            for (size_t i = first; i < n; i += stride) used += size(i);
            if (used > budget) continue;
            const int half = static_cast<int>(n / 2);
            int rows = 0, remote = 0, empty = 0, light = 0;
            for (size_t i = first; i < n; i += stride) {
                const auto degree = size(i);
                ++rows;
                empty += !degree;
                light += degree < mean / 3;
                if (!degree) continue;
                if (csr) {
                    remote += i < n / 2 ? csr->E[csr->V[i + 1] - 1] >= half
                                        : csr->E[csr->V[i]] < half;
                } else {
                    for (const auto& edge : graph.adj.at(i + 1)) {
                        if ((i < n / 2) != (edge.first <= half)) {
                            ++remote;
                            break;
                        }
                    }
                }
            }
            sample = py::make_tuple(double(remote) / rows, double(empty) / rows,
                                    double(light) / rows);
            break;
        }
    }
    return py::make_tuple(arcs, total, peak, squares, diameter, inspected, sample);
}
}  // namespace native_views
