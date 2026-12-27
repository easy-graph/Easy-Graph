#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace easygraph { namespace egmgpu {

inline std::size_t bfs_batch_rows(std::size_t vertices, std::size_t sources) {
    // d_bfs_int_to_double uses signed int even for the final grid-stride
    // increment. Reserve that increment as well as the last valid index.
    constexpr std::size_t limit = std::numeric_limits<int>::max() - 65535 * 256 + 1;
    if (!vertices || !sources) return sources;
    if (vertices > limit)
        throw std::overflow_error("One BFS row exceeds the CUDA conversion index range");
    if (sources <= limit / vertices) return sources;
    // Bound temporary rows when the final matrix already exceeds 15 GiB.
    return std::max<std::size_t>(1, (std::size_t(1) << 26) / vertices);
}

// Only edges attaining a final GPU distance can discover a vertex. Follow
// those edges in public order, including zero-cost ties, up to the target.
template <class Csr, class Links>
void project_target(const Csr& csr, const Links* links,
                    const std::vector<double>* weights, int source, int target,
                    bool bellman, double* row) {
    const double stop = row[target];
    if (!std::isfinite(stop)) return;
    const auto n = csr.V.size() - 1;
    const auto infinity = std::numeric_limits<double>::infinity();
    if (bellman || source == target) {
        std::fill_n(row, n, infinity);
        row[target] = stop;
        return;
    }

    using Entry = std::tuple<double, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry> > heap;
    std::vector<int> hops;
    std::size_t head = 0;
    std::vector<unsigned char> state(n);
    int u = source, ticket = 0;
    for (;;) {
        state[u] = 2;
        if (u == target) break;
        auto visit = [&](int v, double cost, int order) {
            if (state[v] || row[v] > stop || row[u] + cost != row[v]) return;
            state[v] = 1;
            if (weights) heap.emplace(row[v], order, v);
            else hops.push_back(v);
        };
        if (links) {
            // Native links are one-based and run backwards within a row.
            const auto first = hops.size();
            ticket += links->degree[u + 1];
            int next = ticket;
            for (int p = links->head[u + 1]; p != -1; p = links->edges[p].next)
                visit(links->edges[p].to - 1, links->edges[p].w, --next);
            if (!weights) std::reverse(hops.begin() + first, hops.end());
        } else {
            for (int p = csr.V[u]; p < csr.V[u + 1]; ++p)
                visit(csr.E[p], weights ? (*weights)[p] : 1., ++ticket);
        }
        if (weights) {
            if (heap.empty()) break;
            u = std::get<2>(heap.top());
            heap.pop();
        } else {
            if (head == hops.size()) break;
            u = hops[head++];
        }
    }
    if (state[target] != 2)
        throw std::runtime_error("The returned target distance has no shortest path");
    for (std::size_t v = 0; v < n; ++v)
        if (state[v] != 2) row[v] = infinity;
}

// CUDA receives only valid origins. Expand in place from the back so each
// missing origin has an empty distance mapping at its requested position.
template <class Csr, class Links>
void finish_path_rows(const Csr& csr, const Links* links,
                      const std::vector<double>* weights, const std::vector<int>& sources,
                      const std::vector<std::size_t>& missing, int target,
                      bool bellman, double* rows) {
    const auto n = csr.V.size() - 1;
    auto gaps = missing.size();
    for (auto i = sources.size() + gaps; i > 0 && (gaps || target >= 0);) {
        --i;
        double* row = rows + i * n;
        if (gaps && missing[gaps - 1] == i) {
            std::fill_n(row, n, std::numeric_limits<double>::infinity());
            --gaps;
            continue;
        }
        if (gaps) std::copy_n(rows + (i - gaps) * n, n, row);
        if (target >= 0)
            project_target(csr, links, weights, sources[i - gaps], target, bellman, row);
    }
}

}}  // namespace easygraph::egmgpu
