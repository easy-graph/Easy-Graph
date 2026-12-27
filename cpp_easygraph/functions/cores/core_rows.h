#pragma once

#include "../../classes/csr_graph.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

// A directed edge contributes one incidence at either endpoint. The
// simple projection used by other metrics would lose reciprocal edges.
namespace eg_core {

inline int size(const CSRGraph& g) {
    if (g.node_count < 0 || g.node_count >= std::numeric_limits<int>::max() ||
        g.V.size() != static_cast<std::size_t>(g.node_count) + 1 ||
        g.E.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max()) || g.V[0] != 0 ||
        g.V.back() != static_cast<int>(g.E.size()))
        throw std::invalid_argument("Invalid native CSR geometry");
    return static_cast<int>(g.node_count);
}

inline void validate(const int* dst, int count, int n) {
    for (int i = 0; i < count; ++i)
        if (dst[i] < 0 || dst[i] >= n)
            throw std::invalid_argument("CSR endpoint is outside the vertex domain");
}

// The same reverse offsets are also used for the efficiency denominator.
// Never publish a partial transpose after a failed allocation or validation.
inline void transpose(CSRGraph& g) {
    std::lock_guard<std::mutex> lock(g.reverse_mutex);
    if (g.reverse_ready) return;
    const int n = size(g);
    if (!std::is_sorted(g.V.begin(), g.V.end())) throw std::invalid_argument("Invalid CSR offsets");
    std::vector<int> ptr(n + 1), src(g.E.size());
    for (int v : g.E) {
        if (v < 0 || v >= n)
            throw std::invalid_argument("CSR endpoint is outside the vertex domain");
        ++ptr[v + 1];
    }
    for (int v = 0; v < n; ++v) ptr[v + 1] += ptr[v];
    // Use each offset as a fill cursor, then shift it back in place.
    for (int u = 0; u < n; ++u)
        for (int j = g.V[u]; j < g.V[u + 1]; ++j) src[ptr[g.E[j]]++] = u;
    for (int v = n; v > 0; --v) ptr[v] = ptr[v - 1];
    ptr[0] = 0;
    g.reverse_V.swap(ptr);
    g.reverse_E.swap(src);
    g.reverse_ready = true;
}

// Ordinary undirected graphs store both directions by construction. Native
// bulk callers can supply arbitrary arrays, including unsorted rows.
inline void check_symmetric(CSRGraph& g) {
    if (!g.contiguous_zero_based) return;
    std::lock_guard<std::mutex> lock(g.reverse_mutex);
    if (g.core_symmetric) return;
    const int n = size(g);
    if (!std::is_sorted(g.V.begin(), g.V.end())) throw std::invalid_argument("Invalid CSR offsets");
    const std::vector<int>* ids = &g.E;
    std::vector<int> sorted;
    std::vector<int> cursor(g.V.begin(), g.V.end() - 1);
    if (!g.simple_sorted_topology) {
        validate(g.E.data(), g.V.back(), n);
        for (int i = 0; i < n; ++i) {
            if (!std::is_sorted(g.E.begin() + g.V[i], g.E.begin() + g.V[i + 1])) {
                if (ids == &g.E) {
                    sorted = g.E;
                    ids = &sorted;
                }
                std::sort(sorted.begin() + g.V[i], sorted.begin() + g.V[i + 1]);
            }
        }
    }
    for (int u = 0; u < n; ++u) {
        for (int j = g.V[u]; j < g.V[u + 1]; ++j) {
            int v = (*ids)[j];
            if (cursor[v] >= g.V[v + 1] || (*ids)[cursor[v]++] != u)
                throw std::invalid_argument("Undirected core requires reciprocal adjacency");
        }
    }
    g.core_symmetric = true;
}

struct Rows {
    int n;
    const int* row;
    const int* col;
    const int* back;
    const int* src;

    int degree(int v) const {
        std::int64_t count = row[v + 1] - row[v];
        if (back) {
            count += back[v + 1] - back[v];
        } else {
            for (int j = row[v]; j < row[v + 1]; ++j) count += col[j] == v;
        }
        if (count >= std::numeric_limits<int>::max())
            throw std::overflow_error("Degree exceeds the native core limit");
        return static_cast<int>(count);
    }
};

// Batagelj and Zaversnik's bucket algorithm. Return in public node order.
// Both adjacency views are read-only. Each incidence is examined once
// during peeling and each degree decrement costs a single swap.
template <class Number>
inline void decompose(const Rows& graph, Number* core) {
    const int n = graph.n;
    int maximum = 0;
    for (int i = 0; i < n; ++i) {
        const int degree = graph.degree(i);
        maximum = std::max(maximum, degree);
        core[i] = degree;
    }
    std::vector<int> bins(maximum + 1), order(n), position(n);
    for (int i = 0; i < n; ++i) ++bins[core[i]];
    int next = 0;
    for (auto& count : bins) {
        int old = count;
        count = next;
        next += old;
    }
    for (int i = 0; i < n; ++i) {
        position[i] = bins[core[i]]++;
        order[position[i]] = i;
    }
    for (int i = maximum; i > 0; --i) bins[i] = bins[i - 1];
    bins[0] = 0;
    for (int u : order) {
        auto reduce = [&](const int* row, const int* col) {
            for (int j = row[u]; j < row[u + 1]; ++j) {
                const int v = col[j];
                if (core[v] <= core[u]) continue;
                const int first = bins[core[v]]++;
                const int other = order[first];
                std::swap(order[position[v]], order[first]);
                std::swap(position[v], position[other]);
                --core[v];
            }
        };
        reduce(graph.row, graph.col);
        if (graph.back) reduce(graph.back, graph.src);
    }
}

inline Rows rows(CSRGraph& graph, bool directed) {
    const int n = size(graph);
    if (directed)
        transpose(graph);
    else
        check_symmetric(graph);
    return {n, graph.V.data(), graph.E.data(), directed ? graph.reverse_V.data() : nullptr,
            directed ? graph.reverse_E.data() : nullptr};
}

#ifdef EASYGRAPH_ENABLE_GPU
inline int run(CSRGraph& graph, bool directed, int* result, double* seconds) {
    const auto view = rows(graph, directed);
    if (!view.n) return gpu_easygraph::EG_GPU_SUCC;
    if (!directed) return gpu_easygraph::k_core_into(graph.V, graph.E, result, seconds);
    {
        std::lock_guard<std::mutex> lock(graph.reverse_mutex);
        if (graph.core_degrees.empty()) {
            std::vector<int> degree(view.n);
            for (int i = 0; i < view.n; ++i) degree[i] = view.degree(i);
            graph.core_degrees.swap(degree);
        }
    }
    return gpu_easygraph::k_core_split_into(graph.V, graph.E, graph.reverse_V, graph.reverse_E,
                                            graph.core_degrees, result, seconds);
}
#endif
}  // namespace eg_core
