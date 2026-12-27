#pragma once

#include "mutual_rows.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace eg_ego {

// Input rows are already strictly sorted. Pair the two sorted lists in
// one pass without an edge-position table on unit-weight graphs. This
// specialization only runs when the doubled edge count fits native indices.
template <bool weighted>
inline void merge_simple(const std::vector<int>& v, const std::vector<int>& e,
                         const std::vector<double>* weights, Rows& out) {
    const int n = static_cast<int>(v.size()) - 1;
    std::vector<int> incoming(n + 1), rev(e.size());
    std::vector<double> reverse_weight(weighted ? e.size() : 0);
    for (int x : e) {
        if (x < 0 || x >= n) throw std::invalid_argument("Invalid structural-hole column index");
        ++incoming[x];
    }
    int cursor = 0;
    for (int x = 0; x < n; ++x) {
        const int count = incoming[x];
        incoming[x] = cursor;
        cursor += count;
    }
    // The cursors become end positions. No second copy of the offsets.
    for (int x = 0; x < n; ++x) {
        for (int j = v[x]; j < v[x + 1]; ++j) {
            const int pos = incoming[e[j]]++;
            rev[pos] = x;
            if (weighted) reverse_weight[pos] = (*weights)[j];
        }
    }
    int b = 0;
    for (int x = 0; x < n; ++x) {
        int a = v[x];
        const int end = v[x + 1], stop = incoming[x];
        double total = 0., peak = -std::numeric_limits<double>::infinity();
        while (a < end || b < stop) {
            const int left = a < end ? e[a] : n;
            const int right = b < stop ? rev[b] : n;
            const double forward = weighted && a < end ? (*weights)[a] : 1.;
            const double backward = weighted && b < stop ? reverse_weight[b] : 1.;
            const double tie = (left <= right ? forward : 0.) + (right <= left ? backward : 0.);
            out.neighbors.push_back(std::min(left, right));
            out.ties.push_back(tie);
            total += tie;
            peak = std::max(peak, tie);
            a += left <= right;
            b += right <= left;
        }
        out.offsets[x+1] = static_cast<int>(out.neighbors.size());
        if (!out.scale.empty()) out.scale[x] = {total, peak};
    }
}

// Stable scatter produces incoming rows sorted by source. Merge with each
// outgoing row once. No vertex/edge hash maps or per-pair weight lookups.
inline std::shared_ptr<Rows> build_mutual(const std::vector<int>& V,
                                          const std::vector<int>& E,
                                          const std::vector<double>* weights,
                                          bool simple, bool host_scales) {
    if (V.empty() || static_cast<size_t>(V.back()) != E.size() ||
        (weights && weights->size() != E.size()))
        throw std::invalid_argument("Invalid structural-hole CSR");
    const size_t n = V.size() - 1;
    auto layout = std::make_shared<Rows>();
    layout->offsets.resize(n + 1);
    if (host_scales) layout->scale.resize(n);
    // Directed graphs usually have unpaired arcs. Reserve their upper
    // bound for modest inputs, avoiding a full copy on vector growth. Keep
    // large representations demand-sized.
    const auto slots = E.size() <= (1U << 23) && simple ? 2 * E.size() : E.size();
    layout->neighbors.reserve(slots);
    layout->ties.reserve(slots);
    if (simple && E.size() < static_cast<size_t>(std::numeric_limits<int>::max()) / 2) {
        if (weights) merge_simple<true>(V, E, weights, *layout);
        else merge_simple<false>(V, E, weights, *layout);
        return layout;
    }
    struct Incoming { int from, original; };
    std::vector<int> start(n + 1);
    std::vector<Incoming> reverse(E.size());
    for (int target : E) {
        if (target < 0 || static_cast<size_t>(target) >= n)
            throw std::invalid_argument("Invalid structural-hole column index");
        ++start[target + 1];
    }
    for (size_t i = 1; i <= n; ++i) start[i] += start[i - 1];
    {
        auto position = start;
        for (size_t u = 0; u < n; ++u)
            for (int j = V[u]; j < V[u + 1]; ++j)
                reverse[position[E[j]]++] = {static_cast<int>(u), j};
    }
    auto cost = [&](int pos) { return weights ? (*weights)[pos] : 1.; };
    std::vector<Incoming> sorted;
    for (size_t u = 0; u < n; ++u) {
        int a = V[u], b = start[u];
        const int end = V[u + 1], stop = start[u + 1];
        const bool ordered = simple || std::is_sorted(E.begin() + a, E.begin() + end);
        if (!ordered) {
            sorted.clear();
            for (int j = a; j < end; ++j) sorted.push_back({E[j], j});
            std::stable_sort(sorted.begin(), sorted.end(),
                [](const Incoming& x, const Incoming& y) { return x.from < y.from; });
        }
        auto forward = [&](int k) { return ordered ? k : sorted[k - V[u]].original; };
        double sum = 0., maximum = -std::numeric_limits<double>::infinity();
        while (a < end || b < stop) {
            const int v = a == end ? reverse[b].from :
                          b == stop ? E[forward(a)] : std::min(E[forward(a)], reverse[b].from);
            double tie = 0.;
            while (a < end && E[forward(a)] == v) tie += cost(forward(a++));
            while (b < stop && reverse[b].from == v) tie += cost(reverse[b++].original);
            if (layout->neighbors.size() >= static_cast<size_t>(std::numeric_limits<int>::max()) - 1)
                throw std::overflow_error("Mutual CSR exceeds the native index limit");
            layout->neighbors.push_back(v);
            layout->ties.push_back(tie);
            sum += tie;
            maximum = std::max(maximum, tie);
        }
        layout->offsets[u + 1] = static_cast<int>(layout->neighbors.size());
        if (host_scales) layout->scale[u] = {sum, maximum};
    }
    return layout;
}

}  // namespace eg_ego
