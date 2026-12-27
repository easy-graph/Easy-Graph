#pragma once

#include <algorithm>
#include <cstdint>

// A launch hint for single-device BFS. The caller has a host CSR view.
// Inspect bounded neighborhoods, never read a row without checking its
// extent, and keep all offsets in the host index type.
namespace easygraph_wave {
template<class Index>
bool narrow(const Index* rows, const Index* cols, std::int64_t n, std::int64_t m) {
    if (n < 256 || n >= (1 << 25) || m < 4 * n || m > 12 * n) return false;
    const int degree = int((m + n / 2) / n);
    auto row = [&](Index v) -> const Index* {
        if (v < 0 || v >= n) return nullptr;
        const Index start = rows[v];
        if (start < 0 || start > m - degree || rows[v+1] != start + degree)
            return nullptr;
        return cols + start;
    };
    if (!row(Index(n/8))) return false;
    // Bound the second-hop scan to 4096 arcs, including dense stencils.
    const auto probes = std::uint32_t(4096 / (degree * degree));
    for (std::uint32_t i = 0; i < probes; ++i) {
        // A power-of-two stride can revisit one column of a regular grid.
        const std::uint32_t code = i * 2654435769u + 2246822519u;
        const Index u = Index((std::int64_t(code) * n) >> 32);
        const Index* first = row(u);
        if (!first) return false;
        // The first two rings together may contain at most 3 * degree
        // distinct vertices besides u. Each first neighbor must link back.
        Index reached[37];
        auto end = reached;
        for (int j = 0; j < degree; ++j)
            if (std::find(reached, end, first[j]) == end) *end++ = first[j];
        for (int j = 0; j < degree; ++j) {
            const Index* second = row(first[j]);
            if (!second) return false;
            bool back = false;
            for (int k = 0; k < degree; ++k) {
                const Index v = second[k];
                if (v < 0 || v >= n) return false;
                back |= v == u;
                if (std::find(reached, end, v) != end) continue;
                if (end == reached + 3 * degree + 1) return false;
                *end++ = v;
            }
            if (!back) return false;
        }
        if (end <= reached + degree + 1) return false;
    }
    return true;
}
}  // namespace easygraph_wave
