#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gpu_easygraph { namespace runtime {

// Upper bound on explicit temporary device allocations. This is a local
// query policy, independent of the retained-state budget.
inline std::uint64_t auto_transpose_limit(const char* setting) {
    const auto high = std::numeric_limits<std::uint64_t>::max();
    if (!setting) return high;
    std::uint64_t total = 0;
    for (auto cursor = setting; *cursor; ++cursor) {
        if (*cursor < '0' || *cursor > '9')
            throw std::invalid_argument("Invalid EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES");
        const unsigned digit = static_cast<unsigned>(*cursor - '0');
        if (total > (high - digit) / 10)
            throw std::invalid_argument("EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES exceeds uint64");
        total = total * 10 + digit;
    }
    if (!*setting)
        throw std::invalid_argument("Empty EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES");
    return total;
}

inline bool auto_transpose_candidate(std::uint64_t n, std::uint64_t m) {
    // Small rows can fit in CPU cache. Creating an accelerator handle and
    // returning host CSC have a fixed cost even for a symbolic transpose.
    const auto bound = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    return n >= (1ULL << 19) && n <= bound && m >= (1ULL << 24) && m <= bound;
}

inline std::uint64_t auto_transpose_allowance(std::uint64_t available, std::uint64_t limit) {
    // Leave room for CUDA internal allocations and other users of this
    // process. Free memory is a snapshot, not an allocation guarantee.
    const auto headroom = std::max<std::uint64_t>(512ULL << 20, available / 8U);
    return available > headroom ? std::min(limit, available - headroom) : 0;
}

}}  // namespace gpu_easygraph::runtime
