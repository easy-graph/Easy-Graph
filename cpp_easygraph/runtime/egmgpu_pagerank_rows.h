#pragma once

#include "egmgpu_weight_column.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace easygraph { namespace egmgpu {

// The pull kernel divides before multiplying. Scale both the incoming
// weights and the outgoing sum of a source by the same power of two.
// With int32 row lengths this leaves ample headroom for both operations.
inline std::uint64_t page_rank_magnitude(double weight,
        const char* error = "PageRank weights must be finite and nonnegative") {
    std::uint64_t bits;
    static_assert(sizeof(bits) == sizeof(weight) && std::numeric_limits<double>::is_iec559,
                  "PageRank requires binary64");
    std::memcpy(&bits, &weight, sizeof(bits));
    if (bits == (UINT64_C(1) << 63)) return 0;  // Negative zero.
    if (bits >= (UINT64_C(2047) << 52))
        throw std::invalid_argument(error);
    return bits;
}

// A floating-point integer check can accept a subnormal as zero under DAZ.
// Preserve this exception across commits, even in a currently unscaled row.
inline bool page_rank_byte_sums_safe(const std::vector<double>& certified) {
    for (double weight : certified) {
        const auto bits = page_rank_magnitude(weight);
        if (bits && bits < (UINT64_C(1) << 52)) return false;
    }
    return true;
}

inline int page_rank_shift(std::uint64_t maximum) {
    constexpr std::uint64_t bias = 1023;
    if (maximum >= ((bias + 512) << 52)) return -512;
    if (maximum && maximum < ((bias - 512) << 52)) return 512;
    return 0;
}

inline double page_rank_weight(double weight, int shift) {
    if (!shift) return weight;
    if (shift > 0) {
        // Read subnormals as integer multiples of 2^-1074 even with DAZ.
        const auto bits = page_rank_magnitude(weight);
        if (bits && bits < (UINT64_C(1) << 52))
            return std::ldexp(static_cast<double>(bits), shift - 1074);
    }
    return std::ldexp(weight, shift);
}

inline int page_rank_row_shift(const double* weights, std::size_t count) {
    std::uint64_t maximum = 0;
    for (std::size_t i = 0; i < count; ++i)
        maximum = std::max(maximum, page_rank_magnitude(weights[i]));
    return page_rank_shift(maximum);
}

// Borrow ordinary columns. Only the private transpose input can be modified.
inline std::size_t prepare_page_rank_weights(const std::vector<int>& offsets,
        const std::vector<double>& raw, std::vector<double>& storage) {
    std::size_t scaled = 0;
    for (std::size_t row = 1; row < offsets.size(); ++row) {
        const auto first = offsets[row - 1], last = offsets[row];
        if (first == last) continue;
        const int shift = page_rank_row_shift(raw.data() + first, last - first);
        if (!shift) continue;
        if (&raw != &storage && !scaled) storage = raw;
        for (int i = first; i < last; ++i)
            storage[i] = page_rank_weight(raw[i], shift);
        ++scaled;
    }
    return scaled;
}

// Visit a committed row in CSR order without expanding its entire column.
template<class Visitor>
inline void visit_page_rank_row(const WeightColumn& column, int first, int last,
                                Visitor visit) {
    if (!column.sparse() && !column.packed()) {
        visit(column.data() + first, last - first);
        return;
    }
    std::array<double, 1024> block;
    while (first < last) {
        const int count = std::min(last - first, static_cast<int>(block.size()));
        column.copy_range(first, count, block.data());
        visit(block.data(), count);
        first += count;
    }
}

struct PageRankRowEdit {
    int row;
    int before_shift;
    int after_shift;
    double total;
};

// A scale change also changes unedited sibling arcs, possibly on other
// devices. The first pass finds the new scale without ever summing huge
// raw values. The second pass matches the full transpose's addition order.
inline PageRankRowEdit page_rank_row_edit(int row, int first, int last,
        const WeightColumn& before, const WeightColumn& after, bool parent_has_scaled_rows) {
    auto shift = [&](const WeightColumn& column) {
        std::uint64_t maximum = 0;
        visit_page_rank_row(column, first, last, [&](const double* values, int count) {
            for (int i = 0; i < count; ++i)
                maximum = std::max(maximum, page_rank_magnitude(values[i]));
        });
        return page_rank_shift(maximum);
    };
    PageRankRowEdit edit{row, parent_has_scaled_rows ? shift(before) : 0, shift(after), 0.0};
    if (!edit.after_shift) {
        edit.total = after.sum_range(first, last);
    } else {
        visit_page_rank_row(after, first, last, [&](const double* values, int count) {
            for (int i = 0; i < count; ++i)
                edit.total += page_rank_weight(values[i], edit.after_shift);
        });
    }
    return edit;
}

inline double page_rank_sum(const std::vector<double>& values, bool dangling,
                            bool already_reduced = false) {
    double total = 0.0;
    for (double value : values) {
        if (!already_reduced) total += value;
        if (!(value >= 0.0) || !std::isfinite(value) || !std::isfinite(total))
            throw std::runtime_error(dangling ? "Invalid PageRank dangling mass"
                                              : "Invalid PageRank residual");
    }
    return already_reduced ? values.front() : total;
}

inline bool page_rank_converged(double residual, double n, double tolerance) {
    if (!(residual >= 0.0) || !std::isfinite(residual))
        throw std::runtime_error("Invalid PageRank residual");
    return tolerance > std::numeric_limits<double>::max() / n || residual <= n * tolerance;
}

}}  // namespace easygraph::egmgpu
