#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gpu_easygraph {
namespace bellman {

// Finite binary64 costs are signed integers in units of 2^-1074. The
// largest takes 2098 bits. A walk of V int32 edges adds at most 31 bits.
// Bias zero by the high bit so lexicographic comparison is signed order.
struct Potential {
    std::array<std::uint64_t, 34> words = {{std::uint64_t(1) << 63}};

    void adjust(int i, std::uint64_t value, bool subtract) {
        while (value) {
            const auto old = words[i];
            words[i] = subtract ? old - value : old + value;
            value = subtract ? words[i] > old : words[i] < old;
            --i;
        }
    }

    void add(double weight) {
        std::uint64_t bits;
        std::memcpy(&bits, &weight, sizeof(bits));
        const bool subtract = bits >> 63;
        const int exponent = (bits >> 52) & 2047;
        const auto hidden = std::uint64_t(1) << 52;
        const auto mantissa = (bits & (hidden - 1)) | (exponent ? hidden : 0);
        const int shift = exponent ? exponent - 1 : 0;
        const int i = static_cast<int>(words.size()) - 1 - shift / 64;
        const int offset = shift % 64;
        adjust(i, mantissa << offset, subtract);
        if (offset) adjust(i - 1, mantissa >> (64 - offset), subtract);
    }

    // Round once, after all cancellations. Keep the leading 64 bits and
    // consult the entire tail to distinguish a tie from a larger remainder.
    double rounded() const {
        auto magnitude = *this;
        auto& digits = magnitude.words;
        const auto high = std::uint64_t(1) << 63;
        const bool negative = !(digits[0] & high);
        digits[0] ^= high;
        if (negative) {
            for (auto& word : digits) word = ~word;
            magnitude.adjust(static_cast<int>(digits.size()) - 1, 1, false);
        }
        auto it = digits.begin();
        while (it != digits.end() && !*it) ++it;
        if (it == digits.end()) return 0.;
        auto top = *it++;
        int shift = 0;
        while (!(top & high)) { top <<= 1; ++shift; }
        if (shift && it != digits.end()) {
            top |= *it >> (64 - shift);
            *it <<= shift;
        }
        auto mantissa = top >> 11;
        const auto tail = top & 2047;
        if (tail > 1024 || (tail == 1024 && ((mantissa & 1) ||
            std::any_of(it, digits.end(), [](std::uint64_t w) { return w != 0; }))))
            ++mantissa;
        const int exponent = static_cast<int>(digits.end() - it) * 64 - shift + 11 - 1074;
        return std::ldexp(negative ? -double(mantissa) : double(mantissa), exponent);
    }
};

// Rebuild a suspect row from its source. Only improvements enter the queue.
// Keep exact binary64 labels in the output itself and widen lazily, including
// through overflowing prefixes that may still lead to a negative cycle.
inline bool correct_row(const int* offsets, const int* columns, const double* weights,
                        int vertices, int source, double* distance, bool& overflow) {
    // FastTwoSum and the final rounding need gradual underflow even when
    // the calling thread flushes subnormal inputs or results to zero.
    std::fenv_t saved;
    if (std::fegetenv(&saved))
        throw std::runtime_error("Cannot save the Bellman-Ford floating-point environment");
    struct RestoreEnvironment {
        const std::fenv_t& env;
        ~RestoreEnvironment() { std::fesetenv(&env); }
    } restore{saved};
    if (std::fesetenv(FE_DFL_ENV))
        throw std::runtime_error("Cannot establish the Bellman-Ford floating-point environment");

    std::fill_n(distance, vertices, std::numeric_limits<double>::infinity());
    distance[source] = 0.;
    std::unordered_map<int, Potential> wide;
    std::vector<int> length(vertices);
    std::vector<bool> queued(vertices);
    std::queue<int> active;
    active.push(source);
    while (!active.empty()) {
        const int u = active.front();
        active.pop();
        queued[u] = false;
        const auto from = wide.find(u);
        const Potential* base = from == wide.end() ? nullptr : &from->second;
        for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
            const int v = columns[e];
            const double a = distance[u], b = weights[e], sum = a + b;
            const auto to = wide.find(v);
            // FastTwoSum recovers the small operand exactly iff no bits were lost.
            if (!base && to == wide.end() && std::isfinite(sum) &&
                (std::abs(a) >= std::abs(b) ? sum - a == b : sum - b == a)) {
                if (sum >= distance[v]) continue;
                distance[v] = sum;
            } else {
                Potential candidate;
                if (base) candidate = *base;
                else candidate.add(a);
                candidate.add(b);
                if (to != wide.end()) {
                    if (candidate.words >= to->second.words) continue;
                } else if (std::isfinite(distance[v])) {
                    Potential best;
                    best.add(distance[v]);
                    if (candidate.words >= best.words) continue;
                }
                wide[v] = candidate;
            }
            // A strictly improving walk with V edges repeats a vertex.
            if (v == source || v == u || (length[v] = length[u] + 1) >= vertices)
                return true;
            if (!queued[v]) {
                queued[v] = true;
                active.push(v);
            }
        }
    }
    for (const auto& entry : wide) {
        distance[entry.first] = entry.second.rounded();
        if (!std::isfinite(distance[entry.first])) overflow = true;
    }
    return false;
}

}  // namespace bellman
}  // namespace gpu_easygraph
