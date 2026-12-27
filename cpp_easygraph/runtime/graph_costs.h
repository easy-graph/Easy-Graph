#pragma once

// Analyze a private byte column or combine the scan with an owned copy.
// Every call receives at most INT32_MAX elements. Count exactly, including
// explicit zeroes, so reverting the last changed edge needs no graph scan.
#include <algorithm>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__x86_64__) && !defined(_MSC_VER) && (defined(__clang__) || defined(__GNUC__))
#include <immintrin.h>
#endif

namespace easygraph_costs {
using Byte = std::uint8_t;
struct Summary {
    Byte low = 255;
    Byte high = 0;
    unsigned nonunit = 0;
};

#if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__clang__) || defined(__GNUC__))
template <bool Copy>
__attribute__((target("avx2,popcnt")))
inline unsigned blocks(const Byte* src, Byte* dst, unsigned n, Summary& out) {
    auto lo = _mm256_set1_epi8(-1), hi = _mm256_setzero_si256();
    const auto one = _mm256_set1_epi8(1);
    unsigned i = 0, different = 0;
    for (; i + 32 <= n; i += 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        if (Copy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        lo = _mm256_min_epu8(lo, v);
        hi = _mm256_max_epu8(hi, v);
        const unsigned equal = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, one));
        different += __builtin_popcount(~equal);
    }
    Byte mins[32], maxs[32];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mins), lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(maxs), hi);
    out.low = *std::min_element(mins, mins + 32);
    out.high = *std::max_element(maxs, maxs + 32);
    out.nonunit = different;
    return i;
}
#endif

template <bool Copy>
inline Summary summarize(const Byte* src, Byte* dst, unsigned n) {
    Summary out;
    unsigned i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    auto lo = vdupq_n_u8(255), hi = vdupq_n_u8(0);
    const auto one = vdupq_n_u8(1);
    auto sums = vdupq_n_u32(0);
    while (i + 16 <= n) {
        // Widen the counters before any byte can wrap.
        const auto end = std::min(n, i + 16 * 240);
        auto count = vdupq_n_u8(0);
        for (; i + 16 <= end; i += 16) {
            const auto v = vld1q_u8(src + i);
            if (Copy) vst1q_u8(dst + i, v);
            lo = vminq_u8(lo, v);
            hi = vmaxq_u8(hi, v);
            count = vsubq_u8(count, vceqq_u8(v, one));
        }
        sums = vpadalq_u16(sums, vpaddlq_u8(count));
    }
    out.low = vminvq_u8(lo);
    out.high = vmaxvq_u8(hi);
    out.nonunit = i - vaddvq_u32(sums);
#elif defined(__x86_64__) && !defined(_MSC_VER) && (defined(__clang__) || defined(__GNUC__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt"))
        i = blocks<Copy>(src, dst, n, out);
#endif
    for (; i < n; ++i) {
        const Byte value = src[i];
        if (Copy) dst[i] = value;
        out.low = std::min(out.low, value);
        out.high = std::max(out.high, value);
        out.nonunit += value != 1;
    }
    return out;
}
}  // namespace easygraph_costs
