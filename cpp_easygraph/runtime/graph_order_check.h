#pragma once
// Validate sorted, unique neighbors as they are copied into the graph's
// private int32 column. Requiring a strict increase everywhere except at
// recorded row starts permits vectors to straddle arbitrarily short rows.
#include <algorithm>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
namespace easygraph_order {

inline bool available() {
    return true;
}

inline int32x4_t read_ids(const std::int32_t* p) {
    return vld1q_s32(p);
}

inline int32x4_t read_ids(const std::int64_t* p) {
    // Any nonzero upper half is invalid, including for unsigned input.
    // Mark those lanes as negative without changing FPSR's saturation flag.
    const auto a = vld1q_s64(p);
    const auto b = vld1q_s64(p + 2);
    const auto lo = vcombine_s32(vmovn_s64(a), vmovn_s64(b));
    const auto hi = vcombine_s32(vshrn_n_s64(a, 32), vshrn_n_s64(b, 32));
    return vreinterpretq_s32_u32(vorrq_u32(vreinterpretq_u32_s32(lo), vmvnq_u32(vceqzq_s32(hi))));
}

template <typename Index, bool Copy = true>
inline unsigned checked_copy(const std::int32_t* row, const Index* src, std::int32_t* dest, int n,
                             int first, int last) {
    if (row[first] == row[last]) return 0;
    constexpr int tile = 8192;
    auto valid = vdupq_n_u8(255);
    auto maximum = vdupq_n_u32(0);
    auto previous = vdupq_n_s32(-1);
    int u = first;
    unsigned bad = 0;
    for (std::int64_t base = row[first]; base < row[last]; base += tile) {
        const int length = static_cast<int>(std::min<std::int64_t>(tile, row[last] - base));
        std::uint8_t starts[tile] = {};
        for (; u < last && row[u] < base + length; ++u) starts[row[u] - base] = 255;
        int j = 0;
        for (; j <= length - 16; j += 16) {
            const auto a = read_ids(src + base + j);
            const auto b = read_ids(src + base + j + 4);
            const auto c = read_ids(src + base + j + 8);
            const auto d = read_ids(src + base + j + 12);
            const auto ab = vmaxq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b));
            const auto cd = vmaxq_u32(vreinterpretq_u32_s32(c), vreinterpretq_u32_s32(d));
            maximum = vmaxq_u32(maximum, vmaxq_u32(ab, cd));
            const auto aa = vcgtq_s32(a, vextq_s32(previous, a, 3));
            const auto bb = vcgtq_s32(b, vextq_s32(a, b, 3));
            const auto cc = vcgtq_s32(c, vextq_s32(b, c, 3));
            const auto dd = vcgtq_s32(d, vextq_s32(c, d, 3));
            const auto lo = vmovn_u16(vmovn_high_u32(vmovn_u32(aa), bb));
            const auto hi = vmovn_u16(vmovn_high_u32(vmovn_u32(cc), dd));
            const auto order = vorrq_u8(vcombine_u8(lo, hi), vld1q_u8(starts + j));
            valid = vandq_u8(valid, order);
            if (Copy) {
                vst1q_s32(dest + base + j, a);
                vst1q_s32(dest + base + j + 4, b);
                vst1q_s32(dest + base + j + 8, c);
                vst1q_s32(dest + base + j + 12, d);
            }
            previous = d;
        }
        // Only the final tile can have a tail.
        std::int64_t prev = vgetq_lane_s32(previous, 3);
        for (; j < length; ++j) {
            const auto v = src[base + j];
            bad |= v < 0 || v >= n || (!starts[j] && v <= prev);
            if (Copy) dest[base + j] = static_cast<std::int32_t>(v & 0x7fffffff);
            prev = v;
        }
    }
    return bad || vminvq_u8(valid) != 255 || vmaxvq_u32(maximum) >= static_cast<unsigned>(n);
}

#elif defined(__x86_64__) && !defined(_MSC_VER) &&    \
    ((defined(__clang__) && __clang_major__ >= 10) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 9))
#include <immintrin.h>
namespace easygraph_order {

inline bool available() {
    return __builtin_cpu_supports("avx2");
}

__attribute__((target("avx2"))) inline __m256i read_ids(const std::int32_t* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

__attribute__((target("avx2"))) inline __m256i read_ids(const std::int64_t* p) {
    const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4));
    // Interleave four even lanes of a and b, then group their low halves.
    const auto lo = _mm256_castps_si256(_mm256_shuffle_ps(
        _mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _MM_SHUFFLE(2, 0, 2, 0)));
    const auto hi = _mm256_castps_si256(_mm256_shuffle_ps(
        _mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _MM_SHUFFLE(3, 1, 3, 1)));
    const auto high_ok = _mm256_cmpeq_epi32(hi, _mm256_setzero_si256());
    const auto safe = _mm256_or_si256(lo, _mm256_andnot_si256(high_ok, _mm256_set1_epi32(-1)));
    return _mm256_permute4x64_epi64(safe, _MM_SHUFFLE(3, 1, 2, 0));
}

template <typename Index, bool Copy = true>
__attribute__((target("avx2"))) inline unsigned checked_copy(const std::int32_t* row,
                                                             const Index* src, std::int32_t* dest,
                                                             int n, int first, int last) {
    if (row[first] == row[last]) return 0;
    constexpr int tile = 8192;
    auto previous = _mm256_set1_epi32(-1);
    const auto high = _mm256_set1_epi32(n - 1);
    int u = first;
    unsigned bad = 0;
    for (std::int64_t base = row[first]; base < row[last]; base += tile) {
        const int length = static_cast<int>(std::min<std::int64_t>(tile, row[last] - base));
        std::uint8_t starts[tile / 8] = {};
        for (; u < last && row[u] < base + length; ++u) {
            const unsigned j = static_cast<unsigned>(row[u] - base);
            starts[j / 8] |= static_cast<std::uint8_t>(1U << (j % 8));
        }
        int j = 0;
        auto violation = _mm256_setzero_si256();
        for (; j <= length - 8; j += 8) {
            const auto v = read_ids(src + base + j);
            const auto across = _mm256_permute2x128_si256(previous, v, 0x21);
            const auto pred = _mm256_alignr_epi8(v, across, 12);
            const auto order = _mm256_cmpgt_epi32(v, pred);
            const unsigned mask = _mm256_movemask_ps(_mm256_castsi256_ps(order));
            bad |= (mask | starts[j / 8]) ^ 255U;
            // A negative ID or a negative (n - 1 - ID) sets the sign bit.
            violation = _mm256_or_si256(violation, _mm256_or_si256(v, _mm256_sub_epi32(high, v)));
            if (Copy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + base + j), v);
            previous = v;
        }
        bad |= _mm256_movemask_ps(_mm256_castsi256_ps(violation));
        std::int64_t prev = _mm256_extract_epi32(previous, 7);
        for (; j < length; ++j) {
            const auto v = src[base + j];
            const bool first_id = starts[j / 8] & (1U << (j % 8));
            bad |= v < 0 || v >= n || (!first_id && v <= prev);
            if (Copy) dest[base + j] = static_cast<std::int32_t>(v & 0x7fffffff);
            prev = v;
        }
    }
    return bad != 0;
}

#else
namespace easygraph_order {
inline bool available() {
    return false;
}
template <typename Index, bool Copy = true>
inline unsigned checked_copy(const std::int32_t*, const Index*, std::int32_t*, int, int, int) {
    return 1;
}

#endif

template <typename Index>
inline bool use(std::int64_t rows, std::int64_t entries) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    // For long rows the ordinary loop vectorizes well, without a row-start
    // marker array. A 64-bit column also needs upper-lane checks.
    return entries <= rows * (sizeof(Index) == 4 ? 64 : 32);
#else
    (void)rows;
    (void)entries;
    return available();
#endif
}
}  // namespace easygraph_order
