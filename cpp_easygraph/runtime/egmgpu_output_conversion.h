#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define EGGPU_HOST_VECTOR __attribute__((target("avx512f,avx512dq,avx2,popcnt")))
#endif

namespace easygraph { namespace egmgpu { namespace owned_rows {

// Only the dense, contiguous owner interval is eligible. These stores do
// not change the number of labels checked or the format of public results.
enum class Stores { Portable, Regular, Streaming };

inline bool vector_supported() {
#if defined(EGGPU_HOST_VECTOR)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt");
#else
    return false;
#endif
}

#if defined(EGGPU_HOST_VECTOR)
namespace detail {
EGGPU_HOST_VECTOR inline __m512i read8(const std::uint8_t* x) {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x));
    return _mm512_maskz_cvtepu32_epi64(0xff, _mm256_cvtepu8_epi32(bytes));
}
EGGPU_HOST_VECTOR inline __m512i read8(const std::uint16_t* x) {
    const auto shorts = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    return _mm512_maskz_cvtepu32_epi64(0xff, _mm256_cvtepu16_epi32(shorts));
}
EGGPU_HOST_VECTOR inline __m512i read8(const std::uint32_t* x) {
    return _mm512_maskz_cvtepu32_epi64(0xff, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x)));
}
EGGPU_HOST_VECTOR inline __m512i read8(const std::int64_t* x) { return _mm512_loadu_si512(x); }
EGGPU_HOST_VECTOR inline __m512i read8(const std::uint64_t* x) { return _mm512_loadu_si512(x); }

// A worker may start at any vertex. Peel to the next cache line before
// streaming, never writing outside its range. No input overread at the tail.
inline std::size_t prefix(const double* dest) {
    return ((64U - (reinterpret_cast<std::uintptr_t>(dest) & 63U)) & 63U) / sizeof(double);
}

template<bool Labels, class T>
EGGPU_HOST_VECTOR inline std::size_t decode(
    const T* src, double* dest, std::size_t n, std::uint64_t limit,
    Stores stores, std::uint64_t& missing, std::uint64_t& bad) {
    const bool stream = stores == Stores::Streaming && n >= (1U << 17);
    const auto bound = _mm512_set1_epi64(static_cast<long long>(limit));
    const auto stop = std::numeric_limits<T>::max();
    const auto sentinel = _mm512_set1_epi64(static_cast<long long>(stop));
    const double inf = std::numeric_limits<double>::infinity();
    const auto infinity = _mm512_set1_pd(inf);
    const auto head = stream ? prefix(dest) : 0;
    std::size_t i = 0;
    for (; i < head; ++i) {
        const auto v = static_cast<std::uint64_t>(src[i]);
        const bool absent = !Labels && v >= static_cast<std::uint64_t>(stop);
        missing += absent;
        bad += !absent && v >= limit;
        dest[i] = absent ? inf : static_cast<double>(v);
    }
    for (; n - i >= 8; i += 8) {
        const auto values = read8(src + i);
        // On signed distance rows the unsigned comparison also catches
        // every negative (unreachable) label. The reserved invalid code
        // remains a range error, not a second unreachable sentinel.
        const __mmask8 absent = Labels ? 0 :
            _mm512_cmp_epu64_mask(values, sentinel, _MM_CMPINT_NLT);
        const auto invalid = _mm512_mask_cmp_epu64_mask(
            static_cast<__mmask8>(~absent), values, bound, _MM_CMPINT_NLT);
        missing += __builtin_popcount(absent);
        bad += __builtin_popcount(invalid);
        const auto result = _mm512_mask_cvtepu64_pd(
            infinity, static_cast<__mmask8>(~absent), values);
        if (stream) _mm512_stream_pd(dest + i, result);
        else _mm512_storeu_pd(dest + i, result);
    }
    // Visibility before another worker certifies roots or publishes the
    // buffer is part of the public ownership contract.
    if (stream) _mm_sfence();
    return i;
}
}  // namespace detail
#endif

template<bool Labels, class T>
inline std::size_t vector_prefix(
    const T* src, double* dest, std::size_t n, std::uint64_t limit,
    Stores stores, std::uint64_t& missing, std::uint64_t& bad) {
#if defined(EGGPU_HOST_VECTOR)
    if (n >= 128 && stores != Stores::Portable && vector_supported())
        return detail::decode<Labels>(src, dest, n, limit, stores, missing, bad);
#else
    (void)src; (void)dest; (void)n; (void)limit; (void)stores; (void)missing; (void)bad;
#endif
    return 0;
}

}}}  // namespace easygraph::egmgpu::owned_rows
#undef EGGPU_HOST_VECTOR
