#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define EGGPU_WEIGHT_AVX2 1
#endif

namespace easygraph {
namespace egmgpu {

#ifdef EGGPU_WEIGHT_AVX2
// Scan without narrowing the input. For a binary64 number with unbiased
// exponent e in [0,7], the low 52-e significand bits must be zero for an
// integer. Shift them to the top, dropping the sign, exponent and integer.
// Check subnormals by their bits, even if the caller has enabled DAZ.
__attribute__((target("avx2")))
inline int certify_four(const double* p, std::size_t n, const char* error) {
    const auto zero = _mm256_setzero_si256();
    const auto one = _mm256_set1_epi64x(0x3ff0000000000000LL);
    const auto sign = _mm256_set1_epi64x(std::numeric_limits<long long>::min());
    const auto finite = _mm256_set1_epi64x(0x7fefffffffffffffLL);
    const auto bias = _mm256_set1_epi64x(1023 - 12);
    auto high = zero, invalid = zero, fraction = zero;
    for (std::size_t i = 0; i < n; i += 4) {
        const auto bits = _mm256_castpd_si256(_mm256_loadu_pd(p + i));
        const auto x = _mm256_andnot_si256(_mm256_cmpeq_epi64(bits, sign), bits);
        invalid = _mm256_or_si256(invalid, _mm256_or_si256(
            _mm256_cmpgt_epi64(zero, x), _mm256_cmpgt_epi64(x, finite)));
        high = _mm256_blendv_epi8(high, x, _mm256_cmpgt_epi64(x, high));
        const auto shift = _mm256_sub_epi64(_mm256_srli_epi64(x, 52), bias);
        const auto low = _mm256_and_si256(_mm256_cmpgt_epi64(one, x), x);
        fraction = _mm256_or_si256(fraction, _mm256_or_si256(
            low, _mm256_sllv_epi64(x, shift)));
    }
    if (!_mm256_testz_si256(invalid, invalid)) throw std::invalid_argument(error);
    if (!_mm256_testz_si256(fraction, fraction)) return -1;
    double a[4];
    _mm256_storeu_pd(a, _mm256_castsi256_pd(high));
    const auto largest = *std::max_element(a, a + 4);
    return largest > 255. ? -1 : static_cast<int>(largest);
}
#endif

// Validate every weight, even after an earlier fraction has ruled out
// byte storage. Negative zero already compares equal to zero in this
// numeric certificate. The original binary64 column is never rewritten.
inline int certify_host_weights(const double* values, std::size_t n, const char* error) {
    int maximum = 0;
    std::size_t i = 0;
#ifdef EGGPU_WEIGHT_AVX2
    if (n >= 256 && std::numeric_limits<double>::is_iec559 && __builtin_cpu_supports("avx2")) {
        i = n - n % 4;
        maximum = certify_four(values, i, error);
    }
#endif
    for (; i < n; ++i) {
        const double v = values[i];
        if (std::numeric_limits<double>::is_iec559 && sizeof(v) == 8) {
            std::uint64_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            if (bits == 0x8000000000000000ULL) continue;
            if (bits > 0x7fefffffffffffffULL) throw std::invalid_argument(error);
            if (bits && bits < 0x3ff0000000000000ULL) maximum = -1;
        } else if (!std::isfinite(v) || v < 0.) {
            throw std::invalid_argument(error);
        }
        if (maximum < 0) continue;
        if (v > 255. || double(static_cast<int>(v)) != v) maximum = -1;
        else maximum = std::max(maximum, static_cast<int>(v));
    }
    return maximum;
}

}  // namespace egmgpu
}  // namespace easygraph

#ifdef EGGPU_WEIGHT_AVX2
#undef EGGPU_WEIGHT_AVX2
#endif
