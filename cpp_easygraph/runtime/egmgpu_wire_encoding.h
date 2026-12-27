#pragma once

// Optional exact wire encoding for an immutable FP64 page. Require a
// bit-identical round trip, including the sign of zero, before publishing.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstddef>

#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#include <immintrin.h>
#define EG_TRANSFER_SIMD 1
#else
#define EG_TRANSFER_SIMD 0
#endif

namespace eg_transfer {
using Byte = std::uint8_t;
using Encode = bool(*)(const double*, std::size_t, Byte*);

inline bool scalar(const double* in, std::size_t n, Byte* out) {
    for (std::size_t i=0; i<n; ++i) {
        const double v = in[i];
        if (!(v >= 0.0 && v <= 255.0)) return false;
        const auto b = static_cast<Byte>(v);
        const double restored = static_cast<double>(b);
        if (std::memcmp(in+i, &restored, sizeof(double))) return false;
        out[i] = b;
    }
    return true;
}

#if EG_TRANSFER_SIMD
__attribute__((target("avx2")))
inline bool avx2(const double* in, std::size_t n, Byte* out) {
    const __m128i pick = _mm_setr_epi8(0,4,8,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    std::size_t i = 0;
    for (; n-i >= 4; i+=4) {
        const __m256d v = _mm256_loadu_pd(in+i);
        const auto packed = _mm_shuffle_epi8(_mm256_cvttpd_epi32(v),pick);
        const auto integers = _mm_cvtepu8_epi32(packed);
        const auto back = _mm256_cvtepi32_pd(integers);
        const auto diff = _mm256_xor_si256(_mm256_castpd_si256(v),_mm256_castpd_si256(back));
        if (!_mm256_testz_si256(diff,diff)) return false;
        const auto word = _mm_cvtsi128_si32(packed);
        std::memcpy(out+i,&word,4);
    }
    return scalar(in+i,n-i,out+i);
}

__attribute__((target("avx512f,avx512vl")))
inline bool avx512(const double* in, std::size_t n, Byte* out) {
    std::size_t i = 0;
    for (; n-i >= 8; i+=8) {
        const __m512d v = _mm512_loadu_pd(in+i);
        const auto packed = _mm256_cvtepi32_epi8(_mm512_cvttpd_epi32(v));
        const auto integers = _mm256_cvtepu8_epi32(packed);
        const auto back = _mm512_cvtepi32_pd(integers);
        if (_mm512_cmpeq_epi64_mask(_mm512_castpd_si512(v),_mm512_castpd_si512(back)) != 255)
            return false;
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out+i),packed);
    }
    return scalar(in+i,n-i,out+i);
}
#endif

inline Encode fastest() {
#if EG_TRANSFER_SIMD
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl")) return avx512;
    if (__builtin_cpu_supports("avx2")) return avx2;
#endif
    return scalar;
}

// An immutable byte base already contains the exact codes. Only FP64
// inputs need validation and conversion into the temporary block.
inline const Byte* read_block(const double* values, const Byte* bytes, std::size_t i,
                              std::size_t n, Byte* block, Encode encode) {
    if (bytes) return bytes + i;
    return encode(values + i, n, block) ? block : nullptr;
}

// Each code is the exact distance from an integer origin, in [0,15].
// Normally sample one block. A full scan finds a common interval when
// the sample missed a smaller value and only paired codes fit.
inline int origin(const double* values, std::size_t n, Encode encode, bool full = false,
                  const Byte* bytes = nullptr) {
    Byte block[4096];
    if (!n) return -2;
    if (!full) n = std::min(n, sizeof(block));
    int low = 255, high = 0;
    for (std::size_t i = 0; i < n; i += sizeof(block)) {
        const auto count = std::min(n - i, sizeof(block));
        const auto* data = read_block(values, bytes, i, count, block, encode);
        if (!data) return -2;
        const auto limits = std::minmax_element(data, data + count);
        low = std::min(low, int(*limits.first));
        high = std::max(high, int(*limits.second));
        if (high - low > 15) return -1;
    }
    return std::min(240, low);
}

enum class Packing { Success, Wider, Inexact };

inline Packing pairs(const double* values, std::size_t count, Byte* out,
                     int start, Encode encode, const Byte* bytes = nullptr) {
    Byte block[8192];
    for (std::size_t i = 0; i < count; i += sizeof(block)) {
        const auto n = std::min(count-i, sizeof(block));
        const auto* data = read_block(values, bytes, i, n, block, encode);
        if (!data) return Packing::Inexact;
        unsigned invalid = 0;
        // All full blocks contain an even number of codes. A last
        // unpaired value uses the low half of its own final byte.
        for (std::size_t j = 0; j < n / 2; ++j) {
            const unsigned a = unsigned(data[2*j]) - unsigned(start);
            const unsigned b = unsigned(data[2*j+1]) - unsigned(start);
            invalid |= a | b;
            out[i/2+j] = Byte(a | (b << 4));
        }
        if (n % 2) {
            const unsigned a = unsigned(data[n-1]) - unsigned(start);
            invalid |= a;
            out[i/2+n/2] = Byte(a);
        }
        if (invalid > 15) return Packing::Wider;
    }
    return Packing::Success;
}
} // namespace eg_transfer
#undef EG_TRANSFER_SIMD
