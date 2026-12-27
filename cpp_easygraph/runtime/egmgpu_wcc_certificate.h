#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define EGGPU_WCC_GATHER 1
#endif

namespace easygraph { namespace egmgpu { namespace wcc_certificate {

// Single-owner output with a proven zero base. The device emits one
// (local index, nonzero global root) for each departure from that base.
// Callers hold the pinned packet and immutable mapping until publication.
class ZeroScatter {
    std::once_flag ready_;
    double* base_ = nullptr;
    std::size_t size_ = 0;
    const std::uint64_t* rows_ = nullptr;
    const std::uint64_t* packet_ = nullptr;
    std::size_t count_ = 0;
    bool converted_ = false;

    struct Pair { int local, root; };
    static Pair read(const std::uint64_t* p) noexcept {
        static_assert(sizeof(Pair) == sizeof(*p), "invalid WCC packet layout");
        Pair value;
        std::memcpy(&value, p, sizeof(value));
        return value;
    }

public:
    // The caller may start checking while the GPU is still contracting.
    // A worker can finish this step independently even if submission stops
    // before the caller's callback. No writes start until the check returns.
    void prepare(double* values, std::size_t size) {
        std::call_once(ready_, [this, values, size] {
            std::uint64_t bits = 0;
            for (std::size_t i = 0; i < size; ++i) {
                std::uint64_t raw;
                std::memcpy(&raw, values + i, sizeof(raw));
                bits |= raw;
            }
            if (bits) throw std::runtime_error("WCC output base must be all positive zero");
            base_ = values;
            size_ = size;
        });
        if (values != base_ || size != size_)
            throw std::logic_error("WCC output base changed");
    }

    void write(const std::uint64_t* rows, const std::uint64_t* pairs, int count) {
        if (!base_ || converted_ || !rows || (count && !pairs) ||
            count < 0 || static_cast<std::size_t>(count) > size_ / 16)
            throw std::logic_error("invalid WCC exception packet");
        for (int i = 0; i < count; ++i) {
            const auto v = read(pairs + i);
            if (static_cast<std::size_t>(v.local) >= size_ || v.root <= 0)
                throw std::runtime_error("invalid WCC exception index");
            const auto global = rows[v.local];
            if (global >= size_ || static_cast<std::uint64_t>(v.root) > global ||
                base_[global] != 0.)
                throw std::runtime_error("invalid or duplicate WCC exception");
            base_[global] = static_cast<double>(v.root);
        }
        rows_ = rows;
        packet_ = pairs;
        count_ = static_cast<std::size_t>(count);
        converted_ = true;
    }

    // After the writer joins, vertex zero must remain its own root.
    // All unmodified rows then satisfy both predicates by construction.
    // Check every replacement, including its target, in the final array.
    std::uint64_t check(const double* values, std::size_t size) const noexcept {
        if (!converted_ || !size || values != base_ || size != size_ || values[0] != 0.)
            return 1;
        for (std::size_t i = 0; i < count_; ++i) {
            const auto v = read(packet_ + i);
            if (static_cast<std::size_t>(v.local) >= size || v.root <= 0) return 1;
            const auto global = rows_[v.local];
            if (global >= size || static_cast<std::uint64_t>(v.root) > global ||
                values[global] != v.root || values[v.root] != v.root) return 1;
        }
        return 0;
    }
};

// Private post-conversion pass. Before dispatch, ownership covers every
// vertex exactly once, all producers have joined, and every uint64 label
// was checked in [0, count) before its lossless conversion. This contract
// is deliberately stronger than the public NumPy certificate's contract.
// Each lane still proves both label[i] <= i and label[label[i]] == label[i].
using Check = std::uint64_t (*)(const double*, std::size_t, std::size_t);
struct Kernel {
    Check check;
    const char* name;
};

inline std::uint64_t scalar(const double* a, std::size_t first, std::size_t last) {
    std::uint64_t bad = 0;
    for (std::size_t i = first; i < last; ++i) {
        const auto label = static_cast<std::uint64_t>(a[i]);
        if (label > i || a[label] != a[i]) ++bad;
    }
    return bad;
}

inline std::uint64_t portable(const double* a, std::size_t first, std::size_t last) {
    std::uint64_t bad = 0;
    for (std::size_t i = first; i < last; ++i) {
        // The exact FP64 domain ends at 2^53, well below INT64_MAX.
        const auto label = static_cast<std::int64_t>(a[i]);
#if defined(__aarch64__)
        bad += (label > static_cast<std::int64_t>(i)) | (a[label] != a[i]);
#else
        if (label > static_cast<std::int64_t>(i) || a[label] != a[i]) ++bad;
#endif
    }
    return bad;
}

#if defined(EGGPU_WCC_GATHER)
// The range guard in select() is for the whole label domain, never the
// length of a worker slice. A root may be outside the current slice.
__attribute__((target("avx2,popcnt")))
inline std::uint64_t gather4(const double* a, std::size_t i, std::size_t last) {
    std::uint64_t bad = 0;
    __m256d ids = _mm256_setr_pd(i, i + 1., i + 2., i + 3.);
    for (; last - i >= 16; i += 16) {
        for (int j = 0; j < 16; j += 4) {
            const auto labels = _mm256_loadu_pd(a + i + j);
            const auto roots = _mm256_i32gather_pd(a, _mm256_cvttpd_epi32(labels), 8);
            const auto invalid = _mm256_or_pd(_mm256_cmp_pd(labels, ids, _CMP_GT_OQ),
                                              _mm256_cmp_pd(roots, labels, _CMP_NEQ_UQ));
            bad += __builtin_popcount(static_cast<unsigned>(_mm256_movemask_pd(invalid)));
            ids = _mm256_add_pd(ids, _mm256_set1_pd(4.));
        }
    }
    return bad + portable(a, i, last);
}

__attribute__((target("avx512f,popcnt")))
inline std::uint64_t gather8(const double* a, std::size_t i, std::size_t last) {
    std::uint64_t bad = 0;
    __m512d ids = _mm512_setr_pd(i, i + 1., i + 2., i + 3., i + 4., i + 5., i + 6., i + 7.);
    for (; last - i >= 32; i += 32) {
        for (int j = 0; j < 32; j += 8) {
            const auto labels = _mm512_loadu_pd(a + i + j);
            const auto offsets = _mm512_maskz_cvttpd_epi32(0xff, labels);
            const auto roots = _mm512_mask_i32gather_pd(labels, 0xff, offsets, a, 8);
            const auto invalid = _mm512_cmp_pd_mask(labels, ids, _CMP_GT_OQ) |
                                 _mm512_cmp_pd_mask(roots, labels, _CMP_NEQ_UQ);
            bad += __builtin_popcount(static_cast<unsigned>(invalid));
            ids = _mm512_add_pd(ids, _mm512_set1_pd(8.));
        }
    }
    return bad + portable(a, i, last);
}
#endif

inline Kernel select(std::uint64_t count, const char* option) {
    if (option && !std::strcmp(option, "scalar")) return {scalar, "scalar"};
    if (option && std::strcmp(option, "auto"))
        throw std::invalid_argument("EGGPU_WCC_CERTIFICATE_SCAN must be auto or scalar");
#if defined(EGGPU_WCC_GATHER)
    if (count >= 32 && count <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) &&
        __builtin_cpu_supports("popcnt")) {
        if (__builtin_cpu_supports("avx512f")) return {gather8, "avx512f"};
        if (__builtin_cpu_supports("avx2")) return {gather4, "avx2"};
    }
#else
    (void)count;
#endif
    return {portable, "portable"};
}

}}} // namespace easygraph::egmgpu::wcc_certificate

#undef EGGPU_WCC_GATHER
