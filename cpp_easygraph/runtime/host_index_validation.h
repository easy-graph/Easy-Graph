#pragma once

#include "immutable_host_array.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define EGGPU_INDEX_AVX2
#endif

namespace easygraph { namespace egmgpu {

// The endpoint array is immutable between copy-on-write edits. Store the
// least valid local size on its storage. Different consumers may use different
// owned prefixes and local sizes. Only the endpoint range is reusable.
struct HostIndexValidation {
private:
    using Indices = ImmutableHostArray<int>;
    struct Scan {
        unsigned maximum = 0;
        std::uint64_t cuts = 0;
    };

    template<bool CountCuts>
    static Scan tail(const std::vector<int>& values, std::size_t first,
                     unsigned owned, Scan result) {
        for (std::size_t i = first; i < values.size(); ++i) {
            const auto x = static_cast<unsigned>(values[i]);
            result.maximum = std::max(result.maximum, x);
            if (CountCuts) result.cuts += x >= owned;
        }
        return result;
    }

#if defined(EGGPU_INDEX_AVX2)
    template<bool CountCuts>
    __attribute__((target("avx2")))
    static Scan vector_scan(const std::vector<int>& values, unsigned owned) {
        const __m256i threshold = _mm256_set1_epi32(
            owned ? static_cast<int>(owned - 1U) : -1);
        __m256i upper = _mm256_setzero_si256();
        __m256i counts = _mm256_setzero_si256();
        std::size_t i = 0;
        for (; i + 8 <= values.size(); i += 8) {
            const auto ids = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(values.data() + i));
            upper = _mm256_max_epu32(upper, ids);
            if (CountCuts) {
                counts = _mm256_sub_epi32(counts, _mm256_cmpgt_epi32(ids, threshold));
            }
        }
        alignas(32) unsigned peak[8], cut[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(peak), upper);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cut), counts);
        Scan result;
        for (unsigned lane = 0; lane < 8; ++lane) {
            result.maximum = std::max(result.maximum, peak[lane]);
            if (CountCuts) result.cuts += cut[lane];
        }
        return tail<CountCuts>(values, i, owned, result);
    }
#endif

    template<bool CountCuts>
    static Scan scan(const std::vector<int>& values, unsigned owned) {
#if defined(EGGPU_INDEX_AVX2)
        // Every lane has fewer than UINT_MAX entries under this bound.
        if (values.size() >= 256 && values.size() <= UINT_MAX &&
            __builtin_cpu_supports("avx2")) {
            return vector_scan<CountCuts>(values, owned);
        }
#endif
        return tail<CountCuts>(values, 0, owned, Scan{});
    }

    static void publish(const Indices& values, const Scan& result,
                        std::uint64_t local, const char* reason) {
        // Casting a negative int to unsigned always exceeds INT_MAX.
        if (result.maximum > static_cast<unsigned>(INT_MAX) || result.maximum >= local) {
            throw std::invalid_argument(reason);
        }
        values.storage_->minimum_extent.store(
            1ULL + result.maximum, std::memory_order_relaxed);
    }

public:
    static void require(const Indices& values, std::uint64_t local,
                        const char* reason) {
        if (values.empty()) return;
        const auto extent = values.storage_->minimum_extent.load(std::memory_order_relaxed);
        if (extent) {
            if (extent > local) throw std::invalid_argument(reason);
            return;
        }
        publish(values, scan<false>(values.view(), 0), local, reason);
    }

    static std::uint64_t count_cuts(const Indices& values,
                                    std::size_t owned, std::size_t local,
                                    const char* reason) {
        if (values.empty()) return 0;
        if (owned >= local || owned > static_cast<std::size_t>(INT_MAX)) {
            require(values, local, reason);
            return 0;
        }
        const auto result = scan<true>(values.view(), static_cast<unsigned>(owned));
        publish(values, result, local, reason);
        return result.cuts;
    }
};

}}  // namespace easygraph::egmgpu

#ifdef EGGPU_INDEX_AVX2
#undef EGGPU_INDEX_AVX2
#endif
