#pragma once

#include "partitioned_sssp_plan.h"
#include "../../cpp_easygraph/runtime/host_index_validation.h"
#include "../../cpp_easygraph/runtime/egmgpu_host_partitions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define EGGPU_SSSP_AVX2 1
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
#include <arm_neon.h>
#define EGGPU_SSSP_NEON 1
#endif

namespace gpu_easygraph { namespace runtime { namespace sssp_scan {

// Each input edge is checked for a valid endpoint and nonnegative finite
// weight. A compact output is legal only after *every* weight passes the
// exact integer test. Counts support later incremental bound updates.
struct Summary {
    double maximum = 0.;
    std::uint64_t occurrences = 0;
    std::uint64_t fractional = 0;
    std::uint64_t edges = 0;
    std::uint64_t vector_edges = 0;
    std::size_t workers = 0;

    void observe(double value, std::uint64_t count) {
        if (value > maximum) {
            maximum = value;
            occurrences = count;
        } else if (value == maximum) {
            occurrences += count;
        }
    }
    void add(const Summary& other) {
        observe(other.maximum, other.occurrences);
        fractional += other.fractional;
        edges += other.edges;
        vector_edges += other.vector_edges;
    }
};

inline void scalar(const int* indices, const double* weights, std::size_t length,
                   std::size_t vertices, std::uint8_t* output, Summary& stats) {
    for (std::size_t i = 0; i < length; ++i) {
        if (indices[i] < 0 || static_cast<std::size_t>(indices[i]) >= vertices)
            throw std::invalid_argument("SSSP local edge endpoint is out of range");
        const double w = weights[i];
        if (!std::isfinite(w) || w < 0.)
            throw std::invalid_argument("delta-stepping SSSP requires finite nonnegative weights");
        const bool integer = std::floor(w) == w;
        if (output) {
            if (!integer || w > 255.)
                throw std::invalid_argument("u8_exact SSSP requires every weight to be an integer in [0,255]");
            output[i] = static_cast<std::uint8_t>(w);
        }
        stats.fractional += !integer;
        stats.observe(w, 1);
    }
    stats.edges += length;
}

#if defined(EGGPU_SSSP_AVX2)
inline bool available() { return __builtin_cpu_supports("avx2"); }

__attribute__((target("avx2")))
inline bool vector_scan(const int* indices, const double* weights, std::size_t length,
                        std::size_t vertices, std::uint8_t* output, Summary& stats) {
    // Process four FP64 lanes at a time. Signed negatives are out of range
    // when viewed as unsigned IDs, including for INT_MAX local vertices.
    const auto limit = _mm_set1_epi32(static_cast<int>(vertices - 1));
    const auto zero = _mm256_setzero_pd();
    const auto upper = _mm256_set1_pd(output ? 255. : std::numeric_limits<double>::max());
    const auto count = length - length % 4U;
    auto maximum = zero;
    auto occurrences = _mm256_setzero_si256();
    auto fractional = _mm256_setzero_si256();
    for (std::size_t i = 0; i < count; i += 4) {
        const auto ids = _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices + i));
        if (!_mm_test_all_ones(_mm_cmpeq_epi32(_mm_max_epu32(ids, limit), limit)))
            return false;
        const auto w = _mm256_loadu_pd(weights + i);
        const auto valid = _mm256_and_pd(_mm256_cmp_pd(w, zero, _CMP_GE_OQ),
                                         _mm256_cmp_pd(w, upper, _CMP_LE_OQ));
        if (_mm256_movemask_pd(valid) != 15) return false;
        const auto integral = _mm256_cmp_pd(w, _mm256_floor_pd(w), _CMP_EQ_OQ);
        if (output) {
            if (_mm256_movemask_pd(integral) != 15) return false;
            const auto ints = _mm256_cvttpd_epi32(w);
            const auto half = _mm_packs_epi32(ints, ints);
            const auto bytes = _mm_packus_epi16(half, half);
            const int packed = _mm_cvtsi128_si32(bytes);
            std::memcpy(output + i, &packed, sizeof(packed));
        } else {
            fractional = _mm256_sub_epi64(fractional, _mm256_xor_si256(
                _mm256_castpd_si256(integral), _mm256_set1_epi64x(-1)));
        }
        const auto larger = _mm256_castpd_si256(_mm256_cmp_pd(w, maximum, _CMP_GT_OQ));
        occurrences = _mm256_andnot_si256(larger, occurrences);
        maximum = _mm256_max_pd(maximum, w);
        const auto hit = _mm256_castpd_si256(_mm256_cmp_pd(w, maximum, _CMP_EQ_OQ));
        occurrences = _mm256_sub_epi64(occurrences, hit);
    }
    alignas(32) double maxima[4];
    alignas(32) std::uint64_t counts[4], fractions[4];
    _mm256_store_pd(maxima, maximum);
    _mm256_store_si256(reinterpret_cast<__m256i*>(counts), occurrences);
    _mm256_store_si256(reinterpret_cast<__m256i*>(fractions), fractional);
    for (int i = 0; i < 4; ++i) {
        stats.observe(maxima[i], counts[i]);
        stats.fractional += fractions[i];
    }
    stats.edges += count;
    stats.vector_edges += count;
    scalar(indices + count, weights + count, length - count, vertices,
           output ? output + count : nullptr, stats);
    return true;
}
#elif defined(EGGPU_SSSP_NEON)
inline bool available() { return true; }

inline bool vector_scan(const int* indices, const double* weights, std::size_t length,
                        std::size_t vertices, std::uint8_t* output, Summary& stats) {
    const auto limit = vdup_n_u32(static_cast<std::uint32_t>(vertices - 1));
    const auto zero = vdupq_n_f64(0.);
    const auto upper = vdupq_n_f64(output ? 255. : std::numeric_limits<double>::max());
    const auto count = length - length % 2U;
    auto maximum = zero;
    auto occurrences = vdupq_n_u64(0);
    auto fractional = vdupq_n_u64(0);
    for (std::size_t i = 0; i < count; i += 2) {
        const auto ids = vreinterpret_u32_s32(vld1_s32(indices + i));
        if (vminv_u32(vcle_u32(ids, limit)) != UINT32_MAX) return false;
        const auto w = vld1q_f64(weights + i);
        const auto valid = vandq_u64(vcgeq_f64(w, zero), vcleq_f64(w, upper));
        if (vminvq_u32(vreinterpretq_u32_u64(valid)) != UINT32_MAX) return false;
        const auto integral = vceqq_f64(w, vrndmq_f64(w));
        if (output) {
            if (vminvq_u32(vreinterpretq_u32_u64(integral)) != UINT32_MAX) return false;
            const auto ints = vcvtq_u64_f64(w);
            output[i] = static_cast<std::uint8_t>(vgetq_lane_u64(ints, 0));
            output[i+1] = static_cast<std::uint8_t>(vgetq_lane_u64(ints, 1));
        } else {
            fractional = vsubq_u64(fractional, veorq_u64(integral, vdupq_n_u64(UINT64_MAX)));
        }
        occurrences = vbicq_u64(occurrences, vcgtq_f64(w, maximum));
        maximum = vmaxq_f64(maximum, w);
        occurrences = vsubq_u64(occurrences, vceqq_f64(w, maximum));
    }
    stats.observe(vgetq_lane_f64(maximum, 0), vgetq_lane_u64(occurrences, 0));
    stats.observe(vgetq_lane_f64(maximum, 1), vgetq_lane_u64(occurrences, 1));
    stats.fractional += vaddvq_u64(fractional);
    stats.edges += count;
    stats.vector_edges += count;
    scalar(indices + count, weights + count, length - count, vertices,
           output ? output + count : nullptr, stats);
    return true;
}
#else
inline bool available() { return false; }
inline bool vector_scan(const int*, const double*, std::size_t, std::size_t,
                        std::uint8_t*, Summary&) {
    return false;
}
#endif

// One or several host workers validate disjoint contiguous stripes. Their
// only shared output is a vector of bytes sized before starting the tasks.
// A non-vectorizable range or invalid lane goes through the scalar checks.
inline Summary certify(const std::vector<SsspHostPartition>& parts,
                       std::vector<std::vector<std::uint8_t>>* encoded = nullptr,
                       bool share_bytes = false) {
    if (encoded && encoded->size() != parts.size())
        throw std::invalid_argument("SSSP byte column count mismatch");
    const auto* value = std::getenv("EGGPU_SSSP_HOST_SCAN");
    const std::string mode = value ? value : "auto";
    if (mode != "auto" && mode != "scalar" && mode != "parallel")
        throw std::invalid_argument("EGGPU_SSSP_HOST_SCAN must be auto, parallel or scalar");
    const bool simd = mode == "auto" && available();
    std::size_t total = 0;
    for (std::size_t rank = 0; rank < parts.size(); ++rank) {
        const auto n = parts[rank].indices.size();
        if (parts[rank].weights.size() != n)
            throw std::invalid_argument("SSSP weight and endpoint counts differ");
        const bool packed = parts[rank].weights.byte_values() != nullptr;
        if (packed)
            easygraph::egmgpu::HostIndexValidation::require(parts[rank].indices,
                parts[rank].local_to_global.size(), "SSSP local edge endpoint is out of range");
        if (encoded) (*encoded)[rank].resize(packed && share_bytes ? 0 : n);
        total += n;
    }
    const std::size_t bytes = mode == "scalar" ? 0 : total * (sizeof(int) + sizeof(double));
    const std::size_t workers = easygraph::egmgpu::host_partition_width(8, bytes);
    const std::size_t stripe = std::max<std::size_t>(1U << 18, total / (workers * 4U));
    struct Job {std::size_t rank, begin, end;};
    std::vector<Job> jobs;
    for (std::size_t rank = 0; rank < parts.size(); ++rank) {
        const auto length = parts[rank].indices.size();
        for (std::size_t start = 0; start < length;) {
            const auto end = start + std::min(length - start, stripe);
            jobs.push_back({rank, start, end});
            start = end;
        }
    }
    std::vector<Summary> results(jobs.size());
    Summary all;
    all.workers = easygraph::egmgpu::host_partition_tasks(jobs.size(), bytes, [&](std::size_t j) {
        const auto& job = jobs[j];
        const auto& p = parts[job.rank];
        const auto vertices = p.local_to_global.size();
        auto* bytes_out = encoded && !(*encoded)[job.rank].empty()
            ? (*encoded)[job.rank].data() : nullptr;
        Summary stats;
        auto scan = [&](std::size_t start, std::size_t n, const double* weights) {
            const auto* ids = p.indices.data() + start;
            auto* dst = bytes_out ? bytes_out + start : nullptr;
            if (simd && n >= 32U && vertices &&
                vertices <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
                vector_scan(ids, weights, n, vertices, dst, stats)) return;
            scalar(ids, weights, n, vertices, dst, stats);
        };
        if (const auto* values = p.weights.byte_values()) {
            // Endpoints were checked once above against this local extent.
            // Count every occurrence for versioned maximum updates. Separate
            // the maximum from the count within cache-sized pieces.
            const auto* data = values->data();
            for (auto begin = job.begin; begin < job.end;) {
                const auto n = std::min<std::size_t>(32768, job.end - begin);
                const auto* src = data + begin;
                const auto high = *std::max_element(src, src + n);
                stats.observe(high, std::count(src, src + n, high));
                stats.edges += n;
                if (bytes_out) std::memcpy(bytes_out + begin, src, n);
                begin += n;
            }
        } else if (!p.weights.sparse()) {
            scan(job.begin, job.end - job.begin, p.weights.data() + job.begin);
        } else {
            // A version that removed the previous maximum may need a fresh
            // certificate. Bound scratch storage even for a billion arcs.
            std::array<double, 2048> block;
            for (auto k = job.begin; k < job.end;) {
                const auto length = std::min(job.end - k, block.size());
                p.weights.copy_range(k, length, block.data());
                scan(k, length, block.data());
                k += length;
            }
        }
        results[j] = stats;
    });
    for (const auto& row : results) all.add(row);
    if (all.edges != total) throw std::logic_error("Incomplete SSSP scan");
    return all;
}
}}}  // namespace gpu_easygraph::runtime::sssp_scan
#undef EGGPU_SSSP_AVX2
#undef EGGPU_SSSP_NEON
