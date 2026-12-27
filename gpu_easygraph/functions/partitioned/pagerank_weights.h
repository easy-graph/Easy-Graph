#pragma once

#include <cfloat>
#include <climits>

#if defined(EASYGRAPH_ENABLE_GPU) || defined(__CUDACC__)
#include <cuda_runtime_api.h>
#include <cstddef>
#endif

namespace gpu_easygraph {
namespace partitioned {

#if defined(EASYGRAPH_ENABLE_GPU) || defined(__CUDACC__)
void recheck_local_page_rank_rows(
    const int* offsets, const int* sources, const double* weights, const double* totals,
    const double* current, double* next, std::size_t count, double alpha, double base,
    double* residual, cudaStream_t stream, double* partials);
#endif

#ifdef __CUDACC__
__host__ __device__
#endif
inline double page_rank_fraction(double weight, double total) {
    if (total > 0.) return weight / total;
    return total < 0. ? (weight * DBL_MIN) / -total : 0.;
}

// A halo carries one double per source. Ordinary rows (including implicit
// unit weights) send rank / total. Extreme rows send a negative, scaled
// total / rank so the division by the row sum rounds at the edge instead.
constexpr double kPageRankScale = 3.4028236692093846e38;  // 2^128
constexpr double kPageRankLimit = kPageRankScale * kPageRankScale *
                                  kPageRankScale * kPageRankScale;  // 2^512
constexpr double kPageRankSplit = 1. / (kPageRankLimit * kPageRankScale);

#ifdef __CUDACC__
__host__ __device__
#endif
inline double page_rank_contribution(double rank, double total) {
    if (total > INT_MAX || total < 0.) {
        if (rank == 0.) return 0.;
        // The scaled sum is below 4 * INT_MAX even after overflow.
        // Scaling rank up keeps the inverse finite for a subnormal seed.
        const double scaled = total < 0. ? -total : total * DBL_MIN;
        if (rank < scaled * kPageRankLimit)
            return -scaled / (rank * kPageRankScale);
    }
    // Only tiny totals use the interval (-2^-640, 0).
    if (total > 0. && total < DBL_MIN && rank > total * (kPageRankScale / kPageRankSplit))
        return -(total * kPageRankScale) / rank;
    return rank / total;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline double page_rank_weighted_term(double share, double weight) {
    if (share >= 0.) return share * weight;
    if (share > -kPageRankSplit) return (weight * kPageRankScale) / -share;
    // Scale small edges last so the intermediate doesn't round to zero.
    if (weight < kPageRankScale)
        return ((weight / -share) / kPageRankScale) * DBL_MIN;
    return ((weight / kPageRankScale) * DBL_MIN) / -share;
}

}  // namespace partitioned
}  // namespace gpu_easygraph
