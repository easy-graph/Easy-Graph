#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

// One mathematical definition for the native CPU and CUDA paths. Rows are
// sorted by alter. Each unordered pair has tie a_uv+a_vu. A reciprocal pair
// contributes once to the number of alters and twice to the directed degree.
namespace eg_ego {

enum Metric { Size, Constraint, Hierarchy, Combined };

struct Scale {
    double sum, maximum;
};

struct Rows {
    std::vector<int> offsets, neighbors;
    std::vector<double> ties;
    std::vector<Scale> scale;
    std::uint64_t generation = 0;
    std::shared_ptr<const std::vector<double>> source;
};

struct View {
    const int* offsets;
    const int* neighbors;
    const double* ties;
    const Scale* scale;
};

struct Totals {
    double score, entropy, size;
};

#ifdef __CUDACC__
#define EG_EGO_INLINE __host__ __device__ __forceinline__
#else
#define EG_EGO_INLINE inline
#endif

// Advance to the next possible common neighbor. A binary search prevents a
// short row from rescanning a hub from the beginning for every incident edge.
EG_EGO_INLINE int advance(const int* keys, int index, int end, int other, int target) {
    ++index;
    if (end - index <= 2 || keys[index + 1] >= target) return index;
    index += 2;
    if (end - index <= 8LL * other) return index;
    while (index < end) {
        const int mid = index + (end - index) / 2;
        if (keys[mid] < target) index = mid + 1;
        else end = mid;
    }
    return index;
}

EG_EGO_INLINE double normalized(double value, double denominator) {
    return denominator == 0. ? 0. : value / denominator;
}

template <Metric metric, bool unit = false>
EG_EGO_INLINE Totals accumulate(View rows, int v, int lane, int stride) {
    const int begin = rows.offsets[v], end = rows.offsets[v + 1];
    const double strength = unit ? static_cast<double>(end - begin) : rows.scale[v].sum;
    double total = 0., logs = 0., size = 0.;
    for (long long j = static_cast<long long>(begin) + lane; j < end; j += stride) {
        const int u = rows.neighbors[j];
        int a = begin, b = rows.offsets[u];
        const int stop = rows.offsets[u + 1];
        double indirect = 0., redundancy = 0.;
        while (a < end && b < stop) {
            const int left = rows.neighbors[a], right = rows.neighbors[b];
            if (left < right) {
                a = advance(rows.neighbors, a, end, stop - b, right);
            } else if (right < left) {
                b = advance(rows.neighbors, b, stop, end - a, left);
            } else {
                if (unit) {
                    if (metric == Size || metric == Combined) redundancy += 1.;
                    if (metric != Size)
                        indirect += 1. / static_cast<double>(rows.offsets[left + 1] - rows.offsets[left]);
                } else {
                    const double first = normalized(rows.ties[a], strength);
                    if (metric == Size || metric == Combined)
                        redundancy += first * normalized(rows.ties[b], rows.scale[u].maximum);
                    if (metric != Size)
                        indirect += first * normalized(rows.ties[b], rows.scale[left].sum);
                }
                ++a;
                ++b;
            }
        }
        // On unit ties keep the numerator through any lane reduction.
        // The caller divides once by the degree for the completed row.
        if (metric == Size || metric == Combined)
            size += unit ? strength - redundancy : 1. - redundancy;
        if (metric != Size) {
            const double fraction = unit ? (1. + indirect) / strength
                                         : normalized(rows.ties[j], strength) + indirect;
            const double term = fraction * fraction;
            total += term;
            if ((metric == Hierarchy || metric == Combined) && term > 0.) logs += term * log(term);
        }
    }
    return {metric == Size ? size : total, logs, size};
}

template <Metric metric>
EG_EGO_INLINE double finish(int count, Totals t) {
    if (metric != Hierarchy) return count ? t.score : nan("");
    if (count < 2 || t.score <= 0.) return 0.;
    return (t.entropy / t.score - log(t.score) + log(static_cast<double>(count))) /
           log(static_cast<double>(count));
}

#undef EG_EGO_INLINE

// Empty selection means all rows. Subsets are returned in request order.
int run_cuda_csr(const std::vector<int>& offsets, const std::vector<int>& neighbors,
                 const std::vector<double>* ties, std::uint64_t generation,
                 Metric metric, const std::vector<int>& selected,
                 std::vector<double>& output, double* seconds, bool efficiency = false);

inline int run_cuda(const Rows& input, Metric metric, const std::vector<int>& selected,
                    std::vector<double>& output, double* seconds) {
    return run_cuda_csr(input.offsets, input.neighbors, &input.ties,
                        input.generation, metric, selected, output, seconds);
}

}  // namespace eg_ego
