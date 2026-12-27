#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Shared by the whole-graph, selected-row and partitioned reductions.
namespace gpu_easygraph {
namespace projection {

__device__ __forceinline__ double warp_sum(double value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffffU, value, offset);
    return value;
}

// Every projected pair has mutual strength 1 or 2. Carry the numerator
// through the reduction and divide once per vertex, even for large hubs.
__device__ __forceinline__ double size_numerator(
    int strength, int other_max, unsigned long long common
) {
    return 2.0 * strength - (other_max == 1 ? 2.0 : 1.0) * static_cast<double>(common);
}

// The two endpoints share this numerator. Only the strength differs.
__device__ __forceinline__ double weight(std::uint8_t mutual, double indirect) {
    const double tie = static_cast<double>(mutual) + indirect;
    return tie * tie;
}

__device__ __forceinline__ double constraint(double sum, double strength) {
    return strength == 0.0 ? nan("") : sum / (strength * strength);
}

// p = w / sum(w). Using unscaled w and log2 keeps both sums exact
// on stars (including mixed reciprocal ties), where w is either 1 or 4.
__device__ __forceinline__ double entropy_term(double w) {
    return w > 0.0 ? w * log2(w) : 0.0;
}

__device__ __forceinline__ double hierarchy(double sum, double logs, double degree) {
    if (degree <= 1.0 || sum <= 0.0) return 0.0;
    return (logs / sum - log2(sum / degree)) / log2(degree);
}

}  // namespace projection
}  // namespace gpu_easygraph
