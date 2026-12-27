#pragma once

#include "egmgpu_output_conversion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace easygraph {
namespace egmgpu {
namespace owned_rows {

// Only pass a slice of the owned prefix of an immutable partition plan.
// Its constructor checks strict ordering, the global ID range and a
// complete disjoint cover. For strictly increasing integers there are no
// gaps precisely when the endpoints span size - 1. Halos are excluded.
inline bool contiguous(const std::uint64_t* ids, std::size_t size) {
    return size != 0 && ids[size - 1] - ids[0] == size - 1;
}

struct BfsSlice {
    std::uint64_t checked = 0, unreachable = 0, invalid = 0;
};

inline std::size_t distance_width(bool packed, std::uint64_t levels) {
    if (!packed || !levels) return sizeof(std::int64_t);
    if (levels < UINT8_MAX) return 1U;
    if (levels < UINT16_MAX) return 2U;
    if (levels < UINT32_MAX) return 4U;
    return sizeof(std::int64_t);
}

template<typename T>
inline BfsSlice distances(const std::uint64_t* ids, std::size_t size,
                          const T* input, double* output, std::uint64_t n,
                          std::uint64_t value_limit = 0,
                          Stores stores = Stores::Regular) {
    const auto sentinel = std::numeric_limits<T>::max();
    // The reserved invalid code also flags a corrupted device label in a
    // narrow format when n is much larger than the number of BFS levels.
    const std::uint64_t limit = static_cast<std::uint64_t>(sentinel) - 1U;
    // Weighted distances can exceed the number of nodes. Check node
    // identity and numerical range independently.
    if (!value_limit) value_limit = n;
    const std::uint64_t valid = value_limit < limit ? value_limit : limit;
    const auto infinity = std::numeric_limits<double>::infinity();
    BfsSlice result;
    result.checked = size;
    if (contiguous(ids, size) && ids[size - 1] < n) {
        double* block = output + ids[0];
        std::uint64_t unreachable = 0, invalid = 0;
        const auto start = vector_prefix<false>(input, block, size, valid, stores, unreachable, invalid);
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:unreachable,invalid)
#endif
        for (std::size_t i = start; i < size; ++i) {
            const auto distance = input[i];
            const bool absent = distance < 0 || distance == sentinel;
            unreachable += absent;
            invalid += !absent && static_cast<std::uint64_t>(distance) >= valid;
            block[i] = absent ? infinity : static_cast<double>(distance);
        }
        result.unreachable = unreachable;
        result.invalid = invalid;
        return result;
    }
    for (std::size_t i = 0; i < size; ++i) {
        const auto id = ids[i];
        const auto distance = input[i];
        if (id >= n) {
            ++result.invalid;
        } else if (distance < 0 || distance == sentinel) {
            output[id] = infinity;
            ++result.unreachable;
        } else if (static_cast<std::uint64_t>(distance) >= valid) {
            ++result.invalid;
        } else {
            output[id] = static_cast<double>(distance);
        }
    }
    return result;
}

inline BfsSlice encoded_distances(
    const std::uint64_t* ids, std::size_t first, std::size_t size, const void* input,
    std::size_t width, double* output, std::uint64_t n,
    std::uint64_t value_limit = 0, Stores stores = Stores::Regular) {
    if (width == 1U)
        return distances(ids, size, static_cast<const std::uint8_t*>(input)+first, output, n, value_limit, stores);
    if (width == 2U)
        return distances(ids, size, static_cast<const std::uint16_t*>(input)+first, output, n, value_limit, stores);
    if (width == 4U)
        return distances(ids, size, static_cast<const std::uint32_t*>(input)+first, output, n, value_limit, stores);
    if (width == sizeof(std::int64_t))
        return distances(ids, size, static_cast<const std::int64_t*>(input)+first, output, n, value_limit, stores);
    throw std::logic_error("Unknown distance width");
}

inline std::uint64_t labels(const std::uint64_t* ids, std::size_t size,
                            const std::uint64_t* input, double* output, std::uint64_t n,
                            Stores stores = Stores::Regular) {
    std::uint64_t invalid = 0;
    if (contiguous(ids, size) && ids[size - 1] < n) {
        double* block = output + ids[0];
        std::uint64_t missing = 0;
        const auto start = vector_prefix<true>(input, block, size, n, stores, missing, invalid);
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:invalid)
#endif
        for (std::size_t i = start; i < size; ++i) {
            const auto label = input[i];
            invalid += label >= n;
            block[i] = static_cast<double>(label);
        }
    } else {
        for (std::size_t i = 0; i < size; ++i) {
            const auto id = ids[i], label = input[i];
            if (id >= n || label >= n) ++invalid;
            else output[id] = static_cast<double>(label);
        }
    }
    return invalid;
}

inline std::uint64_t weighted(const std::uint64_t* ids, std::size_t size,
                              const double* input, double* output) {
    std::uint64_t reached = 0;
    if (contiguous(ids, size)) {
        double* block = output + ids[0];
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:reached)
#endif
        for (std::size_t i = 0; i < size; ++i) {
            block[i] = input[i];
            reached += std::isfinite(input[i]);
        }
    } else {
        for (std::size_t i = 0; i < size; ++i) {
            output[ids[i]] = input[i];
            reached += std::isfinite(input[i]);
        }
    }
    return reached;
}
}  // namespace owned_rows
}  // namespace egmgpu
}  // namespace easygraph
