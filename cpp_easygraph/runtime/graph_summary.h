#pragma once

// The CLI and offline timeline need just the final counts and distances.
// Reduce borrowed host arrays without allocating vertex-sized masks or IDs.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <pybind11/numpy.h>

namespace eg_summary {
namespace py = pybind11;

// Pinned host buffers and views into byte arrays need not be aligned.
template <typename T>
inline T load(const char* p, std::size_t i) {
    T value;
    std::memcpy(&value, p + i * sizeof(T), sizeof(T));
    return value;
}

template <typename T>
struct Result {
    std::size_t count;
    T maximum;
};

template <typename T, typename Reduce>
inline Result<T> scan(std::size_t n, int workers, const Reduce& reduce) {
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201107
    if (workers > 1) {
        std::size_t count = 0;
        T maximum = 0;
#pragma omp parallel for num_threads(workers) schedule(static) reduction(+:count) reduction(max:maximum)
        for (int i = 0; i < workers; ++i) {
            const auto part = reduce(n * i / workers, n * (i + 1) / workers);
            count += part.count;
            maximum = std::max(maximum, part.maximum);
        }
        return {count, maximum};
    }
#endif
    return reduce(0, n);
}

template <typename T>
inline py::object integers(const char* p, std::size_t n, bool components, int workers) {
    if (components) {
        // Each component has exactly one fixed point, its representative.
        if (n && n - 1 > static_cast<std::size_t>(std::numeric_limits<T>::max()))
            return py::none();
        auto result = scan<T>(n, workers, [p](std::size_t first, std::size_t last) {
            std::size_t count = 0;
            for (auto i = first; i < last; ++i)
                count += load<T>(p, i) == static_cast<T>(i);
            return Result<T>{count, 0};
        });
        return py::int_(result.count);
    }
    auto result = scan<T>(n, workers, [p](std::size_t first, std::size_t last) {
        std::size_t count = 0;
        T farthest = 0;
        for (auto i = first; i < last; ++i) {
            const T distance = load<T>(p, i);
            count += distance >= 0;
            farthest = std::max(farthest, distance);
        }
        return Result<T>{count, farthest};
    });
    return py::make_tuple(result.count, static_cast<double>(result.maximum));
}

template <typename Float, typename Bits>
inline py::object distances(const char* p, std::size_t n, int workers) {
    // Nonnegative finite IEEE-754 values have the same order as their unsigned
    // encoding. Reject negatives, infinities and NaNs with a single comparison.
    // Count both signs of zero, reporting a zero maximum as positive zero.
    if (!std::numeric_limits<Float>::is_iec559 || sizeof(Float) != sizeof(Bits))
        return py::none();
    const Float infinity = std::numeric_limits<Float>::infinity();
    Bits limit;
    std::memcpy(&limit, &infinity, sizeof(limit));
    auto result = scan<Bits>(n, workers, [p, limit](std::size_t first, std::size_t last) {
        const Bits sign = Bits(1) << (std::numeric_limits<Bits>::digits - 1);
        std::size_t count = 0;
        Bits farthest = 0;
        for (auto i = first; i < last; ++i) {
            const Bits raw = load<Bits>(p, i);
            const bool finite = raw < limit;
            count += finite || raw == sign;
            farthest = std::max(farthest, finite ? raw : Bits(0));
        }
        return Result<Bits>{count, farthest};
    });
    Float distance;
    std::memcpy(&distance, &result.maximum, sizeof(distance));
    return py::make_tuple(result.count, static_cast<double>(distance));
}

inline py::object summarize(const py::array& values, bool components, int workers) {
    if (values.ndim() != 1 || !(values.flags() & py::array::c_style))
        return py::none();
    const auto* p = static_cast<const char*>(values.data());
    const auto n = static_cast<std::size_t>(values.size());
    if (py::array_t<std::int32_t>::check_(values))
        return integers<std::int32_t>(p, n, components, workers);
    if (py::array_t<std::int64_t>::check_(values))
        return integers<std::int64_t>(p, n, components, workers);
    if (py::array_t<std::uint32_t>::check_(values))
        return integers<std::uint32_t>(p, n, components, workers);
    if (components) return py::none();
    if (py::array_t<double>::check_(values))
        return distances<double, std::uint64_t>(p, n, workers);
    if (py::array_t<float>::check_(values))
        return distances<float, std::uint32_t>(p, n, workers);
    return py::none();
}
}  // namespace eg_summary
