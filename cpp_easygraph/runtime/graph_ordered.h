#pragma once

// Map ordered signed labels directly into owned CSR buffers. The public
// caller retains the COO and costs. No separate dense pair table is needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <pybind11/numpy.h>

namespace easygraph_ordered {
namespace py = pybind11;
using Offset = std::int32_t;
using Label = std::int64_t;

template <class T>
bool plain(const py::array& a) {
    return a.dtype().is(py::dtype::of<T>()) &&
           (a.flags() & py::array::c_style) &&
           reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) == 0;
}

// The unsigned difference is also defined at INT64_MIN and INT64_MAX.
// A negative or out-of-range label fails the bound before any indexing.
template <class T, bool contiguous>
int scan(const void* source, const double* input, Offset m, std::uint64_t low,
         std::uint64_t width, const Offset* lookup,
         Offset* row, Offset* col, double* weights) {
    const auto* pair = static_cast<const T*>(source);
    Offset last_u = -1, last_v = -1;
    for (Offset k = 0; k < m; ++k, pair += 2) {
        const auto a = static_cast<std::uint64_t>(pair[0]) - low;
        const auto b = static_cast<std::uint64_t>(pair[1]) - low;
        if (a > width || b > width) return 2;
        const Offset u = contiguous ? static_cast<Offset>(a) : lookup[a];
        const Offset v = contiguous ? static_cast<Offset>(b) : lookup[b];
        if (u < 0 || v < 0) return 2;
        if (u < last_u || (u == last_u && v <= last_v)) return 1;
        const double value = input[k];
        if (!std::isfinite(value) || value < 0) return 3;
        ++row[static_cast<std::size_t>(u) + 1];
        col[k] = v;
        weights[k] = value;
        last_u = u;
        last_v = v;
    }
    return 0;
}

inline py::object collect(const py::array& nodes, const py::array& edges,
                          const py::array& costs) {
    if (!plain<Label>(nodes) || !plain<double>(costs) ||
        (!plain<Offset>(edges) && !plain<Label>(edges))) return py::none();
    if (nodes.ndim() != 1 || edges.ndim() != 2 || edges.shape(1) != 2 ||
        costs.ndim() != 1 || costs.size() != edges.shape(0))
        throw py::value_error("Invalid ordered COO geometry");
    if (!nodes.size()) return py::none();
    constexpr auto limit = std::numeric_limits<Offset>::max();
    if (nodes.size() > limit || costs.size() > limit)
        throw py::value_error("Signed int32 CSR capacity required");
    const auto n = nodes.size(), m = costs.size();
    const auto* labels = static_cast<const Label*>(nodes.data());
    const auto* values = static_cast<const double*>(costs.data());
    const std::uint64_t low = labels[0];
    const auto width = static_cast<std::uint64_t>(labels[n-1]) - low;
    const bool dense = width == static_cast<std::uint64_t>(n - 1);
    if (!dense && (width >= 16ULL * n || width >= (64ULL << 20) / sizeof(Offset)))
        return py::none();
    std::vector<Offset> table;
    if (!dense) table.assign(width + 1, -1);
    for (py::ssize_t i = 0; i < n; ++i) {
        const std::uint64_t offset = static_cast<std::uint64_t>(labels[i]) - low;
        if (offset > width || (i && labels[i] <= labels[i-1]))
            throw py::value_error("Sorted unique node labels required");
        if (!dense) table[offset] = static_cast<Offset>(i);
    }

    py::array_t<Offset> row(n + 1), col(m);
    py::array_t<double> weights(m);
    auto* rp = row.mutable_data();
    auto* cp = col.mutable_data();
    auto* wp = weights.mutable_data();
    const bool small = plain<Offset>(edges);
    const void* data = edges.data();
    int status;
    {
        py::gil_scoped_release unlocked;
        std::fill_n(rp, n + 1, 0);
        const auto impl = small
            ? (dense ? &scan<Offset, true> : &scan<Offset, false>)
            : (dense ? &scan<Label, true> : &scan<Label, false>);
        status = impl(data, values, static_cast<Offset>(m), low, width,
                      table.data(), rp, cp, wp);
        if (!status)
            for (py::ssize_t i = 0; i < n; ++i) rp[i+1] += rp[i];
    }
    if (status == 1) return py::none();  // Sort and reject duplicates in the common path.
    if (status == 2) throw py::value_error("Unknown vertex ID");
    if (status == 3) throw py::value_error("Finite nonnegative weights required");
    return py::make_tuple(row, col, weights, table.size() * sizeof(Offset));
}
}  // namespace easygraph_ordered
