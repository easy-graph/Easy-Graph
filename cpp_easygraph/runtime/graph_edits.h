// Host-only bookkeeping for weight changes on an existing graph snapshot.
// Keep one open-addressed slot per occupied bucket, never a borrowed object
// pointer. The record list is also held by the caller until topology changes.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace easygraph_edits {
namespace py = pybind11;
using Int = std::int64_t;
using Array = py::array_t<Int, py::array::c_style>;
using Slot = std::uint32_t;

class Positions {
    py::list records;
    std::vector<Slot> table;
    Py_ssize_t count;
    bool unique = true;

    // Aligned object addresses have poor low bits. Multiplicative hashing
    // uses the high 32 bits and a bounded load, without rounding to powers of 2.
    std::size_t start(std::uintptr_t key) const {
        const std::uint64_t hash = key * UINT64_C(11400714819323198485);
        return ((hash >> 32) * table.size()) >> 32;
    }
    std::uintptr_t identity(Slot slot) const {
        return reinterpret_cast<std::uintptr_t>(PyList_GET_ITEM(records.ptr(), slot - 1));
    }

public:
    explicit Positions(const py::list& items)
        : records(items), count(PyList_GET_SIZE(items.ptr())) {
        if (count > std::numeric_limits<std::int32_t>::max())
            throw py::value_error("Too many edges for sparse weight edits");
        table.resize(count + count / 2 + 1);
        for (Py_ssize_t j = 0; j < count; ++j) {
            const auto key = identity(static_cast<Slot>(j + 1));
            std::size_t i = start(key);
            while (table[i]) {
                if (identity(table[i]) == key) {
                    // One mutable mapping backs more than one logical edge.
                    unique = false;
                    table.clear();
                    return;
                }
                if (++i == table.size()) i = 0;
            }
            table[i] = static_cast<Slot>(j + 1);
        }
    }
    py::object find(const py::iterable& changed) const {
        if (!unique || count != PyList_GET_SIZE(records.ptr())) return py::none();
        py::list result;
        for (auto item : changed) {
            auto key = py::cast<std::uintptr_t>(item);
            if (count != PyList_GET_SIZE(records.ptr())) return py::none();
            std::size_t i = start(key);
            while (table[i]) {
                if (identity(table[i]) == key) {
                    result.append(table[i] - 1);
                    break;
                }
                if (++i == table.size()) i = 0;
            }
        }
        return std::move(result);
    }
};

// Each forward CSR row is sorted. Look up just the changed arcs, including
// the opposite orientation of each undirected non-loop. Check the edge ID
// before returning a position for the device patch.
inline py::object arcs(const Array& ptr, const Array& col, const Array& ids,
                       const Array& u, const Array& v, const Array& edits, bool mirror) {
    if (ptr.ndim() != 1 || ptr.size() < 1 ||
        col.ndim() != 1 || ids.ndim() != 1 || col.size() != ids.size() ||
        col.size() > std::numeric_limits<std::int32_t>::max() ||
        u.ndim() != 1 || v.ndim() != 1 || u.size() != v.size() ||
        edits.ndim() != 1 || edits.size() > u.size())
        return py::none();
    // C-contiguous NumPy views can still start on an unaligned address.
    for (const auto* column : {&ptr, &col, &ids, &u, &v, &edits})
        if (reinterpret_cast<std::uintptr_t>(column->data()) % alignof(Int))
            return py::none();
    py::array_t<std::int32_t> output(edits.size() * (mirror ? 2 : 1));
    auto result = output.mutable_data();
    Int written = 0;
    auto add = [&](Int from, Int to, Int edge) {
        if (from < 0 || from >= ptr.size() - 1 || to < 0 || to >= ptr.size() - 1)
            return false;
        const Int a = ptr.data()[from], b = ptr.data()[from + 1];
        if (a < 0 || b <= a || b > col.size()) return false;
        const auto end = col.data() + b;
        auto p = std::lower_bound(col.data() + a, end, to);
        if (p == end || *p != to || ids.data()[p - col.data()] != edge) return false;
        result[written++] = static_cast<std::int32_t>(p - col.data());
        return true;
    };
    for (Int j = 0; j < edits.size(); ++j) {
        const Int i = edits.data()[j];
        if (i < 0 || i >= u.size()) return py::none();
        const Int from = u.data()[i], to = v.data()[i];
        if (!add(from, to, i) || (mirror && from != to && !add(to, from, i)))
            return py::none();
    }
    if (written < output.size()) output.resize({static_cast<py::ssize_t>(written)});
    return std::move(output);
}

inline void bind(py::module_& m) {
#if !defined(PYPY_VERSION) && !defined(GRAALVM_PYTHON)
    // CPython id() is the address held in this snapshot's owning list.
    py::class_<Positions>(m, "_GraphPositions", py::module_local())
        .def(py::init<const py::list&>())
        .def("find", &Positions::find);
#endif
    m.def("_graph_edited_arcs", &arcs);
}
}  // namespace easygraph_edits
