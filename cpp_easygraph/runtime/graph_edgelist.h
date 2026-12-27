// Batch plain edge-list records without changing Python's tokenization,
// integer bounds, floating conversion or error messages. Unsupported rows
// are handed back, unmodified, before reading any following record.
#pragma once
#include <pybind11/pybind11.h>

namespace easygraph_text {
namespace py = pybind11;

inline py::object own(PyObject* value) {
    if (!value) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(value);
}

inline py::tuple read_block(const py::object& iterator, const py::object& comments,
                            const py::object& delimiter, bool integers, bool weighted,
                            bool ignore_data, const py::dict& names,
                            const py::object& data, const py::object& field,
                            Py_ssize_t label_limit) {
    if (!PyIter_Check(iterator.ptr()) ||
        (!comments.is_none() && (!PyUnicode_CheckExact(comments.ptr()) ||
                                 PyUnicode_GetLength(comments.ptr()) != 1)) ||
        (!delimiter.is_none() && (!PyUnicode_CheckExact(delimiter.ptr()) ||
                                  PyUnicode_GetLength(delimiter.ptr()) == 0)))
        throw py::value_error("Expected an iterator and standard edge-list delimiters");
    const Py_UCS4 marker = comments.is_none() ? 0 : PyUnicode_ReadChar(comments.ptr(), 0);
    py::list batch;
    // The six-argument reader always expects triples in weighted mode.
    Py_ssize_t width = weighted && field.is_none() ? 3 : 0;
    for (int i = 0; i < 16384; ++i) {
        auto original = py::reinterpret_steal<py::object>(PyIter_Next(iterator.ptr()));
        if (!original) {
            if (PyErr_Occurred()) throw py::error_already_set();
            return py::make_tuple(batch, py::none());
        }
        auto hand_back = [&]() { return py::make_tuple(batch, py::make_tuple(original)); };
        if (!PyUnicode_CheckExact(original.ptr())) return hand_back();
        // next() may replace or remove the caller's weight specification.
        if (PyList_CheckExact(data.ptr()) && (PyList_GET_SIZE(data.ptr()) != 1 ||
            PyList_GET_ITEM(data.ptr(), 0) != field.ptr())) return hand_back();
        auto line = original;
        if (!comments.is_none()) {
            const auto pos = PyUnicode_FindChar(line.ptr(), marker, 0, PyUnicode_GetLength(line.ptr()), 1);
            if (pos == -2) throw py::error_already_set();
            if (pos == 0) continue;
            if (pos > 0) line = own(PyUnicode_Substring(line.ptr(), 0, pos));
        }
        if (!delimiter.is_none()) line = own(PyObject_CallMethod(line.ptr(), "strip", nullptr));
        auto fields = own(PyUnicode_Split(line.ptr(), delimiter.is_none() ? nullptr : delimiter.ptr(), 3));
        const auto count = PyList_GET_SIZE(fields.ptr());
        if (count < 2) continue;
        if (weighted) {
            if (count > 3 || (width && count != width)) return hand_back();
            width = count;
        } else if (!ignore_data && count != 2) return hand_back();
        auto node = [&](int k) -> py::object {
            PyObject* part = PyList_GET_ITEM(fields.ptr(), k);
            if (integers) return own(PyLong_FromUnicodeObject(part, 10));
            if (!label_limit) return py::reinterpret_borrow<py::object>(part);
            auto* label = PyDict_Size(names.ptr()) < label_limit
                ? PyDict_SetDefault(names.ptr(), part, part)
                : PyDict_GetItemWithError(names.ptr(), part);
            if (!label && PyErr_Occurred()) throw py::error_already_set();
            return py::reinterpret_borrow<py::object>(label ? label : part);
        };
        try {
            auto u = node(0);
            auto v = node(1);
            if (width == 3) {
                auto value = own(PyFloat_FromString(PyList_GET_ITEM(fields.ptr(), 2)));
                batch.append(py::make_tuple(u, v, value));
            } else {
                batch.append(py::make_tuple(u, v));
            }
        } catch (py::error_already_set& error) {
            if (!error.matches(PyExc_ValueError)) throw;
            return hand_back();
        }
    }
    return py::make_tuple(batch, py::tuple());
}

inline py::tuple rows(const py::object& iterator, const py::object& comments,
                      const py::object& delimiter, bool integers, bool weighted,
                      bool ignore_data) {
    return read_block(iterator, comments, delimiter, integers, weighted, ignore_data,
                      py::dict(), py::none(), py::none(), 0);
}
}  // namespace easygraph_text
