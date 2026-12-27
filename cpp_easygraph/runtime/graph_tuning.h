// Emit the same JSON fragments as _tuning_file.graph_key for ordinary numeric
// edge tables. The caller feeds each block to hashlib. No pointers, vertex
// names or adjacency entries survive a call, even across a high-degree row.
#pragma once
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <pybind11/pybind11.h>

namespace easygraph_tuning {
namespace py = pybind11;

inline void number(std::string& out, long long value) {
    // Locale independent, including the most negative signed integer.
    unsigned long long magnitude = static_cast<unsigned long long>(value);
    if (value < 0) {
        out += '-';
        magnitude = 0 - magnitude;
    }
    char buf[24];
    char* end = buf + sizeof(buf);
    char* p = end;
    do {
        *--p = static_cast<char>('0' + magnitude % 10);
        magnitude /= 10;
    } while (magnitude);
    out.append(p, end);
}

inline void escape(std::string& out, Py_UCS4 ch) {
    const char* hex = "0123456789abcdef";
    out += "\\u";
    for (int shift = 12; shift >= 0; shift -= 4)
        out += hex[(ch >> shift) & 15];
}

inline bool quoted(std::string& out, PyObject* text) {
    const auto n = PyUnicode_GetLength(text);
    if (n > 1024) return false;
    out += '"';
    for (Py_ssize_t i = 0; i < n; ++i) {
        Py_UCS4 ch = PyUnicode_ReadChar(text, i);
        switch (ch) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (32 <= ch && ch < 127) out += static_cast<char>(ch);
            else if (ch < 0x10000) escape(out, ch);
            else {
                ch -= 0x10000;
                escape(out, 0xd800 + (ch >> 10));
                escape(out, 0xdc00 + (ch & 1023));
            }
        }
    }
    out += '"';
    return true;
}

template <class Types>
bool scalar(std::string& out, PyObject* obj, Types& types, bool nested = false) {
    if (PyUnicode_CheckExact(obj)) return quoted(out, obj);
    if (PyTuple_CheckExact(obj) && !nested && PyTuple_GET_SIZE(obj) <= 16) {
        out += "{\"tuple\":[";
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(obj); ++i) {
            if (i) out += ',';
            if (!scalar(out, PyTuple_GET_ITEM(obj, i), types, true)) return false;
        }
        out += "]}";
    } else if (obj == Py_None) {
        out += "null";
    } else if (PyBool_Check(obj)) {
        out += obj == Py_True ? "true" : "false";
    } else if (PyFloat_CheckExact(obj) || (!PyLong_CheckExact(obj) && types.real(obj))) {
        double value = PyFloat_AsDouble(obj);
        if (PyErr_Occurred()) throw py::error_already_set();
        if (!std::isfinite(value)) return false;
        std::unique_ptr<char, decltype(&PyMem_Free)> digits(
            PyOS_double_to_string(value, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr), PyMem_Free);
        if (!digits) throw py::error_already_set();
        out += digits.get();
    } else if (PyLong_CheckExact(obj) || types.integer(obj)) {
        int overflow = 0;
        auto value = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (PyErr_Occurred()) throw py::error_already_set();
        if (overflow) return false;
        number(out, value);
    } else {
        return false;
    }
    return true;
}

template <class Types>
py::object block(const py::dict& nodes, const py::dict& adj, const py::object& standard,
                 Py_ssize_t pos, Py_ssize_t edge) {
    if (pos < 0 || edge < 0 || !PyDict_CheckExact(nodes.ptr()) ||
        !PyDict_CheckExact(adj.ptr()) || nodes.size() != adj.size()) return py::none();
    Types types;
    PyObject *label, *unused, *dest, *data, *key, *value;
    std::string out;
    constexpr std::size_t target = 65536;
    out.reserve(target + 512);
    while (true) {
        const auto start = pos;
        if (!PyDict_Next(nodes.ptr(), &pos, &label, &unused)) break;
        if (!edge) {
            out += "[\"row\",";
            if (!scalar(out, label, types)) return py::none();
            out += ',';
        }
        auto* row = PyDict_GetItemWithError(adj.ptr(), label);
        if (!row) {
            if (PyErr_Occurred()) throw py::error_already_set();
            return py::none();
        }
        if (!PyDict_CheckExact(row)) return py::none();
        if (!edge) {
            number(out, PyDict_Size(row));
            out += ']';
        }
        while (PyDict_Next(row, &edge, &dest, &data)) {
            if (reinterpret_cast<PyObject*>(Py_TYPE(data)) != standard.ptr() ||
                !PyDict_Check(data) || PyDict_Size(data) > 16) return py::none();
            out += '[';
            if (!scalar(out, dest, types)) return py::none();
            out += ",{\"items\":[";
            Py_ssize_t item = 0;
            bool first = true;
            while (PyDict_Next(data, &item, &key, &value)) {
                if (!first) out += ',';
                first = false;
                out += '[';
                if (!scalar(out, key, types)) return py::none();
                out += ',';
                if (!scalar(out, value, types) || out.size() > 2 * target) return py::none();
                out += ']';
            }
            out += "]}]";
            if (out.size() >= target) return py::make_tuple(py::bytes(out), start, edge);
        }
        edge = 0;
        if (out.size() >= target) return py::make_tuple(py::bytes(out), pos, 0);
    }
    return py::make_tuple(py::bytes(out), -1, 0);
}
}  // namespace easygraph_tuning
