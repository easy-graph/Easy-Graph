#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <pybind11/numpy.h>

namespace easygraph_table {
namespace py = pybind11;

// Fast path for exact integer records and ASCII decimal fields. Decline an
// entire batch on the first unfamiliar value. The caller still has the batch
// and performs normal validation and conversion with its record numbers.
inline bool small_integer(PyObject* item, long limit, bool text, std::int32_t& value) {
    if (!text && PyLong_CheckExact(item)) {
        int overflow = 0;
        const auto v = PyLong_AsLongAndOverflow(item, &overflow);
        if (overflow || v < 0 || v > limit) return false;
        value = static_cast<std::int32_t>(v);
        return true;
    }
    if (!text || !PyUnicode_CheckExact(item) || !PyUnicode_IS_ASCII(item)) return false;
    const auto n = PyUnicode_GET_LENGTH(item);
    if (n == 0 || n > 10) return false;
    const auto* data = PyUnicode_1BYTE_DATA(item);
    std::int64_t result = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (data[i] < '0' || data[i] > '9') return false;
        result = result * 10 + data[i] - '0';
    }
    if (result > limit) return false;
    value = static_cast<std::int32_t>(result);
    return true;
}

inline py::object columns(const py::tuple& rows, int width, bool text) {
    if (width != 2 && width != 3) throw py::value_error("Expected pairs or triples");
    const auto count = PyTuple_GET_SIZE(rows.ptr());
    py::array_t<std::int32_t> sources(count), targets(count);
    py::array_t<std::uint8_t> weights(width == 3 ? count : 0);
    auto* x = sources.mutable_data();
    auto* y = targets.mutable_data();
    auto* w = weights.mutable_data();
    // Keep the GIL. Only inspect exact containers without invoking user code.
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* row = PyTuple_GET_ITEM(rows.ptr(), i);
        if ((!PyList_CheckExact(row) && !PyTuple_CheckExact(row)) ||
            PySequence_Fast_GET_SIZE(row) != width)
            return py::none();
        auto** parts = PySequence_Fast_ITEMS(row);
        if (!small_integer(parts[0], INT32_MAX - 1, text, x[i]) ||
            !small_integer(parts[1], INT32_MAX - 1, text, y[i]))
            return py::none();
        if (width == 3) {
            std::int32_t cost = 0;
            if (!small_integer(parts[2], 255, text, cost)) return py::none();
            w[i] = static_cast<std::uint8_t>(cost);
        }
    }
    if (width == 2) return py::make_tuple(sources, targets, py::none());
    return py::make_tuple(sources, targets, weights);
}

// Read the live reader setting once per CSV block, including after a change
// between two file loads. Whitespace-separated input does not use csv.reader.
inline Py_ssize_t field_limit() {
    return py::module_::import("_csv").attr("field_size_limit")().cast<Py_ssize_t>();
}

template<class Char>
inline bool fits_field(const Char* first, const Char* end, Py_ssize_t limit, bool last) {
    if (end - first <= limit) return true;
    // skipinitialspace ignores spaces only. The caller strips trailing
    // spaces from the line, but keeps tabs and spaces before a comma.
    while (first != end && *first == ' ') ++first;
    if (last) while (end != first && end[-1] == ' ') --end;
    // The numeric decoder accepts only simple, unescaped quotes.
    const bool quoted = end - first >= 2 && *first == '"' && end[-1] == '"';
    return end - first - 2 * quoted <= limit;
}

// Decode complete ASCII integer rows into columns. Any nonstandard record
// returns the whole block to the CSV reader before it has been published.
// The Python caller always retains its own immutable text.
inline py::object block(const py::str& buffer, int width, bool csv) {
    if (width != 2 && width != 3) throw py::value_error("Expected pairs or triples");
    if (!PyUnicode_IS_ASCII(buffer.ptr())) return py::none();
    const auto length = PyUnicode_GET_LENGTH(buffer.ptr());
    if (length <= 0 || length > (8 << 20)) return py::none();
    auto* current = PyUnicode_1BYTE_DATA(buffer.ptr());
    auto* end = current + length;
    const auto bound = csv ? field_limit() : length;
    auto* field_start = current;
    const py::ssize_t count = std::count(current, end, '\n') + (end[-1] != '\n');
    if (count > length / (2 * width - 1)) return py::none();
    py::array_t<std::int32_t> sources(count), targets(count);
    py::array_t<std::uint8_t> weights(width == 3 ? count : 0);
    auto* x = sources.mutable_data();
    auto* y = targets.mutable_data();
    auto* w = weights.mutable_data();
    auto spaces = [&] {
        auto* before = current;
        while (current != end && (*current == ' ' || *current == '\t')) ++current;
        return before != current;
    };
    auto next = [&] {
        bool gap = spaces();
        if (!csv) return gap;
        if (current == end || *current != ',' ||
            !fits_field(field_start, current, bound, false)) return false;
        field_start = ++current;
        spaces();
        return true;
    };
    auto number = [&](int limit, std::int32_t& value) {
        std::int64_t v = 0;
        auto* begin = current;
        while (current != end && *current >= '0' && *current <= '9') {
            if (current - begin >= 10) return false;
            v = v * 10 + (*current++ - '0');
        }
        if (current == begin || v > limit) return false;
        value = static_cast<std::int32_t>(v);
        return true;
    };
    for (py::ssize_t i = 0; i < count; ++i) {
        field_start = current;
        spaces();
        if (!number(INT32_MAX - 1, x[i]) || !next() || !number(INT32_MAX - 1, y[i]))
            return py::none();
        if (width == 3) {
            std::int32_t cost = 0;
            if (!next() || !number(255, cost)) return py::none();
            w[i] = static_cast<std::uint8_t>(cost);
        }
        spaces();
        if (csv && !fits_field(field_start, current, bound, true)) return py::none();
        if (current != end && *current++ != '\n') return py::none();
    }
    if (current != end) return py::none();
    if (width == 2) return py::make_tuple(sources, targets, py::none());
    return py::make_tuple(sources, targets, weights);
}

// A second decoder for sparse signed IDs, comments and non-byte costs.
// A field not handled here sends the entire uncommitted block back to
// Python, preserving quoted CSV, Unicode digits and its usual diagnostics.
inline py::object numeric_block(const py::str& buffer, int width, bool csv) {
    if (width != 2 && width != 3) throw py::value_error("Expected pairs or triples");
    if (!PyUnicode_IS_ASCII(buffer.ptr())) return py::none();
    const auto length = PyUnicode_GET_LENGTH(buffer.ptr());
    if (length <= 0 || length > (8 << 20)) return py::none();
    const char* p = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(buffer.ptr()));
    const char* end = p + length;
    const auto bound = csv ? field_limit() : length;
    const char* field_start = p;
    const py::ssize_t lines = std::count(p, end, '\n') + (end[-1] != '\n');
    const auto capacity = std::min(lines, length / (2 * width - 1));
    py::array_t<std::int64_t> sources(capacity), targets(capacity);
    py::array_t<double> costs(width == 3 ? capacity : 0);
    auto* a = sources.mutable_data();
    auto* b = targets.mutable_data();
    auto* w = costs.mutable_data();
    py::ssize_t used = 0;
    std::int64_t maximum = 0;
    bool floating = false;
    auto spaces = [&] {
        const auto before = p;
        while (p != end && (*p == ' ' || *p == '\t')) ++p;
        return p != before;
    };
    auto next = [&] {
        const bool gap = spaces();
        if (!csv) return gap;
        if (p == end || *p != ',' || !fits_field(field_start, p, bound, false)) return false;
        field_start = ++p;
        spaces();
        return true;
    };
    auto integer = [&](std::int64_t& out) {
        if (p == end) return false;
        const bool negative = *p == '-';
        if (negative || *p == '+') ++p;
        const auto start = p;
        std::uint64_t v = 0;
        while (p != end && *p >= '0' && *p <= '9') {
            // Nineteen decimal digits fit into an unsigned 64-bit word.
            if (p - start == 19) return false;
            v = v * 10 + (*p++ - '0');
        }
        const auto limit = std::uint64_t(1) << 63;
        if (p == start || v >= limit + negative) return false;
        if (v == limit) out = std::numeric_limits<std::int64_t>::min();
        else out = negative ? -std::int64_t(v) : std::int64_t(v);
        return true;
    };
    auto weight = [&] {
        const auto start = p;
        std::int64_t value;
        if (integer(value) && (p == end || (*p != '.' && *p != 'e' && *p != 'E'))) {
            if (value < 0 || value > (std::int64_t(1) << 53)) return false;
            maximum = std::max(maximum, value);
            w[used] = double(value);
            return true;
        }
        // An oversized integer must go through the integer range check.
        // Only a decimal point or exponent permits floating conversion.
        const auto q = p;
        while (p != end && *p >= '0' && *p <= '9') ++p;
        if (p == end || (*p != '.' && *p != 'e' && *p != 'E')) return false;
        char* tail = nullptr;
        // The ASCII Unicode buffer has a trailing NUL. Use the Python
        // converter for identical rounding, including signed zero.
        const double x = PyOS_string_to_double(start, &tail, nullptr);
        if (PyErr_Occurred()) {
            if (!PyErr_ExceptionMatches(PyExc_ValueError) &&
                !PyErr_ExceptionMatches(PyExc_OverflowError))
                throw py::error_already_set();
            PyErr_Clear();
            return false;
        }
        if (tail <= q || tail > end || !std::isfinite(x) || x < 0.) return false;
        p = tail;
        w[used] = x;
        floating = true;
        return true;
    };
    // Accept simple quoted numbers. Defer escaped quotes, embedded
    // delimiters and ambiguous whitespace to csv.reader(strict=True).
    auto field = [&](std::int64_t* id, bool last) {
        const bool quoted = csv && p != end && *p == '"';
        if (quoted) {
            // skipinitialspace ignores spaces but a tab starts a field.
            const auto begin = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(buffer.ptr()));
            auto prior = p;
            while (prior != begin && prior[-1] == ' ') --prior;
            if (prior != begin && prior[-1] == '\t') return false;
            ++p;
        }
        if (!(id ? integer(*id) : weight())) return false;
        if (!quoted) return true;
        if (p == end || *p++ != '"') return false;
        return last ? (p == end || *p == '\n' || *p == '#') : (p != end && *p == ',');
    };
    while (p != end) {
        field_start = p;
        spaces();
        if (p != end && *p != '\n' && *p != '#') {
            if (used >= capacity || !field(a + used, false) || !next() ||
                !field(b + used, width == 2))
                return py::none();
            if (width == 3 && (!next() || !field(nullptr, true))) return py::none();
            ++used;
            spaces();
            if (csv && !fits_field(field_start, p, bound, true)) return py::none();
        }
        if (p != end && *p == '#') p = std::find(p, end, '\n');
        if (p != end && *p++ != '\n') return py::none();
    }
    if (used != capacity) {
        sources.resize({used});
        targets.resize({used});
    }
    if (width == 2) return py::make_tuple(sources, targets, py::none(), 0);
    if (floating) {
        if (used != capacity) costs.resize({used});
        return py::make_tuple(sources, targets, costs, maximum);
    }
    if (maximum <= 255) {
        py::array_t<std::uint8_t> bytes(used);
        if (used) std::copy_n(w, used, bytes.mutable_data());
        return py::make_tuple(sources, targets, bytes, maximum);
    }
    py::array_t<std::int64_t> exact(used);
    if (used) std::copy_n(w, used, exact.mutable_data());
    return py::make_tuple(sources, targets, exact, maximum);
}
// The CSV reader owns exact strings. Number them within this input only.
// No label is interned or shared between separate graph loads.
inline bool text_id(PyObject* s, PyObject* ids, std::int32_t& out) {
    if (!PyUnicode_CheckExact(s)) return false;
    PyObject* existing = PyDict_GetItemWithError(ids, s);
    if (existing) {
        if (!PyLong_CheckExact(existing)) throw py::value_error("Invalid name index");
        auto value = PyLong_AsSsize_t(existing);
        if (value < 0 || value >= PyDict_Size(ids)) {
            if (PyErr_Occurred()) throw py::error_already_set();
            throw py::value_error("Name index out of range");
        }
        out = static_cast<std::int32_t>(value);
        return true;
    }
    if (PyErr_Occurred()) throw py::error_already_set();
    const auto count = PyDict_Size(ids);
    if (count >= INT32_MAX) throw py::value_error("Vertex count must be below 2**31");
    const int kind = PyUnicode_KIND(s);
    const void* data = PyUnicode_DATA(s);
    bool visible = false;
    for (Py_ssize_t j = 0; j < PyUnicode_GET_LENGTH(s); ++j) {
        auto c = PyUnicode_READ(kind, data, j);
        if (!c || c == '\r' || c == '\n') return false;
        visible = visible || !Py_UNICODE_ISSPACE(c);
    }
    if (!visible) return false;
    out = static_cast<std::int32_t>(count);
    if (PyDict_SetItem(ids, s, py::int_(count).ptr()) < 0)
        throw py::error_already_set();
    return true;
}

inline bool text_cost(PyObject* s, double& out, std::int64_t& high, bool& decimal) {
    if (!PyUnicode_CheckExact(s) || !PyUnicode_IS_ASCII(s)) return false;
    const auto n = PyUnicode_GET_LENGTH(s);
    if (n == 0 || n > 128) return false;
    const auto* data = PyUnicode_1BYTE_DATA(s);
    std::int64_t value = 0;
    for (Py_ssize_t j = 0; j < n; ++j) {
        auto c = data[j];
        if (c >= '0' && c <= '9') {
            value = value * 10 + c - '0';
            if (value > (std::int64_t{1} << 53)) return false;
        } else if (c == '.' || c == 'e' || c == 'E') {
            // Only an explicit point or exponent may bypass the integer
            // exactness check. Let Python handle other spellings.
            auto x = py::reinterpret_steal<py::object>(PyFloat_FromString(s));
            if (!x) {
                if (!PyErr_ExceptionMatches(PyExc_ValueError) &&
                    !PyErr_ExceptionMatches(PyExc_OverflowError))
                    throw py::error_already_set();
                PyErr_Clear();
                return false;
            }
            out = PyFloat_AS_DOUBLE(x.ptr());
            decimal = true;
            return std::isfinite(out) && out >= 0.;
        } else return false;
    }
    high = std::max(high, value);
    out = static_cast<double>(value);
    return true;
}

inline py::object text_columns(const py::tuple& rows, const py::dict& ids, int width) {
    if (!PyDict_CheckExact(ids.ptr()) || (width != 2 && width != 3) ||
        PyDict_Size(ids.ptr()) > INT32_MAX)
        throw py::value_error("Invalid text column layout");
    const auto count = PyTuple_GET_SIZE(rows.ptr());
    py::array_t<std::int32_t> left(count), right(count);
    py::array_t<double> costs(width == 3 ? count : 0);
    auto* x = left.mutable_data();
    auto* y = right.mutable_data();
    auto* w = costs.mutable_data();
    std::int64_t high = 0;
    bool decimal = false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* row = PyTuple_GET_ITEM(rows.ptr(), i);
        if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != width)
            return py::none();
        // If a field needs the Python reader, the names already assigned
        // remain a valid prefix in its private dictionary.
        if (!text_id(PyList_GET_ITEM(row, 0), ids.ptr(), x[i]) ||
            !text_id(PyList_GET_ITEM(row, 1), ids.ptr(), y[i]) ||
            (width == 3 && !text_cost(PyList_GET_ITEM(row, 2), w[i], high, decimal)))
            return py::none();
    }
    if (width == 2) return py::make_tuple(left, right, py::none(), high);
    if (!decimal && high <= 255) {
        py::array_t<std::uint8_t> bytes(count);
        if (count) std::copy_n(w, count, bytes.mutable_data());
        return py::make_tuple(left, right, bytes, high);
    }
    return py::make_tuple(left, right, costs, high);
}

// Read complete physical records of an already decoded, private file block.
// The delimiter and field limit are those of csv.reader. Multiline fields and
// unusual spellings defer to the original file reader.
template <class Char>
py::object text_block_rows(const Char* data, Py_ssize_t size, const py::dict& ids,
                           int width, int delimiter, Py_ssize_t limit) {
    const auto* end = data + size;
    const auto capacity = std::count(data, end, Char('\n')) +
                          (size && data[size - 1] != '\n' ? 1 : 0);
    if (capacity > INT32_MAX) return py::none();
    py::array_t<std::int32_t> sources(capacity), targets(capacity);
    py::array_t<double> weights(width == 3 ? capacity : 0);
    std::int32_t* output[] = {sources.mutable_data(), targets.mutable_data()};
    auto* w = weights.mutable_data();
    std::int64_t high = 0;
    bool decimal = false;
    Py_ssize_t count = 0;
    // The common source-sorted layout needs just one lookup per source row.
    std::vector<Char> unescaped;
    const Char* previous = nullptr;
    Py_ssize_t previous_size = 0;
    for (const Char* p = data; p != end;) {
        const auto* q = p;
        while (q != end && *q != '\n' && Py_UNICODE_ISSPACE(*q)) ++q;
        if (q == end) break;
        if (*q == '#' || *q == '\n') {
            while (q != end && *q != '\n') ++q;
            p = q + (q != end);
            continue;
        }
        for (int field = 0; field < width; ++field) {
            if (p == end || *p == '\n') return py::none();
            const bool quoted = *p == '"';
            p += quoted;
            const auto* first = p;
            unescaped.clear();
            if (quoted) {
                for (;;) {
                    while (p != end && *p != '"' && *p != '\n') ++p;
                    if (p == end || *p != '"') return py::none();
                    if (p + 1 == end || p[1] != '"') break;
                    // Only copy when a doubled quote appears inside the field.
                    unescaped.insert(unescaped.end(), first, p + 1);
                    p += 2;
                    first = p;
                }
            } else {
                while (p != end && *p != delimiter && *p != '\n') ++p;
            }
            auto length = p - first;
            if (!unescaped.empty()) {
                unescaped.insert(unescaped.end(), first, p);
                length = static_cast<Py_ssize_t>(unescaped.size());
                first = unescaped.data();
            }
            if (!length || length > limit) return py::none();
            p += quoted;
            if (field + 1 == width) {
                if (p != end && *p != '\n') return py::none();
            } else if (p == end || *p != delimiter) {
                return py::none();
            }
            p += p != end;
            if (field == 0 && previous_size == length &&
                std::memcmp(first, previous, length * sizeof(Char)) == 0) {
                output[0][count] = output[0][count - 1];
                continue;
            }
            if (field == 2 && length <= 15) {
                std::int64_t cost = 0;
                Py_ssize_t j = 0;
                for (; j < length && first[j] >= '0' && first[j] <= '9'; ++j)
                    cost = cost * 10 + (first[j] - '0');
                if (j == length) {
                    high = std::max(high, cost);
                    w[count] = static_cast<double>(cost);
                    continue;
                }
            }
            auto value = py::reinterpret_steal<py::object>(
                PyUnicode_FromKindAndData(sizeof(Char), first, length));
            if (!value) throw py::error_already_set();
            if (field < 2) {
                if (!text_id(value.ptr(), ids.ptr(), output[field][count]))
                    return py::none();
                if (field == 0) {
                    previous = first;
                    // Never retain the scratch space across fields.
                    previous_size = unescaped.empty() ? length : 0;
                }
            } else if (!text_cost(value.ptr(), w[count], high, decimal)) {
                return py::none();
            }
        }
        ++count;
    }
    if (count != capacity) {
        sources.resize({count});
        targets.resize({count});
    }
    if (width == 2) return py::make_tuple(sources, targets, py::none(), high);
    if (!decimal && high <= 255) {
        py::array_t<std::uint8_t> bytes(count);
        if (count) std::copy_n(w, count, bytes.mutable_data());
        return py::make_tuple(sources, targets, bytes, high);
    }
    if (count != capacity) weights.resize({count});
    return py::make_tuple(sources, targets, weights, high);
}

inline py::object text_block(const py::str& text, const py::dict& ids, int width,
                             int delimiter, Py_ssize_t limit) {
    if (!PyUnicode_CheckExact(text.ptr()) || !PyDict_CheckExact(ids.ptr()) ||
        (width != 2 && width != 3) || PyDict_Size(ids.ptr()) > INT32_MAX ||
        delimiter < 1 || delimiter > 127 || delimiter == '\n' || delimiter == '\r' ||
        delimiter == '"' || delimiter == '#' || limit <= 0) return py::none();
    const auto length = PyUnicode_GET_LENGTH(text.ptr());
    switch (PyUnicode_KIND(text.ptr())) {
        case PyUnicode_1BYTE_KIND:
            return text_block_rows(PyUnicode_1BYTE_DATA(text.ptr()), length,
                                   ids, width, delimiter, limit);
        case PyUnicode_2BYTE_KIND:
            return text_block_rows(PyUnicode_2BYTE_DATA(text.ptr()), length,
                                   ids, width, delimiter, limit);
        case PyUnicode_4BYTE_KIND:
            return text_block_rows(PyUnicode_4BYTE_DATA(text.ptr()), length,
                                   ids, width, delimiter, limit);
        default:
            return py::none();
    }
}
}  // namespace easygraph_table
