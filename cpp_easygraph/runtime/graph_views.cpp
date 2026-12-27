// Optional host-side acceleration. These routines never create CUDA state.
// Keep Python label and edge order, and retain the original attribute objects
// so subsequent G[u][v] changes are visible to the generation tracker.
#include "graph_views.h"
#include "graph_costs.h"
#include "graph_edits.h"
#include "graph_edgelist.h"
#include "graph_teams.h"
#include "graph_tuning.h"
#include "graph_summary.h"
#include "graph_staging.h"
#include "graph_order_check.h"
#include "graph_neighborhood.h"
#include "graph_coo.h"
#include "graph_labels.h"
#include "graph_table.h"
#include "graph_ordered.h"
#include "graph_symmetry.h"
#include "../functions/cores/core_rows.h"
#include "../functions/centrality/host_centrality.h"
#include "../functions/pagerank/host_rank.h"
#include "graph_host_walk.h"
#include "graph_wave.h"
#include "../functions/structural_holes/python_rows.h"

#include <type_traits>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <functional>
#include <queue>
#include <numeric>
#include <utility>
#include <vector>
#include <pybind11/numpy.h>

#if EASYGRAPH_USE_OPENMP
#include <omp.h>
#endif

namespace {
using Index = std::int64_t;
using Vector = py::array_t<Index, py::array::c_style>;

bool simple_key(PyObject* key) {
    return PyLong_CheckExact(key) || PyUnicode_CheckExact(key);
}

Index lookup(PyObject* mapping, PyObject* key, Index size) {
    PyObject* entry = PyDict_GetItemWithError(mapping, key);
    if (!entry || !PyLong_CheckExact(entry)) {
        if (PyErr_Occurred()) throw py::error_already_set();
        throw py::value_error("Inconsistent graph index");
    }
    const auto value = PyLong_AsSsize_t(entry);
    if (PyErr_Occurred()) throw py::error_already_set();
    if (value < 0 || value >= size) throw py::value_error("Invalid graph index");
    return value;
}

// Restrict fast graph snapshots to exact scalar types. PyLong_Check
// alone misses the NumPy labels preserved by integer edge matrices.
// Resolve the types only if a non-builtin object is encountered.
struct ScalarTypes {
    py::object i32, i64, u32, u64, f32, f64;

    void load() {
        if (i32) return;
        i32 = py::dtype::of<std::int32_t>().attr("type");
        i64 = py::dtype::of<std::int64_t>().attr("type");
        u32 = py::dtype::of<std::uint32_t>().attr("type");
        u64 = py::dtype::of<std::uint64_t>().attr("type");
        f32 = py::dtype::of<float>().attr("type");
        f64 = py::dtype::of<double>().attr("type");
    }
    bool integer(PyObject* value) {
        load();
        auto* t = reinterpret_cast<PyObject*>(Py_TYPE(value));
        return t == i32.ptr() || t == i64.ptr() || t == u32.ptr() || t == u64.ptr();
    }
    bool real(PyObject* value) {
        load();
        auto* t = reinterpret_cast<PyObject*>(Py_TYPE(value));
        return t == f32.ptr() || t == f64.ptr();
    }
    bool label(PyObject* key) { return simple_key(key) || integer(key); }
};

// Integer edge matrices and edits also admit narrow NumPy integers.
// Leave subclasses and custom conversions to the Python caller.
struct IntegerTypes : ScalarTypes {
    py::object i8, u8, i16, u16;

    bool integral(PyObject* value) {
        if (PyLong_CheckExact(value) || integer(value)) return true;
        if (!i8) {
            i8 = py::dtype::of<std::int8_t>().attr("type");
            u8 = py::dtype::of<std::uint8_t>().attr("type");
            i16 = py::dtype::of<std::int16_t>().attr("type");
            u16 = py::dtype::of<std::uint16_t>().attr("type");
        }
        auto* t = reinterpret_cast<PyObject*>(Py_TYPE(value));
        return t == i8.ptr() || t == u8.ptr() || t == i16.ptr() || t == u16.ptr();
    }

    bool number(PyObject* value, Index upper, Index& out) {
        if (!integral(value)) return false;
        int overflow = 0;
        out = PyLong_AsLongLongAndOverflow(value, &overflow);
        if (out == -1 && PyErr_Occurred()) throw py::error_already_set();
        return !overflow && out >= 0 && out <= upper;
    }
};

// Build PageRank, centrality or structural-hole rows directly from an ordinary graph's
// outgoing rows. Centrality and path views can retain exact NumPy integer labels.
// For other inputs, defer to the public Python mapping and conversion rules.
template <bool ego, bool centrality = false, class Labels = py::dict>
py::object numeric_rows(const py::dict& adjacency, const Labels& index, py::object key,
                        py::object attr_type, bool directed) {
    const bool weighted = !key.is_none();
    constexpr bool numbered = std::is_same<Labels, py::tuple>::value;
    const Py_ssize_t n = index.size();
    if (!PyDict_CheckExact(adjacency.ptr()) || (!numbered && !PyDict_CheckExact(index.ptr())) ||
        PyDict_Size(adjacency.ptr()) != n || n >= std::numeric_limits<int>::max() ||
        (weighted && !PyUnicode_CheckExact(key.ptr()))) return py::none();
    PyObject *label, *row, *v, *attrs;
    Py_ssize_t pos = 0, edges = 0, i = 0;
    IntegerTypes types;
    constexpr Index exact_limit = Index(1) << 53;
    const Index max_cost = exact_limit / std::max<Index>(1, n);
    bool integer_cost = false, float_cost = false, wide_integer = false;
    auto supported = [&](PyObject* x) {
        return simple_key(x) || (centrality && types.integral(x));
    };
    auto position = [&](PyObject* x) -> Index {
        if (PyLong_CheckExact(x)) {
            const auto id = PyLong_AsSsize_t(x);
            if (id == -1 && PyErr_Occurred()) PyErr_Clear();  // A label need not fit in an index.
            return id;
        }
        if (PyUnicode_CheckExact(x)) return -1;
        Index id;
        return centrality && types.number(x, n - 1, id) ? id : -1;
    };
    std::vector<PyTypeObject*> scalar_labels;
    bool contiguous = true, numbered_scalars = false;
    auto csr = std::make_shared<CSRGraph>();
    csr->V.reserve(n+1);
    csr->V.push_back(0);
    std::vector<PyObject*> rows;
    rows.reserve(n);
    // Consecutive labels need no Python index or second dictionary scan.
    // Check the public label order as well as each row before using IDs.
    if (!numbered) {
        while (PyDict_Next(adjacency.ptr(), &pos, &label, &row)) {
            if (!supported(label) || !PyDict_CheckExact(row)) return py::none();
        }
        pos = 0;
    }
    PyObject* order = numbered ? adjacency.ptr() : index.ptr();
    while (PyDict_Next(order, &pos, &label, &v)) {
        if (numbered) {
            auto* node = PyTuple_GET_ITEM(index.ptr(), i);
            if (!PyDict_CheckExact(v) || position(label) != i ||
                (label != node && (Py_TYPE(label) != Py_TYPE(node) || position(node) != i)))
                return py::none();
            numbered_scalars |= !PyLong_CheckExact(label);
            row = v;
        } else {
            if (!supported(label) || !PyLong_CheckExact(v)) return py::none();
            if (PyLong_AsSsize_t(v) != i) {
                if (PyErr_Occurred()) throw py::error_already_set();
                return py::none();
            }
            if (contiguous && position(label) != i) contiguous = false;
            if (centrality && !simple_key(label)) {
                if (scalar_labels.empty()) scalar_labels.resize(n);
                scalar_labels[i] = Py_TYPE(label);
            }
            row = PyDict_GetItemWithError(adjacency.ptr(), label);
            if (!row) {
                if (PyErr_Occurred()) throw py::error_already_set();
                return py::none();
            }
        }
        if (PyDict_Size(row) >= std::numeric_limits<int>::max() - edges)
            return py::none();
        rows.push_back(row);
        edges += PyDict_Size(row);
        csr->V.push_back(static_cast<int>(edges));
        ++i;
    }
    csr->E.resize(edges);
    std::vector<double> strength(weighted ? edges : 0);
    const bool mirror = ego && !directed && weighted;
    std::vector<int> positions;
    if (mirror) positions = csr->V;
    for (int u = 0; u < n; ++u) {
        Py_ssize_t p = 0;
        int next = csr->V[u];
        while (PyDict_Next(rows[u], &p, &v, &attrs)) {
            int target;
            if (contiguous) {
                const auto id = position(v);
                if (id < 0 || id >= n) return py::none();
                target = static_cast<int>(id);
            } else {
                if (numbered || !supported(v)) return py::none();
                target = static_cast<int>(lookup(index.ptr(), v, n));
            }
            // BFS returns the keys first discovered in adjacency order.
            // Equal Python and NumPy integers can have different key types.
            if (numbered && numbered_scalars) {
                if (Py_TYPE(v) != Py_TYPE(PyTuple_GET_ITEM(index.ptr(), target))) return py::none();
            } else if (centrality) {
                const auto expected = scalar_labels.empty() ? nullptr : scalar_labels[target];
                if (expected ? Py_TYPE(v) != expected : !simple_key(v)) return py::none();
            }
            if (ego && target == u) return py::none();
            if (mirror && target < u) continue;
            if (mirror && (positions[u] >= csr->V[u+1] || positions[target] >= csr->V[target+1]))
                return py::none();
            const auto j = mirror ? positions[u]++ : next++;
            csr->E[j] = target;
            // With weight=None the public contract ignores edge attributes.
            if (!weighted) continue;
            if (reinterpret_cast<PyObject*>(Py_TYPE(attrs)) != attr_type.ptr() ||
                !PyDict_Check(attrs)) return py::none();
            PyObject *k, *value;
            Py_ssize_t field = 0;
            while (PyDict_Next(attrs, &field, &k, &value))
                if (!PyUnicode_CheckExact(k)) return py::none();
            value = PyDict_GetItemWithError(attrs, key.ptr());
            if (!value) {
                if (PyErr_Occurred()) throw py::error_already_set();
                strength[j] = 1.;
                integer_cost = true;
            } else if (PyFloat_CheckExact(value)) {
                strength[j] = PyFloat_AS_DOUBLE(value);
                float_cost |= strength[j] > 0.;
            } else if (centrality) {
                Index cost;
                if (!types.number(value, exact_limit, cost)) return py::none();
                wide_integer |= cost > max_cost;
                strength[j] = static_cast<double>(cost);
                integer_cost |= cost > 0;
            } else if (PyLong_CheckExact(value)) {
                strength[j] = PyLong_AsDouble(value);
                if (PyErr_Occurred()) throw py::error_already_set();
            } else {
                return py::none();
            }
            if (centrality && (strength[j] < 0. || !std::isfinite(strength[j])))
                return py::none();
            if (ego && (!(strength[j] > 0.) || !std::isfinite(strength[j])))
                return py::none();
            if (mirror) {
                const auto reverse = positions[target]++;
                csr->E[reverse] = u;
                strength[reverse] = strength[j];
            }
        }
        if (mirror && positions[u] != csr->V[u+1]) return py::none();
    }
    if (ego) {
        if (directed && csr->E.size() >= static_cast<size_t>(std::numeric_limits<int>::max()) / 2)
            return py::none();
        return eg_ego::python_rows(*csr, std::move(strength), weighted, directed);
    }
    // A single large integer can exceed the per-vertex bound even when
    // the total cost of *all* edges fits exactly. Check that case only.
    if (centrality && wide_integer) {
        Index remaining = exact_limit;
        for (double w : strength) {
            if (w > remaining) return py::none();
            remaining -= static_cast<Index>(std::ceil(w));
        }
    }
    if (centrality)
        return py::cast(std::make_shared<eg_centrality::Rows>(csr,
            weighted ? std::make_shared<std::vector<double>>(std::move(strength)) : nullptr,
            directed, false, integer_cost && float_cost ? max_cost : 0));
    auto walk = std::make_shared<eg_rank::Transition>();
    walk->normalize(csr, std::move(strength));
    return py::cast(walk);
}

template<bool strict>
py::object rank_scores(const eg_rank::Transition& walk, const py::tuple& labels,
                       double alpha, int limit, double tol, bool lazy) {
    if (labels.size() != walk.reciprocal.size())
        throw py::value_error("Inconsistent PageRank vertex count");
    auto scores = walk.run<strict>(alpha, limit, tol, lazy);
    if (strict && scores.empty() && labels.size()) return py::none();
    py::dict result;
    for (Py_ssize_t i = 0; i < PyTuple_Size(labels.ptr()); ++i) {
        auto value = py::float_(scores[i]);
        if (PyDict_SetItem(result.ptr(), PyTuple_GET_ITEM(labels.ptr(), i), value.ptr()) < 0)
            throw py::error_already_set();
    }
    return std::move(result);
}

// Convert ordinary graph rows straight into a sorted COO tensor. The two
// output arrays own their storage. No Python list per arc, host COO sort in
// PyTorch or device-wide coalescing is needed. Refuse nonstandard keys and
// numeric types so the public Python conversion still controls promotion.
py::object tensor_coo(const py::dict& adjacency, const py::dict& index, bool directed,
                      const py::object& standard_type) {
    if (!PyDict_CheckExact(adjacency.ptr()) || !PyDict_CheckExact(index.ptr()) ||
        index.size() != adjacency.size())
        return py::none();
    const Py_ssize_t n = PyDict_Size(index.ptr());
    PyObject *u, *v, *row, *data;
    Py_ssize_t position = 0, m = 0;
    while (PyDict_Next(index.ptr(), &position, &u, &v))
        if (!simple_key(u) || !PyLong_CheckExact(v)) return py::none();
    position = 0;
    while (PyDict_Next(adjacency.ptr(), &position, &u, &row)) {
        if (!simple_key(u) || !PyDict_CheckExact(row)) return py::none();
        const auto count = PyDict_Size(row);
        if (count > std::numeric_limits<Py_ssize_t>::max() / 2 - m)
            return py::none();
        m += count;
    }

    Vector indices({Py_ssize_t(2), m});
    py::array_t<double> weights(m);
    Index* src = indices.mutable_data();
    Index* dst = src + m;
    double* values = weights.mutable_data();
    py::str name("weight");
    bool integers = m > 0;
    Py_ssize_t i = 0, start = 0;
    std::vector<std::pair<Index, double>> arcs;
    position = 0;
    while (PyDict_Next(adjacency.ptr(), &position, &u, &row)) {
        if (lookup(index.ptr(), u, n) != i || PyDict_Size(row) > m - start)
            return py::none();
        arcs.clear();
        bool ordered = true;
        Py_ssize_t j = 0;
        while (PyDict_Next(row, &j, &v, &data)) {
            if (!simple_key(v) ||
                reinterpret_cast<PyObject*>(Py_TYPE(data)) != standard_type.ptr() ||
                !PyDict_Check(data))
                return py::none();
            const Index col = lookup(index.ptr(), v, n);
            if (!arcs.empty() && arcs.back().first >= col) ordered = false;
            // Hash collisions with a custom key can invoke arbitrary
            // equality code while row references are borrowed.
            Py_ssize_t pos = 0;
            PyObject *key, *entry;
            while (PyDict_Next(data, &pos, &key, &entry))
                if (!simple_key(key)) return py::none();
            PyObject* weight = PyDict_GetItemWithError(data, name.ptr());
            double x = 1.;
            if (!weight) {
                if (PyErr_Occurred()) throw py::error_already_set();
                integers = false;
            } else if (PyFloat_CheckExact(weight)) {
                integers = false;
                x = PyFloat_AS_DOUBLE(weight);
            } else if (PyLong_CheckExact(weight)) {
                int overflow = 0;
                const auto w = PyLong_AsLongLongAndOverflow(weight, &overflow);
                if (PyErr_Occurred()) throw py::error_already_set();
                if (overflow || w < -(Index(1)<<52) || w > (Index(1)<<52))
                    return py::none();
                x = static_cast<double>(w);
            } else {
                return py::none();
            }
            if (!directed && i == col) {
                // The Python path first rounds each occurrence to the
                // tensor dtype and then adds them. For subnormals the
                // reverse order can differ, even when the sum is normal.
                if (x != 0 && std::abs(x) < std::numeric_limits<float>::min())
                    return py::none();
                x *= 2;
            }
            arcs.emplace_back(col, x);
        }
        if (!ordered)
            std::sort(arcs.begin(), arcs.end(),
                      [](const std::pair<Index, double>& a, const std::pair<Index, double>& b) {
                          return a.first < b.first;
                      });
        Index previous = -1;
        for (const auto& arc : arcs) {
            if (arc.first <= previous || start >= m) return py::none();
            previous = arc.first;
            src[start] = i;
            dst[start] = arc.first;
            values[start++] = arc.second;
        }
        ++i;
    }
    if (i != n || start != m) return py::none();
    return py::make_tuple(indices, weights, integers);
}

bool scalar_weight(PyObject* attrs, PyObject* key, PyObject* expected,
                   ScalarTypes& types, Index limit, double& result, bool* path_integers = nullptr) {
    if (!PyDict_Check(attrs) || reinterpret_cast<PyObject*>(Py_TYPE(attrs)) != expected)
        return false;
    // A user key with a custom equality hook could edit the adjacency during
    // traversal. Let Python read such dictionaries after the topology is saved.
    PyObject *field, *item;
    Py_ssize_t pos = 0;
    PyObject* value = nullptr;
    while (PyDict_Next(attrs, &pos, &field, &item)) {
        if (!PyUnicode_CheckExact(field)) {
            if (!PyLong_CheckExact(field)) return false;
            // Integers are safe to validate, but numeric_rows needs string fields.
            if (path_integers) *path_integers = false;
        }
        // A later key can precede this one in the dictionary's probe order.
        if (field == key) value = item;
    }
    if (!value) value = PyDict_GetItemWithError(attrs, key);
    if (path_integers && value && !PyLong_CheckExact(value)) *path_integers = false;
    if (!value) {
        if (PyErr_Occurred()) throw py::error_already_set();
        result = 1.;
    } else if (PyFloat_CheckExact(value)) {
        result = PyFloat_AS_DOUBLE(value);
    } else if (PyLong_CheckExact(value) || types.integer(value)) {
        int overflow = 0;
        const auto x = PyLong_AsLongLongAndOverflow(value, &overflow);
        if (PyErr_Occurred()) throw py::error_already_set();
        if (overflow || x < -limit || x > limit) return false;
        result = static_cast<double>(x);
    } else if (types.real(value)) {
        result = PyFloat_AsDouble(value);
        if (PyErr_Occurred()) throw py::error_already_set();
    } else {
        return false;
    }
    return true;
}

// Freeze sorted outgoing rows without retaining edge IDs or attribute objects.
// Reuse the snapshot's checked label lookup, including permuted dense labels.
template<class Resolve>
py::object topology_csr(const py::dict& adjacency, Py_ssize_t n, bool directed,
                        ScalarTypes& types, const Resolve& resolve) {
    using Offset = std::int32_t;
    constexpr auto limit = std::numeric_limits<Offset>::max();
    if (n >= limit || PyDict_Size(adjacency.ptr()) != n) return py::none();
    py::array_t<Offset> offsets(n + 1);
    auto* ptr = offsets.mutable_data();
    ptr[0] = 0;
    PyObject *node, *row, *neighbor, *data;
    Py_ssize_t pos = 0;
    Offset i = 0;
    while (PyDict_Next(adjacency.ptr(), &pos, &node, &row)) {
        if (i >= n || !PyDict_CheckExact(row) || PyDict_Size(row) > limit - ptr[i])
            return py::none();
        ptr[i + 1] = ptr[i] + static_cast<Offset>(PyDict_Size(row));
        ++i;
    }
    if (i != n) return py::none();
    py::array_t<Offset> columns(ptr[n]);
    auto* col = columns.mutable_data();
    std::vector<Offset> next(ptr, ptr + n);
    pos = 0;
    i = 0;
    while (PyDict_Next(adjacency.ptr(), &pos, &node, &row)) {
        // Only when row order agrees with node order does v < i mean visited.
        if (i >= n || !types.label(node) || !PyDict_CheckExact(row) || resolve(node) != i)
            return py::none();
        const auto start = next[i];  // Earlier mirrors are already sorted.
        Py_ssize_t p = 0;
        while (PyDict_Next(row, &p, &neighbor, &data)) {
            if (!types.label(neighbor)) return py::none();
            const auto v = static_cast<Offset>(resolve(neighbor));
            if (!directed && v < i) continue;
            if (next[i] >= ptr[i + 1]) return py::none();
            col[next[i]++] = v;
            if (!directed && i != v) {
                if (next[v] >= ptr[v + 1]) return py::none();
                col[next[v]++] = i;
            }
        }
        if (next[i] != ptr[i + 1]) return py::none();
        if (next[i] - start > 1 && !std::is_sorted(col + start, col + next[i]))
            std::sort(col + start, col + next[i]);
        ++i;
    }
    if (i != n) return py::none();
    return py::make_tuple(offsets, columns);
}

template<bool weighted, bool topology = false>
py::object snapshot_impl(const py::dict& adjacency, const py::dict& index, bool directed,
                         const py::object& key, const py::object& standard_type) {
    if (!PyDict_CheckExact(adjacency.ptr()) || !PyDict_CheckExact(index.ptr()))
        return py::none();
    const auto n = PyDict_Size(index.ptr());
    ScalarTypes types;
    PyObject *u, *v, *row, *attrs;
    Py_ssize_t pos = 0, offset = 0;
    // A graph built from an edge list commonly has dense numeric labels
    // inserted out of order. Keep insertion order while avoiding one hash
    // lookup per arc. Never size the table from the largest user label.
    std::vector<std::uint32_t> by_label;
    bool dense = n >= 2048 && n <= std::numeric_limits<std::int32_t>::max();
    auto number = [&](PyObject* x) -> Index {
        if (!PyLong_CheckExact(x) && !types.integer(x)) return -1;
        int overflow = 0;
        const Index id = PyLong_AsLongLongAndOverflow(x, &overflow);
        if (PyErr_Occurred()) throw py::error_already_set();
        return overflow || id < 0 || id >= n ? -1 : id;
    };
    while (PyDict_Next(index.ptr(), &pos, &u, &v)) {
        if (!types.label(u)) return py::none();
        if (!dense) continue;
        auto id = number(u);
        if (id < 0 || !PyLong_CheckExact(v)) {
            dense = false;
            continue;
        }
        const auto entry = PyLong_AsSsize_t(v);
        if (PyErr_Occurred()) throw py::error_already_set();
        if (entry < 0 || entry >= n) return py::none();
        if (by_label.empty()) by_label.resize(n);
        by_label[id] = static_cast<std::uint32_t>(entry);
    }
    auto resolve = [&](PyObject* key) -> Index {
        if (dense) {
            const auto id = number(key);
            if (id >= 0) return by_label[id];
        }
        return lookup(index.ptr(), key, n);
    };
    if (topology) return topology_csr(adjacency, n, directed, types, resolve);

    // Bound the output for simple graphs before allocating the three
    // arrays. An undirected row pair contributes one edge, a loop only
    // appears once. Never rely on symmetry for a bounds check.
    Py_ssize_t arcs = 0;
    pos = 0;
    while (PyDict_Next(adjacency.ptr(), &pos, &u, &row)) {
        if (!types.label(u) || !PyDict_CheckExact(row)) return py::none();
        if (PyDict_Size(row) > PY_SSIZE_T_MAX - arcs) return py::none();
        arcs += PyDict_Size(row);
    }
    const auto capacity = directed || arcs <= n ? arcs : arcs - (arcs - n) / 2;
    const auto limit = (Index(1) << 53) / std::max<Index>(1, n);
    bool read_weight = weighted && PyUnicode_CheckExact(key.ptr());
    Vector sources(capacity), targets(capacity);
    py::array_t<double> column(read_weight ? capacity : 0);
    auto* from = sources.mutable_data();
    auto* to = targets.mutable_data();
    auto* values = column.mutable_data();
    std::vector<unsigned char> visited(directed ? 0 : n);
    py::list attributes;
    pos = 0;
    Py_ssize_t count = 0;
    while (PyDict_Next(adjacency.ptr(), &pos, &u, &row)) {
        if (!types.label(u) || !PyDict_CheckExact(row)) return py::none();
        const Index source = resolve(u);
        offset = 0;
        while (PyDict_Next(row, &offset, &v, &attrs)) {
            if (!types.label(v)) return py::none();
            const Index dest = resolve(v);
            if (!directed && visited[dest]) continue;
            if (count >= capacity) return py::none();
            from[count] = source;
            to[count] = dest;
            if (read_weight)
                read_weight = scalar_weight(attrs, key.ptr(), standard_type.ptr(), types,
                                            limit, values[count]);
            if (PyList_Append(attributes.ptr(), attrs) < 0)
                throw py::error_already_set();
            ++count;
        }
        if (!directed) visited[source] = 1;
    }
    if (count != capacity) {
        sources.resize({count});
        targets.resize({count});
        if (read_weight) column.resize({count});
    }
    if (read_weight) return py::make_tuple(sources, targets, attributes, column);
    return py::make_tuple(sources, targets, attributes);
}

template<bool topology>
py::object snapshot(const py::dict& adjacency, const py::dict& index, bool directed) {
    return snapshot_impl<false, topology>(adjacency, index, directed, py::none(), py::none());
}

py::object weights(const py::list& records, py::object key, Index n,
                   py::object standard_type) {
    if (!PyUnicode_CheckExact(key.ptr())) return py::none();
    ScalarTypes types;
    const Index limit = (Index(1) << 53) / std::max<Index>(1, n);
    const auto size = PyList_Size(records.ptr());
    py::array_t<double> values(size);
    auto* result = values.mutable_data();
    for (Py_ssize_t i = 0; i < size; ++i) {
        auto attrs = records[i];
        if (!scalar_weight(attrs.ptr(), key.ptr(), standard_type.ptr(), types, limit, result[i]))
            return py::none();
    }
    return std::move(values);
}

// Count into CSR in linear time and sort only within unsorted rows.
// Existing outgoing arcs precede inserted mirror arcs, as in the NumPy path.
py::tuple csr(Index n, const Vector& source, const Vector& target,
              bool mirror, bool reverse, bool unique) {
    if (n < 0 || n == std::numeric_limits<Index>::max() ||
        source.ndim() != 1 || target.ndim() != 1 || source.size() != target.size())
        throw py::value_error("Invalid graph dimensions");
    auto u = (reverse && !mirror ? target : source).data();
    auto v = (reverse && !mirror ? source : target).data();
    const Index size = source.size();
    Vector offsets(n + 1);
    auto ptr = offsets.mutable_data();
    std::fill(ptr, ptr + n + 1, 0);
    for (Index i = 0; i < size; ++i) {
        if (u[i] < 0 || v[i] < 0 || u[i] >= n || v[i] >= n)
            throw py::value_error("Invalid graph endpoint");
        ++ptr[u[i] + 1];
        if (mirror && u[i] != v[i]) ++ptr[v[i] + 1];
    }
    std::partial_sum(ptr, ptr + n + 1, ptr);
    std::vector<Index> cursor(ptr, ptr + n);
    Vector columns(ptr[n]), indices(ptr[n]);
    auto col = columns.mutable_data();
    auto ids = indices.mutable_data();
    auto put = [&](Index a, Index b, Index id) {
        const auto j = cursor[a]++;
        col[j] = b;
        ids[j] = id;
    };
    for (Index i = 0; i < size; ++i) put(u[i], v[i], i);
    if (mirror)
        for (Index i = 0; i < size; ++i)
            if (u[i] != v[i]) put(v[i], u[i], i);
    std::vector<std::pair<Index, Index>> tmp;
    Index written = 0;
    for (Index i = 0; i < n; ++i) {
        const Index lo = ptr[i], hi = ptr[i + 1];
        if (hi - lo > 1 && !std::is_sorted(col + lo, col + hi)) {
            tmp.clear();
            for (Index j = lo; j < hi; ++j) tmp.emplace_back(col[j], ids[j]);
            if (unique && mirror) {
                // A reciprocal arc can have a lower original edge ID but a
                // different cost. Keep the row's own arc first on equal columns.
                using Entry = std::pair<Index, Index>;
                std::stable_sort(tmp.begin(), tmp.end(), [](const Entry& a, const Entry& b) {
                    return a.first < b.first;
                });
            } else {
                std::sort(tmp.begin(), tmp.end());
            }
            for (Index j = lo; j < hi; ++j) {
                col[j] = tmp[j - lo].first;
                ids[j] = tmp[j - lo].second;
            }
        }
        if (unique) {
            ptr[i] = written;
            for (Index j = lo; j < hi; ++j) {
                if (written > ptr[i] && col[written - 1] == col[j]) continue;
                col[written] = col[j];
                ids[written++] = ids[j];
            }
        }
    }
    if (unique) {
        ptr[n] = written;
        columns.resize({written});
        indices.resize({written});
    }
    return py::make_tuple(offsets, columns, indices);
}
// Reuse the shape of a dense label index, never its values. Many shortest
// paths end at the same small integer distance. Share those immutable Python
// floats within one result only, including when a new call updates the graph.
template <typename Real, bool Reuse = false, bool Dense = false>
py::object as_mapping(const py::tuple& labels, const py::buffer_info& data,
                      bool paths, bool integral, PyObject* index = nullptr) {
    auto result = Dense ? py::reinterpret_steal<py::dict>(PyDict_Copy(index))
                        : eg_walk::result_dict(paths ? 0 : data.size);
    if (!result) throw py::error_already_set();
    std::array<py::object, Reuse ? 256 : 1> pool;
    const auto* bytes = static_cast<const char*>(data.ptr);
    Py_ssize_t written = 0;
    for (Py_ssize_t i = 0; i < data.size; ++i) {
        Real value;
        std::memcpy(&value, bytes + i * sizeof(Real), sizeof(Real));
        PyObject* key = PyTuple_GET_ITEM(labels.ptr(), i);
        if (paths && value == std::numeric_limits<Real>::infinity()) {
            if (Dense && !simple_key(key)) return py::none();
            if (Dense && PyDict_DelItem(result.ptr(), key) < 0)
                throw py::error_already_set();
            continue;
        }
        if (!simple_key(key)) return py::none();
        if (Dense) ++written;
        if (Reuse && value >= 0 && value < 256 && !std::signbit(value)
            && value == static_cast<unsigned>(value)) {
            auto& slot = pool[static_cast<unsigned>(value)];
            if (!slot) slot = py::float_(value);
            if (PyDict_SetItem(result.ptr(), key, slot.ptr()) < 0)
                throw py::error_already_set();
            continue;
        }
        auto* item = integral ? PyLong_FromDouble(value) : PyFloat_FromDouble(value);
        if (!item) throw py::error_already_set();
        const auto rc = PyDict_SetItem(result.ptr(), key, item);
        Py_DECREF(item);
        if (rc < 0) throw py::error_already_set();
    }
    if (Dense && written != PyDict_Size(result.ptr())) return py::none();
    return std::move(result);
}

template <typename Real>
py::object select_path_dict(const py::tuple& labels, const py::buffer_info& data,
                            bool integral, const py::dict& index) {
    const auto* bytes = static_cast<const char*>(data.ptr);
    int reachable = 0, common = 0;
    const auto width = data.size / 64;
    for (Py_ssize_t k = 0; k < 64; ++k) {
        Real value;
        // Stagger the samples so periodic components do not look dense.
        const auto pos = width * k + (k * (k + 1) / 2) % width;
        std::memcpy(&value, bytes + pos * sizeof(Real), sizeof(Real));
        if (value == std::numeric_limits<Real>::infinity()) continue;
        ++reachable;
        if (value >= 0 && value < 256 && value == static_cast<unsigned>(value)) ++common;
    }
    // Sampling controls only allocation strategy. Unreachable vertices and
    // exceptional values are still checked in the full projection.
    bool dense = reachable == 64;
    bool reuse = !integral && common >= 24;
    if (dense && reuse) return as_mapping<Real, true, true>(labels, data, true, integral, index.ptr());
    if (dense) return as_mapping<Real, false, true>(labels, data, true, integral, index.ptr());
    if (reuse) return as_mapping<Real, true, false>(labels, data, true, integral, index.ptr());
    return as_mapping<Real>(labels, data, true, integral);
}

py::object path_values(const py::tuple& labels, const py::array& array, bool integral,
                       const py::dict& index) {
    if (array.ndim() != 1 || array.size() < 64 || array.size() != PyTuple_Size(labels.ptr()) ||
        !PyDict_CheckExact(index.ptr()) || array.size() != PyDict_Size(index.ptr()) ||
        !(array.flags() & py::array::c_style)) return py::none();
    const auto data = array.request();
    if (py::array_t<double>::check_(array))
        return select_path_dict<double>(labels, data, integral, index);
    if (py::array_t<float>::check_(array))
        return select_path_dict<float>(labels, data, integral, index);
    return py::none();
}

py::object values(const py::tuple& labels, const py::array& array,
                  bool paths, bool integral) {
    if (array.ndim() != 1 || array.size() != PyTuple_Size(labels.ptr()) ||
        !(array.flags() & py::array::c_style)) return py::none();
    const auto data = array.request();
    if (py::array_t<double>::check_(array))
        return as_mapping<double>(labels, data, paths, integral);
    if (py::array_t<float>::check_(array))
        return as_mapping<float>(labels, data, paths, integral);
    return py::none();
}

py::object coefficients(const py::tuple& labels, const py::array& values, const py::dict& zeros) {
    if (values.ndim() != 1 || values.size() != PyTuple_Size(labels.ptr()) ||
        values.size() != PyDict_Size(zeros.ptr()) ||
        !(values.flags() & py::array::c_style) ||
        !py::array_t<double>::check_(values)) return py::none();
    // The template stores graph keys and constant positive zeros only.
    // Every invocation returns an independent dictionary from current data.
    auto result = py::reinterpret_steal<py::dict>(PyDict_Copy(zeros.ptr()));
    if (!result) throw py::error_already_set();
    const auto* data = static_cast<const char*>(values.data());
    for (Py_ssize_t i = 0; i < values.size(); ++i) {
        double value;
        std::memcpy(&value, data+i*sizeof(double), sizeof(double));
        if (value==0.0 && !std::signbit(value)) continue;
        PyObject* key = PyTuple_GET_ITEM(labels.ptr(),i);
        const py::float_ item(value);
        if (PyDict_SetItem(result.ptr(),key,item.ptr()) < 0)
            throw py::error_already_set();
    }
    return std::move(result);
}

using Offset = std::int32_t;

// A round trip through pickle can rebuild the NumPy dtype descriptor.
// Compare native dtype equivalence, not Python object identity.
bool int_offsets(const py::array& a) {
    return a.ndim() == 1 && (a.flags() & py::array::c_style) &&
           py::array_t<Offset>::check_(a) &&
           reinterpret_cast<std::uintptr_t>(a.data()) % alignof(Offset) == 0;
}

int copy_workers(Py_ssize_t m, Py_ssize_t threshold = 1 << 22) {
#if EASYGRAPH_USE_OPENMP
    if (m >= threshold && !omp_in_parallel())
        return std::min(4, omp_get_max_threads());
#endif
    return 1;
}

// Allocate only the private, fully overwritten columns of a CSR snapshot.
// On Linux a large NumPy array can opt into synchronous THP compaction on
// first write. Use ordinary process allocation here, as for protected row
// offsets. Never change NumPy's settings or a buffer supplied by the caller.
template <class T>
py::array_t<T> private_column(py::ssize_t count) {
#if defined(__linux__)
    constexpr py::ssize_t threshold = (512 << 20) / sizeof(T);
    if (count >= threshold && !std::getenv("NUMPY_MADVISE_HUGEPAGE")) {
        std::unique_ptr<T[]> data(new T[count]);
        py::capsule owner(data.get(), [](void* p) { delete[] static_cast<T*>(p); });
        T* start = data.release();
        return py::array_t<T>({count}, {sizeof(T)}, start, owner);
    }
#endif
    return py::array_t<T>(count);
}

// A byte column cannot contain a negative or nonfinite cost. Collect
// both exact bounds as the graph takes ownership of a private copy.
template <bool Count, bool Copy = true>
py::object copy_byte_costs(const py::array& data) {
    using Byte = std::uint8_t;
    if (data.ndim() != 1 || !data.size() ||
        data.size() > std::numeric_limits<Offset>::max() ||
        !(data.flags() & py::array::c_style) ||
        !py::array_t<Byte>::check_(data)) return py::none();
    const auto m = data.size();
    const auto* src = static_cast<const Byte*>(data.data());
    py::array owned = data;
    if (Copy) owned = private_column<Byte>(m);
    auto* dst = Copy ? static_cast<Byte*>(owned.mutable_data()) : nullptr;
    const auto workers = copy_workers(m);
    Byte low[4] = {}, high[4] = {};
    unsigned changed[4] = {};
    {
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1)
#endif
        for (int part = 0; part < workers; ++part) {
            const Index begin = Index(m) * part / workers;
            const Index end = Index(m) * (part + 1) / workers;
            const auto stats = easygraph_costs::summarize<Copy>(
                src + begin, Copy ? dst + begin : nullptr, static_cast<unsigned>(end - begin));
            low[part] = stats.low;
            high[part] = stats.high;
            changed[part] = stats.nonunit;
        }
    }
    auto bounds = py::make_tuple(
        *std::min_element(low, low + workers), *std::max_element(high, high + workers));
    if (Count) return py::make_tuple(owned, bounds, std::accumulate(changed, changed + workers, 0u));
    return py::make_tuple(owned, bounds);
}

// A patch changes the normalization of every outgoing arc of its source.
// Sum just the requested rows without an O(m) temporary or an O(n) scan.
py::object byte_strengths(const py::array& row, const py::array& data,
                          const py::array& selected) {
    using Byte = std::uint8_t;
    if (!int_offsets(row) || !int_offsets(selected) || row.size() < 1 ||
        data.ndim() != 1 || !(data.flags() & py::array::c_style) ||
        !py::array_t<Byte>::check_(data) ||
        data.size() > std::numeric_limits<Offset>::max()) return py::none();
    const auto* ptr = static_cast<const Offset*>(row.data());
    const auto* costs = static_cast<const Byte*>(data.data());
    const auto* ids = static_cast<const Offset*>(selected.data());
    const auto n = row.size() - 1;
    if (ptr[0] || ptr[n] != data.size()) throw py::value_error("Invalid CSR extent");
    py::array_t<double> out(selected.size());
    auto* total = out.mutable_data();
    for (Index j = 0; j < selected.size(); ++j) {
        const Index u = ids[j];
        if (u < 0 || u >= n) throw py::value_error("Invalid CSR source");
        const Index begin = ptr[u], end = ptr[u + 1];
        if (begin < 0 || end < begin || end > data.size())
            throw py::value_error("Invalid CSR row");
        std::uint64_t sum = 0;
        for (Index i = begin; i < end; ++i) sum += costs[i];
        total[j] = static_cast<double>(sum);
    }
    return out;
}

// Form a byte-weight PageRank transition directly in the final FP64 column.
// Each integer row sum fits exactly in double. Divide by that sum (rather
// than multiplying by its reciprocal) to match the general normalization.
py::object byte_probabilities(const py::array& row, const py::array& values) {
    using Byte = std::uint8_t;
    if (!int_offsets(row) || !row.size() || values.ndim() != 1 ||
        !(values.flags() & py::array::c_style) || !py::array_t<Byte>::check_(values) ||
        values.size() > std::numeric_limits<Offset>::max()) return py::none();
    const auto n = row.size()-1, m = values.size();
    py::array_t<double> result(m);
    py::array_t<bool> empty(n);
    auto* dst = result.mutable_data();
    auto* mask = empty.mutable_data();
    const auto* src = static_cast<const Byte*>(values.data());
    // Own every address used by the parallel loop. Changes to the input
    // after the GIL is released cannot change a boundary or a probability.
    const auto* raw = static_cast<const Offset*>(row.data());
    std::vector<Offset> ptr(raw, raw+row.size());
    if (ptr.front() != 0 || ptr.back() != m || !std::is_sorted(ptr.begin(), ptr.end()))
        throw py::value_error("Invalid CSR probability offsets");
    const auto workers = copy_workers(m);
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp parallel for simd num_threads(workers) if(workers > 1)
#elif EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1)
#endif
    for (Index j=0; j<m; ++j) dst[j] = double(src[j]);
    {
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4096) if(workers > 1)
#endif
        for (Index u=0; u<n; ++u) {
            const auto lo = ptr[u], hi = ptr[u+1];
            double sum = 0.;
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:sum)
#endif
            for (Index j=lo; j<hi; ++j) sum += dst[j];
            mask[u] = sum == 0.;
            if (!sum) continue;
            for (Index j=lo; j<hi; ++j) dst[j] /= sum;
        }
    }
    return py::make_tuple(result, empty);
}

// Validate ordinary numeric costs in the same pass as their owned copy.
// Preserve the caller's precision, including subnormal values and -0.0.
template <typename Real, bool Count>
py::object copy_validated(const py::array& data, Index vertices) {
    if (reinterpret_cast<std::uintptr_t>(data.data()) % alignof(Real))
        return py::none();
    const auto m = data.size();
    const auto* src = static_cast<const Real*>(data.data());
    auto owned = private_column<Real>(m);
    auto* dst = owned.mutable_data();
    const auto workers = copy_workers(m);
    const bool integer = std::numeric_limits<Real>::is_integer;
    const auto max_cost = (std::uint64_t(1) << 53) / std::max<Index>(1, vertices);
    unsigned invalid = 0, too_large = 0, nonunit = 0;
    {
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp parallel for simd num_threads(workers) if(workers > 1) reduction(|:invalid,too_large) reduction(+:nonunit)
#elif EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1) reduction(|:invalid,too_large) reduction(+:nonunit)
#endif
        for (Index i = 0; i < m; ++i) {
            const Real v = src[i];
            dst[i] = v;
            if (Count) nonunit += v != Real(1);
            if (integer) {
                invalid |= v < 0;
                too_large |= static_cast<std::uint64_t>(v) > max_cost;
            } else {
                invalid |= !(v >= 0 && v <= std::numeric_limits<Real>::max());
            }
        }
    }
    if (invalid)
        throw py::value_error("CSR requires one finite nonnegative real weight per stored arc");
    if (too_large)
        throw py::value_error("Integer distance can exceed exact FP64 range");
    if (Count) return py::make_tuple(owned, py::none(), nonunit);
    return std::move(owned);
}

template <bool Count>
py::object copy_costs(const py::array& data, Index vertices) {
    if (data.ndim() != 1 || !data.size() ||
        data.size() > std::numeric_limits<Offset>::max() ||
        !(data.flags() & py::array::c_style)) return py::none();
    if (Count && py::array_t<std::uint8_t>::check_(data)) return copy_byte_costs<true>(data);
    if (py::array_t<double>::check_(data)) return copy_validated<double, Count>(data, vertices);
    if (py::array_t<float>::check_(data)) return copy_validated<float, Count>(data, vertices);
    if (py::array_t<Index>::check_(data)) return copy_validated<Index, Count>(data, vertices);
    if (py::array_t<std::int8_t>::check_(data))
        return copy_validated<std::int8_t, Count>(data, vertices);
    if (py::array_t<std::int16_t>::check_(data))
        return copy_validated<std::int16_t, Count>(data, vertices);
    if (py::array_t<std::uint16_t>::check_(data))
        return copy_validated<std::uint16_t, Count>(data, vertices);
    if (py::array_t<Offset>::check_(data)) return copy_validated<Offset, Count>(data, vertices);
    if (py::array_t<std::uint64_t>::check_(data))
        return copy_validated<std::uint64_t, Count>(data, vertices);
    if (py::array_t<std::uint32_t>::check_(data))
        return copy_validated<std::uint32_t, Count>(data, vertices);
    return py::none();
}

// For a valid CSR both signed and unsigned inputs are in [0, INT32_MAX].
// Use the corresponding signed type so high-bit values also fail validation.
// Non-native and unaligned arrays stay on the general NumPy path.
template <typename Signed, typename Unsigned>
bool position_array(const py::array& a) {
    return a.ndim() == 1 && (a.flags() & py::array::c_style) &&
           (py::array_t<Signed>::check_(a) || py::array_t<Unsigned>::check_(a)) &&
           reinterpret_cast<std::uintptr_t>(a.data()) % alignof(Signed) == 0;
}

// Only rows discovering several shortest successors need their original
// order. Retain these IDs across sources, never distances or weight copies.
struct PathRows {
    std::vector<std::vector<int>> ties;
    std::unique_ptr<eg_walk::PathOrder> order(
        const py::dict& adjacency, const py::dict& index, const py::array& row,
        const py::array& col, const py::object& data, int source, const py::array& values,
        bool ordered);
};

std::unique_ptr<eg_walk::PathOrder> PathRows::order(
        const py::dict& adjacency, const py::dict& index, const py::array& row,
        const py::array& col, const py::object& data, int source, const py::array& values,
        bool ordered) {
    const auto n = PyDict_Size(index.ptr());
    if (!PyDict_CheckExact(adjacency.ptr()) || !PyDict_CheckExact(index.ptr()) ||
        n >= std::numeric_limits<int>::max() || source < 0 || source >= n ||
        PyDict_Size(adjacency.ptr()) != n || row.size() != n+1 || values.size() != n ||
        !position_array<Index,Index>(row) || !position_array<Index,Index>(col) ||
        !position_array<double,double>(values)) return nullptr;
    const double* cost = nullptr;
    if (!data.is_none()) {
        if (!py::isinstance<py::array>(data)) return nullptr;
        const auto weights = py::reinterpret_borrow<py::array>(data);
        if (!position_array<double,double>(weights) || weights.size() != col.size()) return nullptr;
        cost = static_cast<const double*>(weights.data());
    }
    const auto* ptr = static_cast<const Index*>(row.data());
    const auto* dst = static_cast<const Index*>(col.data());
    const auto* d = static_cast<const double*>(values.data());
    if (ptr[0] || ptr[n] != col.size() || d[source] != 0.) return nullptr;
    if (!ties.empty() && ties.size() != static_cast<std::size_t>(n)) return nullptr;

    // No Python callbacks with borrowed rows. Verify the index before using
    // it to resolve ties, even on graphs with mixed or aliased labels.
    std::vector<PyObject*> rows(n);
    Py_ssize_t a = 0, b = 0;
    PyObject *key, *node, *id;
    int pending = -1;
    for (int u = 0; u < n; ++u) {
        if (!PyDict_Next(index.ptr(), &a, &key, &id) || !simple_key(key) ||
            !PyLong_CheckExact(id) || !PyDict_Next(adjacency.ptr(), &b, &node, &rows[u]) ||
            key != node || !PyDict_CheckExact(rows[u]) || ptr[u+1] < ptr[u] ||
            PyDict_Size(rows[u]) != ptr[u+1] - ptr[u]) return nullptr;
        if (PyLong_AsSsize_t(id) != u) {
            if (PyErr_Occurred()) throw py::error_already_set();
            return nullptr;
        }
        if (std::isfinite(d[u])) {
            if (cost && d[u] != std::floor(d[u])) return nullptr;
            ++pending;
        }
    }
    std::vector<unsigned char> seen(n);
    seen[source] = 1;
    eg_walk::TickQueue queue(n);
    queue.start(source);
    std::unique_ptr<eg_walk::PathOrder> order(new eg_walk::PathOrder());
    order->n = n;
    order->ids.reserve(pending+1);
    auto add = [&](int v) {
        seen[v] = 1;
        queue.improve(v, d[v], std::numeric_limits<double>::infinity(), 1.);
        --pending;
    };
    while (queue.queued) {
        const int u = queue.pop_oldest();
        order->ids.push_back(u);
        if (!pending) continue;
        if (!ordered && !cost && !ties.empty() && !ties[u].empty()) {
            for (int v : ties[u])
                if (!seen[v] && d[u] + 1. == d[v]) add(v);
            continue;
        }
        int count = 0, last = 0;
        const Index first = ptr[u], stop = ptr[u+1];
        if (first < 0 || stop < first || stop > col.size()) return nullptr;
        for (Index j = first; j < stop; ++j) {
            const Index v = dst[j];
            if (v < 0 || v >= n) return nullptr;
            if (seen[v]) continue;
            const double step = cost ? cost[j] : 1.;
            if (d[u] + step == d[v]) {
                // The FIFO buckets require an integral increment up to 255.
                if (!(step >= 0. && step <= 255.) || step != std::floor(step)) return nullptr;
                if (ordered) {
                    add(static_cast<int>(v));
                    continue;
                }
                seen[v] = 2;
                last = static_cast<int>(v);
                ++count;
            }
        }
        if (count == 1) add(last);
        if (count < 2) continue;
        if (ties.empty()) ties.resize(n);
        auto& ids = ties[u];
        if (ids.empty()) {
            std::vector<int> row_ids;
            row_ids.reserve(PyDict_Size(rows[u]));
            Py_ssize_t p = 0;
            PyObject *neighbor, *attrs;
            while (PyDict_Next(rows[u], &p, &neighbor, &attrs)) {
                if (!simple_key(neighbor)) return nullptr;
                row_ids.push_back(static_cast<int>(lookup(index.ptr(), neighbor, n)));
            }
            ids.swap(row_ids);
        }
        for (int v : ids) {
            if (seen[v] != 2) continue;
            add(v);
            if (!--count) break;
        }
        if (count) return nullptr;
    }
    if (pending) return nullptr;
    return order;
}

// NumPy can re-enable writes to its own arrays. Large copies instead give
// the published offsets a read-only base that cannot be made writable by
// setflags. This lets reciprocal validation run without the GIL or a second
// full copy of the offsets. Other callers keep the original guarded path.
constexpr char offset_owner[] = "easygraph.csr.offsets";

py::array_t<Offset> private_offsets(py::ssize_t count) {
    std::unique_ptr<Offset[]> data(new Offset[count]);
    py::capsule owner(data.get(), offset_owner, [](void* p) {
        delete[] static_cast<Offset*>(p);
    });
    Offset* start = data.release();
    return py::array_t<Offset>({count}, {sizeof(Offset)}, start, owner);
}

// Validate offsets before assigning disjoint output ranges to workers.
// Check the owned data, including the first and last column in every row.
// No partial result reaches Python on failure.
// A private int32 column just read from disk already owns its storage.
// Even then copy the offsets before a worker uses them to index a row.
template <typename Position, bool Copy = true>
py::object copy_positions(const py::array& row, const py::array& col, bool wide_rows) {
    const auto n = row.size() - 1;
    const auto m = col.size();
    if (n < 0 || n > std::numeric_limits<Offset>::max() ||
        m > std::numeric_limits<Offset>::max())
        throw py::value_error("Invalid CSR offset geometry");
    const bool protect = m >= (1 << 18) || n >= (1 << 15);
    auto result_row = protect ? private_offsets(n + 1) : py::array_t<Offset>(n + 1);
    auto* ptr = result_row.mutable_data();
    const auto workers = copy_workers(m);
    const auto row_workers = copy_workers(n);
    const void* offsets = row.data();
    unsigned unordered = 0;
    {
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(row_workers) if(row_workers > 1) reduction(|:unordered)
#endif
        for (int part = 0; part < row_workers; ++part) {
            const Index a = (Index(n) + 1) * part / row_workers;
            const Index b = (Index(n) + 1) * (part + 1) / row_workers;
            unsigned bad = 0;
            if (wide_rows) {
                const auto* input = static_cast<const Index*>(offsets);
                for (Index i = a; i < b; ++i) {
                    const auto v = static_cast<std::uint64_t>(input[i]);
                    bad |= v > static_cast<std::uint64_t>(m);
                    ptr[i] = static_cast<Offset>(v & 0x7fffffffU);
                }
            } else {
                const auto* input = static_cast<const Offset*>(offsets);
                std::memcpy(ptr + a, input + a, (b - a) * sizeof(Offset));
            }
            for (Index i = a + 1; i < b; ++i) bad |= ptr[i] < ptr[i - 1];
            unordered |= bad;
        }
    }
    for (int part = 1; part < row_workers; ++part) {
        const Index a = (Index(n) + 1) * part / row_workers;
        unordered |= ptr[a] < ptr[a - 1];
    }
    if (unordered || ptr[0] != 0 || ptr[n] != m)
        throw py::value_error("Invalid CSR offset geometry");

    const bool wide = m >= (1 << 18) && easygraph_staging::available();
    const bool vector_order = m >= (1 << 18) && !wide && easygraph_order::use<Position>(n, m);
    struct Summary {
        Index maximum = 0, squares = 0, first = -1;
        unsigned invalid = 0;
    };
    const int chunks = workers == 1 ? 1 : 16 * workers;
    std::vector<Summary> parts(chunks);
    py::array result_col = col;
    if (Copy) {
        // Dense undirected inputs revisit the endpoint column in the
        // reverse-edge pass. Retain NumPy's default allocation there.
        const bool revisit = n > 0 && n <= (1 << 22) && m >= Index(n) * 48;
        result_col = revisit ? py::array_t<Offset>(m) : private_column<Offset>(m);
    }
    auto* dst = Copy ? static_cast<Offset*>(result_col.mutable_data()) : nullptr;
    const auto* src = static_cast<const Position*>(col.data());
    {
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) if(workers > 1)
#endif
        for (int block = 0; block < chunks; ++block) {
            const Index begin = Index(n) * block / chunks;
            const Index end = Index(n) * (block + 1) / chunks;
            const auto start = ptr[begin];
            const auto size = ptr[end] - start;
            if (!size) continue;
            Summary s;
            if (wide || vector_order) {
                const int rows = static_cast<int>(n);
                const int first = static_cast<int>(begin), last = static_cast<int>(end);
                s.invalid = wide
                    ? easygraph_staging::copy_checked<Position, Copy>(ptr, src, dst, rows, first, last)
                    : easygraph_order::checked_copy<Position, Copy>(ptr, src, dst, rows, first, last);
                Index peak = 0, squares = 0;
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(max:peak) reduction(+:squares)
#endif
                for (Index u = begin; u < end; ++u) {
                    const Index degree = ptr[u + 1] - ptr[u];
                    peak = std::max(peak, degree);
                    squares += degree * degree;
                }
                s.first = std::upper_bound(ptr + begin, ptr + end + 1, start) - ptr - 1;
                s.maximum = peak;
                s.squares = squares;
                parts[block] = s;
                continue;
            }
            for (Index u = begin; u < end; ++u) {
                const Offset lo = ptr[u], hi = ptr[u + 1];
                if (hi == lo) continue;
                if (s.first < 0) s.first = u;
                const Index degree = hi - lo;
                s.maximum = std::max(s.maximum, degree);
                s.squares += degree * degree;
                // Strictly increasing from -1 bounds all values below n
                // when the last one is in range.
                Position previous = -1;
                unsigned invalid = 0;
                for (Offset i = lo; i < hi; ++i) {
                    const auto v = src[i];
                    if (Copy) dst[i] = static_cast<Offset>(v & 0x7fffffff);
                    invalid |= static_cast<unsigned>(v <= previous);
                    previous = v;
                }
                s.invalid |= invalid | static_cast<unsigned>(previous >= n);
            }
            parts[block] = s;
        }
    }
    Summary total;
    for (const auto& part : parts) {
        if (part.invalid)
            throw py::value_error("CSR rows must have sorted unique destination positions within the graph");
        total.maximum = std::max(total.maximum, part.maximum);
        total.squares += part.squares;
        if (total.first < 0) total.first = part.first;
    }
    if (protect) result_row.attr("setflags")(false);
    if (n >= (1 << 15) && m) {
        if (Copy) result_col = easygraph_coo::seal(result_col, result_row);
        else if (const auto* data = easygraph_coo::sealed(col))
            result_col = easygraph_coo::seal(data->storage, result_row);
    }
    return py::make_tuple(result_row, result_col,
                          py::make_tuple(total.maximum, total.squares, total.first));
}

// Build A union A^T in O(n+m) space and time. Global row offsets can
// exceed INT_MAX even for a valid int32 outgoing graph. Only the offsets
// relative to one partition must fit int32 on the worker.
// Structural holes use one byte per unweighted tie. A reciprocal
// weighted tie can have strength 510, so add its bytes in a wider type
// before taking the maximum and sum. Row totals fit exactly in FP64.
template<bool Ties, bool Weighted, class Tie>
py::tuple merge_rows(const py::array& row, const py::array& col,
                     const std::uint8_t* weights) {
    if (!position_array<Offset, Offset>(row) || !position_array<Offset, Offset>(col) ||
        row.size() < 1 || row.size() - 1 > std::numeric_limits<Offset>::max() ||
        col.size() > std::numeric_limits<Offset>::max())
        throw py::value_error("Weak projection requires contiguous int32 CSR");
    const auto n = static_cast<std::size_t>(row.size() - 1);
    const auto m = static_cast<std::size_t>(col.size());
    const auto *r = static_cast<const Offset*>(row.data());
    const auto *c = static_cast<const Offset*>(col.data());
    if (r[0] != 0 || r[n] != static_cast<Offset>(m))
        throw py::value_error("Invalid CSR offset geometry");
    py::array_t<Index> offsets(n + 1);
    auto *out = offsets.mutable_data();
    py::array_t<double> totals(Ties ? n : 0), maxima(Ties ? n : 0);
    double *strength = totals.mutable_data(), *maximum = maxima.mutable_data();
    const int workers = copy_workers(m);
    std::vector<Offset> ends(n + 1, 0);
    std::vector<Offset> incoming(m);
    std::vector<std::uint8_t> costs(Weighted ? m : 0);
    {
        py::gil_scoped_release release;
        for (std::size_t u = 0; u < n; ++u) {
            if (r[u] < 0 || r[u+1] < r[u] || static_cast<std::size_t>(r[u+1]) > m)
                throw std::invalid_argument("Invalid CSR offsets");
            for (Offset i = r[u]; i < r[u+1]; ++i) {
                if (c[i] < 0 || static_cast<std::size_t>(c[i]) >= n ||
                    (i > r[u] && c[i] <= c[i-1]))
                    throw std::invalid_argument("CSR requires sorted unique in-range columns");
                if (Ties && static_cast<std::size_t>(c[i]) == u)
                    throw std::invalid_argument("Mutual ties require a loop-free input");
                if (Weighted && !weights[i])
                    throw std::invalid_argument("Expected positive byte weights for mutual ties");
                ++ends[static_cast<std::size_t>(c[i]) + 1];
            }
        }
        for (std::size_t i = 1; i <= n; ++i) ends[i] += ends[i-1];
        for (std::size_t u = 0; u < n; ++u)
            for (Offset j = r[u]; j < r[u+1]; ++j) {
                const Offset pos = ends[c[j]]++;
                incoming[pos] = static_cast<Offset>(u);
                if (Weighted) costs[pos] = weights[j];
            }
        out[0] = 0;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4096) if(workers > 1)
#endif
        for (Index u = 0; u < static_cast<Index>(n); ++u) {
            Offset i = r[u], j = u ? ends[u-1] : 0;
            Index size = 0;
            while (i < r[u+1] && j < ends[u]) {
                const auto a = c[i], b = incoming[j];
                i += a <= b;
                j += b <= a;
                ++size;
            }
            out[u+1] = size + (r[u+1] - i) + (ends[u] - j);
            // When all vertices are isolated the fill pass below is
            // skipped. Initialize both normalization columns here, too.
            if (Ties && (!Weighted || m == 0)) {
                const Index incidences = Index(r[u+1]) - r[u] + ends[u] - (u ? ends[u-1] : 0);
                strength[u] = static_cast<double>(incidences);
                maximum[u] = (incidences > out[u+1]) ? 2.0 : (incidences ? 1.0 : 0.0);
            }
        }
        std::partial_sum(out, out + n + 1, out);
    }
    if (out[n] > std::numeric_limits<py::ssize_t>::max() / static_cast<Index>(sizeof(Offset)))
        throw std::overflow_error("Weak projection exceeds host address space");
    py::array_t<Offset> columns(static_cast<py::ssize_t>(out[n]));
    py::array_t<Tie> ties(Ties ? static_cast<py::ssize_t>(out[n]) : 0);
    if (m) {
        auto *mutual = ties.mutable_data();
        Offset* target = columns.mutable_data();
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4096) if(workers > 1)
#endif
        for (Index u = 0; u < static_cast<Index>(n); ++u) {
            const Offset start = u ? ends[u-1] : 0;
            if (!Ties) {
                std::set_union(c + r[u], c + r[u+1], incoming.data() + start,
                               incoming.data() + ends[u], target + out[u]);
                continue;
            }
            Offset i = r[u], j = start;
            Index k = out[u];
            std::uint64_t sum = 0;
            unsigned peak = 0;
            auto append = [&](Offset v, unsigned value) {
                target[k] = v;
                mutual[k++] = static_cast<Tie>(value);
                if (Weighted) {
                    sum += value;
                    peak = std::max(peak, value);
                }
            };
            while (i < r[u+1] && j < ends[u]) {
                const auto a = c[i], b = incoming[j];
                const unsigned value = Weighted
                    ? unsigned(a <= b) * weights[i] + unsigned(b <= a) * costs[j]
                    : 1U + unsigned(a == b);
                append(std::min(a, b), value);
                i += a <= b;
                j += b <= a;
            }
            for (; i < r[u+1]; ++i)
                append(c[i], Weighted ? weights[i] : 1U);
            for (; j < ends[u]; ++j)
                append(incoming[j], Weighted ? costs[j] : 1U);
            if (Weighted) {
                strength[u] = static_cast<double>(sum);
                maximum[u] = static_cast<double>(peak);
            }
        }
    }
    if (Ties) return py::make_tuple(offsets, columns, ties, totals, maxima);
    return py::make_tuple(offsets, columns);
}

template<bool Ties>
py::tuple weak_csr(const py::array& row, const py::array& col) {
    return merge_rows<Ties, false, std::uint8_t>(row, col, nullptr);
}

py::tuple byte_ties(const py::array& row, const py::array& col, const py::array& weights) {
    if (!position_array<std::uint8_t, std::uint8_t>(weights) || weights.size() != col.size())
        throw py::value_error("Expected one contiguous uint8 weight per arc");
    return merge_rows<true, true, std::uint16_t>(
        row, col, static_cast<const std::uint8_t*>(weights.data()));
}

py::object file_csr(const py::array& row, const py::array& col) {
    if (!position_array<Offset, Offset>(row) || !position_array<Offset, Offset>(col))
        return py::none();
    return copy_positions<Offset, false>(row, col, false);
}

py::object copy_csr(const py::array& row, const py::array& col) {
    const bool wide_rows = position_array<Index, std::uint64_t>(row);
    if (!wide_rows && !position_array<Offset, std::uint32_t>(row)) return py::none();
    if (position_array<Offset, std::uint32_t>(col))
        return copy_positions<Offset>(row, col, wide_rows);
    if (position_array<Index, std::uint64_t>(col))
        return copy_positions<Index>(row, col, wide_rows);
    return py::none();
}

// A stable transpose visits every destination row in ascending source order.
// Compare in place using a single cursor per vertex. Explicit zeros and absent
// arcs are distinct. A self-loop contributes two incidences to an undirected
// degree but is stored exactly once.
bool csr_shape(const py::array& row, const py::array& col) {
    constexpr auto limit = std::numeric_limits<Offset>::max();
    if (!int_offsets(row) || !int_offsets(col) || row.size() < 1 ||
        row.size() - 1 > limit || col.size() > limit) return false;
    const auto* ptr = static_cast<const Offset*>(row.data());
    return ptr[0] == 0 && ptr[row.size()-1] == col.size() &&
           std::is_sorted(ptr, ptr + row.size());
}

template <class T>
py::object symmetric_rows(const Offset* ptr, const Offset* dst,
                          const T* weights, Index n, bool owned) {
    const auto workers = copy_workers(ptr[n]);
    auto check = [&] {
        return easygraph_symmetry::check(
            ptr, dst, weights, static_cast<Offset>(n), workers);
    };
    easygraph_symmetry::Summary result;
    if (owned) {
        py::gil_scoped_release release;
        result = check();
    } else {
        result = check();
    }
    if (result.error == easygraph_symmetry::order)
        throw py::value_error("Undirected CSR requires symmetric, sorted rows");
    if (result.error == easygraph_symmetry::missing)
        throw py::value_error("Undirected CSR requires symmetric rows");
    if (result.error == easygraph_symmetry::mismatch)
        throw py::value_error("Undirected CSR requires matching reverse weights");
    return py::make_tuple(result.loops, py::make_tuple(
        result.maximum, result.squares, result.first));
}

py::object symmetric_csr(const py::array& row, const py::array& col, const py::object& data) {
    if (!csr_shape(row, col)) throw py::value_error("Invalid CSR geometry");
    auto ptr = static_cast<const Offset*>(row.data());
    auto dst = static_cast<const Offset*>(col.data());
    const Index n = row.size() - 1;
    const auto base = row.base();
    const bool owned = !row.writeable() && !col.writeable() &&
        PyCapsule_IsValid(base.ptr(), offset_owner) &&
        PyCapsule_GetPointer(base.ptr(), offset_owner) == ptr;
    if (data.is_none()) return symmetric_rows<double>(ptr, dst, nullptr, n, owned);
    auto a = data.cast<py::array>();
    if (a.ndim() != 1 || a.size() != col.size()) throw py::value_error("Invalid weight column");
    // Equality is independent of integer signedness. Compare at the
    // original width, including zeros and integers not representable in FP64.
    if (position_array<std::int8_t, std::uint8_t>(a))
        return symmetric_rows(ptr, dst, static_cast<const std::uint8_t*>(a.data()), n, owned);
    if (position_array<std::int16_t, std::uint16_t>(a))
        return symmetric_rows(ptr, dst, static_cast<const std::uint16_t*>(a.data()), n, owned);
    if (position_array<Offset, std::uint32_t>(a))
        return symmetric_rows(ptr, dst, static_cast<const std::uint32_t*>(a.data()), n, owned);
    if (position_array<Index, std::uint64_t>(a))
        return symmetric_rows(ptr, dst, static_cast<const std::uint64_t*>(a.data()), n, owned);
    if (position_array<double, double>(a))
        return symmetric_rows(ptr, dst, static_cast<const double*>(a.data()), n, owned);
    if (position_array<float, float>(a))
        return symmetric_rows(ptr, dst, static_cast<const float*>(a.data()), n, owned);
    return py::none();
}

// The compact and CUDA paths share a symmetric, loop-free projection.
// Close each triangle at its highest (degree, id) vertex. Marking a neighbor
// by its position avoids clearing a vertex-sized table after every row.
py::array_t<double> clustering_csr(const py::array& row, const py::array& col,
                                   const py::object& strengths, const py::array& denominator) {
    if (!csr_shape(row, col) || !position_array<double, double>(denominator) ||
        denominator.size() != row.size() - 1)
        throw py::value_error("Invalid clustering CSR geometry");
    const auto n = static_cast<Offset>(row.size() - 1);
    const auto* ptr = static_cast<const Offset*>(row.data());
    const auto* dst = static_cast<const Offset*>(col.data());
    const auto* denom = static_cast<const double*>(denominator.data());
    eg_core::validate(dst, ptr[n], n);
    py::array values;
    const double* weight = nullptr;
    if (!strengths.is_none()) {
        values = py::cast<py::array>(strengths);
        if (!position_array<double, double>(values) || values.size() != col.size())
            throw py::value_error("Invalid clustering strengths");
        weight = static_cast<const double*>(values.data());
    }
    py::array_t<double> result(n);
    double* score = result.mutable_data();
    std::fill_n(score, n, 0.);
    std::vector<Offset> mark(n, -1);
    for (Offset u = 0; u < n; ++u) {
        const auto degree = ptr[u+1] - ptr[u];
        if (degree < 2) continue;
        for (Offset i = ptr[u]; i < ptr[u+1]; ++i) {
            const auto v = dst[i], size = ptr[v+1] - ptr[v];
            if (size < 2 || size > degree || (size == degree && v >= u)) continue;
            for (Offset j = ptr[v]; j < ptr[v+1]; ++j) {
                const auto w = dst[j], k = mark[w];
                if (k < ptr[u]) continue;
                const double mass = weight ? weight[i] * weight[j] * weight[k] : 1.;
                score[u] += mass;
                score[v] += mass;
                score[w] += mass;
            }
            mark[v] = i;
        }
    }
    for (Offset u = 0; u < n; ++u)
        score[u] = denom[u] > 0 ? 2. * score[u] / denom[u] : 0.;
    return result;
}

// Use the same bucket implementation as GraphC. The caller supplies the
// transpose for directed CSR and can retain it across graph operations.
py::object core_csr(const py::array& row, const py::array& col,
                    const py::object& reverse, const py::object& sources) {
    if (!csr_shape(row, col) || reverse.is_none() != sources.is_none())
        throw py::value_error("Invalid CSR geometry");
    const int n = static_cast<int>(row.size() - 1);
    const auto* ptr = static_cast<const Offset*>(row.data());
    const auto* dst = static_cast<const Offset*>(col.data());
    const Offset *back = nullptr, *src = nullptr;
    eg_core::validate(dst, ptr[n], n);
    py::array a, b;  // Keep any converted reverse arrays alive through the traversal.
    if (!reverse.is_none()) {
        a = py::cast<py::array>(reverse);
        b = py::cast<py::array>(sources);
        if (!csr_shape(a, b) || a.size() != row.size() || b.size() != col.size())
            throw py::value_error("Invalid reverse CSR geometry");
        back = static_cast<const Offset*>(a.data());
        src = static_cast<const Offset*>(b.data());
        eg_core::validate(src, back[n], n);
    }
    auto result = py::array_t<Index>(n);
    eg_core::decompose(eg_core::Rows{n, ptr, dst, back, src}, result.mutable_data());
    return result;
}

bool basic_sequence(PyObject* item) {
    return PyTuple_CheckExact(item) || PyList_CheckExact(item);
}

// Check integer costs before rounding to FP64. A rounded tie can change
// shortest-path multiplicity even when the minimum distance is unchanged.
template<class T>
bool integer_distances(const py::array& data, std::uint64_t limit, std::vector<double>& values) {
    const auto a = data.cast<py::array_t<T, py::array::c_style | py::array::forcecast>>();
    const auto* src = reinterpret_cast<const char*>(a.data());
    for (std::size_t i = 0; i < values.size(); ++i) {
        T x;
        std::memcpy(&x, src + i * sizeof(T), sizeof(T));
        if (x < 0) return false;
        if (static_cast<std::uint64_t>(x) > limit)
            throw py::value_error("Integer distance can exceed exact FP64 range");
        values[i] = static_cast<double>(x);
    }
    return true;
}

// Build only the numeric columns used on the CPU. No Python object per edge.
template <bool centrality>
py::object numeric_csr(const py::array& row, const py::array& col,
                      const py::object& data, bool directed) {
    if (!csr_shape(row, col)) throw py::value_error("Invalid CSR geometry");
    const auto n = row.size() - 1;
    auto ptr = static_cast<const Offset*>(row.data());
    auto dst = static_cast<const Offset*>(col.data());
    if (!centrality && directed && col.size() >= std::numeric_limits<int>::max() / 2) return py::none();
    auto owned = std::make_shared<CSRGraph>();
    auto& csr = *owned;
    csr.V.assign(ptr, ptr + row.size());
    csr.E.resize(col.size());
    for (Index u = 0; u < n; ++u) {
        Offset prev = -1;
        for (Offset i = ptr[u]; i < ptr[u+1]; ++i) {
            const auto v = dst[i];
            if (v <= prev || v >= n || (!centrality && v == u)) return py::none();
            csr.E[i] = prev = v;
        }
    }
    std::vector<double> values;
    if (!data.is_none()) {
        const auto input = data.cast<py::array>();
        if (input.ndim() != 1 || input.size() != col.size())
            throw py::value_error("Invalid weight column");
        if (centrality && py::array_t<std::uint8_t>::check_(input) &&
            (input.flags() & py::array::c_style))
            return py::cast(std::make_shared<eg_centrality::Rows>(owned,
                static_cast<const std::uint8_t*>(input.data()), input.size(), directed, true));
        values.resize(input.size());
        const auto kind = input.dtype().kind();
        // A shortest path with nonnegative costs needs at most n-1 arcs
        // and never more than the graph stores, even with many isolates.
        const auto hops = std::min<Index>(n - 1, input.size());
        const auto limit = (Index(1) << 53) / std::max<Index>(1, hops);
        if (centrality && (kind == 'i' || kind == 'u')) {
            const bool valid = kind == 'i' ? integer_distances<Index>(input, limit, values)
                                           : integer_distances<std::uint64_t>(input, limit, values);
            if (!valid) return py::none();
        } else {
            if (centrality && (kind != 'f' || input.itemsize() > 8)) return py::none();
            auto a = input.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            if (a.size()) std::memcpy(values.data(), a.data(), a.size() * sizeof(double));
            for (double x : values)
                if ((!centrality && !(x > 0.)) || x < 0. || !std::isfinite(x)) return py::none();
            // NumPy can promote a mixed sequence (even int64 and uint64)
            // to floats before we see the array. Check the original integers.
            if (centrality && basic_sequence(data.ptr())) {
                IntegerTypes types;
                for (auto item : data) {
                    Index cost;
                    if (types.integral(item.ptr()) && !types.number(item.ptr(), limit, cost))
                        throw py::value_error("Integer distance can exceed exact FP64 range");
                }
            }
        }
    }
    if (centrality)
        return py::cast(std::make_shared<eg_centrality::Rows>(owned,
            data.is_none() ? nullptr : std::make_shared<std::vector<double>>(std::move(values)), directed, true));
    csr.simple_sorted_topology = true;
    return eg_ego::python_rows(csr, std::move(values), !data.is_none(), directed, true);
}

// The empty-row fast path only touches ordinary Python mappings. Check
// the entire batch before the first insertion. Custom keys, iterators and
// malformed records retain the normal order of Python-side effects.
bool simple_attributes(PyObject* attrs) {
    if (!PyDict_CheckExact(attrs)) return false;
    PyObject *key, *value;
    Py_ssize_t offset = 0;
    while (PyDict_Next(attrs, &offset, &key, &value))
        if (!simple_key(key)) return false;
    return true;
}

// The ordinary graph factory does exactly two operations per new edge:
// dict.__new__ on the internal mapping type and one weak owner assignment.
// Preserve the Python callback for all other factories.
class BoundAttributes {
    py::object owner;
    py::str field{"_owner_ref"};
    py::object allocate = py::reinterpret_borrow<py::object>(
        reinterpret_cast<PyObject*>(&PyDict_Type)).attr("__new__");
    py::tuple args;
    py::tuple empty{0};

public:
    BoundAttributes(py::object type, py::object weak) : owner(std::move(weak)), args(py::make_tuple(type)) {
        if (!PyType_Check(type.ptr()) ||
            !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(type.ptr()), &PyDict_Type) ||
            !PyWeakref_CheckRef(owner.ptr()))
            throw py::type_error("Expected a dictionary type and a weak reference");
    }
    PyObject* mapping_type() const { return PyTuple_GET_ITEM(args.ptr(), 0); }
    void mark_loop() const {
        auto graph = owner();
        if (!graph.is_none()) graph.attr("extra_selfloop") = py::bool_(true);
    }
    py::object create() const {
        // The built-in dict allocator initializes an empty mapping. Only
        // invoke it directly for subclasses inheriting its exact allocator.
        auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(args.ptr(), 0));
        auto result = py::reinterpret_steal<py::object>(
            type->tp_new == PyDict_Type.tp_new && type->tp_new
                ? PyDict_Type.tp_new(type, empty.ptr(), nullptr)
                : PyObject_CallObject(allocate.ptr(), args.ptr()));
        if (!result || PyObject_SetAttr(result.ptr(), field.ptr(), owner.ptr()) < 0)
            throw py::error_already_set();
        return result;
    }
};

const BoundAttributes* bound_attributes(const py::object& factory) {
    return py::isinstance<BoundAttributes>(factory)
        ? factory.cast<const BoundAttributes*>() : nullptr;
}

// Both the batch and iterator paths own Python references across callbacks.
// The caller validates tuple structure and the permitted key types first.
bool write_values(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                const py::dict& attr, PyObject* name, const py::object& factory,
                const py::object& loops, PyObject* u, PyObject* v, PyObject* data,
                PyObject* expected,
                const BoundAttributes* bound) {
    const bool directed = adj.ptr() != reverse.ptr();
    auto insert = [](const py::object& outer, PyObject* key, PyObject* value) {
        if (PyDict_SetItem(outer.ptr(), key, value) < 0) throw py::error_already_set();
    };
    auto row_of = [](const py::dict& outer, PyObject* key) {
        auto* row = PyDict_GetItemWithError(outer.ptr(), key);
        if (!row && PyErr_Occurred()) throw py::error_already_set();
        return py::reinterpret_borrow<py::object>(row);
    };
    // Hand the whole record back to Python before publishing either endpoint.
    auto left = row_of(adj, u);
    auto right = row_of(reverse, v);
    if ((left && !PyDict_CheckExact(left.ptr())) || (right && !PyDict_CheckExact(right.ptr()))) {
        if (expected) return false;
        throw py::value_error("Invalid adjacency row");
    }
    auto new_row = [&](PyObject* u, bool incoming) {
        py::dict empty;
        if (incoming) {
            if (PyDict_GetItemWithError(adj.ptr(), u))
                throw py::value_error("Missing predecessor row");
            if (PyErr_Occurred()) throw py::error_already_set();
            insert(adj, u, py::dict().ptr());
            insert(reverse, u, empty.ptr());
        } else {
            insert(adj, u, empty.ptr());
            if (directed) insert(reverse, u, py::dict().ptr());
        }
        insert(nodes, u, py::dict().ptr());
        return empty;
    };
    if (!left) {
        left = new_row(u, false);
        // The two missing keys may name the same node, including scalar aliases.
        if (!right) right = row_of(reverse, v);
    }
    if (!right) right = new_row(v, directed);
    PyObject* found = PyDict_GetItemWithError(left.ptr(), v);
    if (!found && PyErr_Occurred()) throw py::error_already_set();
    py::object attrs;
    if (found && expected &&
        reinterpret_cast<PyObject*>(Py_TYPE(found)) != expected) return false;
    if (found) attrs = py::reinterpret_borrow<py::object>(found);
    else if (bound) attrs = bound->create();
    else {
        attrs = py::reinterpret_steal<py::object>(PyObject_CallObject(factory.ptr(), nullptr));
        if (!attrs) throw py::error_already_set();
    }
    if (!PyDict_Check(attrs.ptr())) throw py::type_error("Expected an edge dictionary");
    if (attr.size() && PyDict_Update(attrs.ptr(), attr.ptr()) < 0)
        throw py::error_already_set();
    if (data) {
        int rc = name ? PyDict_SetItem(attrs.ptr(),name,data) : PyDict_Update(attrs.ptr(),data);
        if (rc<0) throw py::error_already_set();
    }
    if (!found) {
        insert(left,v,attrs.ptr());
        insert(right,u,attrs.ptr());
        // Standard undirected rows are distinct dicts for distinct
        // nodes. A loop owns the same live mapping in all views.
        if (!directed && !loops.is_none() && left.ptr() == right.ptr()) {
            insert(loops, u, attrs.ptr());
            // Allocating the next row can trigger a GC callback that copies G.
            if (bound && PyDict_GET_SIZE(loops.ptr()) == 1) bound->mark_loop();
        }
    }
    return true;
}

bool write_edge(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                const py::dict& attr, PyObject* name, const py::object& factory,
                const py::object& loops, PyObject* edge, PyObject* expected,
                const BoundAttributes* bound) {
    return write_values(nodes, adj, reverse, attr, name, factory, loops,
                        PyTuple_GET_ITEM(edge,0), PyTuple_GET_ITEM(edge,1),
                        PyTuple_GET_SIZE(edge) == 3 ? PyTuple_GET_ITEM(edge,2) : nullptr,
                        expected, bound);
}

// Reuse immutable NumPy scalars within a single batch. Repeated endpoints
// otherwise retain new Python objects in many adjacency dictionaries.
// Cache only exact bit-pattern matches, including the sign of zero.
struct MatrixScalar {
    std::uint64_t key = 0;
    py::object value;
};

template<int Bytes>
inline std::uint64_t column_bits(const py::array& col, Py_ssize_t row) {
    std::uint64_t key = 0;
    std::memcpy(&key, col.data(row), Bytes);
    return key;
}

inline std::size_t scalar_slot(std::uint64_t key, std::size_t capacity, bool fp) {
    if (fp || key >= capacity) {
        key = (key ^ (key >> 29)) * 0xd6e8feb86659fd93ULL;
        key ^= key >> 32;
    }
    return key & (capacity - 1);
}

template<int Bytes>
bool repeated_values(const py::array& col, bool fp, unsigned minimum,
                     const py::array* other = nullptr) {
    // This probe affects cost only. The caller has at least 8192 rows.
    std::array<std::uint64_t, 4096> recent{};
    unsigned hits = 0;
    auto hit = [&](const py::array& data, int i) {
        const auto key = column_bits<Bytes>(data, i);
        auto& old = recent[scalar_slot(key, recent.size(), fp)];
        if (old == key && ++hits >= minimum) return true;
        old = key;
        return false;
    };
    for (int i = 0; i < 2048; ++i)
        if (hit(col, i) || (other && hit(*other, i))) return true;
    return false;
}

inline py::object array_item(const py::array& col, Py_ssize_t row) {
    auto item = py::reinterpret_steal<py::object>(PySequence_GetItem(col.ptr(), row));
    if (!item) throw py::error_already_set();
    return item;
}

template<int Bytes>
py::object read_scalar(const py::array& col, Py_ssize_t row, bool reuse,
                       std::vector<MatrixScalar>& cache, bool fp) {
    if (!reuse) return array_item(col, row);
    const auto key = column_bits<Bytes>(col, row);
    auto& entry = cache[scalar_slot(key, cache.size(), fp)];
    if (entry.value && entry.key == key) return entry.value;
    auto value = array_item(col, row);
    if (fp) {
        const double x = PyFloat_AsDouble(value.ptr());
        if (x == -1.0 && PyErr_Occurred()) throw py::error_already_set();
        // Two NaNs with identical bits can be distinct dictionary keys.
        if (!std::isfinite(x)) return value;
    }
    entry.key = key;
    entry.value = value;
    return value;
}

template<int Bytes>
Py_ssize_t matrix_rows(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                 const py::tuple& columns, const py::dict& attr, PyObject* name,
                 const py::object& factory, const py::object& loops, bool fp) {
    auto u = py::reinterpret_borrow<py::array>(columns[0]);
    auto v = py::reinterpret_borrow<py::array>(columns[1]);
    auto w = py::reinterpret_borrow<py::array>(columns[name ? 2 : 0]);
    const auto n = u.size();
    if (n < 8192) return 0;
    // Continuous costs often have no exact repeats. With floating-point
    // columns, require more endpoint locality to justify caching them.
    const bool weights = name && repeated_values<Bytes>(w, fp, 12);
    const bool append = nodes.size() != 0;
    const unsigned minimum = append ? (fp && name && !weights ? 240 : 48)
                                    : (fp && name && !weights ? 96 : 12);
    bool left = repeated_values<Bytes>(u, fp, minimum);
    bool right = repeated_values<Bytes>(v, fp, minimum);
    if (!left && !right) {
        // In a chain each endpoint occurs once per column, but the next
        // source can reuse the preceding destination in the shared cache.
        if (!repeated_values<Bytes>(u, fp, minimum, &v)) return 0;
        left = right = true;
    }
    std::size_t count = 8192;
    while (count < (1U << 17) && count < static_cast<std::size_t>(n)) count *= 2;
    std::vector<MatrixScalar> cache;
    try {
        cache.resize(count);
    } catch (const std::bad_alloc&) {
        return 0;
    }
    // An earlier batch may already own NumPy scalars in the node
    // dictionary. Reuse those exact objects in small domains to avoid
    // invoking scalar equality on each lookup. Never walk a large graph
    // for a small append or coerce Python labels to the column dtype.
    if (append && nodes.size() <= count / 2) {
        const auto type = u.dtype().attr("type");
        const bool swap = Bytes > 1 && !u.dtype().attr("isnative").cast<bool>();
        for (auto item : nodes) {
            auto* label = item.first.ptr();
            if (reinterpret_cast<PyObject*>(Py_TYPE(label)) != type.ptr()) continue;
            if (fp) {
                const double x = PyFloat_AsDouble(label);
                if (x == -1.0 && PyErr_Occurred()) throw py::error_already_set();
                if (!std::isfinite(x)) continue;
            }
            Py_buffer view{};
            if (PyObject_GetBuffer(label, &view, PyBUF_SIMPLE) < 0)
                throw py::error_already_set();
            std::uint64_t key = 0;
            bool valid = view.len == Bytes && view.buf;
            if (valid) std::memcpy(&key, view.buf, Bytes);
            PyBuffer_Release(&view);
            if (!valid) continue;
            auto* raw = reinterpret_cast<unsigned char*>(&key);
            if (swap) std::reverse(raw, raw + Bytes);
            auto& entry = cache[scalar_slot(key, cache.size(), fp)];
            entry.key = key;
            entry.value = py::reinterpret_borrow<py::object>(item.first);
        }
    }
    const auto* bound = bound_attributes(factory);
    auto* expected = bound->mapping_type();
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto x = read_scalar<Bytes>(u, i, left, cache, fp);
        auto y = read_scalar<Bytes>(v, i, right, cache, fp);
        py::object cost;
        if (name) cost = read_scalar<Bytes>(w, i, weights, cache, fp);
        // A populated graph may contain a custom edge mapping. Stop
        // before touching it and let the regular iterator handle the
        // suffix, without replaying any successful writes.
        if (!write_values(nodes, adj, reverse, attr, name, factory, loops,
                          x.ptr(), y.ptr(), cost.ptr(), expected, bound))
            return i;
    }
    return n;
}

Py_ssize_t build_matrix(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                  const py::tuple& columns, const py::dict& attr, const py::tuple& weight,
                  const py::object& factory, const py::object& loops) {
    if (!PyDict_CheckExact(nodes.ptr()) || !PyDict_CheckExact(adj.ptr()) ||
        !PyDict_CheckExact(reverse.ptr()) ||
        nodes.size() != adj.size() || adj.size() != reverse.size() ||
        (!loops.is_none() && !PyDict_CheckExact(loops.ptr())) ||
        !simple_attributes(attr.ptr()) || weight.size() > 1 || columns.size() != 2 + weight.size()
        || !bound_attributes(factory)) return 0;
    auto* name = weight.size() ? PyTuple_GET_ITEM(weight.ptr(), 0) : nullptr;
    if (name && !simple_key(name)) return 0;
    if (!py::isinstance<py::array>(columns[0])) return 0;
    auto col = py::reinterpret_borrow<py::array>(columns[0]);
    const auto dtype = col.dtype();
    const auto kind = dtype.kind();
    const bool fp = kind == 'f';
    if (!fp && kind != 'i' && kind != 'u') return 0;
    // Caching repeated bits must not bypass a subclass's indexing rules.
    const auto ndarray = py::module_::import("numpy").attr("ndarray");
    for (auto column : columns) {
        if (reinterpret_cast<PyObject*>(Py_TYPE(column.ptr())) != ndarray.ptr()) return 0;
        auto data = py::reinterpret_borrow<py::array>(column);
        if (data.ndim() != 1 || data.size() != col.size() ||
            !data.dtype().is(dtype)) return 0;
    }
    const auto size = dtype.itemsize();
    if (size == 1) return matrix_rows<1>(nodes, adj, reverse, columns, attr, name, factory, loops, fp);
    if (size == 2) return matrix_rows<2>(nodes, adj, reverse, columns, attr, name, factory, loops, fp);
    if (size == 4) return matrix_rows<4>(nodes, adj, reverse, columns, attr, name, factory, loops, fp);
    if (size == 8) return matrix_rows<8>(nodes, adj, reverse, columns, attr, name, factory, loops, fp);
    return 0;
}

bool build_records(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                const py::object& batch, const py::dict& attr, const py::tuple& weight,
                const py::object& factory, const py::object& loops,
                const py::object* attributes) {
    if ((!loops.is_none() && !PyDict_CheckExact(loops.ptr())) ||
        !PyDict_CheckExact(nodes.ptr()) || !PyDict_CheckExact(adj.ptr()) ||
        !PyDict_CheckExact(reverse.ptr()) || !basic_sequence(batch.ptr()) ||
        !simple_attributes(attr.ptr()) || weight.size() > 1)
        return false;
    PyObject* name = weight.size() ? PyTuple_GET_ITEM(weight.ptr(), 0) : nullptr;
    if (name && !simple_key(name)) return false;
    const bool directed = adj.ptr() != reverse.ptr();
    if (nodes.size() != adj.size() || adj.size() != reverse.size()) return false;
    for (auto item : nodes) {
        if (!simple_key(item.first.ptr())) return false;
        for (const auto& mapping : {adj, reverse}) {
            auto* row = PyDict_GetItemWithError(mapping.ptr(), item.first.ptr());
            if (!row && PyErr_Occurred()) throw py::error_already_set();
            if (!row || !PyDict_CheckExact(row) || PyDict_Size(row)) return false;
            if (!directed) break;
        }
    }
    // Mixed or mutable rows belong to the stream reader. Decline them
    // before copying a potentially large outer list of references.
    if (!attributes && PyList_CheckExact(batch.ptr())) {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(batch.ptr()); ++i)
            if (!PyTuple_CheckExact(PyList_GET_ITEM(batch.ptr(), i))) return false;
    }
    // Freeze the sequence itself. Building an owner-bound attribute object
    // can run Python code, including a garbage collection callback.
    auto records = py::reinterpret_steal<py::tuple>(PySequence_Tuple(batch.ptr()));
    if (!records) throw py::error_already_set();
    // add_edges uses strict pairs and a separate attribute list. Validate
    // both sequences completely before modifying any of the graph rows.
    py::tuple values;
    if (attributes && !attributes->is_none()) {
        if (!basic_sequence(attributes->ptr())) return false;
        values = py::reinterpret_steal<py::tuple>(PySequence_Tuple(attributes->ptr()));
        if (!values) throw py::error_already_set();
        if (values.size() != records.size()) return false;
        for (auto data : values)
            if (!simple_attributes(data.ptr())) return false;
    }
    for (auto record : records) {
        auto* edge = record.ptr();
        if (!PyTuple_CheckExact(edge)) return false;
        const auto count = PyTuple_GET_SIZE(edge);
        if ((attributes && count != 2) || (count != 3 && (count != 2 || name)) ||
            !simple_key(PyTuple_GET_ITEM(edge,0)) || !simple_key(PyTuple_GET_ITEM(edge,1)) ||
            (!name && count == 3 && !simple_attributes(PyTuple_GET_ITEM(edge,2))))
            return false;
    }
    const auto* bound = bound_attributes(factory);
    if (values.size()) {
        Py_ssize_t i = 0;
        for (auto record : records) {
            auto* pair = record.ptr();
            write_values(nodes, adj, reverse, attr, nullptr, factory, loops,
                         PyTuple_GET_ITEM(pair, 0), PyTuple_GET_ITEM(pair, 1),
                         PyTuple_GET_ITEM(values.ptr(), i), nullptr, bound);
            ++i;
        }
    } else {
        for (auto record : records)
            write_edge(nodes, adj, reverse, attr, name, factory, loops, record.ptr(), nullptr, bound);
    }
    return true;
}

bool build_rows(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                const py::object& batch, const py::dict& attr, const py::tuple& weight,
                const py::object& factory, const py::object& loops) {
    return build_records(nodes, adj, reverse, batch, attr, weight, factory, loops, nullptr);
}

bool build_pairs(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                 const py::object& batch, const py::object& data,
                 const py::object& factory, const py::object& loops) {
    return build_records(nodes, adj, reverse, batch, py::dict(), py::tuple(), factory, loops, &data);
}

// Edit existing edges in place, preserving the identity of each edge
// dictionary. A batch can use a separate data column, inline mappings or
// a named weight. Validate everything before applying the first update.
py::object edit_pairs(const py::dict& adj, const py::dict& reverse,
                      const py::object& batch, const py::object& data,
                      const py::object& expected, const py::object& owner,
                      Py_ssize_t limit, const py::tuple& weight) {
    if (!PyDict_CheckExact(adj.ptr()) || !PyDict_CheckExact(reverse.ptr()) ||
        !basic_sequence(batch.ptr()) || weight.size() > 1 || limit < 0 ||
        !PyType_Check(expected.ptr()) || !PyWeakref_CheckRef(owner.ptr()))
        return py::none();
    auto* name = weight.size() ? PyTuple_GET_ITEM(weight.ptr(), 0) : nullptr;
    const bool separate = !data.is_none();
    if ((separate && (!basic_sequence(data.ptr()) || name)) ||
        (name && !simple_key(name))) return py::none();
    auto pairs = py::reinterpret_steal<py::tuple>(PySequence_Tuple(batch.ptr()));
    if (!pairs) throw py::error_already_set();
    py::tuple values;
    if (separate) {
        values = py::reinterpret_steal<py::tuple>(PySequence_Tuple(data.ptr()));
        if (!values) throw py::error_already_set();
        if (values.size() != pairs.size()) return py::none();
    }
    auto find = [](PyObject* mapping, PyObject* key) {
        auto* result = PyDict_GetItemWithError(mapping, key);
        if (!result && PyErr_Occurred()) throw py::error_already_set();
        return result;
    };
    auto value_at = [&](std::size_t i) {
        return separate ? PyTuple_GET_ITEM(values.ptr(), i) :
            PyTuple_GET_ITEM(PyTuple_GET_ITEM(pairs.ptr(), i), 2);
    };
    std::vector<py::object> targets;
    targets.reserve(pairs.size());
    py::dict changes;
    py::str field("_owner_ref");
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        auto* pair = PyTuple_GET_ITEM(pairs.ptr(), i);
        if (!PyTuple_CheckExact(pair) ||
            PyTuple_GET_SIZE(pair) != (separate ? 2 : 3)) return py::none();
        auto* patch = value_at(i);
        if (!name && !simple_attributes(patch)) return py::none();
        auto* u = PyTuple_GET_ITEM(pair, 0);
        auto* v = PyTuple_GET_ITEM(pair, 1);
        if (!simple_key(u) || !simple_key(v)) return py::none();
        auto* out = find(adj.ptr(), u);
        if (!out || !PyDict_CheckExact(out)) return py::none();
        auto* target = find(out, v);
        if (!target || reinterpret_cast<PyObject*>(Py_TYPE(target)) != expected.ptr() ||
            !PyDict_Check(target)) return py::none();
        targets.push_back(py::reinterpret_borrow<py::object>(target));
        auto* in = find(reverse.ptr(), v);
        if (!in || !PyDict_CheckExact(in) || find(in, u) != target)
            return py::none();
        auto own = py::reinterpret_steal<py::object>(PyObject_GetAttr(target, field.ptr()));
        if (!own) throw py::error_already_set();
        if (own.ptr() != owner.ptr()) return py::none();
        // A custom equality operation or a finalizer may re-enter the graph.
        // Leave those records on the normal Python notification path.
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(target, &pos, &key, &value))
            if (!simple_key(key)) return py::none();
        py::object identity;
        auto accept = [&](PyObject* key) {
            auto* old = find(target, key);
            if (old && !simple_key(old) && !PyFloat_CheckExact(old) &&
                !PyBool_Check(old) && old != Py_None) return false;
            if (!limit) return true;
            auto* ids = find(changes.ptr(), key);
            if (ids == Py_None) return true;
            if (!ids) {
                py::set fresh;
                if (PyDict_SetItem(changes.ptr(), key, fresh.ptr()) < 0)
                    throw py::error_already_set();
                ids = fresh.ptr();
            }
            if (!identity) {
                identity = py::reinterpret_steal<py::object>(PyLong_FromVoidPtr(target));
                if (!identity) throw py::error_already_set();
            }
            if (PySet_Add(ids, identity.ptr()) < 0) throw py::error_already_set();
            // Count unique targets. Repeated writes to one edge are sparse.
            if (PySet_GET_SIZE(ids) > limit &&
                PyDict_SetItem(changes.ptr(), key, Py_None) < 0)
                throw py::error_already_set();
            return true;
        };
        if (name) {
            if (!accept(name)) return py::none();
        } else {
            pos = 0;
            while (PyDict_Next(patch, &pos, &key, &value))
                if (!accept(key)) return py::none();
        }
    }
    for (std::size_t i = 0; i < targets.size(); ++i) {
        auto* target = targets[i].ptr();
        auto* patch = value_at(i);
        const int rc = name ? PyDict_SetItem(target, name, patch) : PyDict_Update(target, patch);
        if (rc < 0) throw py::error_already_set();
    }
    return std::move(changes);
}

// Consume only supported records. Hand the first unsupported one back to
// Python, leaving the rest of the iterator untouched. Notify after publishing
// both directions so a generator can read the graph between successive yields.
py::object stream_rows(const py::dict& nodes, const py::dict& adj, const py::dict& reverse,
                      const py::object& iterator, const py::dict& attr, const py::tuple& weight,
                      const py::object& factory, const py::object& loops, const py::object& expected,
                      const py::object& invalidate, const py::tuple& integers) {
    if (!PyIter_Check(iterator.ptr()) || !PyDict_CheckExact(nodes.ptr()) ||
        !PyDict_CheckExact(adj.ptr()) || !PyDict_CheckExact(reverse.ptr()) ||
        (!loops.is_none() && !PyDict_CheckExact(loops.ptr())) ||
        !simple_attributes(attr.ptr()) || weight.size() > 1) return py::tuple();
    PyObject* name = weight.size() ? PyTuple_GET_ITEM(weight.ptr(), 0) : nullptr;
    if (name && !simple_key(name)) return py::tuple();
    const auto* bound = bound_attributes(factory);
    bool list_batch = false;
    auto supported = [&](PyObject* u) {
        if (simple_key(u)) return true;
        auto* type = reinterpret_cast<PyObject*>(Py_TYPE(u));
        for (auto item : integers)
            if (type == item.ptr()) return true;
        return false;
    };
    for (;;) {
        auto record = py::reinterpret_steal<py::object>(PyIter_Next(iterator.ptr()));
        auto* edge = record.ptr();
        if (!edge) {
            if (PyErr_Occurred()) throw py::error_already_set();
            return py::none();
        }
        if (PyList_CheckExact(edge)) {
            // Only a list starting an unobserved, empty build opts in.
            // Keep the original handoff for tuple prefixes and iterators.
            const auto count = PyList_GET_SIZE(edge);
            if ((!list_batch && (nodes.size() || !invalidate.is_none())) ||
                (count != 3 && (count != 2 || name))) return py::make_tuple(record);
            list_batch = true;
            // A factory or GC callback can change this row and later ones.
            auto hold = [edge](int i) {
                return py::reinterpret_borrow<py::object>(PyList_GET_ITEM(edge, i));
            };
            auto u = hold(0), v = hold(1), data = count == 3 ? hold(2) : py::object();
            if (!simple_key(u.ptr()) || !simple_key(v.ptr()) ||
                (!name && data && !simple_attributes(data.ptr())) ||
                !write_values(nodes, adj, reverse, attr, name, factory, loops,
                              u.ptr(), v.ptr(), data.ptr(), expected.ptr(), bound))
                return py::make_tuple(record);
            continue;
        }
        const auto count = PyTuple_CheckExact(edge) ? PyTuple_GET_SIZE(edge) : 0;
        if ((count != 3 && (count != 2 || name)) ||
            !supported(PyTuple_GET_ITEM(edge,0)) || !supported(PyTuple_GET_ITEM(edge,1)) ||
            (!name && count == 3 && !simple_attributes(PyTuple_GET_ITEM(edge,2))) ||
            !write_edge(nodes, adj, reverse, attr, name, factory, loops, edge, expected.ptr(), bound))
            return py::make_tuple(record);
        if (invalidate.is_none()) continue;
        auto rv = py::reinterpret_steal<py::object>(PyObject_CallObject(invalidate.ptr(), nullptr));
        if (!rv) throw py::error_already_set();
    }
}

// Prim only needs the winning edges: the strict rank ordering makes the
// lightest crossing edge of every cut a member of this forest. Use an
// indexed adjacency table and one heap instead of Python tuples per vertex.
Vector prim_order(Index n, const Vector& u, const Vector& v,
                  const Vector& ranked, const Vector& chosen) {
    if (n < 0 || u.ndim() != 1 || v.ndim() != 1 || ranked.ndim() != 1 ||
        chosen.ndim() != 1 || u.size() != v.size() || chosen.size() > n ||
        ranked.size() > u.size() || chosen.size() > ranked.size())
        throw py::value_error("Invalid forest dimensions");
    if ((reinterpret_cast<std::uintptr_t>(u.data()) |
         reinterpret_cast<std::uintptr_t>(v.data()) |
         reinterpret_cast<std::uintptr_t>(ranked.data()) |
         reinterpret_cast<std::uintptr_t>(chosen.data())) % alignof(Index))
        throw py::value_error("Unaligned forest arrays");
    Vector output(chosen.size());
    if (!chosen.size()) return output;
    auto* out = output.mutable_data();
    // The implementation never reads input arrays while holding references
    // into Python containers and never mutates the prepared edge order.
    struct Link {
        Index next, rank, dest;
    };
    using Entry = std::pair<Index, Index>;
    std::vector<Index> head(n, -1);
    std::vector<Link> arcs;
    arcs.reserve(2 * static_cast<std::size_t>(chosen.size()));
    auto add = [&](Index a, Index b, Index k) {
        arcs.push_back({head[a], k, b});
        head[a] = static_cast<Index>(arcs.size() - 1);
    };
    for (Py_ssize_t j = 0; j < chosen.size(); ++j) {
        const auto rank = chosen.data()[j];
        if (rank < 0 || rank >= ranked.size()) throw py::value_error("Invalid edge rank");
        const auto e = ranked.data()[rank];
        if (e < 0 || e >= u.size()) throw py::value_error("Invalid edge index");
        auto a = u.data()[e], b = v.data()[e];
        if (a < 0 || a >= n || b < 0 || b >= n || a == b)
            throw py::value_error("Invalid forest endpoint");
        add(a, b, rank);
        add(b, a, rank);
    }
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    std::vector<unsigned char> seen(n);
    auto visit = [&](Index a) {
        seen[a] = 1;
        for (Index i = head[a]; i >= 0; i = arcs[i].next) {
            const auto& arc = arcs[i];
            if (!seen[arc.dest]) heap.emplace(arc.rank, arc.dest);
        }
    };
    Index size = 0;
    for (Index i = 0; i < n; ++i) {
        if (seen[i] || head[i] < 0) continue;
        visit(i);
        while (!heap.empty()) {
            auto entry = heap.top();
            heap.pop();
            if (seen[entry.second]) continue;
            if (size >= chosen.size()) throw py::value_error("Invalid forest size");
            out[size++] = ranked.data()[entry.first];
            visit(entry.second);
        }
    }
    if (size != chosen.size()) throw py::value_error("Expected an acyclic forest");
    return output;
}

// Clone ordinary adjacency dicts with their insertion order. Private shallow
// copies keep strong references to each row while new owner-bound edge
// mappings are being allocated. Changing a value does not change key order.
py::object copy_rows(const py::dict& source) {
    if (!PyDict_CheckExact(source.ptr())) return py::none();
    auto rows = py::reinterpret_steal<py::object>(PyDict_Copy(source.ptr()));
    if (!rows) throw py::error_already_set();
    Py_ssize_t pos = 0;
    PyObject *u, *row, *v, *data;
    while (PyDict_Next(rows.ptr(), &pos, &u, &row)) {
        if (!simple_key(u) || !PyDict_CheckExact(row)) return py::none();
        auto copied = py::reinterpret_steal<py::object>(PyDict_Copy(row));
        if (!copied) throw py::error_already_set();
        Py_ssize_t offset = 0;
        while (PyDict_Next(copied.ptr(), &offset, &v, &data))
            if (!simple_key(v)) return py::none();
        if (PyDict_SetItem(rows.ptr(), u, copied.ptr()) < 0) throw py::error_already_set();
    }
    return rows;
}

// Copy only the induced rows. Validate the private set of primitive keys
// before doing any membership tests. Each output row owns its entries
// before the edge factories run, just as for a full graph copy.
py::object selected_rows(const py::dict& source, const py::object& keys, bool relabel) {
    if (!PyDict_CheckExact(source.ptr())) return py::none();
    py::dict result;
    Py_ssize_t pos = 0;
    PyObject *u, *mapped, *v, *data;
    while (PyDict_Next(keys.ptr(), &pos, &u, &mapped)) {
        py::dict row;
        auto* raw = PyDict_GetItemWithError(source.ptr(), u);
        if (!raw) {
            if (PyErr_Occurred()) throw py::error_already_set();
            return py::none();
        }
        if (!PyDict_CheckExact(raw)) return py::none();
        auto original = py::reinterpret_borrow<py::object>(raw);
        // Small induced graphs may contain a hub. If at most one
        // selected key is present its insertion order is unambiguous.
        if (PyDict_Size(raw) / 12 > PyDict_Size(keys.ptr())) {
            Py_ssize_t at = 0;
            PyObject *key, *next;
            bool many = false;
            while (PyDict_Next(keys.ptr(), &at, &key, &next)) {
                auto* value = PyDict_GetItemWithError(raw, key);
                if (!value) {
                    if (PyErr_Occurred()) throw py::error_already_set();
                    continue;
                }
                if (PyDict_Size(row.ptr())) {
                    many = true;
                    break;
                }
                if (PyDict_SetItem(row.ptr(), relabel ? next : key, value) < 0)
                    throw py::error_already_set();
            }
            if (!many) {
                if (PyDict_SetItem(result.ptr(), relabel ? mapped : u, row.ptr()) < 0)
                    throw py::error_already_set();
                continue;
            }
            PyDict_Clear(row.ptr());
        }
        Py_ssize_t offset = 0;
        while (PyDict_Next(original.ptr(), &offset, &v, &data)) {
            if (!simple_key(v)) return py::none();
            auto* label = PyDict_GetItemWithError(keys.ptr(), v);
            if (!label) {
                if (PyErr_Occurred()) throw py::error_already_set();
                continue;
            }
            if (PyDict_SetItem(row.ptr(), relabel ? label : v, data) < 0)
                throw py::error_already_set();
        }
        if (PyDict_SetItem(result.ptr(), relabel ? mapped : u, row.ptr()) < 0)
            throw py::error_already_set();
    }
    if (PyDict_Size(result.ptr()) != PyDict_Size(keys.ptr())) return py::none();
    return result;
}

py::object bind_edge_rows(const py::object& adj, const py::object& incoming, bool directed,
                          const py::object& attr_type, const py::object& factory,
                          const BoundAttributes* bound = nullptr) {
    if (!bound) bound = bound_attributes(factory);
    if (incoming.is_none()) return py::none();
    py::set visited;
    Py_ssize_t pos = 0;
    PyObject *u, *row, *v, *attrs;
    while (PyDict_Next(adj.ptr(), &pos, &u, &row)) {
        Py_ssize_t offset = 0;
        while (PyDict_Next(row, &offset, &v, &attrs)) {
            if (!directed) {
                int seen = PySet_Contains(visited.ptr(), v);
                if (seen < 0) throw py::error_already_set();
                if (seen) continue;
            }
            if (!PyDict_Check(attrs) ||
                reinterpret_cast<PyObject*>(Py_TYPE(attrs)) != attr_type.ptr()) return py::none();
            auto* back = PyDict_GetItemWithError(incoming.ptr(), v);
            if (!back || PyDict_GetItemWithError(back, u) != attrs) {
                if (PyErr_Occurred()) throw py::error_already_set();
                return py::none();
            }
            auto owned = bound ? bound->create() : py::reinterpret_steal<py::object>(
                PyObject_CallObject(factory.ptr(), nullptr));
            if (!owned) throw py::error_already_set();
            if (!PyDict_Check(owned.ptr()) || owned.ptr() == attrs)
                throw py::type_error("Expected a new edge dictionary");
            if ((PyDict_Size(attrs) && PyDict_Update(owned.ptr(), attrs) < 0) ||
                PyDict_SetItem(row, v, owned.ptr()) < 0 ||
                PyDict_SetItem(back, u, owned.ptr()) < 0)
                throw py::error_already_set();
        }
        if (!directed && PySet_Add(visited.ptr(), u) < 0) throw py::error_already_set();
    }
    return py::make_tuple(adj, directed ? incoming : py::none());
}

py::object clone_edges(const py::dict& source, const py::object& pred,
                       const py::object& attr_type, const py::object& factory) {
    const bool directed = !pred.is_none();
    if (directed && !PyDict_CheckExact(pred.ptr())) return py::none();
    auto adj = copy_rows(source);
    if (adj.is_none()) return py::none();
    auto incoming = directed ? copy_rows(py::reinterpret_borrow<py::dict>(pred)) : adj;
    return bind_edge_rows(adj, incoming, directed, attr_type, factory);
}

py::object mapped_edges(const py::dict& source, const py::object& pred,
                         const py::dict& selection, bool relabel, const py::object& attr_type,
                         const py::object& owner) {
    const bool directed = !pred.is_none();
    if ((directed && !PyDict_CheckExact(pred.ptr())) ||
        !PyDict_CheckExact(selection.ptr())) return py::none();
    auto keys = py::reinterpret_steal<py::object>(PyDict_Copy(selection.ptr()));
    if (!keys) throw py::error_already_set();
    Py_ssize_t pos = 0;
    PyObject *label, *unused;
    while (PyDict_Next(keys.ptr(), &pos, &label, &unused))
        if (!simple_key(label) || (relabel && !simple_key(unused))) return py::none();
    auto adj = selected_rows(source, keys, relabel);
    if (adj.is_none()) return py::none();
    auto incoming = directed
        ? selected_rows(py::reinterpret_borrow<py::dict>(pred), keys, relabel)
        : adj;
    BoundAttributes bound(attr_type, owner);
    return bind_edge_rows(adj, incoming, directed, attr_type, py::none(), &bound);
}

// Materialize a selected forest as owning Python adjacency rows. Input is
// the same edge snapshot used to rank the cuts. No re-lookup in G or Python
// integer/tuple per edge. Build into private objects before publishing them.
template <bool flat>
py::object forest_rows(const py::tuple& labels, const Vector& source, const Vector& target,
                       const py::list& data, const Vector& selected,
                       const py::object& attr_type, const py::object& factory) {
    const auto n = PyTuple_Size(labels.ptr()), m = PyList_Size(data.ptr());
    if (source.ndim() != 1 || target.ndim() != 1 || selected.ndim() != 1 ||
        source.size() != m || target.size() != m || selected.size() > n)
        throw py::value_error("Invalid forest dimensions");
    if ((reinterpret_cast<std::uintptr_t>(source.data()) |
         reinterpret_cast<std::uintptr_t>(target.data()) |
         reinterpret_cast<std::uintptr_t>(selected.data())) % alignof(Index))
        return py::none();
    for (auto label : labels)
        if (!simple_key(label.ptr())) return py::none();

    struct Edge {
        Index left, right;
        py::object attrs;
    };
    // Capture strong references before allocating owner-bound dictionaries.
    // Their factory may run Python, including arbitrary GC callbacks.
    std::vector<Edge> edges;
    edges.reserve(selected.size());
    for (Py_ssize_t i = 0; i < selected.size(); ++i) {
        const Index e = selected.data()[i];
        if (e < 0 || e >= m) throw py::value_error("Invalid edge index");
        const Index u = source.data()[e], v = target.data()[e];
        if (u < 0 || u >= n || v < 0 || v >= n || u == v)
            throw py::value_error("Invalid forest endpoint");
        auto* attrs = PyList_GET_ITEM(data.ptr(), e);
        if (!PyDict_Check(attrs) ||
            reinterpret_cast<PyObject*>(Py_TYPE(attrs)) != attr_type.ptr())
            return py::none();
        edges.push_back({u, v, py::reinterpret_borrow<py::object>(attrs)});
    }
    const auto* bound = bound_attributes(factory);
    auto copy = [&](const py::object& original) {
        auto value = bound ? bound->create() : py::reinterpret_steal<py::object>(
            PyObject_CallObject(factory.ptr(), nullptr));
        if (!value) throw py::error_already_set();
        if (!PyDict_Check(value.ptr()) || value.ptr() == original.ptr())
            throw py::type_error("Expected a new edge dictionary");
        if (PyDict_Update(value.ptr(), original.ptr()) < 0) throw py::error_already_set();
        return value;
    };
    if (flat) {
        // A caller asking for edges can consume the forest without a
        // dictionary per vertex. Keep insertion order for *both* sides
        // separately from the public row-major enumeration order.
        std::vector<Py_ssize_t> offsets(n + 1, 0);
        for (const auto& e : edges) ++offsets[std::min(e.left, e.right) + 1];
        for (Py_ssize_t i = 0; i < n; ++i) offsets[i + 1] += offsets[i];
        // Write into the final private buffer without an aligned temporary.
        constexpr auto width = 3 * sizeof(Index);
        if (edges.size() > PY_SSIZE_T_MAX / width)
            throw py::value_error("Forest order exceeds host address space");
        auto buffer = py::reinterpret_steal<py::bytes>(
            PyBytes_FromStringAndSize(nullptr, edges.size() * width));
        if (!buffer) throw py::error_already_set();
        auto* bytes = PyBytes_AS_STRING(buffer.ptr());
        py::tuple attrs(edges.size());
        Py_ssize_t j = 0;
        for (const auto& e : edges) {
            auto owned = copy(e.attrs);
            const auto u = std::min(e.left, e.right), v = std::max(e.left, e.right);
            PyTuple_SET_ITEM(attrs.ptr(), j, owned.release().ptr());
            const Index record[] = {u, v, offsets[u]++};
            std::memcpy(bytes + j * width, record, width);
            ++j;
        }
        return py::make_tuple(labels, buffer, attrs);
    }
    py::dict nodes, adj;
    std::vector<py::dict> rows(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* key = PyTuple_GET_ITEM(labels.ptr(), i);
        if (PyDict_SetItem(nodes.ptr(), key, py::dict().ptr()) < 0 ||
            PyDict_SetItem(adj.ptr(), key, rows[i].ptr()) < 0)
            throw py::error_already_set();
    }
    for (const auto& e : edges) {
        auto owned = copy(e.attrs);
        auto* u = PyTuple_GET_ITEM(labels.ptr(), e.left);
        auto* v = PyTuple_GET_ITEM(labels.ptr(), e.right);
        if (PyDict_SetItem(rows[e.left].ptr(), v, owned.ptr()) < 0 ||
            PyDict_SetItem(rows[e.right].ptr(), u, owned.ptr()) < 0)
            throw py::error_already_set();
    }
    return py::make_tuple(nodes, adj);
}

// Node edits need not change the topology generation. Never invoke a
// mapping hook here or reject an already packed forest on its account.
bool empty_node_attrs(py::handle nodes) {
    if (!PyDict_CheckExact(nodes.ptr())) return false;
    Py_ssize_t pos = 0;
    PyObject *key, *attrs;
    while (PyDict_Next(nodes.ptr(), &pos, &key, &attrs))
        if (!PyDict_CheckExact(attrs) || PyDict_GET_SIZE(attrs)) return false;
    return true;
}

py::dict forest_nodes(const py::tuple& labels) {
    py::dict nodes;
    for (auto label : labels) {
        if (!simple_key(label.ptr())) throw py::value_error("Unexpected forest node");
        if (PyDict_SetItem(nodes.ptr(), label.ptr(), py::dict().ptr()) < 0)
            throw py::error_already_set();
    }
    return nodes;
}

// The immutable byte buffer has no Python references. Attributes remain in
// a Python tuple so cyclic garbage and changes through G.edges stay visible.
py::object unpack_forest(const py::tuple& labels, const py::bytes& indices,
                         const py::tuple& attrs, bool as_list, bool with_nodes) {
    const auto n = PyTuple_Size(labels.ptr()), m = PyTuple_Size(attrs.ptr());
    if (m > n || m > PY_SSIZE_T_MAX / 3 / Py_ssize_t(sizeof(Index)) ||
        PyBytes_Size(indices.ptr()) != 3 * m * Py_ssize_t(sizeof(Index)))
        throw py::value_error("Invalid forest data");
    const auto* bytes = PyBytes_AsString(indices.ptr());
    if (!bytes) throw py::error_already_set();
    py::list ordered(as_list ? m : 0);
    std::vector<unsigned char> used(as_list ? 0 : m, 0);
    py::dict nodes, adj;
    std::vector<py::dict> rows(as_list ? 0 : n);
    if (!as_list) {
        for (Py_ssize_t i = 0; i < n; ++i) {
            auto* key = PyTuple_GET_ITEM(labels.ptr(), i);
            if (!simple_key(key)) throw py::value_error("Unexpected forest node");
            if ((with_nodes && PyDict_SetItem(nodes.ptr(), key, py::dict().ptr()) < 0) ||
                PyDict_SetItem(adj.ptr(), key, rows[i].ptr()) < 0)
                throw py::error_already_set();
        }
    }
    for (Py_ssize_t i = 0; i < m; ++i) {
        Index row[3];
        std::memcpy(row, bytes + i * sizeof(row), sizeof(row));
        auto* data = PyTuple_GET_ITEM(attrs.ptr(), i);
        if (row[0] < 0 || row[1] >= n || row[0] >= row[1] || !PyDict_Check(data))
            throw py::value_error("Invalid forest record");
        auto* u = PyTuple_GET_ITEM(labels.ptr(), row[0]);
        auto* v = PyTuple_GET_ITEM(labels.ptr(), row[1]);
        if (row[2] < 0 || row[2] >= m ||
            (as_list ? PyList_GET_ITEM(ordered.ptr(), row[2]) != nullptr : used[row[2]] != 0))
            throw py::value_error("Invalid forest order");
        if (as_list) {
            auto* item = PyTuple_Pack(3, u, v, data);
            if (!item) throw py::error_already_set();
            PyList_SET_ITEM(ordered.ptr(), row[2], item);
        } else {
            used[row[2]] = 1;
            if (PyDict_SetItem(rows[row[0]].ptr(), v, data) < 0 ||
                PyDict_SetItem(rows[row[1]].ptr(), u, data) < 0)
                throw py::error_already_set();
        }
    }
    if (as_list) return ordered;
    return py::make_tuple(nodes, adj);
}

void prefetch_index(const Offset* value) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(value, 0, 1);
#else
    (void)value;
#endif
}

// A sufficient subgraph for weak connectivity. Copy at most two real arcs
// per row. Empty rows or unsupported layouts defer to the general algorithm.
// This is only a candidate, the GPU must still prove connectivity.
py::object first_neighbors(const py::array& row, const py::array& col) {
    if (!int_offsets(row) || !int_offsets(col) || row.size() <= 1 ||
        row.size() - 1 > std::numeric_limits<Offset>::max() ||
        col.size() > std::numeric_limits<Offset>::max() ||
        row.size() - 1 > std::numeric_limits<Py_ssize_t>::max() / 2)
        return py::none();
    const auto n = row.size() - 1;
    const auto m = col.size();
    const auto* ptr = static_cast<const Offset*>(row.data());
    const auto* src = static_cast<const Offset*>(col.data());
    if (ptr[0] || ptr[n] != m || m < n) return py::none();
    py::array_t<Offset> pairs(2 * n);
    auto* out = pairs.mutable_data();
    unsigned invalid = 0;
    {
        py::gil_scoped_release release;
#if EASYGRAPH_USE_OPENMP
        const auto workers = copy_workers(n, 1 << 18);
#pragma omp parallel for num_threads(workers) if(workers > 1) reduction(|:invalid)
#endif
        for (Py_ssize_t i = 0; i < n; ++i) {
            const auto first = ptr[i], end = ptr[i+1];
            if (first < 0 || first >= end || end > m) {
                invalid = 1;
                continue;
            }
            // On high-degree inputs successive row starts rarely share a line.
            if (i < n - 64) {
                const auto next = ptr[i+64];
                if (next >= 0 && next < m) prefetch_index(src + next);
            }
            const auto a = src[first];
            const auto b = end - first > 1 ? src[first+1] : -1;
            invalid |= a < 0 || a >= n || (end - first > 1 && (b < 0 || b >= n));
            out[2*i] = a;
            out[2*i+1] = b;
        }
    }
    if (invalid) return py::none();
    return std::move(pairs);
}

// Map validated endpoints to edge positions. Workers only read ordinary
// arrays, never Python objects. Missing arcs return -1 for the caller.
void locate_edges(const Offset* offsets, const Offset* columns, Offset m, Offset* positions,
                  const Offset* targets, Py_ssize_t count) {
    constexpr int block = 64;
#if EASYGRAPH_USE_OPENMP
    const int threads = copy_workers(count, 4096);
#endif
    const auto groups = (count + block - 1) / block;
#if EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(threads) if (threads > 1)
#endif
    for (Py_ssize_t group = 0; group < groups; group++) {
        const auto start = group * block;
        const int width = int(std::min<Py_ssize_t>(count - start, block));
        auto* keys = targets + start;
        auto* rows = positions + start;
        std::array<Offset, block> lo, hi;
        for (int j = 0; j < width; ++j) prefetch_index(offsets + rows[j]);
        for (int j = 0; j < width; ++j) {
            Offset i = rows[j];
            const auto a = offsets[i], b = offsets[i + 1];
            if (a < 0 || a >= b || b > m) {
                lo[j] = hi[j] = -1;
                continue;
            }
            lo[j] = a;
            hi[j] = b - 1;
            prefetch_index(columns + a + (b - 1 - a) / 2);
        }
        // Advance independent lower bounds together, so a cold cache line
        // for one row can arrive while another row makes progress.
        for (int k = 0; k < 8; ++k) {
            bool any = false;
            for (int j = 0; j < width; ++j) {
                if (hi[j] - lo[j] < 8) continue;
                const auto mid = lo[j] + (hi[j] - lo[j]) / 2;
                if (columns[mid] < keys[j])
                    lo[j] = mid + 1;
                else
                    hi[j] = mid;
                prefetch_index(columns + lo[j] + (hi[j] - lo[j]) / 2);
                any = true;
            }
            if (!any) break;
        }
        for (int j = 0; j < width; ++j) {
            if (lo[j] < 0) {
                rows[j] = -1;
                continue;
            }
            const auto* end = columns + hi[j] + 1;
            const auto* it = std::lower_bound(columns + lo[j], end, keys[j]);
            rows[j] = (it == end || *it != keys[j]) ? -1 : Offset(it - columns);
        }
    }
}

// A matrix and a record sequence both enter the same checked lookup.
// The column type is an integer: no conversion of floating vertex IDs.
template<class T, class Emit>
bool emit_integer_edits(const py::array& batch, std::uint64_t n,
                        std::uint64_t limit, Emit emit) {
    if (!py::array_t<T>::check_(batch) ||
        reinterpret_cast<std::uintptr_t>(batch.data()) % alignof(T))
        return false;
    const auto* p = static_cast<const T*>(batch.data());
    for (Py_ssize_t i = 0; i < batch.shape(0); ++i, p += 3) {
        // Negative signed values fail these unsigned bounds as well.
        if (static_cast<std::uint64_t>(p[0]) >= n ||
            static_cast<std::uint64_t>(p[1]) >= n ||
            static_cast<std::uint64_t>(p[2]) > limit) return false;
        emit(static_cast<Offset>(p[0]), static_cast<Offset>(p[1]),
             static_cast<double>(p[2]));
    }
    return true;
}

template<class Emit>
bool emit_matrix_edits(const py::array& a, Index n, Index limit, Emit emit) {
    // Dispatch on the actual native dtype, including the narrow integer cases.
    switch (a.itemsize()) {
    case 1: return emit_integer_edits<std::int8_t>(a, n, limit, emit) ||
                   emit_integer_edits<std::uint8_t>(a, n, limit, emit);
    case 2: return emit_integer_edits<std::int16_t>(a, n, limit, emit) ||
                   emit_integer_edits<std::uint16_t>(a, n, limit, emit);
    case 4: return emit_integer_edits<std::int32_t>(a, n, limit, emit) ||
                   emit_integer_edits<std::uint32_t>(a, n, limit, emit);
    case 8: return emit_integer_edits<std::int64_t>(a, n, limit, emit) ||
                   emit_integer_edits<std::uint64_t>(a, n, limit, emit);
    default: return false;
    }
}

// A floating cost must never force integer vertex IDs through a float matrix.
// Accept only the exact native record layout. Unaligned records are legal.
bool cost_records(const py::array& a) {
    if (a.ndim() != 1 || a.itemsize() != 16) return false;
    py::list fields;
    fields.append(py::make_tuple("source", py::dtype::of<Offset>()));
    fields.append(py::make_tuple("target", py::dtype::of<Offset>()));
    fields.append(py::make_tuple("weight", py::dtype::of<double>()));
    return a.dtype().equal(py::dtype::from_args(fields));
}

// A pure type check for workflow admission, before allocating patch storage.
// Exact types exclude bool, subclasses and user-defined conversions. Leave
// malformed or mixed rows to Python for the original error and iterator order.
bool plain_edits(py::handle batch) {
    if (!basic_sequence(batch.ptr())) return false;
    const auto count = PySequence_Fast_GET_SIZE(batch.ptr());
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* row = PySequence_Fast_GET_ITEM(batch.ptr(), i);
        if (!basic_sequence(row) || PySequence_Fast_GET_SIZE(row) != 3) return false;
        auto* fields = PySequence_Fast_ITEMS(row);
        if (!PyLong_CheckExact(fields[0]) || !PyLong_CheckExact(fields[1]) ||
            !(PyLong_CheckExact(fields[2]) || PyFloat_CheckExact(fields[2]))) return false;
    }
    return true;
}

// Coalesce a whole batch before publishing a mutation. A reverse assignment
// follows its forward edge immediately, preserving the order of the original
// undirected update even when a later row reverses that edge.
py::object patch(const py::array& row, const py::array& col, py::object batch,
                 bool mirror) {
    if (!int_offsets(row) || !int_offsets(col) ||
        row.size() < 2 || row.size() - 1 > std::numeric_limits<Offset>::max() ||
        col.size() == 0 || col.size() > std::numeric_limits<Offset>::max())
        return py::none();
    const auto n = row.size() - 1;
    const auto limit = (Index(1) << 53) / n;
    const auto* offsets = static_cast<const Offset*>(row.data());
    const auto* columns = static_cast<const Offset*>(col.data());
    const bool matrix = py::isinstance<py::array>(batch);
    Py_ssize_t rows;
    if (matrix) {
        const auto a = py::reinterpret_borrow<py::array>(batch);
        if (!(a.flags() & py::array::c_style) ||
            !((a.ndim() == 2 && a.shape(1) == 3) || cost_records(a)))
            return py::none();
        rows = a.shape(0);
    } else {
        if (!basic_sequence(batch.ptr())) return py::none();
        rows = PySequence_Fast_GET_SIZE(batch.ptr());
    }
    const auto stride = mirror ? 2 : 1;
    if (rows <= 0 || rows > std::numeric_limits<Offset>::max() / (2 * stride))
        return py::none();
    const auto allocation = rows * stride;
    py::array_t<Offset> positions(allocation);
    py::array_t<double> values(allocation);
    auto* pos = positions.mutable_data();
    auto* out = values.mutable_data();
    std::vector<Offset> targets(allocation);
    Py_ssize_t count = 0;
    const auto append = [&](Offset u, Offset v, double value) {
        pos[count] = u;
        targets[count] = v;
        out[count++] = value;
    };
    const auto emit = [&](Offset u, Offset v, double value) {
        append(u, v, value);
        if (mirror && u != v) append(v, u, value);
    };
    if (matrix) {
        const auto a = py::reinterpret_borrow<py::array>(batch);
        if (a.ndim() == 1) {
            const auto* p = static_cast<const unsigned char*>(a.data());
            for (Py_ssize_t i = 0; i < rows; ++i, p += 16) {
                Offset u, v;
                double value;
                std::memcpy(&u, p, 4);
                std::memcpy(&v, p + 4, 4);
                std::memcpy(&value, p + 8, 8);
                if (u < 0 || u >= n || v < 0 || v >= n ||
                    !std::isfinite(value) || value < 0) return py::none();
                emit(u, v, value);
            }
        } else if (!emit_matrix_edits(a, n, limit, emit)) {
            return py::none();
        }
    } else {
        IntegerTypes types;
        for (Py_ssize_t i = 0; i < rows; ++i) {
            auto* item = PySequence_Fast_GET_ITEM(batch.ptr(), i);
            if (!basic_sequence(item) || PySequence_Fast_GET_SIZE(item) != 3)
                return py::none();
            auto* fields = PySequence_Fast_ITEMS(item);
            Index u, v, w;
            if (!types.number(fields[0], n - 1, u) || !types.number(fields[1], n - 1, v))
                return py::none();
            double value;
            if (PyFloat_CheckExact(fields[2])) {
                value = PyFloat_AS_DOUBLE(fields[2]);
            } else if (types.number(fields[2], limit, w)) {
                value = static_cast<double>(w);
            } else if (types.real(fields[2])) {
                value = PyFloat_AsDouble(fields[2]);
                if (PyErr_Occurred()) throw py::error_already_set();
            } else {
                return py::none();
            }
            if (!std::isfinite(value) || value < 0) return py::none();
            emit(static_cast<Offset>(u), static_cast<Offset>(v), value);
        }
    }
    locate_edges(offsets, columns, static_cast<Offset>(col.size()), pos, targets.data(), count);
    // Reuse the temporary endpoint buffer as a half-full hash table.
    // Positions keep first-seen order. Repeated edits take the last value.
    const auto capacity = static_cast<std::size_t>(std::min(count, col.size()));
    std::size_t size = 1;
    unsigned shift = 32;
    while (size < 2 * capacity) {
        size *= 2;
        --shift;
    }
    targets.assign(size, -1);
    auto& records = targets;
    Py_ssize_t used = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        const Offset index = pos[i];
        if (index < 0) return py::none();
        std::size_t h = (std::uint32_t(index) * 2654435769u) >> shift;
        // Fall back to the ordinary mapping on pathological collisions.
        unsigned probes = 0;
        while (records[h] >= 0 && pos[records[h]] != index) {
            if (++probes > 128) return py::none();
            h = (h + 1) & (size - 1);
        }
        if (records[h] < 0) {
            records[h] = Offset(used);
            pos[used++] = index;
        }
        out[records[h]] = out[i];
    }
    if (used != allocation) {
        positions.resize({used});
        values.resize({used});
    }
    return py::make_tuple(positions, values);
}

// Visit the same incident edges in the same order as the Python graph.
// Decline custom labels and rows: their equality and mapping protocol may
// execute application code, for which the original iterator is authoritative.
template <class Visitor>
bool walk_edges(const py::dict& adjacency, bool directed, Visitor emit) {
    if (!PyDict_CheckExact(adjacency.ptr())) return false;
    PyObject *u, *v, *row, *data;
    Py_ssize_t pos = 0;
    py::set visited;
    while (PyDict_Next(adjacency.ptr(), &pos, &u, &row)) {
        if (!simple_key(u) || !PyDict_CheckExact(row)) return false;
        Py_ssize_t offset = 0;
        while (PyDict_Next(row, &offset, &v, &data)) {
            if (!simple_key(v)) return false;
            if (!directed) {
                const int seen = PySet_Contains(visited.ptr(), v);
                if (seen < 0) throw py::error_already_set();
                if (seen) continue;
            }
            if (!emit(u, v, data)) return false;
        }
        if (!directed && PySet_Add(visited.ptr(), u) < 0)
            throw py::error_already_set();
    }
    return true;
}

// A target may be settled before the invalid edge is reached. Check
// every row without building a second graph or a dense weight vector.
py::object path_weight_flags(const py::dict& adjacency, const py::str& key,
                             const py::object& standard_type) {
    if (!PyUnicode_CheckExact(key.ptr())) return py::none();
    ScalarTypes types;
    bool unit = true, nonnegative = true, bytes = true;
    const bool ok = walk_edges(adjacency, true, [&](PyObject*, PyObject*, PyObject* attrs) {
        double x;
        if (!scalar_weight(attrs, key.ptr(), standard_type.ptr(), types, Index(1) << 53, x, &bytes))
            return false;
        if (!std::isfinite(x))
            throw py::value_error("Dijkstra requires finite nonnegative weights. BellmanFord requires finite weights.");
        if (x < 0) nonnegative = false;
        if (x < 0 || x > 255) bytes = false;
        if (x != 1.) unit = false;
        return true;
    });
    if (!ok) return py::none();
    return py::make_tuple(unit, nonnegative, bytes);
}

py::object edge_list(const py::dict& adjacency, bool directed) {
    py::list entries;
    const bool ok = walk_edges(adjacency, directed, [&](PyObject* u, PyObject* v, PyObject* data) {
        auto item = py::reinterpret_steal<py::object>(PyTuple_Pack(3, u, v, data));
        if (!item || PyList_Append(entries.ptr(), item.ptr()) < 0)
            throw py::error_already_set();
        return true;
    });
    if (!ok) return py::none();
    return std::move(entries);
}

PyObject* optional_value(PyObject* mapping, PyObject* key, PyObject* fallback) {
    auto* value = PyDict_GetItemWithError(mapping, key);
    if (!value && PyErr_Occurred()) throw py::error_already_set();
    return value ? value : fallback;
}

void accumulate(PyObject* output, PyObject* key, PyObject* value) {
    auto* previous = optional_value(output, key, nullptr);
    py::object sum;
    if (previous) {
        sum = py::reinterpret_steal<py::object>(PyNumber_Add(previous, value));
        if (!sum) throw py::error_already_set();
        value = sum.ptr();
    }
    if (PyDict_SetItem(output, key, value) < 0) throw py::error_already_set();
}

// Keep arbitrary-size Python integers and the historical order of FP additions.
// Incoming and outgoing sums are combined only after scanning all arcs.
py::object weighted_degree(const py::dict& nodes, const py::dict& adjacency,
                           py::object key, py::object standard_type,
                           bool directed, bool incoming, bool outgoing) {
    if (!PyDict_CheckExact(nodes.ptr()) || !PyUnicode_CheckExact(key.ptr()))
        return py::none();
    py::dict first, second;
    py::int_ zero(0), unit(1);
    const bool combine = directed && incoming && outgoing;
    const bool ok = walk_edges(adjacency, directed, [&](PyObject* u, PyObject* v, PyObject* data) {
        if (!PyDict_Check(data) || reinterpret_cast<PyObject*>(Py_TYPE(data)) != standard_type.ptr())
            return false;
        auto* price = optional_value(data, key.ptr(), unit.ptr());
        if (!PyFloat_CheckExact(price) && !PyLong_CheckExact(price)) return false;
        if (outgoing) accumulate(first.ptr(), u, price);
        if (incoming) accumulate(combine ? second.ptr() : first.ptr(), v, price);
        return true;
    });
    if (!ok) return py::none();

    py::dict result;
    PyObject *node, *data;
    Py_ssize_t pos = 0;
    while (PyDict_Next(nodes.ptr(), &pos, &node, &data)) {
        if (!simple_key(node)) return py::none();
        if (combine) {
            auto* out = optional_value(first.ptr(), node, zero.ptr());
            auto* in = optional_value(second.ptr(), node, zero.ptr());
            auto sum = py::reinterpret_steal<py::object>(PyNumber_Add(out, in));
            if (!sum || PyDict_SetItem(result.ptr(), node, sum.ptr()) < 0)
                throw py::error_already_set();
        } else if (!PyDict_SetDefault(first.ptr(), node, zero.ptr())) {
            throw py::error_already_set();
        }
    }
    if (combine) return std::move(result);
    return std::move(first);
}

// Collect degree moments directly from the adjacency dictionary. Fall back
// to the Python mapping protocol for custom rows or custom node equality.
py::object degree_summary(const py::dict& adjacency, bool directed) {
    if (!PyDict_CheckExact(adjacency.ptr())) return py::none();
    ScalarTypes types;
    const auto limit = std::numeric_limits<Index>::max();
    Index arcs = 0, total = 0, maximum = 0, squares = 0;
    PyObject *u, *row;
    Py_ssize_t pos = 0;
    while (PyDict_Next(adjacency.ptr(), &pos, &u, &row)) {
        if (!PyDict_CheckExact(row) || !types.label(u)) return py::none();
        const Index size = PyDict_Size(row);
        if (size >= limit - total) return py::none();
        const int loop = directed ? 0 : PyDict_Contains(row, u);
        if (loop < 0) throw py::error_already_set();
        const Index degree = size + loop;
        if (degree && degree > (limit - squares) / degree) return py::none();
        squares += degree * degree;
        maximum = std::max(maximum, degree);
        total += degree;
        arcs += size;
    }
    return py::make_tuple(arcs, total, maximum, squares);
}

// Read the immutable CSR offsets once. For m < 2^31, sum(d_i^2) <= m^2
// fits in int64. No length-n degree vector or floating temporary is needed.
py::object row_summary(const py::array& row) {
    if (row.ndim() != 1 || row.size() < 1 ||
        !(row.flags() & py::array::c_style) ||
        !py::array_t<std::int32_t>::check_(row)) return py::none();
    const auto data = row.request();
    const auto* bytes = static_cast<const char*>(data.ptr);
    Index maximum = 0, squares = 0, first = -1;
    std::int32_t start;
    std::memcpy(&start, bytes, sizeof(start));
    if (start != 0) throw py::value_error("CSR offsets must begin at zero");
    for (Py_ssize_t i = 1; i < data.size; ++i) {
        std::int32_t end;
        std::memcpy(&end, bytes + i * sizeof(end), sizeof(end));
        if (end < start) throw py::value_error("Decreasing CSR offsets");
        const Index degree = end - start;
        if (degree && first < 0) first = i - 1;
        squares += degree * degree;
        maximum = std::max(maximum, degree);
        start = end;
    }
    return py::make_tuple(maximum, squares, first);
}

// Locate only the neighbors touched by a small sample. Iterate the node
// dictionary in insertion order, independently of adjacency order. Return
// to Python for custom labels with arbitrary comparison or hashing hooks.
py::object sample_positions(const py::dict& nodes, const py::set& needed) {
    if (!PyDict_CheckExact(nodes.ptr()) || Py_TYPE(needed.ptr()) != &PySet_Type ||
        needed.size() > 16384) return py::none();
    ScalarTypes types;
    for (auto key : needed) if (!types.label(key.ptr())) return py::none();
    PyObject *node, *data;
    Py_ssize_t pos = 0, index = 0;
    py::dict selected;
    while (PyDict_Next(nodes.ptr(), &pos, &node, &data)) {
        if (!types.label(node)) return py::none();
        const int match = PySet_Contains(needed.ptr(), node);
        if (match < 0) throw py::error_already_set();
        if (match) {
            const py::int_ value(index);
            if (PyDict_SetItem(selected.ptr(), node, value.ptr()) < 0)
                throw py::error_already_set();
            if (selected.size() == needed.size()) break;
        }
        ++index;
    }
    return std::move(selected);
}

// Two bounded BFS sweeps for the automatic placement heuristic. Visit order
// is part of the model: the last vertex discovered in the first pass starts
// the second. The edge budget counts revisits as well as tree edges.
py::object probe_distances(const py::array& row, const py::array& col,
                           Index first, Index budget) {
    if (!int_offsets(row) || !int_offsets(col) || row.size() < 2 ||
        budget <= 0 || budget > 16384) return py::none();
    const Index n = row.size() - 1, m = col.size();
    if (n > std::numeric_limits<Offset>::max() ||
        m > std::numeric_limits<Offset>::max()) return py::none();
    const auto* offsets = static_cast<const Offset*>(row.data());
    const auto* neighbors = static_cast<const Offset*>(col.data());
    if (first < 0 || first >= n || offsets[0] || offsets[n] != m)
        throw py::value_error("Invalid compact graph sample");
    // No n-sized scratch or scan of the full graph. At most one new vertex
    // can be enqueued per edge. Keep the hash table less than half full.
    const auto size = static_cast<std::size_t>(std::min(budget, m)) + 1;
    std::size_t slots = 8;
    while (slots <= 2 * size) slots *= 2;
    std::vector<Offset> seen(slots);
    std::vector<Offset> queue(size);
    Index inspected = 0, diameter = 0;
    auto sweep = [&](Offset start, Index stop) -> Offset {
        std::fill(seen.begin(), seen.end(), -1);
        std::size_t tail = 0;
        auto visit = [&](Offset v) {
            if (v < 0 || v >= n) throw py::value_error("Invalid compact graph neighbor");
            auto h = static_cast<std::uint32_t>(v);
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            std::size_t key = h & (slots - 1);
            while (seen[key] != -1) {
                if (seen[key] == v) return;
                key = (key + 1) & (slots - 1);
            }
            // Imported graphs are validated, but this binding can also be
            // called directly with overlapping or otherwise invalid rows.
            if (tail == size) throw py::value_error("Invalid compact graph sample");
            seen[key] = v;
            queue[tail++] = v;
        };
        visit(start);
        Index depth = 0;
        for (std::size_t head = 0; head < tail && inspected < stop;) {
            const auto level = tail;
            for (; head < level && inspected < stop; ++head) {
                const Index v = queue[head], end = offsets[v + 1];
                Index begin = offsets[v];
                if (begin < 0 || begin > end || end > m)
                    throw py::value_error("Invalid compact graph offsets");
                for (; begin < end && inspected < stop; ++begin, ++inspected)
                    visit(neighbors[begin]);
            }
            if (tail > level) diameter = std::max(diameter, ++depth);
        }
        return queue[tail - 1];
    };
    const auto far = sweep(static_cast<Offset>(first), (budget + 1) / 2);
    sweep(far, budget);
    return py::make_tuple(diameter, inspected);
}

// Sample the same sorted offsets as linspace(0, n - 1, count, dtype=int32).
// Use its floating step, including explicit assignment of the last position.
// A row crosses the bisection if one of its two extremes is on the other side.
py::object probe_rows(const py::array& row, const py::array& col, Index budget,
                      double mean) {
    if (!int_offsets(row) || !int_offsets(col) || row.size() < 3 ||
        budget <= 0 || budget > 16384) return py::none();
    const Index n = row.size() - 1, m = col.size();
    if (n > std::numeric_limits<Offset>::max() ||
        m > std::numeric_limits<Offset>::max()) return py::none();
    const auto* offsets = static_cast<const Offset*>(row.data());
    const auto* neighbors = static_cast<const Offset*>(col.data());
    if (offsets[0] || offsets[n] != m)
        throw py::value_error("Invalid compact graph sample");
    const Index count = std::min(n, budget), half = n / 2;
    const double step = count == 1 ? 0.0 : double(n - 1) / (count - 1);
    double remote = 0, sinks = 0, light = 0;
    for (Index i = 0; i < count; ++i) {
        const Index v = i && i == count - 1 ? n - 1 : static_cast<Index>(i * step);
        const Index begin = offsets[v], end = offsets[v + 1];
        if (begin < 0 || begin > end || end > m)
            throw py::value_error("Invalid compact graph offsets");
        light += (end - begin) < mean / 3;
        if (begin == end) {
            ++sinks;
        } else {
            remote += v < half ? neighbors[end - 1] >= half : neighbors[begin] < half;
        }
    }
    return py::make_tuple(remote / count, sinks / count, light / count);
}

// Keep the output owned by Python, including on a second call using the same
// CUDA scratch. No temporary stack of NumPy scalars or lossy byte conversion.
template <typename T, typename Convert>
static py::object result_list_impl(const py::array& values, Convert convert) {
    auto data = values.request();
    py::list result(data.size);
    const auto* bytes = static_cast<const char*>(data.ptr);
    for (Py_ssize_t i = 0; i < data.size; ++i) {
        T value;
        // The CSR and pinned-transfer APIs also accept unaligned views.
        std::memcpy(&value, bytes + i * sizeof(T), sizeof(T));
        PyObject* item = convert(value);
        if (!item) throw py::error_already_set();
        PyList_SET_ITEM(result.ptr(), i, item);
    }
    return std::move(result);
}

static py::object result_list(const py::array& values) {
    if (values.ndim() != 1 || !(values.flags() & py::array::c_style))
        return py::none();
    if (py::array_t<std::int32_t>::check_(values))
        return result_list_impl<std::int32_t>(values, PyLong_FromLong);
    if (py::array_t<std::uint32_t>::check_(values))
        return result_list_impl<std::uint32_t>(values, PyLong_FromUnsignedLong);
    if (py::array_t<double>::check_(values))
        return result_list_impl<double>(values, PyFloat_FromDouble);
    return py::none();
}

// A full unit-cost path query can consume the preceding BFS traversal.
// Its float64 output must outlive, and never alias, the public int32 hops.
py::object unit_path_costs(const py::array& values) {
    if (values.ndim() != 1 || !(values.flags() & py::array::c_style) ||
        !py::array_t<std::int32_t>::check_(values)) return py::none();
    const auto n = values.size();
    const auto* bytes = static_cast<const char*>(values.data());
    py::array_t<double> output(n);
    auto* data = output.mutable_data();
    const double inf = std::numeric_limits<double>::infinity();
#if EASYGRAPH_USE_OPENMP
    const int workers = copy_workers(n);
#endif
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp parallel for simd num_threads(workers) if(workers > 1)
#elif EASYGRAPH_USE_OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1)
#endif
    for (Py_ssize_t i = 0; i < n; ++i) {
        const auto hops = eg_summary::load<std::int32_t>(bytes, i);
        data[i] = hops >= 0 ? static_cast<double>(hops) : inf;
    }
    return std::move(output);
}

// Session.native returns FP64 and +inf. The array workflow promises signed
// int32 with -1 for unreachable nodes. Avoid a bool mask and a FP64 scratch
// vector while leaving both the input and the public Session ABI untouched.
py::object bfs_distances(const py::array& values) {
    if (values.ndim() != 1 || !(values.flags() & py::array::c_style) ||
        !py::array_t<double>::check_(values)) return py::none();
    auto data = values.request();
    const auto* bytes = static_cast<const char*>(data.ptr);
    py::array_t<std::int32_t> output(data.size);
    auto* result = output.mutable_data();
    const auto infinity = std::numeric_limits<double>::infinity();
    std::size_t invalid = 0;
#if EASYGRAPH_USE_OPENMP && defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:invalid)
#endif
    for (Py_ssize_t i = 0; i < data.size; ++i) {
        double value;
        std::memcpy(&value, bytes + i * sizeof(value), sizeof(value));
        const bool valid = value >= 0 && value <= std::numeric_limits<std::int32_t>::max();
        const auto converted = static_cast<std::int32_t>(valid ? value : -1.0);
        invalid += value != infinity && (!valid || converted != value);
        result[i] = converted;
    }
    if (invalid) throw py::value_error("Invalid BFS distance for int32 output");
    return std::move(output);
}

py::object components(const py::tuple& labels, const py::array& ids) {
    if (ids.ndim() != 1 || ids.size() != PyTuple_Size(labels.ptr()) ||
        !(ids.flags() & py::array::c_style) ||
        !py::array_t<std::int32_t>::check_(ids)) return py::none();
    auto data = ids.request();
    const auto* bytes = static_cast<const char*>(data.ptr);
    py::list output;
    std::vector<PyObject*> sets(data.size, nullptr);
    for (Py_ssize_t i = 0; i < data.size; ++i) {
        std::int32_t label;
        std::memcpy(&label, bytes + i * sizeof(label), sizeof(label));
        if (label < 0 || label > i) throw py::value_error("Invalid component root");
        if (label == i) {
            auto group = py::set();
            output.append(group);
            sets[i] = group.ptr();
        }
        if (!sets[label]) throw py::value_error("Missing component root");
        PyObject* key = PyTuple_GET_ITEM(labels.ptr(), i);
        if (!simple_key(key)) return py::none();
        if (PySet_Add(sets[label], key) < 0) throw py::error_already_set();
    }
    return std::move(output);
}
}  // namespace

void bind_graph_views(py::module_& m) {
    m.def("_graph_tuning_block", &easygraph_tuning::block<ScalarTypes>);
    m.def("_graph_teams", &easygraph_teams::teams);
    m.def("_graph_startup", &easygraph_teams::startup);
    m.def("_graph_snapshot", &snapshot<false>);
    m.def("_graph_topology_csr", &snapshot<true>);
    m.def("_graph_weighted_snapshot", &snapshot_impl<true>);
    m.def("_graph_tensor_coo", &tensor_coo);
    m.def("_graph_weights", &weights);
    m.def("_graph_csr", &csr);
    m.def("_graph_result_summary", [](const py::array& values, bool components) {
        return eg_summary::summarize(values, components, copy_workers(values.size()));
    }, py::arg("values").noconvert(), py::arg("components"));
    m.def("_graph_list", &result_list, py::arg("values").noconvert());
    m.def("_graph_values", &values);
    m.def("_graph_path_values", &path_values);
    py::class_<PathRows>(m, "_GraphPathRows")
        .def(py::init<>())
        .def("order", &PathRows::order);
    m.def("_graph_coefficients", &coefficients);
    m.def("_graph_unit_path_costs", &unit_path_costs, py::arg("values").noconvert());
    m.def("_graph_thin_wave", [](const py::array& row, const py::array& col) -> py::object {
        const auto n = row.size() - 1, m = col.size();
        if (int_offsets(row) && int_offsets(col)) {
            return py::bool_(easygraph_wave::narrow(
                static_cast<const Offset*>(row.data()), static_cast<const Offset*>(col.data()), n, m));
        }
        auto wide = [](const py::array& a) {
            return a.ndim() == 1 && (a.flags() & py::array::c_style) &&
                   py::array_t<Index>::check_(a) &&
                   reinterpret_cast<std::uintptr_t>(a.data()) % alignof(Index) == 0;
        };
        if (!wide(row) || !wide(col)) return py::none();
        return py::bool_(easygraph_wave::narrow(
            static_cast<const Index*>(row.data()), static_cast<const Index*>(col.data()), n, m));
    }, py::arg("rows").noconvert(), py::arg("columns").noconvert());
    m.def("_graph_bfs_distances", &bfs_distances);
    m.def("_graph_components", &components);
    m.def("_graph_first_neighbors", &first_neighbors);
    easygraph_staging::bind(m);
    easygraph_edits::bind(m);
    m.def("_graph_read_lines", &easygraph_text::rows);
    m.def("_graph_read_block", &easygraph_text::read_block);
    m.def("_graph_copy_csr", &copy_csr);
    m.def("_graph_file_csr", &file_csr);
    m.def("_graph_ordered_rows", &easygraph_ordered::collect);
    m.def("_graph_table_block", &easygraph_table::block);
    m.def("_graph_numeric_block", &easygraph_table::numeric_block);
    m.def("_graph_table_columns", &easygraph_table::columns);
    m.def("_graph_text_columns", &easygraph_table::text_columns);
    m.def("_graph_text_block", &easygraph_table::text_block);
    m.def("_graph_coo_rows", [](const py::array& a, const py::array& b,
                                Offset n, bool directed, bool last, const py::object& weights) -> py::object {
        if (!int_offsets(a) || !int_offsets(b)) return py::none();
        return easygraph_coo::collect(a, b, n, directed, last, weights,
                                      copy_workers(a.size(), 1 << 15));
    });
    m.def("_graph_mirror_coo", [](const py::array& a, const py::array& b,
                                  Offset n, bool last, const py::object& weights) -> py::object {
        if (!int_offsets(a) || !int_offsets(b)) return py::none();
        return easygraph_coo::collect<true>(a, b, n, false, last, weights,
                                            copy_workers(a.size(), 1 << 15));
    });
    m.def("_graph_relabel", &easygraph_labels::columns);
    m.def("_graph_symmetric_csr", &symmetric_csr);
    m.def("_graph_weak_csr", &weak_csr<false>);
    m.def("_graph_binary_ties", &weak_csr<true>);
    m.def("_graph_byte_ties", &byte_ties);
    m.def("_graph_selected_ties", [](const py::array& row, const py::array& col,
                                     const py::object& weights, const py::array& ids,
                                     bool directed, Offset limit) {
        const auto* data = directed ? nullptr : easygraph_coo::sealed(col);
        const bool checked = data && data->offsets.is(row) && !row.writeable();
        return eg_neighborhood::select(row, col, weights, ids, directed, limit,
                                       copy_workers(col.size()), checked);
    });
    m.def("_graph_core_csr", &core_csr);
    m.def("_graph_clustering_csr", &clustering_csr);
    m.def("_graph_mutual_csr", &numeric_csr<false>);
    py::class_<eg_walk::PathOrder>(m, "_PathOrder")
        .def("apply", &eg_walk::PathOrder::apply);
    py::class_<eg_walk::HostRank, std::shared_ptr<eg_walk::HostRank>>(m, "_HostRank")
        .def("dense", &eg_walk::HostRank::dense);
    py::class_<eg_centrality::Rows, std::shared_ptr<eg_centrality::Rows>>(m, "_CentralityRows")
        .def("weak_labels", &eg_walk::weak_labels)
        .def("strong_labels", &eg_walk::strong_labels)
        .def("distances", &eg_walk::distances)
        .def("distance_rows", &eg_walk::distance_rows)
        .def("path_order", &eg_walk::path_order)
        .def("project_distances", &eg_walk::project_distances)
        .def("ordered_hops", &eg_walk::ordered_hops)
        .def("ordered_lengths_from", &eg_walk::ordered_lengths)
        .def("ordered_lengths", [](const eg_centrality::Rows& view, const py::tuple& labels,
                                   int source, int target) {
            return eg_walk::ordered_lengths(view, labels, source, target, py::none());
        })
        .def("transition", &eg_walk::transition)
        .def("pair", &eg_centrality::Rows::pair, py::arg("sources"), py::arg("normalized"),
             py::arg("endpoints"), py::arg("workers") = 0)
        .def("scores", &eg_centrality::Rows::scores, py::arg("sources"), py::arg("betweenness"),
             py::arg("normalized"), py::arg("endpoints"), py::arg("cutoff") = -1.,
             py::arg("workers") = 0);
    m.def("_graph_native_centrality", &eg_centrality::native);
    m.def("_graph_centrality_view", &numeric_rows<false,true>);
    m.def("_graph_numbered_rows", &numeric_rows<false,true,py::tuple>);
    m.def("_graph_centrality_csr", &numeric_csr<true>);
    m.def("_graph_copy_byte_costs", &copy_byte_costs<false>);
    m.def("_graph_byte_strengths", &byte_strengths);
    m.def("_graph_byte_probabilities", &byte_probabilities);
    m.def("_graph_copy_costs", &copy_costs<false>);
    m.def("_graph_counted_costs", &copy_costs<true>);
    m.def("_graph_file_costs", &copy_byte_costs<true, false>);
    m.def("_graph_plain_edits", &plain_edits);
    m.def("_graph_patch", &patch, py::arg("row"), py::arg("col"), py::arg("batch"),
          py::arg("mirror") = false);
    m.attr("_graph_batch_patch") = m.attr("_graph_patch");
    py::class_<BoundAttributes>(m, "_GraphAttributeFactory")
        .def("create", &BoundAttributes::create)
        .def(py::init<py::object, py::object>());
    m.def("_graph_matrix_prefix", &build_matrix);
    m.def("_graph_build_rows", &build_rows);
    m.def("_graph_build_pairs", &build_pairs);
    m.def("_graph_edit_pairs", &edit_pairs);
    m.def("_graph_stream_rows", &stream_rows);
    m.def("_graph_forest", &forest_rows<false>);
    m.def("_graph_forest_edges", &forest_rows<true>);
    m.def("_graph_empty_node_attrs", &empty_node_attrs);
    m.def("_graph_forest_node_rows", &forest_nodes);
    m.def("_graph_unpack_forest", &unpack_forest, py::arg("labels"), py::arg("indices"),
          py::arg("attrs"), py::arg("as_list"), py::arg("with_nodes") = true);
    m.def("_graph_clone_edges", &clone_edges);
    m.def("_graph_mapped_edges", &mapped_edges);
    m.def("_graph_prim_order", &prim_order);
    py::class_<eg_rank::Transition, std::shared_ptr<eg_rank::Transition>>(m, "_RankView")
        .def("scores", &rank_scores<false>)
        .def("strict_scores", &rank_scores<true>);
    m.def("_graph_rank_view", &numeric_rows<false>, py::arg("adjacency"),
          py::arg("index"), py::arg("key"), py::arg("attr_type"), py::arg("directed") = false);
    py::class_<eg_ego::PythonRows, std::shared_ptr<eg_ego::PythonRows>>(m, "_MutualRows")
        .def("columns", &eg_ego::PythonRows::columns)
        .def("scores", &eg_ego::PythonRows::scores, py::arg("names"), py::arg("selection"),
             py::arg("workers") = 1);
    m.def("_graph_mutual_view", &numeric_rows<true>);
    m.def("_graph_native_rank", &eg_rank::native);
    m.def("_graph_row_summary", &row_summary);
    m.def("_graph_probe_distances", &probe_distances);
    m.def("_graph_probe_rows", &probe_rows);
    m.def("_graph_sample_positions", &sample_positions);
    m.def("_graph_degree_summary", &degree_summary);
    m.def("_graph_weighted_degree", &weighted_degree);
    m.def("_graph_edges", &edge_list);
    m.def("_graph_path_weight_flags", &path_weight_flags);
}
