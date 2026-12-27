#pragma once

#include "directed_graph.h"
#include "mutation.h"
#include "native_attributes.h"

namespace native_views {

// Walk the native rows directly. The unordered map already suppresses
// parallel arcs. With reciprocal rows, keep the first orientation visited.
template <typename Emit>
inline void visit(const Graph& graph, bool directed, Emit emit) {
    std::vector<unsigned char> done(directed ? 0 : graph.node.size() + 1);
    for (const auto& row : graph.adj) {
        const node_t u = row.first;
        for (const auto& edge : row.second)
            if (directed || !done[edge.first]) emit(u, edge.first, edge.second);
        if (!directed) done[u] = 1;
    }
}

inline py::object edges(Graph& graph, bool directed) {
    // Results are independent lists of immutable endpoint tuples. Reuse the
    // tuples on repeated inspection without retaining an unbounded edge list.
    auto copy = [](py::handle items) {
        auto* data = PyList_GetSlice(items.ptr(), 0, PyList_Size(items.ptr()));
        if (!data) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(data);
    };
    if (graph.edge_cache) return copy(py::object(graph.edge_cache));
    return build_view(graph, [&](AttributeFactory& factory) {
        py::list result;
        size_t fields = 0;
        const auto adj = graph.dirty_adj ? py::object() : graph.adj_cache;
        std::vector<py::object> labels(graph.node.size() + 1);
        for (size_t i = 1; i < labels.size(); ++i)
            labels[i] = graph.id_to_node[py::int_(i)];
        visit(graph, directed, [&](node_t u, node_t v, const edge_attr_dict_factory& attrs) {
            fields += attrs.size();
            const auto& a = labels[u];
            const auto& b = labels[v];
            const auto data = adj ? adj[a][b].cast<py::object>() : factory.make(attrs, a, b);
            auto item = py::reinterpret_steal<py::object>(PyTuple_Pack(3, a.ptr(), b.ptr(), data.ptr()));
            if (!item || PyList_Append(result.ptr(), item.ptr()) < 0)
                throw py::error_already_set();
            factory.check();
        });
        if (result.size() <= (1U << 17) && fields <= (1U << 19)) {
            auto cached = copy(result);
            factory.check();
            graph.edge_cache = std::move(cached);
        }
        return result;
    });
}

struct Total {
    std::int64_t count = 0;
    weight_t sum = 0;
    bool has_weight = false;

    void accumulate(const adj_attr_dict_factory& row, node_t loop,
                    const std::string* name) {
        if (!name) {
            count += row.size();
            if (loop) count += row.count(loop);
            return;
        }
        for (const auto& edge : row) {
            const auto found = edge.second.find(*name);
            has_weight |= found != edge.second.end();
            const auto w = found == edge.second.end() ? 1. : found->second;
            sum += w;
            if (edge.first == loop) sum += w;
        }
    }
};

// Undirected loops contribute twice to degree and once to size. Directed
// loops occur once in adj and once in pred. Keep unweighted counts integral
// even when a single graph has more than INT_MAX stored arcs.
inline py::object degree(Graph& graph, const py::object& weight,
                         const adj_dict_factory* outgoing,
                         const adj_dict_factory* incoming, bool directed) {
    py::dict result;
    const auto key = weight.is_none() ? std::string{} : weight_to_string(weight);
    const auto* selected = weight.is_none() ? nullptr : &key;
    for (size_t i = 1; i <= graph.node.size(); ++i) {
        const node_t u = static_cast<node_t>(i);
        Total total;
        if (outgoing) total.accumulate(outgoing->at(u), directed ? 0 : u, selected);
        if (incoming) total.accumulate(incoming->at(u), 0, selected);
        result[graph.id_to_node[py::int_(u)]] =
            total.has_weight ? py::cast(total.sum)
                             : py::cast(selected ? static_cast<std::int64_t>(total.sum)
                                                 : total.count);
    }
    return result;
}

inline py::object size(Graph& graph, const py::object& weight, bool directed) {
    const auto key = weight.is_none() ? std::string{} : weight_to_string(weight);
    const auto* selected = weight.is_none() ? nullptr : &key;
    Total total;
    for (const auto& row : graph.adj)
        total.accumulate(row.second, directed ? 0 : row.first, selected);
    const int divisor = directed ? 1 : 2;
    return selected ? py::cast(total.sum / divisor) : py::cast(total.count / divisor);
}

// Constructors can prepopulate the result or retain a reference to it.
// Swap only complete topology into that instance, keeping its metadata and
// releasing the former labels after all caches have been retired.
inline void publish_topology(Graph& out, DiGraph& built) {
    graph_mutation::IndexEdit edit(out);
    std::swap(out.node_to_id, built.node_to_id);
    std::swap(out.id_to_node, built.id_to_node);
    out.id = built.id;
    out.node.swap(built.node);
    out.adj.swap(built.adj);
    if (auto* directed = dynamic_cast<DiGraph*>(&out)) directed->pred.swap(built.pred);
    out.drop_cache();
}

// Work proportional to the requested rows. Do not build a Python adjacency
// of the whole graph or repeatedly scan the node list for membership.
template <bool directed>
py::object induced(py::object self, const py::iterable& labels, py::object strict) {
    auto& graph = self.cast<Graph&>();
    auto result = self.attr("__class__")();
    auto& out = result.cast<Graph&>();
    out.require_mutable();
    out.graph.attr("update")(graph.graph);
    DiGraph sub;
    auto* pred = directed ? &sub.pred : nullptr;
    std::unordered_map<node_t, node_t> ids;
    auto select = py::module_::import("easygraph.functions._node_checks").attr("selected_nodes");
    auto chosen = select(graph.editing_index > 0 ? self : graph.node_to_id, labels, strict).cast<py::dict>();
    ids.reserve(chosen.size());
    graph_mutation::Generation before(graph);
    for (auto item : chosen) {
        const auto label = py::reinterpret_borrow<py::object>(item.first);
        const auto next = graph_mutation::node(sub, label, pred);
        const auto id = graph_mutation::lookup_id(graph, label);
        if (!id) throw std::runtime_error("Graph changed during node selection");
        before.check();
        sub.node.at(next) = graph.node.at(id);
        ids.emplace(id, next);
    }
    for (const auto& from : ids) {
        auto& row = sub.adj.at(from.second);
        for (const auto& edge : graph.adj.at(from.first)) {
            auto to = ids.find(edge.first);
            if (to == ids.end()) continue;
            row.emplace(to->second, edge.second);
            if (pred) pred->at(to->second).emplace(from.second, edge.second);
        }
    }
    publish_topology(out, sub);
    return result;
}

// Construct privately in one pass over the rows. If a user-defined label,
// mapping, converter or numeric type is involved, defer to the public methods.
// Reading only builtin keys and numbers avoids Python callbacks during traversal.
inline bool plain_attributes(PyObject* mapping, node_attr_dict_factory& result) {
    if (!PyDict_Check(mapping)) return false;
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(mapping, &pos, &key, &value)) {
        if (!PyUnicode_CheckExact(key)) return false;
        Py_ssize_t length = 0;
        const char* raw = PyUnicode_AsUTF8AndSize(key, &length);
        if (!raw) throw py::error_already_set();
        double x;
        if (PyFloat_CheckExact(value)) x = PyFloat_AS_DOUBLE(value);
        else if (PyLong_CheckExact(value) || PyBool_Check(value)) {
            x = PyLong_AsDouble(value);
            if (PyErr_Occurred()) throw py::error_already_set();
        } else return false;
        result.emplace(std::string(raw, length), x);
    }
    return true;
}

inline py::object from_python(py::object factory, const py::dict& nodes, const py::dict& rows,
                               const py::object& type) {
    const auto n = PyDict_Size(nodes.ptr());
    if (!PyDict_CheckExact(nodes.ptr()) || !PyDict_CheckExact(rows.ptr()) ||
        n >= std::numeric_limits<int>::max() || PyDict_Size(rows.ptr()) != n)
        return py::none();
    py::object result = factory();
    auto& out = result.cast<Graph&>();
    out.require_mutable();
    if (out.id || !out.node.empty() || !out.adj.empty())
        throw py::value_error("Native conversion requires an empty graph");
    DiGraph graph;
    auto* pred = py::isinstance<DiGraph>(result) ? &graph.pred : nullptr;
    graph.node.reserve(n);
    graph.adj.reserve(n);
    if (pred) pred->reserve(n);
    PyObject *u, *v, *row, *attrs;
    auto basic = [](PyObject* key) { return PyLong_CheckExact(key) || PyUnicode_CheckExact(key); };
    Py_ssize_t pos = 0;
    while (PyDict_Next(rows.ptr(), &pos, &u, &row))
        if (!basic(u) || !PyDict_CheckExact(row)) return py::none();
    pos = 0;
    std::vector<PyObject*> source;
    source.reserve(n);
    while (PyDict_Next(nodes.ptr(), &pos, &u, &attrs)) {
        if (!basic(u) || !PyDict_CheckExact(attrs)) return py::none();
        row = PyDict_GetItemWithError(rows.ptr(), u);
        if (!row) {
            if (PyErr_Occurred()) throw py::error_already_set();
            return py::none();
        }
        const auto id = ++graph.id;
        auto label = py::reinterpret_borrow<py::object>(u);
        graph.node_to_id[label] = id;
        graph.id_to_node[py::int_(id)] = label;
        if (!plain_attributes(attrs, graph.node[id])) return py::none();
        graph.adj[id].reserve(PyDict_Size(row));
        if (pred) pred->emplace(id, adj_attr_dict_factory{});
        source.push_back(row);
    }
    for (int a = 1; a <= graph.id; ++a) {
        pos = 0;
        auto& forward = graph.adj.at(a);
        while (PyDict_Next(source[a-1], &pos, &v, &attrs)) {
            if (!basic(v) || reinterpret_cast<PyObject*>(Py_TYPE(attrs)) != type.ptr())
                return py::none();
            auto* value = PyDict_GetItemWithError(graph.node_to_id.ptr(), v);
            if (!value) {
                if (PyErr_Occurred()) throw py::error_already_set();
                return py::none();
            }
            const auto b = static_cast<int>(PyLong_AsLong(value));
            if (!pred && b < a) continue;
            auto& data = forward[b];
            if (!plain_attributes(attrs, data)) return py::none();
            if (pred || a != b) (pred ? *pred : graph.adj).at(b).emplace(a, data);
        }
    }
    publish_topology(out, graph);
    return result;
}

// Do not expose the native graph's cached dictionaries to a mutable
// Python graph. Both directions of an edge must share one tracked mapping.
inline py::object to_python(Graph& graph, bool directed) {
    auto result = py::module_::import("easygraph").attr(directed ? "DiGraph" : "Graph")();
    result.attr("graph").attr("update")(graph.graph);
    py::dict nodes = result.attr("_node");
    py::dict adj = result.attr("_adj");
    py::dict incoming = directed ? result.attr("_pred").cast<py::dict>() : adj;
    py::dict loops;
    py::dict index = result.attr("_node_index");
    graph_mutation::Generation before(graph);
    std::vector<py::object> labels(graph.node.size() + 1);
    for (size_t i = 1; i < labels.size(); ++i) {
        auto& label = labels[i];
        label = graph.id_to_node[py::int_(i)];
        nodes[label] = attr_to_dict(graph.node.at(static_cast<node_t>(i)));
        index[label] = py::int_(i - 1);
        adj[label] = py::dict();
        if (directed) incoming[label] = py::dict();
        before.check();
    }
    auto make = result.attr("_new_edge_attr_dict");
    before.check();
    std::unordered_map<std::string, py::str> keys;
    visit(graph, directed, [&](node_t u, node_t v, const edge_attr_dict_factory& attrs) {
        auto data = make();
        before.check();
        if (!PyDict_Check(data.ptr()))
            throw py::type_error("Expected a fresh Python edge dictionary");
        // The graph is still private. Populate without a temporary dict or
        // a mutation callback for every attribute. Share immutable keys.
        for (const auto& item : attrs) {
            auto key = keys.find(item.first);
            if (key == keys.end())
                key = keys.emplace(item.first, py::str(item.first)).first;
            if (PyDict_SetItem(data.ptr(), key->second.ptr(), py::float_(item.second).ptr()) < 0)
                throw py::error_already_set();
        }
        adj[labels[u]][labels[v]] = data;
        incoming[labels[v]][labels[u]] = data;
        if (!directed && u == v) loops[labels[u]] = data;
        before.check();
    });
    result.attr("_id") = graph.node.size();
    if (!directed) result.attr("_raw_selfloop_dict") = loops;
    return result;
}

}  // namespace native_views
