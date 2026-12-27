#pragma once

#include "directed_graph.h"
#include "mutation.h"

namespace native_views {

inline void insert(py::handle mapping, py::handle key, py::handle data) {
    if (PyDict_SetItem(mapping.ptr(), key.ptr(), data.ptr()) < 0)
        throw py::error_already_set();
}

struct AttributeFactory : graph_mutation::Generation {
    py::object owner;
    py::weakref ref;
    py::object topology, attrs;
    std::unordered_map<std::string, py::str> keys;

    explicit AttributeFactory(Graph& graph)
        : Generation(graph), owner(py::cast(&graph, py::return_value_policy::reference)), ref(owner) {
        auto module = py::module_::import("easygraph.classes._native_graphs");
        topology = module.attr("_Topology");
        attrs = module.attr("_NativeAttributes");
        check();
    }

    py::object mapping() const {
        auto result = topology();
        check();
        return result;
    }

    void put(py::handle mapping, py::handle label, py::handle value) const {
        insert(mapping, label, value);
        check();  // Hashing the label may have invalidated a native row iterator.
    }

    py::object make(const node_attr_dict_factory& data, py::handle u, py::handle v) {
        auto result = py::reinterpret_steal<py::object>(
            PyObject_CallFunctionObjArgs(attrs.ptr(), ref.ptr(), u.ptr(), v.ptr(), nullptr));
        if (!result) throw py::error_already_set();
        check();  // The Python constructor ran while data was borrowed.
        for (const auto& item : data) {
            auto key = keys.find(item.first);
            if (key == keys.end())
                key = keys.emplace(item.first, py::str(item.first)).first;
            insert(result, key->second, py::float_(item.second));
        }
        return result;
    }
};

// Discard a partial view on reentry. Retry once, so a callback that edits
// the graph on every read cannot spin forever. Propagate Python errors.
template <typename Build>
inline py::object build_view(Graph& graph, Build build) {
    for (int attempt = 0; ; ++attempt) {
        try {
            AttributeFactory factory(graph);
            auto result = build(factory);
            factory.check();
            return result;
        } catch (const graph_mutation::Generation::Changed&) {
            if (attempt) throw;
        }
    }
}

// Graph metadata is already authoritative. Run dict operations against the
// live mapping so update(iterable) can read its own prefix, even on error.
inline py::object apply_metadata(py::object attrs, py::object operation,
                                 py::args args, py::kwargs kwargs) {
    auto owner = attrs.attr("_owner")();
    if (owner.is_none()) return operation(attrs, *args, **kwargs);
    auto& graph = owner.cast<Graph&>();
    try {
        auto result = operation(attrs, *args, **kwargs);
        ++graph.mutation_generation;
        return result;
    } catch (...) {
        // A failed update may already have overwritten an existing key.
        if (operation.is(py::type::of(py::dict()).attr("update")))
            ++graph.mutation_generation;
        throw;
    }
}

inline bool same_attributes(const node_attr_dict_factory& a, const node_attr_dict_factory& b) {
    if (a.size() != b.size()) return false;
    auto j = b.begin();
    for (auto i = a.begin(); i != a.end(); ++i, ++j)
        if (i->first != j->first ||
            (i->second != j->second && !(std::isnan(i->second) && std::isnan(j->second))))
            return false;
    return true;
}

inline py::dict replace_attributes(py::object self, py::object u, py::object v,
                                    const py::dict& old, const py::dict& updated) {
    auto& graph = self.cast<Graph&>();
    graph.require_mutable();
    // Convert and validate the complete edit before taking references into
    // native storage. Failed conversions must leave both directions intact.
    node_attr_dict_factory expected, next;
    for (auto item : updated)
        if (!py::isinstance<py::str>(item.first))
            throw py::type_error("Native attribute names must be strings");
    graph_mutation::merge(expected, old);
    try {
        graph_mutation::merge(next, updated);
    } catch (const py::cast_error&) {
        throw py::type_error("Native graph attributes require numeric values");
    }
    auto result = attr_to_dict(next);
    graph_mutation::Generation before(graph);
    const auto a = graph.node_to_id[u].cast<node_t>();
    const auto b = v.is_none() ? 0 : graph.node_to_id[v].cast<node_t>();
    // _NativeAttributes updates itself in place after this call. Only a
    // detached writer can leave a different cached node mapping stale.
    auto nodes = graph.nodes_cache;
    const bool detached = !b && !graph.dirty_nodes &&
        nodes[u].cast<py::object>().ptr() != old.ptr();
    before.check();
    if (b && !graph.adj.at(a).count(b)) throw py::key_error("Edge no longer exists");
    auto& current = b ? graph.adj.at(a).at(b) : graph.node.at(a);
    if (!same_attributes(current, expected))
        throw std::runtime_error("Native attributes changed. Read the current graph entry before editing");
    if (b) {
        auto& reverse = py::isinstance<DiGraph>(self) ? self.cast<DiGraph&>().pred : graph.adj;
        auto& backward = reverse.at(b).at(a);
        auto other = next;
        if (&backward != &current) backward.swap(other);
        current.swap(next);
        graph.drop_cache();
    } else {
        current.swap(next);
        ++graph.mutation_generation;
        if (detached) {
            graph.dirty_nodes = true;
            graph.nodes_cache = py::none();
        }
    }
    return result;
}

inline py::object row(Graph& graph, const py::object& label) {
    if (!graph.dirty_adj) return py::object(graph.adj_cache)[label];
    return build_view(graph, [&](AttributeFactory& factory) {
        const auto id = graph_mutation::lookup_id(graph, label);
        if (!id) {
            PyErr_SetObject(PyExc_KeyError, py::make_tuple(label).ptr());
            throw py::error_already_set();
        }
        auto result = factory.mapping();
        for (const auto& edge : graph.adj.at(id)) {
            auto v = graph.id_to_node[py::int_(edge.first)].cast<py::object>();
            factory.put(result, v, factory.make(edge.second, label, v));
        }
        return result;
    });
}

// Public probes accept the same labels as "node in graph". A missing
// or unhashable node has no native ID. Other lookup errors propagate.
inline node_t lookup(Graph& graph, py::handle label) {
    return graph_mutation::lookup_id(graph, label, true);
}

// Look up just one writable mapping without constructing G.nodes or G.adj.
inline py::object node_attributes(Graph& graph, py::object label) {
    const auto id = lookup(graph, label);
    if (!id) return py::none();
    if (!graph.dirty_nodes) return py::object(graph.nodes_cache)[label];
    AttributeFactory factory(graph);
    return factory.make(graph.node.at(id), label, py::none());
}

// A scalar assignment needs neither an attribute copy nor a new proxy.
inline bool set_node_attribute(Graph& graph, py::object label, const py::str& name,
                               weight_t value) {
    graph.require_mutable();
    const auto id = lookup(graph, label);
    if (!id) return false;
    const auto key = name.cast<std::string>();
    py::object cached;
    if (!graph.dirty_nodes) {
        graph_mutation::Generation before(graph);
        cached = py::object(graph.nodes_cache)[label];
        before.check();
    }
    graph.node.at(id)[key] = value;
    ++graph.mutation_generation;
    if (cached) insert(cached, py::str(key), py::float_(value));
    return true;
}

inline const edge_attr_dict_factory* edge(Graph& graph, py::handle u, py::handle v) {
    const auto from = lookup(graph, u);
    if (!from) return nullptr;
    const auto to = lookup(graph, v);
    if (!to) return nullptr;
    const auto& row = graph.adj.at(from);
    auto it = row.find(to);
    return it == row.end() ? nullptr : &it->second;
}

inline py::object edge_data(Graph& graph, py::object u, py::object v, py::object fallback) {
    const auto* data = edge(graph, u, v);
    if (!data) return fallback;
    if (!graph.dirty_adj) return py::object(graph.adj_cache)[u][v];
    return AttributeFactory(graph).make(*data, u, v);
}

inline py::object neighbors(Graph& graph, const py::object& label, bool outgoing,
                            const adj_dict_factory* incoming = nullptr) {
    const auto id = lookup(graph, label);
    if (!id) {
        py::module_::import("easygraph.functions._node_checks").attr("warn_missing")(label);
        return py::iter(py::tuple());
    }
    py::list result;
    if (outgoing)
        for (const auto& edge : graph.adj.at(id))
            result.append(graph.id_to_node[py::int_(edge.first)]);
    if (incoming)
        for (const auto& edge : incoming->at(id))
            result.append(graph.id_to_node[py::int_(edge.first)]);
    return result.attr("__iter__")();
}

}  // namespace native_views
