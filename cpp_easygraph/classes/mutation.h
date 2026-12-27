#pragma once

#include "graph.h"
#include "../common/utils.h"

#include <sstream>
#include <stdexcept>

namespace graph_mutation {

struct Generation {
    const Graph& graph;
    const std::uint64_t start;

    struct Changed : std::runtime_error {
        Changed() : std::runtime_error("Graph changed during native lookup") {}
    };

    explicit Generation(const Graph& g) : graph(g), start(g.mutation_generation) {}
    void check() const {
        if (graph.mutation_generation != start) throw Changed();
    }
};

// A dict insertion or deletion can itself call Python. Allow reads, but
// never compact or grow the index underneath an unfinished index write.
struct IndexEdit {
    Graph& graph;
    explicit IndexEdit(Graph& g) : graph(g) {
        if (g.editing_index) throw std::runtime_error("Native node index is being edited");
        g.editing_index = -1;
    }
    ~IndexEdit() { graph.editing_index = 0; }
};

// A colliding key can call back from __eq__ while PyDict_Update moves the
// tail. The reverse index still describes the complete pre-removal graph.
inline node_t lookup_id(const Graph& graph, py::handle label, bool probe = false) {
    Generation before(graph);
    auto* value = PyDict_GetItemWithError(graph.node_to_id.ptr(), label.ptr());
    if (!value && PyErr_Occurred()) {
        if (!probe || !PyErr_ExceptionMatches(PyExc_TypeError)) throw py::error_already_set();
        PyErr_Clear();
        return 0;
    }
    before.check();
    if (value) return py::cast<node_t>(py::handle(value));
    if (graph.editing_index > 0) {
        py::object removed = graph.id_to_node[py::int_(graph.editing_index)];
        if (removed.is(label) || removed.equal(label)) return graph.editing_index;
    }
    return 0;
}

// iter(G) holds the ID dictionary even through map, filter or a generator.
// Detach once on the first label change while that iterator is alive.
inline void detach_labels(Graph& graph) {
    if (graph.id_to_node.ref_count() > 1)
        graph.id_to_node = graph.id_to_node.attr("copy")().cast<py::kwargs>();
}

// All link-graph kernels address the current vertices by dense 1-based IDs.
// Fill a deletion hole from the tail and update only the incident rows.
// In particular, a loop must not erase the entry currently being visited.
template <typename Map>
inline void rekey(Map& map, node_t from, node_t to) {
    auto found = map.find(from);
    if (found == map.end()) throw py::value_error("Inconsistent native graph");
    auto value = std::move(found->second);
    map.erase(found);
    map.emplace(to, std::move(value));
}

inline void disconnect(const adj_attr_dict_factory& row, node_t id,
                       adj_dict_factory& reverse) {
    for (const auto& edge : row)
        if (edge.first != id) reverse.at(edge.first).erase(id);
}

inline void relabel(adj_attr_dict_factory& row, node_t tail, node_t id,
                    adj_dict_factory& reverse) {
    for (const auto& edge : row)
        if (edge.first != tail) rekey(reverse.at(edge.first), tail, id);
    if (row.count(tail)) rekey(row, tail, id);
}

// Strict deletion and the missing-tolerant batch share the same mutation.
// Validate bulk storage before writes, then retire views after Python
// lookups. A label's hash or an input iterator can itself rebuild a view.
inline void remove_edge(Graph& graph, py::handle u, py::handle v, bool strict,
                        adj_dict_factory* pred = nullptr) {
    graph.require_mutable();
    if (const auto a = lookup_id(graph, u)) {
        const auto b = lookup_id(graph, v);
        if (b && graph.adj.at(a).erase(b)) {
            if (pred) pred->at(b).erase(a);
            else if (a != b) graph.adj.at(b).erase(a);
            graph.drop_cache();
            return;
        }
    }
    if (strict) {
        auto error = py::module_::import("easygraph.exception").attr("EdgeNotFound");
        PyErr_SetObject(error.ptr(), error(u, v).ptr());
        throw py::error_already_set();
    }
}

inline void remove_edges(Graph& graph, py::iterable edges, bool strict,
                         adj_dict_factory* pred = nullptr) {
    for (auto edge : edges) {
        if (!PySequence_Check(edge.ptr())) throw py::value_error("Expected an edge pair");
        auto pair = py::reinterpret_borrow<py::sequence>(edge);
        if (pair.size() < 2) throw py::value_error("Expected an edge pair");
        py::object u = pair[0], v = pair[1];
        remove_edge(graph, u, v, strict, pred);
    }
}

[[noreturn]] inline void missing_node(py::handle label) {
    auto error = py::module_::import("easygraph.utils.exception").attr("EasyGraphError");
    PyErr_Format(error.ptr(), "No node %R in graph. Use remove_nodes_from to ignore absent nodes.",
                 label.ptr());
    throw py::error_already_set();
}

inline py::object remove(Graph& graph, py::object label, adj_dict_factory* pred = nullptr) {
    graph.require_mutable();
    const node_t id = lookup_id(graph, label);
    if (!id) missing_node(label);
    IndexEdit edit(graph);
    const node_t tail = graph.id;
    if (tail != static_cast<node_t>(graph.node.size()) || id < 1 || id > tail)
        throw py::value_error("Inconsistent native node index");
    // Hash both labels against the old graph. Updating from an exact dict
    // reuses its stored hash, so a tail label's __hash__ never sees a hole.
    py::object original = graph.id_to_node[py::int_(id)];
    py::object last = graph.id_to_node[py::int_(tail)];
    py::dict moved, restore;
    if (tail != id) {
        // Resolve collisions before deletion. A failing comparison could
        // otherwise prevent both moving the tail and reinserting the key.
        if (lookup_id(graph, last) != tail)
            throw py::value_error("Inconsistent native tail index");
        moved[last] = py::int_(id);
        restore[original] = py::int_(id);
    }
    if (PyDict_DelItem(graph.node_to_id.ptr(), original.ptr()) < 0)
        throw py::error_already_set();
    if (tail != id) {
        graph.editing_index = id;
        if (PyDict_Update(graph.node_to_id.ptr(), moved.ptr()) < 0) {
            py::error_already_set error;
            // Do not call __hash__ again while recovering from a callback.
            if (PyDict_Update(graph.node_to_id.ptr(), restore.ptr()) < 0)
                throw py::error_already_set();
            graph.editing_index = -1;
            graph.drop_cache();
            throw error;
        }
        graph.editing_index = -1;
    }
    detach_labels(graph);
    auto& incoming = pred ? *pred : graph.adj;
    disconnect(graph.adj.at(id), id, incoming);
    if (pred) disconnect(incoming.at(id), id, graph.adj);
    graph.adj.erase(id);
    if (pred) pred->erase(id);
    graph.node.erase(id);
    if (tail != id) {
        relabel(graph.adj.at(tail), tail, id, incoming);
        if (pred) relabel(pred->at(tail), tail, id, graph.adj);
        rekey(graph.adj, tail, id);
        if (pred) rekey(*pred, tail, id);
        rekey(graph.node, tail, id);
        graph.id_to_node[py::int_(id)] = last;
    }
    if (PyDict_DelItem(graph.id_to_node.ptr(), py::int_(tail).ptr()) < 0)
        throw py::error_already_set();
    --graph.id;
    graph.drop_cache();
    return py::none();
}


// Strict removal checks all labels first. The tolerant variant publishes
// each removal before resuming a generator.
inline void remove_nodes(Graph& graph, py::iterable nodes, bool strict,
                         adj_dict_factory* pred = nullptr) {
    if (!strict) {
        for (auto node : nodes)
            if (graph.node_to_id.contains(node))
                remove(graph, py::reinterpret_borrow<py::object>(node), pred);
        return;
    }
    py::dict labels;
    for (auto node : nodes) {
        if (graph.node_to_id.contains(node)) labels[node] = py::none();
        else missing_node(node);
    }
    for (auto item : labels) remove(graph, py::reinterpret_borrow<py::object>(item.first), pred);
}

// Resolve a hashable tuple as a single label. Only an unhashable pair
// carries per-node data, which takes precedence over the batch defaults.
inline void merge(node_attr_dict_factory& out, const py::dict& attrs) {
    for (auto item : attrs) {
        auto key = item.first.cast<py::object>();
        auto name = py::isinstance<py::str>(key) ? key.cast<std::string>()
                                                  : weight_to_string(key);
        out[name] = item.second.cast<weight_t>();
    }
}

inline node_t find_id(const Graph& graph, py::handle label) {
    if (label.is_none()) throw py::value_error("None cannot be a node");
    return lookup_id(graph, label);
}

inline node_t node(Graph& graph, const py::object& label, adj_dict_factory* pred,
                   const node_attr_dict_factory& attributes = {}) {
    if (const node_t id = find_id(graph, label)) {
        if (!attributes.empty()) {
            auto& current = graph.node.at(id);
            for (const auto& pair : attributes) current[pair.first] = pair.second;
            graph.drop_cache();
        }
        return id;
    }
    if (graph.id == std::numeric_limits<node_t>::max())
        throw py::value_error("Too many vertices for a native graph");
    IndexEdit edit(graph);
    const node_t id = graph.id + 1;
    graph.node_to_id[label] = id;
    detach_labels(graph);
    graph.id_to_node[py::int_(id)] = label;
    graph.node.emplace(id, attributes);
    graph.adj.emplace(id, adj_attr_dict_factory{});
    if (pred) pred->emplace(id, adj_attr_dict_factory{});
    graph.id = id;
    graph.drop_cache();
    return id;
}

inline py::object add_nodes(Graph& graph, const py::object& batch,
                            const py::dict& attrs, adj_dict_factory* pred = nullptr) {
    graph.require_mutable();
    node_attr_dict_factory defaults;
    merge(defaults, attrs);
    for (auto item : batch) {
        auto label = item.cast<py::object>();
        // Pybind11 has already taken ownership of the Python exception
        // when it throws. PyErr_Fetch here would silently lose the batch.
        try {
            node(graph, label, pred, defaults);
        } catch (const py::error_already_set& exc) {
            if (!exc.matches(PyExc_TypeError) ||
                !(py::isinstance<py::tuple>(label) || py::isinstance<py::list>(label)) ||
                py::len(label) != 2)
                throw;
            auto pair = py::reinterpret_borrow<py::sequence>(label);
            if (!py::isinstance<py::dict>(pair[1])) throw;
            auto attributes = defaults;
            merge(attributes, pair[1].cast<py::dict>());
            node(graph, pair[0], pred, attributes);
        }
    }
    return py::none();
}

inline void connect(Graph& graph, adj_dict_factory* pred,
                    const py::object& source, const py::object& target,
                    const edge_attr_dict_factory& updates) {
    // Validate the second endpoint before inserting the first. A new
    // self-loop resolves its target only after the source has been added.
    const node_t existing = find_id(graph, target);
    const node_t u = node(graph, source, pred);
    const node_t v = existing ? existing : node(graph, target, pred);
    auto& out = graph.adj.at(u);
    auto& in = (pred ? *pred : graph.adj).at(v);
    auto& forward = out[v];
    auto& backward = in[u];
    for (const auto& item : updates) {
        forward[item.first] = item.second;
        backward[item.first] = item.second;
    }
    graph.drop_cache();
}

inline py::object add_edges(Graph& graph, const py::object& batch, const py::dict& attrs,
                            adj_dict_factory* pred = nullptr, const std::string* weight = nullptr) {
    graph.require_mutable();
    edge_attr_dict_factory defaults;
    merge(defaults, attrs);
    for (auto item : batch) {
        auto edge = py::isinstance<py::tuple>(item) || py::isinstance<py::list>(item)
                        ? py::reinterpret_borrow<py::sequence>(item)
                        : py::sequence(py::list(item.cast<py::object>()));
        auto count = edge.size();
        edge_attr_dict_factory attributes;
        if (weight) {
            if (count != 3) throw py::value_error("Expected (u, v, weight)");
            defaults[*weight] = edge[2].cast<weight_t>();
        } else if (count == 3) {
            if (!py::isinstance<py::dict>(edge[2])) throw py::type_error("Expected edge data dict");
            attributes = defaults;
            merge(attributes, edge[2].cast<py::dict>());
        } else if (count != 2) {
            throw py::value_error("Expected (u, v) or (u, v, data)");
        }
        connect(graph, pred, edge[0], edge[1], weight || count == 2 ? defaults : attributes);
    }
    return py::none();
}

inline void read_edges(Graph& graph, const std::string& file, bool weighted,
                       adj_dict_factory* pred = nullptr) {
    std::ifstream input(file);
    if (!input.is_open()) {
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, file.c_str());
        throw py::error_already_set();
    }
    graph.require_mutable();
    std::string line, source, target;
    std::istringstream fields;
    fields.imbue(std::locale::classic());
    size_t number = 0;
    edge_attr_dict_factory data;
    while (std::getline(input, line)) {
        ++number;
        const auto comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        std::replace(line.begin(), line.end(), ',', ' ');
        fields.clear();
        fields.str(line);
        if (!(fields >> source)) continue;
        if (!(fields >> target) || (weighted && !(fields >> data["weight"])))
            throw py::value_error("Invalid edge on line " + std::to_string(number));
        connect(graph, pred, py::str(source), py::str(target), data);
    }
    if (input.bad()) throw std::runtime_error("Could not finish reading the edge list");
}

}  // namespace graph_mutation
