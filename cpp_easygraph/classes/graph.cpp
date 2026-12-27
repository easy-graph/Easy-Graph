#include "graph.h"
#include "directed_graph.h"
#include "linkgraph.h"
#include "../common/utils.h"
#include "mutation.h"
#include "native_views.h"

#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

Graph::Graph() {
    this->id = 0;
    this->dirty_nodes = true;
    this->dirty_adj = true;
    this->csr_graph = nullptr;
    this->node_to_id = py::dict();
    this->id_to_node = py::dict();
    this->graph = py::dict();
    this->nodes_cache = py::dict();
    this->adj_cache = py::dict();
    this->coo_graph = nullptr;
}

py::object Graph__init__(py::args args, py::kwargs kwargs) {
    py::object self = args[0];
    self.attr("__init__")();
    Graph& self_ = self.cast<Graph&>();
    py::dict graph_attr = kwargs;
    self_.graph.attr("update")(graph_attr);
    if (graph_attr.size()) ++self_.mutation_generation;
    return py::none();
}

py::object Graph__iter__(py::object self) {
    return self.cast<Graph&>().id_to_node.attr("values")().attr("__iter__")();
}

py::object Graph__len__(py::object self) {
    return Graph_number_of_nodes(self.cast<Graph&>());
}

py::object Graph__contains__(py::object self, py::object node) {
    return Graph_has_node(self.cast<Graph&>(), node);
}

py::object Graph__getitem__(py::object self, py::object node) {
    return native_views::row(self.cast<Graph&>(), node);
}

node_t _add_one_node(Graph& self, py::object label, py::object attrs = py::dict()) {
    node_attr_dict_factory data;
    graph_mutation::merge(data, attrs.cast<py::dict>());
    return graph_mutation::node(self, label, nullptr, data);
}

py::object Graph_add_node(py::args args, py::kwargs kwargs) {
    Graph& self = args[0].cast<Graph&>();
    self.require_mutable();
    py::object one_node_for_adding = args[1];
    py::dict node_attr = kwargs;
    _add_one_node(self, one_node_for_adding, node_attr);
    return py::none();
}

py::object Graph_add_nodes(Graph& self, py::list nodes_for_adding, py::list nodes_attr) {
    self.require_mutable();
    if (py::len(nodes_attr) != 0) {
        if (py::len(nodes_for_adding) != py::len(nodes_attr)) {
            PyErr_Format(PyExc_AssertionError, "Nodes and Attributes lists must have same length.");
            throw py::error_already_set();
        }
    }
    for (int i = 0; i < py::len(nodes_for_adding); i++) {
        py::object one_node_for_adding = nodes_for_adding[i];
        py::dict node_attr;
        if (py::len(nodes_attr)) {
            node_attr = nodes_attr[i].cast<py::dict>();
        } else {
            node_attr = py::dict();
        }
        _add_one_node(self, one_node_for_adding, node_attr);
    }
    return py::none();
}

py::object Graph_add_nodes_from(py::args args, py::kwargs kwargs) {
    auto& self = args[0].cast<Graph&>();
    return graph_mutation::add_nodes(self, args[1], kwargs, nullptr);
}

py::object Graph_remove_node(Graph& self, py::object node_to_remove) {
    return graph_mutation::remove(self, node_to_remove);
}

void Graph_remove_nodes(Graph& self, py::iterable nodes_to_remove) {
    graph_mutation::remove_nodes(self, nodes_to_remove, true);
}

void Graph_remove_nodes_from(Graph& self, py::iterable nodes) {
    graph_mutation::remove_nodes(self, nodes, false);
}

py::object Graph_number_of_nodes(Graph& self) {
    return py::cast(int(self.node.size()));
}

py::object Graph_has_node(Graph& self, py::object node) {
    return py::cast(native_views::lookup(self, node) != 0);
}

py::object Graph_nbunch_iter(py::object self, py::object nbunch) {
    if (nbunch.is_none()) return Graph__iter__(self);
    // The keys view keeps the label index alive without copying either input.
    auto& graph = self.cast<Graph&>();
    auto keys = graph.editing_index > 0 ? self : graph.node_to_id.attr("keys")();
    return py::module_::import("easygraph.functions._node_checks")
        .attr("node_bunch")(keys, nbunch);
}

void _add_one_edge(Graph& self, py::object a, py::object b, py::object attrs) {
    edge_attr_dict_factory data;
    graph_mutation::merge(data, attrs.cast<py::dict>());
    graph_mutation::connect(self, nullptr, a, b, data);
}

py::object Graph_add_edge(py::args args, py::kwargs kwargs) {
    Graph& self = args[0].cast<Graph&>();
    self.require_mutable();
    py::object u_of_edge = args[1], v_of_edge = args[2];
    py::dict edge_attr = kwargs;
    _add_one_edge(self, u_of_edge, v_of_edge, edge_attr);
    return py::none();
}

py::object Graph_add_edges(Graph& self, py::list edges_for_adding, py::list edges_attr) {
    self.require_mutable();
    if (py::len(edges_attr) != 0) {
        if (py::len(edges_for_adding) != py::len(edges_attr)) {
            PyErr_Format(PyExc_AssertionError, "Edges and Attributes lists must have same length.");
            throw py::error_already_set();
        }
    }
    for (int i = 0; i < py::len(edges_for_adding); i++) {
        py::sequence one_edge_for_adding = edges_for_adding[i].cast<py::sequence>();
        if (one_edge_for_adding.size() < 2) throw py::value_error("Expected an edge pair");
        py::dict edge_attr;
        if (py::len(edges_attr)) {
            edge_attr = edges_attr[i].cast<py::dict>();
        } else {
            edge_attr = py::dict();
        }
        _add_one_edge(self, one_edge_for_adding[0], one_edge_for_adding[1], edge_attr);
    }
    return py::none();
}

py::object Graph_add_edges_from(py::args args, py::kwargs attr) {
    auto& self = args[0].cast<Graph&>();
    return graph_mutation::add_edges(self, args[1], attr, nullptr);
}

py::object Graph_add_edges_from_file(Graph& self, py::str file, py::object weighted,
                                      py::object is_transform) {
    graph_mutation::read_edges(self, file.cast<std::string>(), weighted.cast<bool>(), nullptr);
    if (is_transform.cast<bool>()) {
        self.links(false);
    }
    return py::none();
}

py::object Graph_add_weighted_edge(Graph& self, py::object u_of_edge, py::object v_of_edge, weight_t weight) {
    self.require_mutable();
    py::dict edge_attr;
    edge_attr["weight"] = weight;
    _add_one_edge(self, u_of_edge, v_of_edge, edge_attr);
    return py::none();
}

void Graph_remove_edge(Graph& self, py::object u, py::object v) {
    graph_mutation::remove_edge(self, u, v, true);
}

void Graph_remove_edges(Graph& self, py::iterable edges) {
    graph_mutation::remove_edges(self, edges, true);
}

void Graph_remove_edges_from(Graph& self, py::iterable edges) {
    graph_mutation::remove_edges(self, edges, false);
}

py::object Graph_number_of_edges(py::object self, py::object u, py::object v) {
    if (u.is_none() && v.is_none()) {
        return self.attr("size")();
    }
    return py::int_(native_views::edge(self.cast<Graph&>(), u, v) ? 1 : 0);
}

py::object Graph_has_edge(Graph& self, py::object u, py::object v) {
    return py::cast(native_views::edge(self, u, v) != nullptr);
}

static py::object copy_graph(py::object self, const py::object& begin) {
    auto& graph = self.cast<Graph&>();
    auto result = self.attr("__class__")();
    auto& out = result.cast<Graph&>();
    out.require_mutable();
    out.graph.attr("update")(graph.graph);
    DiGraph built;
    graph_mutation::Generation before(graph);
    if (!begin) {
        built.id_to_node = graph.id_to_node.attr("copy")().cast<py::kwargs>();
        built.node_to_id = graph.node_to_id.attr("copy")().cast<py::kwargs>();
        if (graph.editing_index > 0)
            built.node_to_id[built.id_to_node[py::int_(graph.editing_index)]] = graph.editing_index;
    } else {
        // Native rows are already indexed. Only the external labels change.
        py::dict index_of_node, node_of_index;
        for (size_t i = 1; i <= graph.node.size(); ++i) {
            const py::int_ id(i);
            py::object label = graph.id_to_node[id];
            py::object idx = begin + py::int_(i - 1);
            built.id_to_node[id] = idx;
            built.node_to_id[idx] = id;
            index_of_node[label] = idx;
            before.check();
            node_of_index[idx] = label;
        }
        result = py::make_tuple(result, index_of_node, node_of_index);
    }
    before.check();
    built.id = graph.id;
    built.node = graph.node;
    built.adj = graph.adj;
    if (auto* directed = dynamic_cast<DiGraph*>(&graph)) built.pred = directed->pred;
    native_views::publish_topology(out, built);
    return result;
}

py::object Graph_copy(py::object self) {
    return copy_graph(self, py::object());
}

py::object Graph_degree(py::object self, py::object weight) {
    auto& graph = self.cast<Graph&>();
    return native_views::degree(graph, weight, &graph.adj, nullptr, false);
}

py::object Graph_neighbors(py::object self, py::object node) {
    return native_views::neighbors(self.cast<Graph&>(), node, true);
}

py::object Graph_generate_linkgraph(py::object self, py::object weight){
    Graph& G_ = self.cast<Graph&>();
    std::string w = weight_to_string(weight);
    G_.links(false, w, !weight.is_none());
    return py::none();
}

py::object Graph_ego_subgraph(py::object self, py::object center) {
    py::list neighbors_of_center = py::list(self.attr("all_neighbors")(center));
    if (self.contains(center)) neighbors_of_center.append(center);
    return self.attr("nodes_subgraph")(neighbors_of_center);
}

py::object Graph_size(py::object self, py::object weight) {
    return native_views::size(self.cast<Graph&>(), weight, false);
}

py::object Graph_is_directed(py::object self) {
    return py::cast(false);
}

py::object Graph_is_multigraph(py::object self) {
    return py::cast(false);
}

py::object Graph_to_index_node_graph(py::object self, py::object begin_index) {
    if (!PyIndex_Check(begin_index.ptr())) throw py::type_error("Expected an integer index");
    const auto begin = py::reinterpret_steal<py::object>(PyNumber_Index(begin_index.ptr()));
    if (!begin) throw py::error_already_set();
    return copy_graph(self, begin);
}

py::object Graph_py(py::object self) {
    return native_views::to_python(self.cast<Graph&>(), false);
}

py::object Graph::get_nodes() {
    if (this->dirty_nodes) {
        nodes_cache = native_views::build_view(*this, [&](native_views::AttributeFactory& factory) {
            auto nodes = factory.mapping();
            // Native algorithms return dense arrays in node_index order.
            for (std::size_t i = 1; i <= node.size(); ++i) {
                const auto id = static_cast<node_t>(i);
                auto label = id_to_node[py::cast(id)].cast<py::object>();
                factory.put(nodes, label, factory.make(node.at(id), label, py::none()));
            }
            return nodes;
        });
        this->dirty_nodes = false;
    }
    return this->nodes_cache;
}

py::object Graph::get_name() {
    return this->graph.attr("get")("name", "");
}

py::object Graph::set_name(py::object name) {
    native_views::insert(graph, py::str("name"), name);
    ++mutation_generation;
    return py::none();
}

py::object Graph::get_node_index() {
    py::dict node_index = py::dict();
    int len = py::len(id_to_node);
    for(int i = 1; i <= len; i++){
        node_index[this->id_to_node[py::cast(i)]] = py::cast(i - 1);
    }
    return node_index;
}
py::object Graph::get_graph() {
    // Reuse the weak owner and dict methods, but skip numeric write-back.
    // Define this subtype lazily to avoid importing EasyGraph at module init.
    if (PyDict_CheckExact(graph.ptr()) && (!csr_graph || !csr_graph->contiguous_zero_based)) {
        auto cls = py::type::of<Graph>();
        auto metadata = py::getattr(cls, "_GraphAttributes", py::none());
        if (metadata.is_none()) {
            py::object base = py::module_::import("easygraph.classes._native_graphs").attr("_NativeAttributes");
            py::dict methods;
            methods["__slots__"] = py::tuple();
            methods["__module__"] = cls.attr("__module__");
            methods["_apply"] = py::cpp_function(&native_views::apply_metadata, py::is_method(base));
            metadata = py::type::of(base)("_GraphAttributes", py::make_tuple(base), methods);
            cls.attr("_GraphAttributes") = metadata;
        }
        auto owner = py::cast(this, py::return_value_policy::reference);
        auto attrs = metadata(py::weakref(owner), py::none(), py::none());
        if (PyDict_Update(attrs.ptr(), graph.ptr()) < 0) throw py::error_already_set();
        graph = py::reinterpret_borrow<py::kwargs>(attrs);
    }
    return graph;
}

py::object Graph::get_adj() {
    if (!dirty_adj) return adj_cache;
    adj_cache = native_views::build_view(*this, [&](native_views::AttributeFactory& factory) {
        auto result = factory.mapping();
        const bool directed = py::isinstance<DiGraph>(factory.owner);
        std::vector<py::object> labels(node.size()+1), rows(node.size()+1);
        for (size_t i = 1; i < labels.size(); ++i) {
            labels[i] = id_to_node[py::int_(i)];
            rows[i] = factory.mapping();
            factory.put(result, labels[i], rows[i]);
        }
        auto add = [&](node_t u, node_t v, py::handle data) {
            factory.put(rows[u], labels[v], data);
            if (!directed && u != v) factory.put(rows[v], labels[u], data);
        };
        if (edge_cache) {
            const auto edges = edge_cache;
            for (auto entry : edges) {
                const auto edge = py::reinterpret_borrow<py::tuple>(entry);
                const auto u = graph_mutation::lookup_id(*this, edge[0]);
                const auto v = graph_mutation::lookup_id(*this, edge[1]);
                factory.check();
                if (!u || !v) throw py::key_error("Missing cached edge endpoint");
                add(u, v, edge[2]);
            }
        } else {
            native_views::visit(*this, directed, [&](node_t u, node_t v, const edge_attr_dict_factory& attrs) {
                add(u, v, factory.make(attrs, labels[u], labels[v]));
            });
        }
        return result;
    });
    dirty_adj = false;
    return adj_cache;
}

py::object Graph::get_edges() {
    return native_views::edges(*this, false);
}

std::vector<graph_edge> Graph::_get_edges(bool if_directed) {
    std::vector<graph_edge> edges;
    native_views::visit(*this, if_directed, [&](node_t u, node_t v, const edge_attr_dict_factory& data) {
        edges.emplace_back(u, v, data);
    });
    return edges;
}

void Graph::require_mutable() const {
    if (editing_index > 0) throw std::runtime_error("Native node index is being edited");
    if (csr_graph && csr_graph->contiguous_zero_based)
        throw py::value_error("Bulk CSR storage cannot be edited through native graph mutators");
}

void Graph::drop_cache() {
    if (csr_graph) require_mutable();
    ++mutation_generation;
    if (!nodes_cache && !adj_cache && !edge_cache && !linkgraph && !csr_graph && !coo_graph)
        return;
    // Retiring a Python view can invoke a finalizer. Detach all views
    // before releasing any references to the previous generation.
    auto nodes = std::move(nodes_cache);
    auto rows = std::move(adj_cache);
    auto edges = std::move(edge_cache);
    dirty_nodes = true;
    dirty_adj = true;
    linkgraph.reset();
    csr_graph = nullptr;
    coo_graph = nullptr;
}

namespace {
constexpr size_t index_limit = static_cast<size_t>(std::numeric_limits<int>::max());

double read_weight(const edge_attr_dict_factory& attrs, const std::string& key) {
    const auto entry = attrs.find(key);
    return entry == attrs.end() ? 1. : entry->second;
}

// Native insertion and deletion keep ids dense in [1,n]. Build privately so
// a failed allocation or range check cannot publish an incomplete layout.
std::shared_ptr<CSRGraph> make_native_csr(const Graph& graph, const std::string* key) {
    auto result = std::make_shared<CSRGraph>();
    auto& csr = *result;
    const auto n = graph.node.size();
    if (n >= index_limit || n != static_cast<size_t>(graph.id))
        throw py::value_error("Invalid node count for the signed 32-bit EGGPU CSR");
    size_t m = 0;
    for (const auto& row : graph.adj) {
        if (row.second.size() >= index_limit - m)
            throw py::value_error("adjacency entry count exceeds the signed 32-bit EGGPU CSR limit");
        m += row.second.size();
    }
    csr.nodes.resize(n);
    csr.node2idx.reserve(n);
    csr.V.resize(n + 1);
    csr.E.resize(m);
    csr.node_count = static_cast<std::int64_t>(n);
    std::vector<const adj_attr_dict_factory*> rows(n);
    size_t max_degree = 0;
    for (int row = 0; row < static_cast<int>(n); ++row) {
        const auto id = row + 1;
        const auto& entries = graph.adj.at(id);
        rows[row] = &entries;
        csr.nodes[row] = id;
        csr.node2idx.emplace(id, row);
        csr.V[row + 1] = csr.V[row] + static_cast<int>(entries.size());
        max_degree = std::max(max_degree, entries.size());
    }
    if (csr.V.back() != static_cast<int>(m))
        throw py::value_error("Inconsistent native graph rows");
    // Reserve all storage before any OpenMP workers start. Each row has a
    // private contiguous destination. A hub must not multiply peak scratch
    // usage by the number of workers.
    int workers = 1;
#ifdef _OPENMP
    if (m >= 65536 && n >= 512 && !omp_in_parallel()) {
        workers = std::min({omp_get_max_threads(), 8, static_cast<int>(m / 32768)});
        if (key && max_degree > 65536) workers = 1;
    }
#endif
    constexpr int batch_limit = 16;
    const int tile = m >= 65536 && n >= 512 && (!key || max_degree <= 4096)
                   ? batch_limit : 1;
    std::vector<std::vector<std::pair<int, double>>> scratch(workers);
    std::shared_ptr<std::vector<double>> values;
    if (key) {
        values = std::make_shared<std::vector<double>>(m);
        for (auto& buffer : scratch) buffer.resize(max_degree * tile);
    }
    // Empty unweighted_W denotes one unit per arc. Keep actual attribute
    // columns in W_map, even when every stored value happens to equal one.
    int loop = 0;
    // The unordered rows are independent pointer chains. Interleave a
    // bounded number of rows to overlap cache misses. All destinations and
    // weighted sorting buffers are disjoint across workers.
    using It = adj_attr_dict_factory::const_iterator;
    const auto batches = static_cast<int>((n + tile - 1) / tile);
    #pragma omp parallel for schedule(static) if(workers > 1) num_threads(workers) reduction(|:loop)
    for (int batch = 0; batch < batches; ++batch) {
        const int first = batch * tile;
        const int length = std::min(tile, static_cast<int>(n) - first);
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
#endif
        auto& pairs = scratch[worker];
        It it[batch_limit];
        int pos[batch_limit], active[batch_limit];
        int live = 0;
        for (int i = 0; i < length; ++i) {
            it[i] = rows[first+i]->begin();
            pos[i] = csr.V[first+i];
            if (pos[i] != csr.V[first+i+1]) active[live++] = i;
        }
        while (live) {
            int count = 0;
            for (int j = 0; j < live; ++j) {
                const int i = active[j];
                const int target = it[i]->first - 1;
                loop |= target == first+i;
                if (key) {
                    const auto p = max_degree*i + (pos[i] - csr.V[first+i]);
                    pairs[p] = {target, read_weight(it[i]->second, *key)};
                } else {
                    csr.E[pos[i]] = target;
                }
                ++pos[i];
                ++it[i];
                if (pos[i] != csr.V[first+i+1]) active[count++] = i;
            }
            live = count;
        }
        for (int row = first; row < first + length; ++row) {
            const int start = csr.V[row], stop = csr.V[row+1];
            if (!key) {
                std::sort(csr.E.begin() + start, csr.E.begin() + stop);
                continue;
            }
            const auto data = pairs.begin() + (row - first)*max_degree;
            std::sort(data, data + (stop - start),
                      [](const std::pair<int, double>& x, const std::pair<int, double>& y) {
                          return x.first < y.first;
                      });
            for (int j = start; j < stop; ++j) {
                csr.E[j] = data[j-start].first;
                (*values)[j] = data[j-start].second;
            }
        }
    }
    // Adjacency keys are unique. With sorted rows, a self-loop is the
    // only remaining reason the simple-topology contract might fail.
    csr.simple_sorted_topology = !loop;
    if (key) csr.W_map.emplace(*key, std::move(values));
    return result;
}
}  // namespace

std::shared_ptr<CSRGraph> Graph::gen_CSR(const std::string& weight) {
    if (!csr_graph) {
        csr_graph = make_native_csr(*this, &weight);
        return csr_graph;
    }
    auto& csr = *csr_graph;
    std::lock_guard<std::mutex> guard(csr.weights_mutex);
    if (csr.implicit_unit_weights)
        throw std::runtime_error(
            "weighted operations require a bulk CSR artifact with explicit "
            "edge weights; this topology-only artifact stores implicit unit weights");
    if (csr.W_map.count(weight)) return csr_graph;
    if (csr.contiguous_zero_based)
        throw py::key_error("weight key is not present in the graph CSR");
    auto data = std::make_shared<std::vector<double>>();
    data->reserve(csr.E.size());
    // Iterate in cached column order, never the unordered adjacency order.
    for (size_t row = 0; row < csr.nodes.size(); ++row) {
        const auto& entries = adj.at(csr.nodes[row]);
        for (int offset = csr.V[row]; offset < csr.V[row + 1]; ++offset)
            data->push_back(read_weight(entries.at(csr.nodes[csr.E[offset]]), weight));
    }
    csr.W_map.emplace(weight, std::move(data));
    return csr_graph;
}

std::shared_ptr<CSRGraph> Graph::gen_CSR() {
    if (!csr_graph) csr_graph = make_native_csr(*this, nullptr);
    return csr_graph;
}

std::shared_ptr<std::vector<int>> Graph::gen_CSR_sources(const py::object& py_sources) {
    auto sources = std::make_shared<std::vector<int>>();

    // Iteration, __index__ and node lookups can call arbitrary Python. Hold
    // the snapshot until the final generation check, including on error.
    const auto snapshot = csr_graph;
    if (!snapshot) throw std::runtime_error("Build the CSR layout before selecting sources");
    if (py_sources.is_none()) {
        for (int i = 0; i < snapshot->V.size() - 1; ++i) {
            sources->push_back(i);
        }
    } else if (snapshot->contiguous_zero_based) {
        const std::int64_t n = static_cast<std::int64_t>(snapshot->V.size()) - 1;
        for (auto it = py_sources.begin(); it != py_sources.end(); ++it) {
            std::int64_t source = py::cast<std::int64_t>(*it);
            if (source < 0 || source >= n) {
                throw py::value_error("source node should exist in the graph");
            }
            sources->push_back(static_cast<int>(source));
        }
    } else {
        for (auto it = py_sources.begin(); it != py_sources.end(); ++it) {
            const auto id = node_to_id[*it].cast<node_t>();
            if (snapshot != csr_graph)
                throw std::runtime_error("Graph changed while selecting sources");
            sources->push_back(snapshot->node2idx.at(id));
        }
    }

    if (snapshot != csr_graph) throw std::runtime_error("Graph changed while selecting sources");
    return sources;
}

std::shared_ptr<COOGraph> Graph::gen_COO() {
    return transfer_csr_to_coo(gen_CSR());
}

std::shared_ptr<COOGraph> Graph::gen_COO(const std::string& weight) {
    return transfer_csr_to_coo(gen_CSR(weight));
}

std::shared_ptr<COOGraph> Graph::transfer_csr_to_coo(const std::shared_ptr<CSRGraph>& csr) {
    // COO columns and all weight views must have exactly the same ordering.
    // Unit weights and named weights can coexist on one graph generation.
    auto converted = csr == csr_graph ? coo_graph : nullptr;
    if (!converted) {
        converted = std::make_shared<COOGraph>();
        converted->nodes = csr->nodes;
        converted->node2idx = csr->node2idx;
        converted->col = csr->E;
        converted->row.resize(csr->E.size());
        for (size_t i = 1; i < csr->V.size(); ++i)
            std::fill(converted->row.begin() + csr->V[i - 1],
                      converted->row.begin() + csr->V[i], static_cast<int>(i - 1));
    }
    std::lock_guard<std::mutex> guard(csr->weights_mutex);
    for (const auto& item : csr->W_map)
        converted->W_map.emplace(item.first, item.second);
    if (converted->unweighted_W.empty() && !csr->unweighted_W.empty())
        converted->unweighted_W = csr->unweighted_W;
    if (csr == csr_graph) coo_graph = converted;
    return converted;
}
