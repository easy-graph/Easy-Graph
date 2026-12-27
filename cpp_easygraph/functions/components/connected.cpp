#include "connected.h"
#include "strongly_connected.h"

#include <algorithm>
#include <unordered_map>
#include <pybind11/stl.h>

#include "../../classes/graph.h"
#include "../../classes/mutation.h"
#include "../../common/csr_results.h"
#include "../../classes/directed_graph.h"
#include "../../common/utils.h"
#include "time.h"
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

namespace {
void traverse(const adj_dict_factory& adj, node_t source, std::vector<unsigned char>& seen,
              std::vector<node_t>& queue, std::vector<size_t>* levels = nullptr,
              node_t target = 0, bool reciprocal = false) {
    seen[source] = 1;
    queue.clear();
    queue.push_back(source);
    std::vector<size_t> rank;
    for (size_t i = 0; i < queue.size();) {
        const auto end = queue.size();
        if (levels) levels->push_back(end);
        for (; i < end; ++i) {
            const auto u = queue[i];
            const auto first = queue.size();
            for (const auto& edge : adj.at(u)) {
                const auto v = edge.first;
                if (seen[v]) continue;
                seen[v] = 1;
                queue.push_back(v);
                if (!reciprocal && v == target) break;
            }
            if (reciprocal && queue.size() > first + 1) {
                // get_adj inserts reverse entries while it visits earlier rows,
                // then appends this row's remaining neighbors in storage order.
                if (rank.empty()) {
                    rank.resize(seen.size());
                    size_t pos = 0;
                    for (const auto& row : adj) rank[row.first] = pos++;
                }
                const auto cap = rank[u];
                auto earlier = [&](node_t a, node_t b) {
                    return std::min(rank[a], cap) < std::min(rank[b], cap);
                };
                const auto from = queue.begin() + first;
                if (!std::is_sorted(from, queue.end(), earlier))
                    std::stable_sort(from, queue.end(), earlier);
            }
            if (target && seen[target]) {
                auto stop = std::find(queue.begin() + first, queue.end(), target);
                queue.erase(stop + 1, queue.end());
                levels->push_back(queue.size());
                return;
            }
        }
    }
}
node_t bfs_node(const Graph& graph, py::handle label, const char* role) {
    const node_t id = graph_mutation::lookup_id(graph, label, true);
    if (!id)
        py::module_::import("easygraph.functions._node_checks").attr("warn_missing")(label, role);
    return id;
}
}  // namespace

bool connected_for_paths(const Graph& graph) {
    // Dense native IDs start at one. A directed graph must allow a trip
    // both to and from this root. No Python component sets are needed.
    const auto n = graph.node.size();
    if (n != static_cast<size_t>(graph.id))
        throw std::runtime_error("Inconsistent native node count");
    if (n <= 1) return n == 1;
    std::vector<unsigned char> seen(n + 1);
    std::vector<node_t> queue;
    traverse(graph.adj, 1, seen, queue);
    if (queue.size() != n) return false;
    if (const auto* directed = dynamic_cast<const DiGraph*>(&graph)) {
        std::fill(seen.begin(), seen.end(), 0);
        traverse(directed->pred, 1, seen, queue);
    }
    return queue.size() == n;
}

py::dict bfs_distances(py::object G, py::object source, py::object target) {
    auto& graph = G.cast<Graph&>();
    graph_mutation::Generation snapshot(graph);
    const auto root = bfs_node(graph, source, "Source node");
    if (!root) return py::dict();
    const auto stop = target.is_none() ? 0 : bfs_node(graph, target, "Target node");
    snapshot.check();
    py::dict result;
    if (root == stop) {
        result[source] = 0;
        snapshot.check();
        return result;
    }
    // Record one boundary per level. No Python adjacency or edge objects.
    std::vector<unsigned char> seen(graph.node.size() + 1);
    std::vector<node_t> queue;
    std::vector<size_t> levels;
    traverse(graph.adj, root, seen, queue, &levels, stop, !dynamic_cast<const DiGraph*>(&graph));
    for (size_t d = 0, i = 0; d < levels.size(); ++d) {
        const py::int_ depth(d);
        for (; i < levels[d]; ++i)
            result[graph.id_to_node[py::int_(queue[i])]] = depth;
    }
    snapshot.check();
    return result;
}

py::object plain_bfs(py::object G, py::object source) {
    auto& graph = G.cast<Graph&>();
    graph_mutation::Generation snapshot(graph);
    const node_t root = bfs_node(graph, source, "Source node");
    if (!root) return py::list();
    snapshot.check();
    std::vector<unsigned char> seen(graph.node.size() + 1);
    std::vector<node_t> queue;
    traverse(graph.adj, root, seen, queue);
    py::list result;
    for (auto v : queue) result.append(graph.id_to_node[py::int_(v)]);
    return result;
}

py::object connected_component_undirected(py::object G) {
    if (G.attr("is_directed")().cast<bool>())
        throw py::value_error("Expected an undirected graph");
    auto& graph = G.cast<Graph&>();
    graph_mutation::Generation snapshot(graph);
    std::vector<unsigned char> seen(graph.node.size() + 1);
    std::vector<node_t> queue;
    py::list result;
    for (size_t i = 1; i < seen.size(); ++i) {
        if (seen[i]) continue;
        traverse(graph.adj, static_cast<node_t>(i), seen, queue);
        py::set component;
        for (auto v : queue) component.add(graph.id_to_node[py::int_(v)]);
        snapshot.check();
        result.append(component);
    }
    return result;
}

py::object connected_component_directed(py::object G) {
    bool is_directed = G.attr("is_directed")().cast<bool>();
    if (is_directed == false) {
        printf("connected_component_directed is designed for directed graphs.\n");
        return py::list();
    }
    auto& graph = G.cast<DiGraph&>();
    graph_mutation::Generation snapshot(graph);
    auto rows = graph.links(true, "", false);
    py::list result;
    // The linked representation numbers vertices from one.
    eg_scc::components(rows->n,
        [&](int u) { return rows->head[u + 1]; },
        [&](int, int& pos) {
            if (pos == -1) return -1;
            const auto& edge = rows->edges[pos];
            pos = edge.next;
            return edge.to - 1;
        },
        [&](const int* first, const int* last) {
            py::set component;
            while (last != first) component.add(graph.id_to_node[py::int_(*--last + 1)]);
            snapshot.check();
            result.append(component);
        });
    return result;
}

py::object _connected_components_gpu_native(py::object G, py::object directed) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    bool directed_mode = directed.cast<bool>();
    G_.gen_CSR();
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);

    std::vector<int> labels;
    double kernel_seconds = 0.0;
    int gpu_r = gpu_easygraph::connected_components(
        csr_graph->V,
        csr_graph->E,
        directed_mode,
        labels,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::dict out;
    py::dict values;
    const int n = eg_result::rows(*csr_graph, labels.size());
    for (int i = 0; i < n; ++i) {
        values[eg_result::label(G_, *csr_graph, i)] = py::int_(labels[i]);
    }
    out["labels"] = values;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
#else
    py::dict out;
    out["labels"] = py::dict();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}

py::object _connected_components_gpu_native_dense(py::object G, py::object directed) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    bool directed_mode = directed.cast<bool>();
    G_.gen_CSR();
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);

    std::vector<int> labels;
    double kernel_seconds = 0.0;
    int gpu_r = gpu_easygraph::connected_components(
        csr_graph->V,
        csr_graph->E,
        directed_mode,
        labels,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::dict out;
    py::array_t<int> labels_dense(labels.size());
    if (!labels.empty()) {
        std::copy(labels.begin(), labels.end(), labels_dense.mutable_data());
    }
    out["labels_dense"] = labels_dense;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
#else
    py::dict out;
    out["labels_dense"] = py::list();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}

py::object _connected_components_gpu_native_sets(py::object G, py::object directed) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    bool directed_mode = directed.cast<bool>();
    G_.gen_CSR();
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);

    std::vector<int> labels;
    double kernel_seconds = 0.0;
    int gpu_r = gpu_easygraph::connected_components(
        csr_graph->V,
        csr_graph->E,
        directed_mode,
        labels,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    const int n = eg_result::rows(*csr_graph, labels.size());
    int max_label = -1;
    for (int i = 0; i < n; ++i) {
        if (labels[i] > max_label) max_label = labels[i];
    }

    py::list components;
    if (max_label < 0) {
        py::dict out;
        out["components"] = components;
        out["kernel_seconds"] = py::float_(kernel_seconds);
        return out;
    }

    std::vector<int> counts((size_t)max_label + 1, 0);
    for (int i = 0; i < n; ++i) {
        int lab = labels[i];
        if (lab >= 0 && lab <= max_label) ++counts[(size_t)lab];
    }

    // Singleton-heavy SCC outputs are common on web graphs. Avoid routing each
    // singleton through an unordered_map and only allocate grouped sets for
    // labels that actually need aggregation.
    std::unordered_map<int, py::set> grouped;
    for (int i = 0; i < n; ++i) {
        int lab = labels[i];
        if (lab < 0 || lab > max_label) continue;
        py::object node = eg_result::label(G_, *csr_graph, i);
        if (counts[(size_t)lab] == 1) {
            py::set comp;
            comp.add(node);
            components.append(comp);
        } else {
            py::set& comp = grouped[lab];
            comp.add(node);
        }
    }

    for (auto& kv : grouped) {
        components.append(kv.second);
    }

    py::dict out;
    out["components"] = components;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
#else
    py::dict out;
    out["components"] = py::list();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}
