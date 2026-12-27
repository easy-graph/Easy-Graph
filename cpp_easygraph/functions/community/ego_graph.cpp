#include "ego_graph.h"
#include "subgraph.h"
#include "../../classes/graph.h"
#include "../../classes/directed_graph.h"
#include "../../classes/native_attributes.h"
#include "../../classes/csr_graph.h"
#include "../../common/utils.h"
#include "../../classes/linkgraph.h"
#include "../path/path.h"
#include <cmath>
#include <string>


struct _EgoGraphCore {
    std::shared_ptr<const Graph_L> G_l;
    std::vector<node_t> node_ids;                 
    std::unordered_map<node_t, int> node_to_idx;  
    py::dict id_to_node_py;
    bool weak;
    std::string weight_key;
};


static _EgoGraphCore _cpp_ego_graph_compute_impl(
    Graph& G_,
    py::object n,
    double radius_val,
    bool center_val,
    bool undirected_val,
    bool is_directed,
    const std::string& weight_key, bool weighted) {

    if (G_.csr_graph && G_.csr_graph->contiguous_zero_based)
        throw py::value_error("Native ego graph queries do not support bulk CSR storage");

    _EgoGraphCore out;
    const node_t center_id = native_views::lookup(G_, n);
    if (!center_id) {
        PyErr_Format(PyExc_KeyError, "Node %R is not in the graph.", n.ptr());
        throw py::error_already_set();
    }

    out.id_to_node_py = G_.id_to_node;

    out.weak = is_directed && undirected_val;
    if (out.weak && weighted) out.weight_key = weight_key;
    out.G_l = G_.links(is_directed, weight_key, weighted, undirected_val);
    out.G_l->check_distances();
    const auto dist = _dijkstra(*out.G_l, center_id, -1);
    int N = out.G_l->n;
    for (int i = 1; i <= N; i++) {
        if (!std::isfinite(dist[i]) || dist[i] > radius_val) continue;
        if (!center_val && i == (int)center_id) continue;
        out.node_to_idx[i] = (int)out.node_ids.size();
        out.node_ids.push_back(i);
    }
    return out;
}


static _EgoGraphCore _cpp_ego_graph_compute(
    py::object G,
    py::object n,
    py::object radius,
    py::object center,
    py::object undirected,
    py::object distance) {

    bool is_directed     = G.attr("is_directed")().cast<bool>();
    bool center_val      = center.cast<bool>();
    bool undirected_val  = undirected.cast<bool>();
    double radius_val    = radius.cast<double>();
    std::string weight_key = weight_to_string(distance);

    if (is_directed) {
        DiGraph& G_ = G.cast<DiGraph&>();
        return _cpp_ego_graph_compute_impl(
            G_, n, radius_val, center_val, undirected_val, is_directed, weight_key, !distance.is_none());
    } else {
        Graph& G_ = G.cast<Graph&>();
        return _cpp_ego_graph_compute_impl(
            G_, n, radius_val, center_val, undirected_val, is_directed, weight_key, !distance.is_none());
    }
}


py::object cpp_ego_graph(
    py::object G,
    py::object n,
    py::object radius,
    py::object center,
    py::object undirected,
    py::object distance) {

    _EgoGraphCore core = _cpp_ego_graph_compute(G, n, radius, center, undirected, distance);

    return nodes_subgraph_cpp(G, core.node_ids);
}


py::object cpp_ego_graph_csr(
    py::object G,
    py::object n,
    py::object radius,
    py::object center,
    py::object undirected,
    py::object distance) {

    _EgoGraphCore core = _cpp_ego_graph_compute(G, n, radius, center, undirected, distance);

    int n_nodes = (int)core.node_ids.size();
    if (n_nodes == 0) {
        return py::dict();
    }

    std::vector<int> V(n_nodes + 1, 0);
    std::vector<int> E;
    std::vector<double> W;
    const auto& graph = G.cast<Graph&>();
    const bool weighted = !distance.is_none();

    for (int new_u = 0; new_u < n_nodes; new_u++) {
        node_t u = core.node_ids[new_u];
        if (core.weak) {
            // The search projection merges opposite costs and adds reverse arcs.
            // Only the original outgoing rows describe the induced subgraph.
            for (const auto& edge : graph.adj.at(u)) {
                const auto it = core.node_to_idx.find(edge.first);
                if (it == core.node_to_idx.end()) continue;
                const auto& attrs = edge.second;
                const auto cost = weighted ? attrs.find(core.weight_key) : attrs.end();
                E.push_back(it->second);
                W.push_back(cost == attrs.end() ? 1. : cost->second);
            }
        } else {
            for (int e = core.G_l->head[u]; e != -1 && e <= core.G_l->e; e = core.G_l->edges[e].next) {
                const auto& edge = core.G_l->edges[e];
                const auto it = core.node_to_idx.find(edge.to);
                if (it == core.node_to_idx.end()) continue;
                E.push_back(it->second);
                W.push_back(edge.w);
            }
        }
        V[new_u + 1] = static_cast<int>(E.size());
    }

    py::list original_nodes;
    for (node_t internal_id : core.node_ids) {
        original_nodes.append(core.id_to_node_py[py::cast(internal_id)]);
    }

    py::dict result;
    result["nodes"] = original_nodes;
    result["V"] = py::cast(V);
    result["E"] = py::cast(E);
    result["W"] = py::cast(W);

    return result;
}
