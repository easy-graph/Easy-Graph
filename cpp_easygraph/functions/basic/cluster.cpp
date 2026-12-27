#include "cluster.h"
#include <algorithm>
#include "../../classes/graph.h"
#include "../../common/csr_results.h"
#include "../../classes/directed_graph.h"
#include "../../common/utils.h"
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

template <typename Attributes>
static weight_t edge_value(const Attributes& attr, const std::string& key) {
	const auto it = attr.find(key);
	return it == attr.end() ? 1 : it->second;
}

static weight_t clustering_scale(const adj_dict_factory& adj, const std::string& key) {
	weight_t high = 0, low = 0;
	bool first = true;
	for (const auto& row : adj) {
		for (const auto& edge : row.second) {
			const auto w = edge_value(edge.second, key);
			high = first ? w : std::max(high, w);
			low = std::min(low, w);
			first = false;
		}
	}
	// Zero-strength ties contribute zero. A zero maximum can coexist with negative ties.
	return high != 0 ? high : (low != 0 ? -low : 1);
}

namespace {

using Neighborhood = std::unordered_map<node_t, double>;

struct Strength {
    const std::string key;
    const bool weighted;
    const double scale;

    double operator()(const edge_attr_dict_factory& attrs) const {
        return weighted ? std::cbrt(edge_value(attrs, key) / scale) : 1.;
    }
};

// Intersect the smaller row with the larger one. Each pair of neighbors
// is closed at most once per orientation, including reciprocal arcs.
double closed(const Neighborhood& neighbors, node_t u, const adj_attr_dict_factory& row,
              const Strength& strength) {
    double sum = 0;
    if (row.size() < neighbors.size()) {
        for (const auto& edge : row) {
            if (edge.first <= u) continue;
            const auto v = neighbors.find(edge.first);
            if (v != neighbors.end()) sum += v->second * strength(edge.second);
        }
    } else {
        for (const auto& v : neighbors) {
            if (v.first <= u) continue;
            const auto edge = row.find(v.first);
            if (edge != row.end()) sum += v.second * strength(edge->second);
        }
    }
    return sum;
}

double coefficient(node_t center, const adj_dict_factory& adj, const adj_dict_factory* pred,
                   const Strength& strength, Neighborhood& neighbors) {
    const auto& out = adj.at(center);
    const double degree = out.size() - out.count(center)
        + (pred ? pred->at(center).size() - pred->at(center).count(center) : 0);
    if (degree < 2) return 0;
    neighbors.clear();
    for (const auto& edge : out)
        if (edge.first != center) neighbors[edge.first] = strength(edge.second);
    if (pred) {
        for (const auto& edge : pred->at(center))
            if (edge.first != center) neighbors[edge.first] += strength(edge.second);
    }
    if (neighbors.size() < 2) return 0;
    double triangles = 0;
    for (const auto& u : neighbors) {
        if (!u.second) continue;
        double joined = closed(neighbors, u.first, adj.at(u.first), strength);
        if (pred) joined += closed(neighbors, u.first, pred->at(u.first), strength);
        triangles += u.second * joined;
    }
    if (!pred) return 2 * triangles / (degree * (degree - 1));
    const double reciprocal = degree - neighbors.size();
    return triangles / (degree * (degree - 1) - 2 * reciprocal);
}

}  // namespace

py::object clustering(py::object G, py::object nodes, py::object weight) {
    const auto& graph = G.cast<Graph&>();
    const auto* pred = G.attr("is_directed")().cast<bool>() ? &G.cast<DiGraph&>().pred : nullptr;
    const auto key = weight_to_string(weight);
    const Strength strength{key, !weight.is_none(),
                            weight.is_none() ? 1. : clustering_scale(graph.adj, key)};
    Neighborhood neighbors;
    py::dict result;
    for (auto label : G.attr("nbunch_iter")(nodes)) {
        const auto id = graph.node_to_id[label].cast<node_t>();
        result[label] = coefficient(id, graph.adj, pred, strength, neighbors);
    }
    if (G.contains(nodes)) return result[nodes];
    return result;
}

static py::dict clustering_gpu_result(const py::object& G, bool dense) {
    py::dict out;
    double kernel_seconds = 0.0;
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    const bool directed = G.attr("is_directed")().cast<bool>();
    G_.gen_CSR();
    const auto csr_graph = G_.csr_graph;
    if (directed && !csr_graph->undirected_projection) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_easygraph::EG_UNSUPPORTED_GRAPH));
    }
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);
    const int n = eg_result::rows(*csr_graph);
    py::array_t<double> scores(n);
    double* data = scores.mutable_data();
    int gpu_r;
    if (directed) {
        const auto& projection = *csr_graph->undirected_projection;
        gpu_r = gpu_easygraph::clustering_forward_into(
            projection.forward_V, projection.forward_E, projection.degree,
            data, n, &kernel_seconds);
    } else {
        gpu_r = gpu_easygraph::clustering_into(
            csr_graph->V, csr_graph->E, directed, data, n, &kernel_seconds);
    }
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    if (dense) {
        out["values_dense"] = scores;
    } else {
        py::dict values;
        for (int i = 0; i < n; ++i) {
            values[eg_result::label(G_, *csr_graph, i)] = py::float_(data[i]);
        }
        out["values"] = values;
    }
#else
    if (dense) out["values_dense"] = py::list();
    else out["values"] = py::dict();
#endif
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
}

py::object _clustering_gpu_native(py::object G) {
    return clustering_gpu_result(G, false);
}

py::object _clustering_gpu_native_dense(py::object G) {
    return clustering_gpu_result(G, true);
}
