#ifdef _OPENMP
#include <omp.h>
#endif
#include "mst.h"

#include <cmath>

#include "../../classes/graph.h"
#include "../../classes/native_views.h"
#include "../../common/csr_results.h"
#include "../../common/utils.h"
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

struct IntUnionFind {
    std::vector<int> parent;
    std::vector<int> rank;
    int component_count;

    IntUnionFind(int n) : parent(n), rank(n, 0), component_count(n) {
        for (int i = 0; i < n; i++) parent[i] = i;
    }

    int find(int i) {
        if (parent[i] == i) return i;
        return parent[i] = find(parent[i]);
    }

    int find_readonly(int i) const {
        while (i != parent[i]) {
            i = parent[i];
        }
        return i;
    }

    bool unite(int i, int j) {
        int root_i = find(i);
        int root_j = find(j);
        if (root_i != root_j) {
            if (rank[root_i] < rank[root_j]) parent[root_i] = root_j;
            else if (rank[root_i] > rank[root_j]) parent[root_j] = root_i;
            else { parent[root_i] = root_j; rank[root_j]++; }
            component_count--;
            return true;
        }
        return false;
    }
};

namespace {

struct ForestEdge {
    double cost;
    node_t u, v;
    bool operator>(const ForestEdge& other) const { return cost > other.cost; }
};

class Forest {
  public:
    const Graph& graph;
    const std::string key;
    const bool weighted, with_data, skip_nan;
    const int sign;
    py::list result;

    Forest(const Graph& g, const py::object& minimum, const py::object& weight,
           const py::object& data, const py::object& ignore_nan)
        : graph(g), key(weight_to_string(weight)), weighted(!weight.is_none()),
          with_data(data.cast<bool>()), skip_nan(ignore_nan.cast<bool>()),
          sign(minimum.cast<bool>() ? 1 : -1) {}

    double cost(const edge_attr_dict_factory& attrs) const {
        if (!weighted) return sign;
        const auto item = attrs.find(key);
        const double value = item == attrs.end() ? 1. : item->second;
        if (std::isnan(value) && !skip_nan)
            throw py::value_error("NaN found as an edge weight.");
        return value * sign;
    }

    void append(const ForestEdge& edge) {
        const py::object u = graph.id_to_node[py::int_(edge.u)];
        const py::object v = graph.id_to_node[py::int_(edge.v)];
        if (with_data)
            result.append(py::make_tuple(u, v, attr_to_dict(graph.adj.at(edge.u).at(edge.v))));
        else
            result.append(py::make_tuple(u, v));
    }
};

}  // namespace

py::object kruskal_mst_edges(py::object G, py::object minimum, py::object weight,
                             py::object data, py::object ignore_nan) {
    Forest forest(G.cast<Graph&>(), minimum, weight, data, ignore_nan);
    std::vector<ForestEdge> edges;
    // Each undirected edge participates once. Copy attributes only for
    // the selected edges and keep the public order among equal weights.
    native_views::visit(forest.graph, py::isinstance<DiGraph>(G), [&](node_t u, node_t v,
                                                   const edge_attr_dict_factory& attrs) {
        const double cost = forest.cost(attrs);
        if (u != v && !std::isnan(cost)) edges.push_back({cost, u, v});
    });
    std::stable_sort(edges.begin(), edges.end(), [](const ForestEdge& a, const ForestEdge& b) {
        return a.cost < b.cost;
    });
    IntUnionFind sets(forest.graph.id);
    for (const auto& edge : edges) {
        if (sets.unite(edge.u - 1, edge.v - 1)) forest.append(edge);
        if (sets.component_count == 1) break;
    }
    return forest.result;
}

py::object prim_mst_edges(py::object G, py::object minimum, py::object weight,
                          py::object data, py::object ignore_nan) {
    Forest forest(G.cast<Graph&>(), minimum, weight, data, ignore_nan);
    std::vector<unsigned char> taken(forest.graph.node.size() + 1);
    std::priority_queue<ForestEdge, std::vector<ForestEdge>, std::greater<ForestEdge>> frontier;
    auto visit = [&](node_t u) {
        taken[u] = 1;
        for (const auto& item : forest.graph.adj.at(u)) {
            const node_t v = item.first;
            if (v != u && taken[v]) continue;
            const double cost = forest.cost(item.second);
            if (u != v && !std::isnan(cost)) frontier.push({cost, u, v});
        }
    };
    for (const auto& row : forest.graph.node) {
        if (taken[row.first]) continue;
        visit(row.first);
        while (!frontier.empty()) {
            const auto edge = frontier.top();
            frontier.pop();
            if (taken[edge.v]) continue;
            forest.append(edge);
            visit(edge.v);
        }
    }
    return forest.result;
}

#ifdef EASYGRAPH_ENABLE_GPU
static int run_native_gpu_mst(
    const std::shared_ptr<CSRGraph>& csr_graph,
    const py::object& weight,
    const std::string& weight_key,
    std::vector<int>& mst_src,
    std::vector<int>& mst_dst,
    std::vector<double>& mst_weight,
    double* kernel_seconds
) {
    const auto& projection = csr_graph->undirected_projection;
    if (projection) {
        static const std::vector<double> unit_weights;
        const std::vector<double>* weights = &unit_weights;
        if (!weight.is_none()) {
            if (projection->lower_W.size() != projection->lower_E.size() ||
                projection->weight_key != weight_key) {
                return gpu_easygraph::EG_UNSUPPORTED_GRAPH;
            }
            weights = &projection->lower_W;
        }
        return gpu_easygraph::mst_single_incidence(
            projection->lower_V,
            projection->lower_E,
            *weights,
            mst_src,
            mst_dst,
            mst_weight,
            kernel_seconds
        );
    }

    std::vector<double>* weights = weight.is_none()
        ? &(csr_graph->unweighted_W)
        : csr_graph->W_map.find(weight_key)->second.get();
    return gpu_easygraph::mst(
        csr_graph->V,
        csr_graph->E,
        *weights,
        mst_src,
        mst_dst,
        mst_weight,
        kernel_seconds
    );
}
#endif

py::object _mst_gpu_native(py::object G, py::object weight) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    std::string weight_key = weight_to_string(weight);
    if (weight.is_none()) {
        G_.gen_CSR();
    } else {
        G_.gen_CSR(weight_key);
    }
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);
    std::vector<int> mst_src;
    std::vector<int> mst_dst;
    std::vector<double> mst_weight;
    double kernel_seconds = 0.0;
    int gpu_r = run_native_gpu_mst(
        csr_graph,
        weight,
        weight_key,
        mst_src,
        mst_dst,
        mst_weight,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::list edges;
    const int n = eg_result::rows(*csr_graph);
    const int limit = std::min({(int)mst_src.size(), (int)mst_dst.size(), (int)mst_weight.size()});
    for (int i = 0; i < limit; ++i) {
        int su = mst_src[i];
        int sv = mst_dst[i];
        if (su < 0 || sv < 0 || su >= n || sv >= n)
            throw std::runtime_error("MST result has an invalid endpoint");
        edges.append(py::make_tuple(
            eg_result::label(G_, *csr_graph, su),
            eg_result::label(G_, *csr_graph, sv),
            py::float_(mst_weight[i])
        ));
    }
    py::dict out;
    out["edges"] = edges;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
#else
    py::dict out;
    out["edges"] = py::list();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}

py::object _mst_gpu_native_index_edges(py::object G, py::object weight) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    std::string weight_key = weight_to_string(weight);
    if (weight.is_none()) {
        G_.gen_CSR();
    } else {
        G_.gen_CSR(weight_key);
    }
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);
    std::vector<int> mst_src;
    std::vector<int> mst_dst;
    std::vector<double> mst_weight;
    double kernel_seconds = 0.0;
    int gpu_r = run_native_gpu_mst(
        csr_graph,
        weight,
        weight_key,
        mst_src,
        mst_dst,
        mst_weight,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::dict out;
    py::list index_edges;
    const int limit = std::min({(int)mst_src.size(), (int)mst_dst.size(), (int)mst_weight.size()});
    for (int i = 0; i < limit; ++i) {
        index_edges.append(py::make_tuple(
            py::int_(mst_src[i]),
            py::int_(mst_dst[i]),
            py::float_(mst_weight[i])
        ));
    }
    out["index_edges"] = index_edges;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
#else
    py::dict out;
    out["index_edges"] = py::list();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}

py::object _mst_gpu_native_tree(py::object G, py::object weight) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    std::string weight_key = weight_to_string(weight);
    if (weight.is_none()) {
        G_.gen_CSR();
    } else {
        G_.gen_CSR(weight_key);
    }
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);
    std::vector<int> mst_src;
    std::vector<int> mst_dst;
    std::vector<double> mst_weight;
    double kernel_seconds = 0.0;
    int gpu_r = run_native_gpu_mst(
        csr_graph,
        weight,
        weight_key,
        mst_src,
        mst_dst,
        mst_weight,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::object tree = py::module_::import("easygraph").attr("Graph")();
    py::dict node_dict;
    py::dict node_index;
    const int n = csr_graph->contiguous_zero_based
        ? static_cast<int>(csr_graph->node_count)
        : static_cast<int>(csr_graph->nodes.size());
    if (!csr_graph->contiguous_zero_based) {
        const std::vector<node_t>& nodes = csr_graph->nodes;
        for (int i = 0; i < n; ++i) {
            node_t internal_id = nodes[i];
            py::object node = G_.id_to_node[py::cast(internal_id)];
            node_dict[node] = py::dict();
            node_index[node] = py::int_(i);
        }
    }

    const int limit = std::min({(int)mst_src.size(), (int)mst_dst.size(), (int)mst_weight.size()});
    py::array_t<int> src_arr(limit);
    py::array_t<int> dst_arr(limit);
    py::array_t<double> weight_arr(limit);
    int* src_data = src_arr.mutable_data();
    int* dst_data = dst_arr.mutable_data();
    double* weight_data = weight_arr.mutable_data();
    for (int i = 0; i < limit; ++i) {
        src_data[i] = mst_src[i];
        dst_data[i] = mst_dst[i];
        weight_data[i] = mst_weight[i];
    }

    tree.attr("_node") = node_dict;
    tree.attr("_adj") = py::dict();
    tree.attr("_node_index") = node_index;
    tree.attr("_id") = py::int_(n);
    py::dict cache;
    cache["_lazy_edge_arrays"] = py::make_tuple(src_arr, dst_arr, weight_arr, weight);
    tree.attr("cache") = cache;

    py::dict out;
    out["tree"] = tree;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
#else
    py::dict out;
    out["tree"] = py::none();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}

struct CompactEdge {
    int u, v, id;
    double wt;
};

struct AtomicBest {
    std::atomic<int> edge_idx;
    AtomicBest() : edge_idx(-1) {}
    AtomicBest(const AtomicBest& other) : edge_idx(other.edge_idx.load()) {}
};

py::object boruvka_mst_edges(py::object G, py::object minimum, py::object weight, py::object data, py::object ignore_nan) {
    Graph& G_ = G.cast<Graph&>();
    const bool weighted = !weight.is_none();
    const auto weight_key = weighted ? weight_to_string(weight) : std::string();
    int sign = minimum.cast<bool>() ? 1 : -1;
    bool return_data = data.cast<bool>();
    bool ignore_n = ignore_nan.cast<bool>();

    const auto coo = weighted ? G_.gen_COO(weight_key) : G_.gen_COO();
    int num_nodes = coo->nodes.size();
    int num_edges = coo->row.size();

    if (num_nodes == 0) return py::list();

    std::vector<CompactEdge> active_edges;
    active_edges.reserve(num_edges / 2);
    const bool directed = py::isinstance<DiGraph>(G);
    
    const auto* costs = weighted ? coo->W_map.at(weight_key).get() : nullptr;

    for (int i = 0; i < num_edges; ++i) {
        if (!directed && coo->row[i] > coo->col[i]) continue;
        const double wt = costs ? (*costs)[i] * sign : sign;
        if (std::isnan(wt)) {
            if (!ignore_n) {
                throw py::value_error("NaN found as an edge weight.");
            }
            continue;
        }
        if (coo->row[i] != coo->col[i]) active_edges.push_back({coo->row[i], coo->col[i], i, wt});
    }

    IntUnionFind uf(num_nodes);
    std::vector<bool> in_mst(num_edges, false);
    {
        py::gil_scoped_release release;
        
        while (uf.component_count > 1) {
            std::vector<AtomicBest> best_at(num_nodes);
            bool changed = false;

            #pragma omp parallel for if(active_edges.size() >= 32768)
            for (int i = 0; i < (int)active_edges.size(); ++i) {
                int root_u = uf.find_readonly(active_edges[i].u);
                int root_v = uf.find_readonly(active_edges[i].v);   

                if (root_u != root_v) {
                    auto update_best = [&](int root, int edge_idx) {
                        int current = best_at[root].edge_idx.load(std::memory_order_relaxed);
                        while (current == -1 || active_edges[edge_idx].wt < active_edges[current].wt ||
                               (active_edges[edge_idx].wt == active_edges[current].wt &&
                                edge_idx < current)) {
                            if (best_at[root].edge_idx.compare_exchange_weak(current, edge_idx)) break;
                        }
                    };
                    update_best(root_u, i);
                    update_best(root_v, i);
                }
            }

            for (int i = 0; i < num_nodes; ++i) {
                int e_idx = best_at[i].edge_idx.load();
                if (e_idx != -1) {
                    const auto& e = active_edges[e_idx];
                    if (uf.unite(e.u, e.v)) {
                        in_mst[e.id] = true;
                        changed = true;
                    }
                }
            }

            if (!changed) break;

            auto new_end = std::remove_if(active_edges.begin(), active_edges.end(), [&](const CompactEdge& e) {
                return uf.find(e.u) == uf.find(e.v);
            });
            active_edges.erase(new_end, active_edges.end());
        }
    }

    if (G_.coo_graph != coo) throw std::runtime_error("Graph changed during forest construction");
    py::list ret;
    for (int i = 0; i < num_edges; ++i) {
        if (in_mst[i]) {
            node_t u = coo->nodes[coo->row[i]];
            node_t v = coo->nodes[coo->col[i]];
            
            py::object u_obj = G_.id_to_node[py::cast(u)];
            py::object v_obj = G_.id_to_node[py::cast(v)];

            if (return_data) {
                const auto& edge_attr = G_.adj.at(u).at(v);
                ret.append(py::make_tuple(u_obj, v_obj, attr_to_dict(edge_attr)));
            } else {
                ret.append(py::make_tuple(u_obj, v_obj));
            }
        }
    }

    return ret;
}
