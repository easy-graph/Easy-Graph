#include "path.h"

#include "../../classes/graph.h"
#include "../../common/csr_results.h"
#include "../../common/utils.h"
#include "../components/connected.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {
double bfs_sum(const Graph_L& graph, int source) {
    std::vector<int> distance(graph.n + 1, -1);
    std::vector<int> queue;
    queue.reserve(graph.n);
    queue.push_back(source);
    distance[source] = 0;
    double sum = 0.0;
    for (size_t i = 0; i < queue.size(); ++i) {
        const int u = queue[i];
        sum += distance[u];
        for (int p = graph.head[u]; p != -1; p = graph.edges[p].next) {
            const int v = graph.edges[p].to;
            if (distance[v] >= 0) continue;
            distance[v] = distance[u] + 1;
            queue.push_back(v);
        }
    }
    return queue.size() == static_cast<size_t>(graph.n)
        ? sum : std::numeric_limits<double>::infinity();
}

double dijkstra_sum(const Graph_L& graph, int source) {
    const auto distances = _dijkstra(graph, source, -1);
    return std::accumulate(distances.begin() + 1, distances.end(), 0.);
}

[[noreturn]] void graph_error(const char* name, const char* message) {
    const py::object type = py::module_::import("easygraph.exception").attr(name);
    PyErr_SetString(type.ptr(), message);
    throw py::error_already_set();
}

// A callable may assign different costs in the two directions. Traverse
// immutable endpoints and never retain a live adjacency iterator across it.
std::shared_ptr<const Graph_L> callback_links(Graph& graph, bool directed, py::object weight) {
    const auto csr = graph.gen_CSR();
    const auto generation = graph.mutation_generation;
    const int n = eg_result::rows(*csr);
    if (csr->contiguous_zero_based || n != graph.id)
        throw py::value_error("Callable weights require native node labels");
    auto result = std::make_shared<Graph_L>(n, directed);
    result->edges.reserve(csr->E.size() + 1);
    for (int i = 0; i < n; ++i) {
        const auto u = csr->nodes[i];
        const py::object a = graph.id_to_node[py::int_(u)];
        for (int p = csr->V[i]; p < csr->V[i + 1]; ++p) {
            const auto v = csr->nodes[csr->E[p]];
            const py::object b = graph.id_to_node[py::int_(v)];
            const auto cost = weight(a, b, attr_to_dict(graph.adj.at(u).at(v))).cast<double>();
            if (graph.mutation_generation != generation || graph.csr_graph != csr)
                throw std::runtime_error("Graph changed while evaluating edge weights");
            result->add_weighted_edge(u, v, cost);
        }
    }
    return result;
}
}  // namespace

py::object average_shortest_path_length(py::object G, py::object weight, py::object method) {
    auto& graph = G.cast<Graph&>();
    const std::string name = method.is_none() ? (weight.is_none() ? "unweighted" : "dijkstra")
        : py::isinstance<py::str>(method) ? method.cast<std::string>() : "";
    const bool bfs = name == "unweighted" || name == "single_source_bfs";
    const bool bellman = name == "bellman-ford";
    const bool floyd = name == "Floyed" || name == "Floyd" ||
                       name == "floyd-warshall" || name == "floyd-warshall-numpy";
    if (!bfs && !bellman && !floyd && name != "dijkstra")
        throw py::value_error("method not supported: " + py::str(method).cast<std::string>());

    const bool is_directed = G.attr("is_directed")().cast<bool>();
    if (graph.node.empty())
        graph_error("EasyGraphPointlessConcept",
                    "the null graph has no paths, thus there is no average shortest path length");
    if (graph.node.size() == 1) return py::float_(0.);
    if (!connected_for_paths(graph))
        graph_error("EasyGraphError", is_directed ? "Graph is not strongly connected."
                                                  : "Graph is not connected.");
    const bool weighted = !bfs && !weight.is_none();
    const auto layout = weighted && PyCallable_Check(weight.ptr())
        ? callback_links(graph, is_directed, weight)
        : eg_path::links(graph, is_directed, weighted ? weight.cast<std::string>() : "", weighted);
    const auto& G_l = *layout;
    const int N = G_l.n;

    eg_path::DistanceSum total;
    if (floyd) {
        if (!G_l.finite) throw py::value_error("Distances must be finite");
        const size_t n = N;
        if (n > std::vector<double>().max_size() / n)
            throw py::value_error("Distance matrix is too large");
        std::vector<double> matrix;
        const double limit = std::numeric_limits<double>::max() / n;
        bool checked = !G_l.nonnegative;
        {
            py::gil_scoped_release release;
            matrix.assign(n * n, std::numeric_limits<double>::infinity());
            for (int u = 1; u <= N; ++u) {
                auto* row = matrix.data() + (u - 1) * n;
                row[u - 1] = 0.;
                for (int p = G_l.head[u]; p != -1; p = G_l.edges[p].next) {
                    const auto& edge = G_l.edges[p];
                    checked |= edge.w > limit;
                    row[edge.to - 1] = std::min(row[edge.to - 1], edge.w);
                }
            }
        }
        eg_path::floyd(matrix.data(), n, checked, &total);
    } else if (bellman) {
        // SPFA is the queue-based Bellman-Ford implementation.
        for (int i = 1; i <= N && total.connected; ++i)
            eg_path::spfa(G_l, i, &total);
    } else {
        G_l.check_distances();
        std::vector<double> sums(N);
        {
            py::gil_scoped_release release;
            #pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < N; ++i)
                sums[i] = G_l.unit ? bfs_sum(G_l, i + 1) : dijkstra_sum(G_l, i + 1);
        }
        // The exact accumulator owns Python integers. Only use it after the
        // workers finish. Replay just the rows whose paths or sums overflowed.
        for (int i = 0; i < N && total.connected; ++i) {
            if (!G_l.unit && !std::isfinite(sums[i]))
                eg_path::spfa(G_l, i + 1, &total);
            else
                total.add(&sums[i], 1);
        }
    }

    if (!total.connected)
        graph_error("EasyGraphError", is_directed ? "Graph is not strongly connected."
                                                  : "Graph is not connected.");

    return py::float_(total.mean(N));
}
