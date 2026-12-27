#pragma once

#include "../../common/common.h"

struct Graph;
struct Graph_L;

namespace eg_path {
std::shared_ptr<const Graph_L> links(Graph& graph, bool directed, const std::string& key,
                                     bool weighted, bool weak = false);
node_t vertex(Graph& graph, const Graph_L& layout, py::handle label,
              const char* role = nullptr, bool* warned = nullptr);
// When only an average is requested, accumulate before rounding each path.
struct DistanceSum {
    double value = 0.;
    double correction = 0.;
    py::object exact;
    bool connected = true;

    void add(const double* distances, size_t count, const py::object* wide = nullptr,
             bool signed_weights = false);
    double mean(int n) const;
};
std::vector<double> spfa(const Graph_L& graph, node_t start, DistanceSum* total = nullptr);
void floyd(double* distances, size_t n, bool checked, DistanceSum* total = nullptr);
}  // namespace eg_path

py::object _dijkstra_multisource(py::object G, py::object sources, py::object weight, py::object target);
py::object _dijkstra_multisource_gpu_dense(py::object G, py::object sources, py::object weight, py::object target);
py::object _bellman_ford_multisource_gpu_dense(py::object G, py::object sources, py::object weight, py::object target);
py::object dijkstra_rows(py::object G, py::object sources, py::object weight, py::object target);
py::dict dijkstra_distances(py::object G, py::object source, const std::string& weight,
                            py::object target, py::object cutoff, bool both);
py::object _spfa(py::object G, py::object source, py::object weight);
py::object Floyd(py::object G,py::object weight);
py::object Prim(py::object G,py::object weight);
py::object Kruskal(py::object G,py::object weight);
py::object average_shortest_path_length(py::object G, py::object weight, py::object method);
py::object eccentricity(py::object G, py::object v, py::object sp, py::object weight);
