#include "path.h"
#include "../selected_labels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

#include "../../classes/graph.h"
#include "../../common/utils.h"
#include "../../runtime/egmgpu_host_partitions.h"

namespace {

double farthest(const Graph_L& graph, int source, std::vector<int>& distance,
                std::vector<int>& queue) {
    if (!graph.unit) {
        const auto costs = _dijkstra(graph, source, -1);
        return *std::max_element(costs.begin() + 1, costs.end());
    }
    // Reuse one contiguous queue per worker. Entries are in level order.
    distance.assign(graph.n + 1, -1);
    queue.clear();
    queue.push_back(source);
    distance[source] = 0;
    for (size_t i = 0; i < queue.size(); ++i) {
        const int u = queue[i];
        for (int p = graph.head[u]; p != -1; p = graph.edges[p].next) {
            const int v = graph.edges[p].to;
            if (distance[v] >= 0) continue;
            distance[v] = distance[u] + 1;
            queue.push_back(v);
        }
    }
    return queue.size() == static_cast<size_t>(graph.n) ? distance[queue.back()] : -1.;
}

}  // namespace

py::object eccentricity(py::object G, py::object v, py::object sp, py::object weight) {
    if (py::isinstance<py::list>(v)) v = easygraph::selected_labels(v);
    // Supplied lengths need the same mapping and connectivity checks on
    // both graph types. Do not rebuild an adjacency layout for this case.
    if (!sp.is_none())
        return py::module_::import("easygraph.functions.path.diameter")
            .attr("_from_distances")(G, v, sp);

    Graph& graph = G.cast<Graph&>();
    const bool single = !v.is_none() && G.contains(v);
    const auto labels = easygraph::selected_labels(G.attr("nbunch_iter")(v));
    if (labels.empty()) return py::dict();
    const bool directed = G.attr("is_directed")().cast<bool>();
    const auto links = eg_path::links(graph, directed, weight_to_string(weight), !weight.is_none());
    links->check_distances();
    std::vector<node_t> ids;
    ids.reserve(labels.size());
    for (auto node : labels) ids.push_back(eg_path::vertex(graph, *links, node));

    std::vector<double> result(ids.size());
    std::atomic<bool> connected{true};
    {
        py::gil_scoped_release release;
        // Bound additional queues and use the same host worker limits as
        // graph preparation. Each worker owns a contiguous range of sources.
        const size_t bytes = static_cast<size_t>(links->n) * 8 +
                             (links->unit ? 0 : links->edges.size() * 32);
        const size_t limit = 1 + (64u << 20) / std::max<size_t>(1, bytes);
        const size_t tasks = std::min({ids.size(), limit, size_t(8)});
        const size_t work = bytes + links->edges.size() * sizeof(LinkEdge);
        easygraph::egmgpu::host_partition_tasks(tasks, work * ids.size(), [&](size_t task) {
            std::vector<int> distance, queue;
            const size_t end = (task + 1) * ids.size() / tasks;
            for (size_t i = task * ids.size() / tasks; i < end; ++i) {
                if (!connected.load(std::memory_order_relaxed)) break;
                result[i] = farthest(*links, ids[i], distance, queue);
                if (result[i] < 0 || !std::isfinite(result[i]))
                    connected.store(false, std::memory_order_relaxed);
            }
        });
    }
    if (!connected) {
        const auto error = py::module_::import("easygraph").attr("EasyGraphError");
        PyErr_SetString(error.ptr(), directed
            ? "Found infinite path length because the digraph is not strongly connected"
            : "Found infinite path length because the graph is not connected");
        throw py::error_already_set();
    }
    if (single) return py::float_(result.front());
    py::dict out;
    for (size_t i = 0; i < result.size(); ++i) out[labels[i]] = result[i];
    return out;
}
