#include "centrality.h"

#include "../../classes/native_views.h"

namespace {
py::object centrality(py::object input, bool include_out, bool include_in) {
    auto& graph = input.cast<Graph&>();
    const bool directed = py::isinstance<DiGraph>(input);
    const auto* incoming = directed && include_in ? &input.cast<DiGraph&>().pred : nullptr;
    const auto* outgoing = include_out ? &graph.adj : nullptr;
    const auto n = graph.node.size();
    const double scale = n > 1 ? 1. / (n - 1) : 0.;
    // Match EasyGraph's Python degree() default, including the "weight"
    // attribute, self loops, isolates and the singleton convention.
    const std::string key("weight");
    py::dict result;
    for (size_t i = 1; i <= n; ++i) {
        const auto u = static_cast<node_t>(i);
        native_views::Total degree;
        if (outgoing) degree.accumulate(outgoing->at(u), directed ? 0 : u, &key);
        if (incoming) degree.accumulate(incoming->at(u), 0, &key);
        result[graph.id_to_node[py::int_(u)]] = n == 1 ? 1. : degree.sum * scale;
    }
    return result;
}
}  // namespace

py::object degree_centrality(py::object G) {
    return centrality(G, true, true);
}

py::object in_degree_centrality(py::object G) {
    return centrality(G, false, true);
}

py::object out_degree_centrality(py::object G) {
    return centrality(G, true, false);
}
