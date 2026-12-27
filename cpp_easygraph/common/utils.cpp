#include "utils.h"
#include "../classes/graph.h"
#include "../classes/linkgraph.h"
#include "../classes/native_views.h"

py::object attr_to_dict(const node_attr_dict_factory& attr) {
	py::dict attr_dict = py::dict();
	for (const auto& kv : attr) {
		attr_dict[py::cast(kv.first)] = kv.second;
	}
	return attr_dict;
}

std::string weight_to_string(py::object weight) {
	if (!py::isinstance<py::str>(weight)) {
		if (!weight.is_none()) {
			py::module_::import("warnings").attr("warn")(py::str(weight) + py::str(" would be transformed into an instance of str."));
		}
		weight = py::str(weight);
	}
	std::string weight_key = weight.cast<std::string>();
	return weight_key;
}

py::object py_sum(py::object o) {
	py::object sum = py::module_::import("builtins").attr("sum");
	return sum(o);
}

namespace {
Graph_L make_links(Graph& graph, bool directed, const std::string& key,
                   bool degree, bool reverse, bool weighted, bool weak) {
    if (graph.node.size() >= static_cast<size_t>(std::numeric_limits<int>::max()))
        throw py::value_error("Too many vertices for a native link graph");
    Graph_L result(static_cast<int>(graph.node.size()), directed && !weak, degree);
    size_t arcs = 0;
    for (const auto& row : graph.adj) arcs += row.second.size();
    if (arcs >= static_cast<size_t>(std::numeric_limits<int>::max()))
        throw py::value_error("Too many arcs for a native link graph");
    result.edges.reserve(arcs + 1);
    auto emit = [&](node_t u, node_t v, weight_t cost) {
        if (result.e >= std::numeric_limits<int>::max() - 1)
            throw py::value_error("Too many arcs for a native link graph");
        if (reverse) std::swap(u, v);
        result.add_weighted_edge(u, v, cost);
    };
    auto cost = [&](const edge_attr_dict_factory& data) {
        if (!weighted) return 1.;
        auto found = data.find(key);
        return found != data.end() ? found->second : 1.;
    };
    native_views::visit(graph, directed, [&](node_t u, node_t v, const edge_attr_dict_factory& data) {
        auto w = cost(data);
        // A weak ego neighbourhood can be reached from either endpoint.
        // Use the cheaper direction when both arcs exist.
        if (weak && directed) {
            const auto& other = graph.adj.at(v);
            auto back = other.find(u);
            if (back != other.end()) {
                if (u > v) return;
                w = std::min(w, cost(back->second));
            }
        }
        emit(u, v, w);
        if (!directed || weak) emit(v, u, w);
    });
    return result;
}
}  // namespace

Graph_L graph_to_linkgraph(Graph& graph, bool directed, std::string weight_key,
                           bool degree, bool reverse) {
    return make_links(graph, directed, weight_key, degree, reverse, true, false);
}

std::shared_ptr<const Graph_L> Graph::links(bool directed, const std::string& key,
                                            bool weighted, bool weak) {
    weak = weak && directed;
    if (linkgraph && link_directed == directed && link_weak == weak &&
        link_weighted == weighted && (!weighted || link_weight == key))
        return linkgraph;
    auto next = std::make_shared<Graph_L>(
        make_links(*this, directed, key, true, false, weighted, weak));
    link_weight = key;
    link_weighted = weighted;
    link_directed = directed;
    link_weak = weak;
    linkgraph = next;
    return next;
}
