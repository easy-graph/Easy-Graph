#include "subgraph.h"

#include "../../classes/native_views.h"

py::object nodes_subgraph_cpp(py::object self, std::vector<node_t>& node_ids) {
    auto& graph = self.cast<Graph&>();
    py::list labels;
    for (auto id : node_ids) labels.append(graph.id_to_node[py::int_(id)]);
    return self.attr("nodes_subgraph")(labels);
}
