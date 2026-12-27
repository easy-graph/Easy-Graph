#include "operation.h"
#include "graph.h"

py::object density(py::object G) {
    Graph& G_ = G.cast<Graph&>();
    const auto n = G_.node.size();
    const auto m = G.attr("number_of_edges")().cast<std::int64_t>();
    if (m == 0 || n <= 1) {
        return py::cast(0);
    }
    weight_t d = m / (static_cast<double>(n) * (n - 1));
    if(G.attr("is_directed")().equal(py::cast(false))){
        d*=2;
    }
    return py::cast(d);
}
