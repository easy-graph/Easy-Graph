#include "modularity.h"
#include "../../classes/native_attributes.h"
#include "../../common/utils.h"

#include <limits>

namespace {

py::float_ undefined_modularity(const char* message) {
    py::module_::import("warnings").attr("warn")(message);
    return py::float_(std::numeric_limits<double>::quiet_NaN());
}

}  // namespace

py::object cpp_modularity(py::object G, py::object communities, py::object weight) {
    auto& graph = G.cast<Graph&>();
    if (graph.csr_graph && graph.csr_graph->contiguous_zero_based && graph.csr_graph->node_count)
        throw py::value_error("Native modularity does not support bulk CSR graphs.");
    const bool directed = G.attr("is_directed")().cast<bool>();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    const int n = static_cast<int>(graph.node.size());
    std::vector<int> membership(n, -1);
    int count = 0, assigned = 0;

    // Check the iteration protocol without invoking __iter__ twice or
    // swallowing exceptions raised by a user-supplied iterator.
    auto iterable = [](py::handle value) {
        return Py_TYPE(value.ptr())->tp_iter || PySequence_Check(value.ptr());
    };
    auto is_label = [](py::handle value) {
        return PyIndex_Check(value.ptr()) && !PySequence_Check(value.ptr());
    };
    if (!iterable(communities))
        return undefined_modularity("Expected community IDs or iterable groups of nodes.");
    auto groups = py::iter(communities);
    const auto end = py::iterator::sentinel();
    if (groups != end && is_label(*groups)) {
        py::dict labels;
        const py::int_ zero(0);
        for (; groups != end; ++groups) {
            auto item = *groups;
            if (assigned == n)
                return undefined_modularity("Expected one community ID per node.");
            if (!is_label(item))
                return undefined_modularity("Community IDs must be nonnegative integers.");
            auto label = py::reinterpret_steal<py::object>(PyNumber_Index(item.ptr()));
            if (!label) throw py::error_already_set();
            if (label < zero)
                return undefined_modularity("Community IDs must be nonnegative integers.");
            if (!labels.contains(label)) labels[label] = count++;
            membership[assigned++] = labels[label].cast<int>();
        }
    } else {
        for (; groups != end; ++groups) {
            const int before = assigned;
            if (!iterable(*groups))
                return undefined_modularity("Expected community IDs or iterable groups of nodes.");
            for (auto node : py::iter(*groups)) {
                const node_t id = native_views::lookup(graph, node);
                if (id < 1 || id > n) {
                    py::module_::import("easygraph.functions._node_checks")
                        .attr("warn_missing")(node, "Community member", "Modularity is undefined.");
                    return py::float_(std::numeric_limits<double>::quiet_NaN());
                }
                if (membership[id - 1] != -1)
                    return undefined_modularity("Each node must occur exactly once. Modularity is undefined.");
                membership[id - 1] = count;
                ++assigned;
            }
            if (assigned != before) ++count;
        }
    }
    if (!assigned) {
        py::module_::import("warnings").attr("warn")(
            "cpp_modularity: received an empty community list; returning Q = 0.0.");
        return py::float_(0.0);
    }
    if (assigned != n || graph.node.size() != membership.size())
        return undefined_modularity("Include every node in a community. Modularity is undefined.");

    const auto& adj = graph.adj;
    auto cost = [&](const edge_attr_dict_factory& data) {
        if (!weighted) return 1.0;
        const auto it = data.find(key);
        return it == data.end() ? 1.0 : it->second;
    };
    // Each worker writes only its own rows. Use the existing reverse rows
    // for directed graphs instead of a community array per thread.
    const auto* pred = directed ? &G.cast<DiGraph&>().pred : nullptr;
    std::vector<double> out(n, 0.0), in(directed ? n : 0, 0.0);
    double internal = 0.0, total = 0.0;
    #pragma omp parallel for if(n >= 1024) reduction(+:internal,total)
    for (int i = 0; i < n; ++i) {
        const node_t u = i + 1;
        for (const auto& edge : adj.at(u)) {
            const node_t v = edge.first;
            double w = cost(edge.second);
            if (!directed && u == v) w *= 2.0;
            out[i] += w;
            if (membership[i] == membership[v - 1]) internal += w;
        }
        total += out[i];
        if (directed) {
            for (const auto& edge : pred->at(u)) in[i] += cost(edge.second);
        }
    }
    if (total == 0.0) {
        py::module_::import("warnings").attr("warn")(
            "cpp_modularity: graph has no edges (m == 0); returning Q = 0.0.");
        return py::float_(0.0);
    }

    std::vector<double> k_out(count, 0.0), k_in(directed ? count : 0, 0.0);
    for (int i = 0; i < n; ++i) {
        k_out[membership[i]] += out[i];
        if (directed) k_in[membership[i]] += in[i];
    }
    double expected = 0.0;
    #pragma omp parallel for if(count >= 1024) reduction(+:expected)
    for (int c = 0; c < count; ++c) {
        expected += (k_out[c] / total) * ((directed ? k_in[c] : k_out[c]) / total);
    }
    return py::float_(internal / total - expected);
}
