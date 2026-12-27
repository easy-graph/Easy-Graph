#pragma once

#include "../classes/graph.h"

#include <cstddef>
#include <stdexcept>
#include <pybind11/pybind11.h>

// Bulk graphs deliberately omit the Python label dictionaries. A public
// index in those graphs is the zero-based CSR position. Native Graph and
// DiGraph use a different internal ID space and arbitrary Python labels.
namespace eg_result {

inline int rows(const CSRGraph& csr) {
    const auto count = csr.contiguous_zero_based
        ? static_cast<std::size_t>(csr.node_count) : csr.nodes.size();
    if (csr.V.empty() || count != csr.V.size() - 1)
        throw std::runtime_error("CSR row and vertex counts disagree");
    return static_cast<int>(count);
}

inline int rows(const CSRGraph& csr, std::size_t length) {
    const int n = rows(csr);
    if (static_cast<std::size_t>(n) != length)
        throw std::runtime_error("Expected one result per CSR row");
    return n;
}

inline py::object label(const Graph& owner, const CSRGraph& csr, int index) {
    if (csr.contiguous_zero_based) return py::int_(index);
    if (owner.csr_graph.get() != &csr)
        throw std::runtime_error("Graph changed while returning results");
    return owner.id_to_node[py::cast(csr.nodes.at(index))];
}

inline int target_index(Graph& graph, const py::object& target) {
    if (target.is_none()) return -1;
    // Reuse source validation, including the generation check around
    // Python callbacks. CUDA targets and sources use the same index space.
    return graph.gen_CSR_sources(py::make_tuple(target))->at(0);
}

}  // namespace eg_result
