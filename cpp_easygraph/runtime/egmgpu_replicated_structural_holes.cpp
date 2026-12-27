#include "egmgpu_replicated_structural_holes.h"

#ifdef EASYGRAPH_ENABLE_GPU
#include "../classes/graph.h"

#include <gpu_easygraph.h>
#include <runtime/native_runtime.h>
#include <runtime/source_shard.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#endif

namespace {

#ifdef EASYGRAPH_ENABLE_GPU
enum class StructuralMetric {
    EffectiveSize,
    Efficiency,
    Constraint,
    Hierarchy,
};

struct PreparedStructuralCall {
    std::shared_ptr<CSRGraph> graph;
    std::shared_ptr<UndirectedProjection> projection;
    std::vector<int> nodes;
    std::vector<int> devices;
};

std::vector<int> structural_requested_devices(const py::object& requested) {
    const gpu_easygraph::runtime::RuntimeStatus status =
        gpu_easygraph::runtime::runtime_manager().status();
    if (!status.running) {
        throw std::runtime_error(
            "EGMGPU native runtime must be started before cooperative execution");
    }
    std::vector<int> devices = requested.is_none()
        ? status.device_ids
        : requested.cast<std::vector<int> >();
    if (devices.empty()) {
        throw std::invalid_argument(
            "replicated VertexShard execution requires at least one CUDA device");
    }
    std::sort(devices.begin(), devices.end());
    if (std::adjacent_find(devices.begin(), devices.end()) != devices.end()) {
        throw std::invalid_argument(
            "replicated VertexShard device identifiers must be unique");
    }
    if (devices.front() < 0) {
        throw std::invalid_argument("EGMGPU device identifiers must be non-negative");
    }
    for (int device : devices) {
        if (!std::binary_search(
                status.device_ids.begin(), status.device_ids.end(), device)) {
            throw std::out_of_range(
                "replicated VertexShard device is outside the active runtime");
        }
    }
    return devices;
}

std::vector<int> structural_nodes(
    const py::object& nodes_object,
    std::size_t vertex_count) {
    std::vector<int> nodes;
    if (nodes_object.is_none()) {
        nodes.resize(vertex_count);
        for (std::size_t node = 0; node < vertex_count; ++node) {
            nodes[node] = static_cast<int>(node);
        }
        return nodes;
    }

    std::unordered_set<int> seen;
    for (auto item : nodes_object) {
        const std::int64_t value = py::cast<std::int64_t>(item);
        if (value < 0 || static_cast<std::uint64_t>(value) >= vertex_count) {
            throw py::key_error(
                "node is outside the contiguous bulk-CSR vertex domain");
        }
        const int node = static_cast<int>(value);
        if (seen.insert(node).second) nodes.push_back(node);
    }
    return nodes;
}

PreparedStructuralCall prepare_structural_call(
    py::object graph_object,
    py::object nodes_object,
    py::object weight_object,
    const py::object& requested_devices) {
    if (!weight_object.is_none()) {
        throw std::invalid_argument(
            "replicated structural-hole execution currently requires weight=None");
    }
    if (!graph_object.attr("is_directed")().cast<bool>()) {
        throw std::invalid_argument(
            "replicated structural-hole execution currently requires a directed "
            "graph with a validated undirected projection");
    }

    Graph& graph = graph_object.cast<Graph&>();
    PreparedStructuralCall prepared;
    prepared.graph = graph.gen_CSR();
    prepared.projection = prepared.graph->undirected_projection;
    const std::size_t vertex_count = prepared.graph->V.empty()
        ? 0U
        : prepared.graph->V.size() - 1U;
    if (!prepared.graph->contiguous_zero_based ||
        !prepared.graph->simple_sorted_topology ||
        prepared.projection == nullptr ||
        prepared.projection->lower_V.size() != prepared.graph->V.size() ||
        prepared.projection->upper_V.size() != prepared.graph->V.size() ||
        prepared.projection->forward_V.size() != prepared.graph->V.size() ||
        prepared.projection->degree.size() != vertex_count) {
        throw std::invalid_argument(
            "replicated structural-hole execution requires a validated "
            "contiguous bulk CSR and its logical-undirected projection");
    }
    prepared.nodes = structural_nodes(nodes_object, vertex_count);
    prepared.devices = structural_requested_devices(requested_devices);
    return prepared;
}

void ensure_directed_degrees(CSRGraph& graph) {
    // Directed k-core shares this immutable CSR's in + out degrees. A
    // loop-free vertex has at most as many incidences as the CSR has arcs.
    std::lock_guard<std::mutex> lock(graph.reverse_mutex);
    if (!graph.core_degrees.empty()) return;
    const std::size_t vertex_count = graph.V.size() - 1U;
    std::vector<int> degree(vertex_count);
    for (std::size_t node = 0; node < vertex_count; ++node) {
        degree[node] = graph.V[node + 1] - graph.V[node];
        if (graph.reverse_ready) {
            degree[node] += graph.reverse_V[node + 1] - graph.reverse_V[node];
        }
    }
    if (!graph.reverse_ready) {
        for (int target : graph.E) {
            if (target < 0 || static_cast<std::size_t>(target) >= vertex_count) {
                throw std::runtime_error(
                    "frozen CSR contains an endpoint outside its vertex domain");
            }
            ++degree[target];
        }
    }
    graph.core_degrees.swap(degree);
}

int run_structural_subset(
    StructuralMetric metric,
    const std::shared_ptr<CSRGraph>& graph,
    const std::shared_ptr<UndirectedProjection>& projection,
    const std::vector<int>& nodes,
    std::vector<double>& values,
    double* kernel_seconds) {
    if (metric == StructuralMetric::EffectiveSize ||
        metric == StructuralMetric::Efficiency) {
        return gpu_easygraph::effective_size_ego_edge_statistics_subset(
            graph->V,
            graph->E,
            projection->lower_V,
            projection->lower_E,
            projection->upper_V,
            projection->upper_E,
            projection->forward_V,
            projection->forward_E,
            projection->degree,
            graph->cache_id,
            nodes,
            values,
            kernel_seconds);
    }
    if (metric == StructuralMetric::Constraint) {
        return gpu_easygraph::constraint_ego_edge_statistics_subset(
            graph->V,
            graph->E,
            projection->lower_V,
            projection->lower_E,
            projection->upper_V,
            projection->upper_E,
            projection->forward_V,
            projection->forward_E,
            projection->degree,
            graph->cache_id,
            nodes,
            values,
            kernel_seconds);
    }
    return gpu_easygraph::hierarchy_ego_edge_statistics_subset(
        graph->V,
        graph->E,
        projection->lower_V,
        projection->lower_E,
        projection->upper_V,
        projection->upper_E,
        projection->forward_V,
        projection->forward_E,
        projection->degree,
        graph->cache_id,
        nodes,
        values,
        kernel_seconds);
}

py::dict structural_result(
    const PreparedStructuralCall& prepared,
    const std::vector<gpu_easygraph::runtime::ContiguousShard>& shards,
    std::vector<std::vector<double> >& partials,
    const std::vector<double>& kernel_times,
    bool return_diagnostics,
    bool dense_only) {
    const auto& nodes = prepared.nodes;
    py::object node_array, value_array;
    const double* ordered = nullptr;
    if (return_diagnostics || dense_only) {
        py::array_t<int> dense_nodes(nodes.size());
        py::array_t<double> dense_values(nodes.size());
        auto* ids = dense_nodes.mutable_data();
        auto* values = dense_values.mutable_data();
        {
            py::gil_scoped_release release;
            std::copy(nodes.begin(), nodes.end(), ids);
            for (std::size_t i = 0; i < shards.size(); ++i) {
                auto& part = partials[i];
                std::copy(part.begin(), part.end(), values + shards[i].begin);
                std::vector<double>().swap(part);
            }
        }
        ordered = values;
        node_array = std::move(dense_nodes);
        value_array = std::move(dense_values);
    }

    py::dict out;
    if (!dense_only) {
        // Diagnostics reuse the final array. Plain mappings read the shards directly.
        py::dict values_by_node;
        for (std::size_t i = 0; i < shards.size(); ++i) {
            const auto& shard = shards[i];
            const double* part = ordered ? ordered + shard.begin : partials[i].data();
            for (std::size_t j = 0; j < shard.size(); ++j) {
                values_by_node[py::int_(nodes[shard.begin + j])] = py::float_(part[j]);
            }
        }
        out["values"] = std::move(values_by_node);
    }
    out["kernel_seconds"] = kernel_times.empty() ? 0.0
        : *std::max_element(kernel_times.begin(), kernel_times.end());
    out["devices_used"] = prepared.devices;
    out["execution_mode"] = "replicated_vertex_shard";
    if (return_diagnostics || dense_only) {
        out["nodes_dense"] = std::move(node_array);
        out["values_dense"] = std::move(value_array);
    }
    if (return_diagnostics) {
        out["per_device_kernel_seconds"] = kernel_times;
    }
    return out;
}

py::dict replicated_structural_hole(
    StructuralMetric metric,
    py::object graph_object,
    py::object nodes_object,
    py::object weight_object,
    py::object requested_devices,
    bool return_diagnostics,
    const std::string& output_format) {
    if (output_format != "mapping" && output_format != "dense") {
        throw std::invalid_argument("output_format must be 'mapping' or 'dense'");
    }
    const bool dense_only = output_format == "dense";
    PreparedStructuralCall prepared = prepare_structural_call(
        graph_object, nodes_object, weight_object, requested_devices);

    const std::vector<gpu_easygraph::runtime::ContiguousShard> shards =
        gpu_easygraph::runtime::balanced_contiguous_shards(
            prepared.nodes.size(), prepared.devices.size());
    prepared.devices.resize(shards.size());
    const auto nodes_by_device =
        std::make_shared<std::vector<std::vector<int> > >();
    const std::shared_ptr<std::vector<std::vector<double> > > partials(
        new std::vector<std::vector<double> >(shards.size()));
    const std::shared_ptr<std::vector<double> > kernel_times(
        new std::vector<double>(shards.size(), 0.0));

    std::vector<gpu_easygraph::runtime::NativeRuntime::Task> tasks;
    tasks.reserve(shards.size());
    for (std::size_t index = 0; index < shards.size(); ++index) {
        const std::shared_ptr<CSRGraph> graph = prepared.graph;
        const std::shared_ptr<UndirectedProjection> projection =
            prepared.projection;
        tasks.push_back(
            [metric, graph, projection, nodes_by_device, partials, kernel_times,
             index](int device) {
                const auto& shard = (*nodes_by_device)[index];
                auto& values = (*partials)[index];
                gpu_easygraph::DeviceCsrCacheScope cache_scope(graph->cache_id);
                const int status = run_structural_subset(
                    metric,
                    graph,
                    projection,
                    shard,
                    values,
                    &(*kernel_times)[index]);
                if (status != gpu_easygraph::EG_GPU_SUCC) {
                    throw std::runtime_error(
                        "replicated structural-hole evaluation on device " +
                        std::to_string(device) + ": " +
                        gpu_easygraph::err_code_detail(status));
                }
                if (metric == StructuralMetric::Efficiency) {
                    if (values.size() != shard.size()) {
                        throw std::runtime_error(
                            "effective-size result length differs from its node shard on device " +
                            std::to_string(device));
                    }
                    const auto& degrees = graph->core_degrees;
                    for (std::size_t i = 0; i < shard.size(); ++i) {
                        const int degree = degrees.at(shard[i]);
                        values[i] = degree == 0
                            ? std::numeric_limits<double>::quiet_NaN()
                            : values[i] / degree;
                    }
                }
            });
    }

    if (!prepared.nodes.empty()) {
        py::gil_scoped_release release;
        nodes_by_device->reserve(shards.size());
        std::size_t covered = 0;
        for (const auto& shard : shards) {
            if (shard.begin != covered || shard.end <= covered ||
                shard.end > prepared.nodes.size()) {
                throw std::invalid_argument("Invalid contiguous VertexShard range");
            }
            nodes_by_device->emplace_back(
                prepared.nodes.begin() + shard.begin, prepared.nodes.begin() + shard.end);
            covered = shard.end;
        }
        if (covered != prepared.nodes.size()) {
            throw std::invalid_argument(
                "VertexShard results do not cover every requested node");
        }
        if (metric == StructuralMetric::Efficiency) {
            ensure_directed_degrees(*prepared.graph);
        }
        gpu_easygraph::runtime::runtime_manager().execute_gang(
            prepared.devices, std::move(tasks));

        for (std::size_t i = 0; i < shards.size(); ++i) {
            const auto& shard = shards[i];
            const auto& ids = (*nodes_by_device)[i];
            if (ids.size() != shard.size() || (*partials)[i].size() != shard.size()) {
                throw std::invalid_argument("VertexShard node and value lengths differ");
            }
            if (!std::equal(ids.begin(), ids.end(), prepared.nodes.begin() + shard.begin)) {
                throw std::invalid_argument(
                    "VertexShard nodes do not match canonical request order");
            }
        }
        nodes_by_device->clear();
    }

    return structural_result(
        prepared, shards, *partials, *kernel_times, return_diagnostics, dense_only);
}

py::dict replicated_effective_size(
    py::object graph,
    py::object nodes,
    py::object weight,
    py::object devices,
    bool return_diagnostics,
    const std::string& output_format) {
    return replicated_structural_hole(
        StructuralMetric::EffectiveSize, graph, nodes, weight, devices,
        return_diagnostics, output_format);
}

py::dict replicated_efficiency(
    py::object graph,
    py::object nodes,
    py::object weight,
    py::object devices,
    bool return_diagnostics,
    const std::string& output_format) {
    return replicated_structural_hole(
        StructuralMetric::Efficiency, graph, nodes, weight, devices,
        return_diagnostics, output_format);
}

py::dict replicated_constraint(
    py::object graph,
    py::object nodes,
    py::object weight,
    py::object devices,
    bool return_diagnostics,
    const std::string& output_format) {
    return replicated_structural_hole(
        StructuralMetric::Constraint, graph, nodes, weight, devices,
        return_diagnostics, output_format);
}

py::dict replicated_hierarchy(
    py::object graph,
    py::object nodes,
    py::object weight,
    py::object devices,
    bool return_diagnostics,
    const std::string& output_format) {
    return replicated_structural_hole(
        StructuralMetric::Hierarchy, graph, nodes, weight, devices,
        return_diagnostics, output_format);
}
#endif

}  // namespace

void bind_egmgpu_replicated_structural_holes(py::module_& module) {
#ifdef EASYGRAPH_ENABLE_GPU
    module.def(
        "cpp_egmgpu_replicated_effective_size",
        &replicated_effective_size,
        py::arg("G"),
        py::arg("nodes") = py::none(),
        py::arg("weight") = py::none(),
        py::arg("devices") = py::none(),
        py::arg("return_diagnostics") = false,
        py::kw_only(),
        py::arg("output_format") = "mapping");
    module.def(
        "cpp_egmgpu_replicated_efficiency",
        &replicated_efficiency,
        py::arg("G"),
        py::arg("nodes") = py::none(),
        py::arg("weight") = py::none(),
        py::arg("devices") = py::none(),
        py::arg("return_diagnostics") = false,
        py::kw_only(),
        py::arg("output_format") = "mapping");
    module.def(
        "cpp_egmgpu_replicated_constraint",
        &replicated_constraint,
        py::arg("G"),
        py::arg("nodes") = py::none(),
        py::arg("weight") = py::none(),
        py::arg("devices") = py::none(),
        py::arg("return_diagnostics") = false,
        py::kw_only(),
        py::arg("output_format") = "mapping");
    module.def(
        "cpp_egmgpu_replicated_hierarchy",
        &replicated_hierarchy,
        py::arg("G"),
        py::arg("nodes") = py::none(),
        py::arg("weight") = py::none(),
        py::arg("devices") = py::none(),
        py::arg("return_diagnostics") = false,
        py::kw_only(),
        py::arg("output_format") = "mapping");
#else
    (void)module;
#endif
}
