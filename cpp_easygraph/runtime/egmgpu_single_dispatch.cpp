#include "egmgpu_single_dispatch.h"

#include <pybind11/numpy.h>

#ifdef EASYGRAPH_ENABLE_GPU
#include "compact_workflow_bindings.h"
#include "egmgpu_path_rows.h"
#include "../classes/graph.h"
#include "../functions/cores/core_rows.h"
#include "../functions/structural_holes/mutual.h"

#include <gpu_easygraph.h>
#include <runtime/native_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#endif

namespace {

#ifdef EASYGRAPH_ENABLE_GPU

enum class SingleOperation {
    PageRank,
    Mst,
    Lcc,
    Wcc,
    Scc,
    Bfs,
    Dijkstra,
    BellmanFord,
    Sssp,
    KCore,
    Betweenness,
    Closeness,
    EffectiveSize,
    Efficiency,
    Constraint,
    Hierarchy,
};

struct PreparedSingleCall {
    SingleOperation operation;
    std::shared_ptr<CSRGraph> graph;
    std::shared_ptr<const Graph_L> links;
    std::shared_ptr<std::vector<double> > weights;
    std::vector<int> sources;
    std::vector<std::size_t> missing_sources;
    std::vector<int> nodes;
    std::size_t batch_rows = 0;
    int device = -1;
    int target = -1;
    bool directed = false;
    bool weighted = false;
    bool normalized = true;
    bool endpoints = false;
    bool scalar_nodes_result = false;
    double alpha = 0.85;
    int max_iter = 200;
    double tolerance = 1.0e-6;
};

struct SingleNativeResult {
    std::vector<double> values;
    double* batched_values = nullptr;
    std::vector<int> integer_values;
    std::vector<int> nodes;
    std::vector<int> mst_sources;
    std::vector<int> mst_targets;
    std::vector<double> mst_weights;
    double kernel_seconds = 0.0;
};

SingleOperation parse_operation(const std::string& name) {
    if (name == "pagerank") return SingleOperation::PageRank;
    if (name == "mst") return SingleOperation::Mst;
    if (name == "lcc") return SingleOperation::Lcc;
    if (name == "wcc") return SingleOperation::Wcc;
    if (name == "scc") return SingleOperation::Scc;
    if (name == "bfs") return SingleOperation::Bfs;
    if (name == "dijkstra") return SingleOperation::Dijkstra;
    if (name == "bellman_ford") return SingleOperation::BellmanFord;
    if (name == "sssp") return SingleOperation::Sssp;
    if (name == "kcore") return SingleOperation::KCore;
    if (name == "bc") return SingleOperation::Betweenness;
    if (name == "closeness") return SingleOperation::Closeness;
    if (name == "effective_size") return SingleOperation::EffectiveSize;
    if (name == "efficiency") return SingleOperation::Efficiency;
    if (name == "constraint") return SingleOperation::Constraint;
    if (name == "hierarchy") return SingleOperation::Hierarchy;
    throw std::invalid_argument("unknown EGMGPU single-device operation: " + name);
}

bool is_structural(SingleOperation operation) {
    return operation == SingleOperation::EffectiveSize ||
           operation == SingleOperation::Efficiency ||
           operation == SingleOperation::Constraint ||
           operation == SingleOperation::Hierarchy;
}

bool is_path(SingleOperation operation) {
    return operation == SingleOperation::Bfs ||
           operation == SingleOperation::Dijkstra ||
           operation == SingleOperation::BellmanFord ||
           operation == SingleOperation::Sssp;
}

template <typename T>
T parameter_or(const py::dict& parameters, const char* name, const T& fallback) {
    const py::str key(name);
    if (!parameters.contains(key) || parameters[key].is_none()) return fallback;
    return parameters[key].cast<T>();
}

py::object parameter_object(const py::dict& parameters, const char* name) {
    const py::str key(name);
    return parameters.contains(key)
        ? py::reinterpret_borrow<py::object>(parameters[key])
        : py::none();
}

std::vector<int> all_nodes(std::size_t count) {
    std::vector<int> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        values[index] = static_cast<int>(index);
    }
    return values;
}

std::vector<int> parse_nodes(
    const py::object& object,
    std::size_t vertex_count,
    bool* scalar) {
    if (scalar != nullptr) *scalar = false;
    if (object.is_none()) return all_nodes(vertex_count);

    std::vector<int> nodes;
    if (py::isinstance<py::int_>(object)) {
        const std::int64_t value = object.cast<std::int64_t>();
        if (value < 0 || static_cast<std::uint64_t>(value) >= vertex_count) {
            throw py::key_error("node is outside the contiguous bulk-CSR domain");
        }
        nodes.push_back(static_cast<int>(value));
        if (scalar != nullptr) *scalar = true;
        return nodes;
    }

    for (const py::handle item : object) {
        const std::int64_t value = py::cast<std::int64_t>(item);
        if (value < 0 || static_cast<std::uint64_t>(value) >= vertex_count) {
            throw py::key_error("node is outside the contiguous bulk-CSR domain");
        }
        nodes.push_back(static_cast<int>(value));
    }
    return nodes;
}

int vertex_index(py::handle label, std::size_t vertex_count) {
    int overflow = 0;
    const auto value = PyLong_AsLongLongAndOverflow(label.ptr(), &overflow);
    if (value == -1 && PyErr_Occurred()) throw py::error_already_set();
    if (overflow || value < 0 || static_cast<std::uint64_t>(value) >= vertex_count) return -1;
    return static_cast<int>(value);
}

std::vector<int> parse_sources(
    const py::object& object,
    std::size_t vertex_count,
    bool default_all,
    std::vector<std::size_t>* missing = nullptr) {
    if (object.is_none()) {
        return default_all ? all_nodes(vertex_count) : std::vector<int>();
    }
    std::vector<int> sources;
    for (const py::handle item : object) {
        const int value = vertex_index(item, vertex_count);
        if (value < 0) {
            if (!missing)
                throw py::key_error("source is outside the contiguous bulk-CSR domain");
            if (missing->empty())
                py::module_::import("easygraph.functions._node_checks").attr("warn_missing")(
                    item, "Source node", "Skipping missing sources.");
            missing->push_back(sources.size() + missing->size());
            continue;
        }
        sources.push_back(value);
    }
    return sources;
}

int parse_target(const py::object& object, std::size_t vertex_count) {
    if (object.is_none()) return -1;
    const int value = vertex_index(object, vertex_count);
    if (value < 0) {
        py::module_::import("easygraph.functions._node_checks").attr("warn_missing")(
            object, "Target node", "Returning all reachable nodes.");
    }
    return value;
}

void validate_fixed_worker(int device) {
    const gpu_easygraph::runtime::RuntimeStatus status =
        gpu_easygraph::runtime::runtime_manager().status();
    if (!status.running) {
        throw std::runtime_error(
            "EGMGPU native runtime must be started before single-device execution");
    }
    if (std::find(status.device_ids.begin(), status.device_ids.end(), device) ==
        status.device_ids.end()) {
        throw std::out_of_range(
            "requested device is outside the active EGMGPU native runtime");
    }
}

std::shared_ptr<std::vector<double> > parse_weights(
    const std::shared_ptr<CSRGraph>& graph,
    const py::object& weight_object,
    SingleOperation operation,
    bool* weighted) {
    if (weighted == nullptr) throw std::invalid_argument("weighted output is null");
    *weighted = false;
    if (weight_object.is_none()) return std::shared_ptr<std::vector<double> >();
    const std::string key = weight_object.cast<std::string>();
    // A frozen generation can receive concurrent requests for distinct
    // weight attributes.  gen_CSR(weight) serializes map insertion; protect
    // this lookup as well so another controller cannot rehash W_map while the
    // shared_ptr is copied out.  CUDA execution starts only after this lock is
    // released.
    std::lock_guard<std::mutex> weight_guard(graph->weights_mutex);
    const std::unordered_map<
        std::string,
        std::shared_ptr<std::vector<double> > >::const_iterator found =
        graph->W_map.find(key);
    if (found == graph->W_map.end()) {
        // A bulk artifact without a weight vector represents the normal
        // EasyGraph default of unit weights for a missing edge attribute.
        if (graph->W_map.empty() && graph->implicit_unit_weights) {
            return std::shared_ptr<std::vector<double> >();
        }
        throw py::key_error("requested weight key is absent from the immutable CSR");
    }
    if (!found->second || found->second->size() != graph->E.size()) {
        throw std::runtime_error("immutable CSR weight vector has an invalid length");
    }
    if (is_path(operation)) {
        if (graph->checked_distances != found->second) {
            bool nonnegative = true;
            for (double cost : *found->second) {
                if (!std::isfinite(cost))
                    throw std::invalid_argument("Shortest paths require finite weights");
                if (cost < 0.) nonnegative = false;
            }
            graph->nonnegative_distances = nonnegative;
            graph->checked_distances = found->second;
        }
        if (operation != SingleOperation::BellmanFord && !graph->nonnegative_distances)
            throw std::invalid_argument("Dijkstra requires finite nonnegative weights");
    }
    *weighted = true;
    return found->second;
}

PreparedSingleCall prepare_call(
    py::object graph_object,
    const std::string& operation_name,
    const py::dict& parameters,
    int device) {
    validate_fixed_worker(device);
    Graph& graph = graph_object.cast<Graph&>();
    if (!graph.csr_graph) {
        throw std::invalid_argument(
            "single/request execution requires a prebuilt immutable native CSR");
    }
    PreparedSingleCall call;
    call.operation = parse_operation(operation_name);
    call.graph = graph.csr_graph;
    call.device = device;
    call.directed = graph_object.attr("is_directed")().cast<bool>();
    if (call.graph->V.size() !=
        static_cast<std::size_t>(call.graph->node_count) + 1U) {
        throw std::invalid_argument(
            "single/request execution requires a complete immutable native CSR");
    }
    const std::size_t vertex_count = static_cast<std::size_t>(call.graph->node_count);
    const bool path = is_path(call.operation);
    if (path) {
        const bool single = call.operation == SingleOperation::Bfs ||
                            call.operation == SingleOperation::Dijkstra;
        auto labels = parameter_object(parameters, single ? "source" : "sources");
        if (single && labels.is_none()) throw std::invalid_argument("source is required");
        // NumPy arrays also expose __index__, but a vector still supplies rows.
        if (single && PyIndex_Check(labels.ptr()) && !PySequence_Check(labels.ptr()))
            labels = py::make_tuple(labels);
        call.sources = parse_sources(labels, vertex_count, false, &call.missing_sources);
        call.target = parse_target(parameter_object(parameters, "target"), vertex_count);
    }
    const py::object weight_object =
        call.operation == SingleOperation::Bfs || (path && call.sources.empty())
        ? py::none() : parameter_object(parameters, "weight");
    if (!weight_object.is_none() && !call.graph->contiguous_zero_based) {
        // A mutable EasyGraph source is copied into a private native Graph at
        // submission.  Materialize the requested weight view from that copy
        // while the controller still owns the GIL; fixed workers subsequently
        // retain only CSR vectors and never touch Python objects.
        graph.gen_CSR(weight_object.cast<std::string>());
    }
    call.weights = parse_weights(
        call.graph, weight_object, call.operation, &call.weighted);

    call.alpha = parameter_or<double>(parameters, "alpha", 0.85);
    call.max_iter = parameter_or<int>(parameters, "max_iter", 200);
    call.tolerance = parameter_or<double>(parameters, "tol", 1.0e-6);
    call.normalized = parameter_or<bool>(parameters, "normalized", true);
    call.endpoints = parameter_or<bool>(parameters, "endpoints", false);
    if (!(call.alpha >= 0.0 && call.alpha <= 1.0)) {
        throw std::invalid_argument("PageRank alpha must be in [0, 1]");
    }
    if (call.max_iter < 1 || call.tolerance < 0.0) {
        throw std::invalid_argument("PageRank iteration parameters are invalid");
    }

    switch (call.operation) {
        case SingleOperation::Bfs:
        case SingleOperation::Dijkstra:
        case SingleOperation::BellmanFord:
        case SingleOperation::Sssp: {
            const auto rows = call.sources.size() + call.missing_sources.size();
            const auto max_items = std::numeric_limits<py::ssize_t>::max() / sizeof(double);
            if (vertex_count && rows > max_items / vertex_count)
                throw std::overflow_error("Distance matrix is too large");
            const bool bellman = call.operation == SingleOperation::BellmanFord;
            if (!call.weighted && !bellman) {
                call.batch_rows = easygraph::egmgpu::bfs_batch_rows(vertex_count, call.sources.size());
            } else if (call.sources.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::overflow_error("Too many sources for a CUDA path query");
            }
            if (!bellman && call.target >= 0 && !call.sources.empty() &&
                !call.graph->contiguous_zero_based) {
                // Native CSR rows are sorted. Retain the frozen graph's public order.
                call.links = graph.links(call.directed,
                    call.weighted ? weight_object.cast<std::string>() : std::string(), call.weighted);
            }
            if (graph.csr_graph != call.graph)
                throw std::runtime_error("Graph changed while preparing shortest paths");
            break;
        }
        case SingleOperation::Betweenness:
        case SingleOperation::Closeness:
            call.sources = parse_sources(
                parameter_object(parameters, "sources"), vertex_count, true);
            if (call.sources.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::overflow_error("Too many sources for a CUDA centrality query");
            break;
        case SingleOperation::Lcc:
        case SingleOperation::EffectiveSize:
        case SingleOperation::Efficiency:
        case SingleOperation::Constraint:
        case SingleOperation::Hierarchy:
            call.nodes = parse_nodes(
                parameter_object(parameters, "nodes"), vertex_count,
                &call.scalar_nodes_result);
            break;
        default:
            break;
    }

    if (call.operation == SingleOperation::Lcc && call.weighted) {
        throw std::invalid_argument(
            "the current native LCC ABI supports weight=None only");
    }
    if (call.operation == SingleOperation::Lcc && call.directed &&
        call.graph->undirected_projection == nullptr) {
        throw std::invalid_argument(
            "directed bulk LCC requires a validated logical-undirected projection");
    }
    if (call.operation == SingleOperation::Mst && call.directed) {
        throw std::invalid_argument("minimum_spanning_tree requires an undirected graph");
    }
    if (call.operation == SingleOperation::Mst &&
        parameter_or<bool>(parameters, "ignore_nan", false)) {
        throw std::invalid_argument(
            "native MST does not implement ignore_nan=True edge filtering");
    }
    if (call.operation == SingleOperation::Mst) {
        const std::string algorithm =
            parameter_or<std::string>(parameters, "algorithm", "kruskal");
        if (algorithm != "kruskal" && algorithm != "prim" && algorithm != "boruvka") {
            throw std::invalid_argument("unknown minimum-spanning-tree algorithm");
        }
    }
    if (is_structural(call.operation) && call.weighted &&
        !call.graph->simple_sorted_topology) {
        throw std::invalid_argument(
            "weighted structural-hole execution requires validated simple sorted CSR");
    }
    return call;
}

const std::vector<double>& call_weights(const PreparedSingleCall& call) {
    return call.weighted ? *call.weights : call.graph->unweighted_W;
}

void throw_gpu_error(int status) {
    if (status != gpu_easygraph::EG_GPU_SUCC) {
        throw std::runtime_error(gpu_easygraph::err_code_detail(status));
    }
}

void run_bfs(const PreparedSingleCall& call, SingleNativeResult* result) {
    const auto& graph = *call.graph;
    // Both BFS kernels finish the target level. finish_path_rows orders its ties.
    if (!result->batched_values) {
        throw_gpu_error(gpu_easygraph::sssp_unweighted_bfs(
            graph.V, graph.E, call.sources, call.target, result->values, &result->kernel_seconds));
        return;
    }
    const auto n = static_cast<std::size_t>(graph.node_count);
    for (std::size_t first = 0; first < call.sources.size(); first += call.batch_rows) {
        const auto count = std::min(call.batch_rows, call.sources.size() - first);
        const auto begin = call.sources.begin() + first;
        const std::vector<int> sources(begin, begin + count);
        std::vector<double> rows;
        double seconds = 0.;
        throw_gpu_error(gpu_easygraph::sssp_unweighted_bfs(
            graph.V, graph.E, sources, call.target, rows, &seconds));
        if (rows.size() != count * n) throw std::runtime_error("Incomplete BFS batch");
        std::copy(rows.begin(), rows.end(), result->batched_values + first * n);
        result->kernel_seconds += seconds;
    }
}

void run_structural(
    const PreparedSingleCall& call,
    SingleNativeResult* result) {
    const std::shared_ptr<CSRGraph>& graph = call.graph;
    const std::size_t vertex_count = static_cast<std::size_t>(graph->node_count);
    result->nodes = call.nodes;
    if (call.nodes.empty()) return;

    const std::shared_ptr<UndirectedProjection>& projection =
        graph->undirected_projection;
    const bool projection_path =
        call.directed && !call.weighted && graph->simple_sorted_topology &&
        projection != nullptr &&
        projection->lower_V.size() == graph->V.size() &&
        projection->upper_V.size() == graph->V.size() &&
        projection->forward_V.size() == graph->V.size() &&
        projection->degree.size() == vertex_count;
    int status = gpu_easygraph::EG_GPU_DEVICE_ERR;
    std::vector<double> values;
    if (projection_path) {
        if (call.operation == SingleOperation::EffectiveSize ||
            call.operation == SingleOperation::Efficiency) {
            status = gpu_easygraph::effective_size_ego_edge_statistics_subset(
                graph->V, graph->E,
                projection->lower_V, projection->lower_E,
                projection->upper_V, projection->upper_E,
                projection->forward_V, projection->forward_E,
                projection->degree, graph->cache_id, call.nodes, values,
                &result->kernel_seconds);
        } else if (call.operation == SingleOperation::Constraint) {
            status = gpu_easygraph::constraint_ego_edge_statistics_subset(
                graph->V, graph->E,
                projection->lower_V, projection->lower_E,
                projection->upper_V, projection->upper_E,
                projection->forward_V, projection->forward_E,
                projection->degree, graph->cache_id, call.nodes, values,
                &result->kernel_seconds);
        } else {
            status = gpu_easygraph::hierarchy_ego_edge_statistics_subset(
                graph->V, graph->E,
                projection->lower_V, projection->lower_E,
                projection->upper_V, projection->upper_E,
                projection->forward_V, projection->forward_E,
                projection->degree, graph->cache_id, call.nodes, values,
                &result->kernel_seconds);
        }
        throw_gpu_error(status);
    } else {
        const auto metric = call.operation == SingleOperation::Constraint
                          ? eg_ego::Constraint
                          : call.operation == SingleOperation::Hierarchy
                          ? eg_ego::Hierarchy : eg_ego::Size;
        status = eg_ego::run_graph_cuda(*graph, call.weighted ? call.weights : nullptr,
                                        call.directed, metric, call.nodes, values,
                                        &result->kernel_seconds,
                                        call.operation == SingleOperation::Efficiency);
        throw_gpu_error(status);
    }

    if (values.size() != call.nodes.size()) {
        throw std::runtime_error("structural-hole native result has invalid length");
    }
    if (projection_path && call.operation == SingleOperation::Efficiency) {
        eg_core::transpose(*graph);
        for (size_t i = 0; i < values.size(); ++i) {
            const int v = call.nodes[i];
            const double d = static_cast<double>(graph->V[v + 1] - graph->V[v]) +
                             (graph->reverse_V[v + 1] - graph->reverse_V[v]);
            values[i] = d == 0. ? std::numeric_limits<double>::quiet_NaN() : values[i] / d;
        }
    }
    result->values.swap(values);
}

void execute_single_call(
    const PreparedSingleCall& call,
    SingleNativeResult* result) {
    gpu_easygraph::DeviceCsrCacheScope cache_scope(call.graph->cache_id);
    const std::shared_ptr<CSRGraph>& graph = call.graph;
    const std::size_t vertex_count = static_cast<std::size_t>(graph->node_count);
    int status = gpu_easygraph::EG_GPU_SUCC;
    if (vertex_count == 0U) {
        result->nodes = call.nodes;
        return;
    }
    if (call.sources.empty() &&
        (call.operation == SingleOperation::Betweenness ||
         call.operation == SingleOperation::Closeness)) {
        if (call.operation == SingleOperation::Betweenness) {
            result->values.assign(vertex_count, 0.0);
        }
        return;
    }
    switch (call.operation) {
        case SingleOperation::PageRank:
            status = gpu_easygraph::pagerank(
                graph->V, graph->E, call_weights(call), call.alpha,
                call.max_iter, call.tolerance, result->values,
                &result->kernel_seconds);
            break;
        case SingleOperation::Mst:
            if (graph->undirected_projection != nullptr) {
                const std::shared_ptr<UndirectedProjection>& projection =
                    graph->undirected_projection;
                const std::vector<double>& weights = call.weighted
                    ? projection->lower_W
                    : graph->unweighted_W;
                if (call.weighted &&
                    weights.size() != projection->lower_E.size()) {
                    throw std::runtime_error(
                        "MST projection lacks aligned requested weights");
                }
                status = gpu_easygraph::mst_single_incidence(
                    projection->lower_V, projection->lower_E, weights,
                    result->mst_sources, result->mst_targets,
                    result->mst_weights, &result->kernel_seconds);
            } else {
                status = gpu_easygraph::mst(
                    graph->V, graph->E, call_weights(call),
                    result->mst_sources, result->mst_targets,
                    result->mst_weights, &result->kernel_seconds);
            }
            break;
        case SingleOperation::Lcc: {
            std::vector<double> dense;
            if (call.directed) {
                const std::shared_ptr<UndirectedProjection>& projection =
                    graph->undirected_projection;
                status = gpu_easygraph::clustering_forward(
                    projection->forward_V, projection->forward_E,
                    projection->degree, dense, &result->kernel_seconds);
            } else {
                status = gpu_easygraph::clustering(
                    graph->V, graph->E, false, dense,
                    &result->kernel_seconds);
            }
            throw_gpu_error(status);
            result->nodes = call.nodes;
            result->values.reserve(call.nodes.size());
            for (std::size_t index = 0; index < call.nodes.size(); ++index) {
                result->values.push_back(
                    dense[static_cast<std::size_t>(call.nodes[index])]);
            }
            return;
        }
        case SingleOperation::Wcc:
        case SingleOperation::Scc:
            status = gpu_easygraph::connected_components(
                graph->V, graph->E,
                call.operation == SingleOperation::Scc,
                result->integer_values, &result->kernel_seconds);
            break;
        case SingleOperation::Bfs:
        case SingleOperation::Dijkstra:
        case SingleOperation::Sssp:
            if (!call.weighted) return run_bfs(call, result);
            status = gpu_easygraph::sssp_dijkstra(
                graph->V, graph->E, *call.weights, call.sources, call.target,
                result->values, &result->kernel_seconds);
            break;
        case SingleOperation::BellmanFord:
            status = gpu_easygraph::sssp_bellman_ford(
                graph->V, graph->E, call_weights(call),
                call.sources, -1, result->values,
                &result->kernel_seconds);
            break;
        case SingleOperation::KCore:
            result->integer_values.resize(vertex_count);
            status = eg_core::run(*graph, call.directed, result->integer_values.data(),
                                  &result->kernel_seconds);
            break;
        case SingleOperation::Betweenness:
            status = gpu_easygraph::betweenness_centrality(
                graph->V, graph->E, call_weights(call), call.sources,
                call.directed, call.normalized, call.endpoints,
                !call.weighted, result->values, &result->kernel_seconds);
            break;
        case SingleOperation::Closeness:
            status = gpu_easygraph::closeness_centrality(
                graph->V, graph->E, call_weights(call), call.sources,
                !call.weighted, result->values, &result->kernel_seconds);
            break;
        case SingleOperation::EffectiveSize:
        case SingleOperation::Efficiency:
        case SingleOperation::Constraint:
        case SingleOperation::Hierarchy:
            run_structural(call, result);
            return;
    }
    throw_gpu_error(status);
}

template <typename T>
py::array_t<T> copy_array(const std::vector<T>& values) {
    py::array_t<T> array(values.size());
    if (!values.empty()) {
        std::copy(values.begin(), values.end(), array.mutable_data());
    }
    return array;
}

py::dict materialize_raw_result(
    const std::string& operation,
    const PreparedSingleCall& call,
    const SingleNativeResult& result,
    const py::object& batched) {
    py::dict out;
    out["operation"] = operation;
    out["device"] = call.device;
    out["kernel_seconds"] = result.kernel_seconds;
    out["scalar_nodes_result"] = call.scalar_nodes_result;
    if (batched) {
        out["values_dense"] = batched;
    } else if (!result.values.empty() ||
        call.operation == SingleOperation::PageRank ||
        is_path(call.operation) ||
        call.operation == SingleOperation::Betweenness ||
        call.operation == SingleOperation::Closeness ||
        call.operation == SingleOperation::Lcc ||
        is_structural(call.operation)) {
        out["values_dense"] = copy_array(result.values);
    }
    if (!result.nodes.empty() || call.operation == SingleOperation::Lcc ||
        is_structural(call.operation)) {
        out["nodes_dense"] = copy_array(result.nodes);
    }
    if (call.operation == SingleOperation::Wcc ||
        call.operation == SingleOperation::Scc ||
        call.operation == SingleOperation::KCore) {
        out["integer_values_dense"] = copy_array(result.integer_values);
    }
    if (call.operation == SingleOperation::Mst) {
        out["mst_sources"] = copy_array(result.mst_sources);
        out["mst_targets"] = copy_array(result.mst_targets);
        out["mst_weights"] = copy_array(result.mst_weights);
    }
    return out;
}

py::dict single_execute(
    py::object graph_object,
    const std::string& operation,
    const py::dict& parameters,
    int device) {
    // Everything above the release point runs under the controller's GIL.
    // PreparedSingleCall retains only shared native buffers and scalar/vector
    // values.  The worker lambda below neither captures nor accesses Python.
    const PreparedSingleCall prepared =
        prepare_call(graph_object, operation, parameters, device);
    const std::shared_ptr<SingleNativeResult> result(new SingleNativeResult());
    const auto n = static_cast<std::size_t>(prepared.graph->node_count);
    const auto count = prepared.sources.size() + prepared.missing_sources.size();
    const bool empty_paths = prepared.sources.empty() && is_path(prepared.operation);
    py::object batched;
    if (empty_paths || (prepared.batch_rows && prepared.batch_rows < prepared.sources.size())) {
        // The controller retains this private array until all batches succeed.
        // Avoid a second full-size host matrix when materializing the result.
        py::array_t<double> rows(count * n);
        result->batched_values = rows.mutable_data();
        batched = std::move(rows);
    }
    {
        py::gil_scoped_release release;
        if (!empty_paths) {
            std::vector<gpu_easygraph::runtime::NativeRuntime::Task> tasks;
            tasks.push_back([prepared, result](int worker_device) {
                if (worker_device != prepared.device) {
                    throw std::runtime_error(
                        "native runtime dispatched single request to the wrong fixed worker");
                }
                execute_single_call(prepared, result.get());
            });
            gpu_easygraph::runtime::runtime_manager().execute_gang(
                std::vector<int>(1, device), std::move(tasks));
        }
        if (n && (prepared.target >= 0 || !prepared.missing_sources.empty())) {
            double* rows = result->batched_values;
            if (!rows) {
                if (result->values.size() != prepared.sources.size() * n)
                    throw std::runtime_error("Incomplete distance matrix");
                result->values.resize(count * n);
                rows = result->values.data();
            }
            easygraph::egmgpu::finish_path_rows(
                *prepared.graph, prepared.links.get(), prepared.weights.get(),
                prepared.sources, prepared.missing_sources, prepared.target,
                prepared.operation == SingleOperation::BellmanFord, rows);
        }
    }
    // No result object is exposed until the native task has completed without
    // error.  This is the sole coordinator-side Python materialization point.
    return materialize_raw_result(operation, prepared, *result, batched);
}

#endif

}  // namespace

void bind_egmgpu_single_dispatch(py::module_& module) {
#ifdef EASYGRAPH_ENABLE_GPU
    easygraph_compact::bind(module);
    module.def(
        "cpp_egmgpu_single_execute",
        &single_execute,
        py::arg("G"),
        py::arg("operation"),
        py::arg("parameters"),
        py::arg("device"));
#else
    (void)module;
#endif
}
