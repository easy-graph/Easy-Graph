#include "evaluation.h"
#include "mutual.h"
#include "../selected_labels.h"

#include "../../classes/directed_graph.h"
#include "../../common/csr_results.h"
#include "../../common/gpu_dispatch.h"
#include "../../common/utils.h"

#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

namespace {
using eg_ego::Metric;
enum Format { Public, Dense };

#ifdef EASYGRAPH_ENABLE_GPU
// Large bulk graphs may already provide the degree-oriented triangle view.
// Keep that path in place. It avoids a second full symmetric CSR.
int projected_metric(CSRGraph& csr, Metric metric, std::vector<double>& out,
                     double* seconds) {
    const auto& p = *csr.undirected_projection;
    auto run = metric == eg_ego::Size
             ? gpu_easygraph::effective_size_ego_edge_statistics
             : metric == eg_ego::Constraint
             ? gpu_easygraph::constraint_ego_edge_statistics
             : gpu_easygraph::hierarchy_ego_edge_statistics;
    gpu_easygraph::DeviceCsrCacheScope scope(csr.cache_id);
    return run(csr.V, csr.E, p.forward_V, p.forward_E, p.degree,
               csr.cache_id, out, seconds);
}
#endif

// Input validation and label mapping hold the GIL. The numerical work only
// touches shared immutable arrays, never a live graph adjacency or Python.
py::object evaluate(py::object input, py::object nodes, py::object weight,
                    py::object n_workers, Metric metric, bool efficiency,
                    Format format = Public) {
    auto& graph = input.cast<Graph&>();
    int workers = 1;
#ifdef _OPENMP
    workers = omp_get_max_threads();
#endif
    if (!n_workers.is_none()) {
        const int requested = n_workers.cast<int>();
        if (requested <= 0) throw py::value_error("n_workers must be positive");
        workers = std::min(workers, requested);
    }
    bool device = false;
#ifdef EASYGRAPH_ENABLE_GPU
    device = format == Dense || easygraph::gpu_dispatch_enabled();
#endif
    const bool mapping = format == Public &&
                         (metric == eg_ego::Hierarchy || (efficiency && device));
    if (efficiency && format == Public && PyList_CheckExact(nodes.ptr()) &&
        PyList_GET_SIZE(nodes.ptr()) == 0) {
        if (mapping) return py::dict();
        return py::array_t<double>(py::ssize_t{0});
    }
    const bool directed = py::isinstance<DiGraph>(input);
    const bool all = nodes.is_none();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    const auto csr = weighted ? graph.gen_CSR(key) : graph.gen_CSR();
    const auto n = static_cast<size_t>(eg_result::rows(*csr));
    const auto weights = weighted ? eg_ego::named_weights(*csr, key) : nullptr;
    std::vector<int> ids;
    py::list labels;
    if (!all) {
        // Iteration can rebuild the CSR even when the row count is unchanged.
        labels = easygraph::selected_labels(nodes);
        if (graph.csr_graph != csr)
            throw std::runtime_error("Graph changed while selecting sources");
        ids = std::move(*graph.gen_CSR_sources(labels));
        if (ids.size() != labels.size() ||
            std::any_of(ids.begin(), ids.end(), [n](int v) {
                return v < 0 || static_cast<size_t>(v) >= n;
            }))
            throw std::runtime_error("Invalid structural-hole selection");
    }
    const auto count = all ? n : ids.size();
    if (mapping && all) {
        if (csr->contiguous_zero_based) {
            for (size_t i = 0; i < n; ++i) labels.append(py::int_(i));
        } else {
            for (auto id : csr->nodes) labels.append(graph.id_to_node[py::int_(id)]);
        }
    }
    if (graph.csr_graph != csr || (!csr->contiguous_zero_based && graph.node.size() != n))
        throw std::runtime_error("Graph changed while selecting sources");
    double seconds = 0.;
    std::vector<double> values;
    if (count) {
        py::gil_scoped_release release;
        bool done = false;
#ifdef EASYGRAPH_ENABLE_GPU
        const auto& p = csr->undirected_projection;
        if (device && !weighted && !efficiency && directed && all &&
            csr->contiguous_zero_based && csr->simple_sorted_topology &&
            p && p->forward_V.size() == n + 1 && p->degree.size() == n) {
            const int status = projected_metric(*csr, metric, values, &seconds);
            if (status != gpu_easygraph::EG_GPU_SUCC)
                throw std::runtime_error(gpu_easygraph::err_code_detail(status));
            done = true;
        } else if (device) {
            const int status = eg_ego::run_graph_cuda(
                *csr, weights, directed, metric, ids, values, &seconds, efficiency);
            if (status != gpu_easygraph::EG_GPU_SUCC)
                throw std::runtime_error(gpu_easygraph::err_code_detail(status));
            done = true;
        }
#endif
        if (!done) {
            auto rows = eg_ego::prepare(*csr, weights);
            if (all) {
                ids.resize(n);
                for (size_t i = 0; i < n; ++i) ids[i] = static_cast<int>(i);
            }
            if (metric == eg_ego::Size)
                eg_ego::run_host<eg_ego::Size>(*rows, ids, values, workers);
            else if (metric == eg_ego::Constraint)
                eg_ego::run_host<eg_ego::Constraint>(*rows, ids, values, workers);
            else
                eg_ego::run_host<eg_ego::Hierarchy>(*rows, ids, values, workers);
            if (efficiency) {
                for (size_t i = 0; i < count; ++i) {
                    const auto v = all ? static_cast<int>(i) : ids[i];
                    const double d = eg_ego::degree(*rows, v, directed);
                    values[i] = d == 0. ? std::numeric_limits<double>::quiet_NaN()
                                       : values[i] / d;
                }
            }
        }
    }
    if (values.size() != count)
        throw std::runtime_error("Structural-hole result length mismatch");
    if (mapping) {
        py::dict result;
        for (size_t i = 0; i < count; ++i) result[labels[i]] = values[i];
        return result;
    }
    if (format == Public)
        return py::array_t<double>(count, values.data());
    // Preserve the native dense binding's full-length masked output.
    py::dict out;
    if (all) {
        out["values_dense"] = py::array_t<double>(n, values.data());
    } else {
        py::array_t<double> dense(n);
        auto* data = dense.mutable_data();
        std::fill(data, data + n, 0.);
        for (size_t i = 0; i < count; ++i) data[ids[i]] = values[i];
        out["values_dense"] = dense;
    }
    out["kernel_seconds"] = seconds;
    return out;
}
}  // namespace

py::object constraint(py::object G, py::object nodes, py::object weight, py::object workers) {
    return evaluate(G, nodes, weight, workers, eg_ego::Constraint, false);
}

py::object effective_size(py::object G, py::object nodes, py::object weight, py::object workers) {
    return evaluate(G, nodes, weight, workers, eg_ego::Size, false);
}

py::object efficiency(py::object G, py::object nodes, py::object weight, py::object workers) {
    return evaluate(G, nodes, weight, workers, eg_ego::Size, true);
}

py::object hierarchy(py::object G, py::object nodes, py::object weight, py::object workers) {
    return evaluate(G, nodes, weight, workers, eg_ego::Hierarchy, false);
}

#ifdef EASYGRAPH_ENABLE_GPU
py::object gpu_constraint_dense(py::object G, py::object nodes, py::object weight) {
    return evaluate(G, nodes, weight, py::none(), eg_ego::Constraint, false, Dense);
}

py::object gpu_effective_size_dense(py::object G, py::object nodes, py::object weight) {
    return evaluate(G, nodes, weight, py::none(), eg_ego::Size, false, Dense);
}

py::object gpu_hierarchy_dense(py::object G, py::object nodes, py::object weight) {
    return evaluate(G, nodes, weight, py::none(), eg_ego::Hierarchy, false, Dense);
}
#endif
