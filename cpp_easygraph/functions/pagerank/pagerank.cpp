#include <vector>
#include <cmath>
#include <string>
#include <algorithm>
#include <pybind11/pybind11.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "pagerank.h"
#include "host_rank.h"
#include "../../classes/directed_graph.h"
#include "../../classes/graph.h"
#include "../../common/csr_results.h"
#include "../../common/utils.h"
#include "../../classes/linkgraph.h"
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

namespace py = pybind11;

py::object eg_rank::native(const py::object& graph, double alpha, int limit,
                           double tol, const py::object& weight, bool lazy) {
    auto& owner = graph.cast<Graph&>();
    const std::string key = weight_to_string(weight);
    // Retain this graph generation and the selected CSR weight view.
    std::shared_ptr<CSRGraph> csr = weight.is_none() ? owner.gen_CSR() : owner.gen_CSR(key);
    std::vector<double> weights;
    if (!weight.is_none()) {
        std::lock_guard<std::mutex> lock(csr->weights_mutex);
        weights = *csr->W_map.at(key);
    }
    eg_rank::Transition walk;
    walk.normalize(csr, std::move(weights));
    return py::cast(walk.run(alpha, limit, tol, lazy));
}

py::object _pagerank(py::object G, double alpha, int max_iterator, double threshold, py::object weight) {
    return eg_rank::native(G, alpha, max_iterator, threshold, weight, false);
}

py::object _pagerank_gpu_native(py::object G, double alpha, int max_iterator, double threshold, py::object weight) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    std::string weight_key = weight_to_string(weight);
    if (weight.is_none()) {
        G_.gen_CSR();
    } else {
        G_.gen_CSR(weight_key);
    }
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);
    const auto& V = csr_graph->V;
    const auto& E = csr_graph->E;
    std::shared_ptr<std::vector<double>> column;
    if (!weight.is_none()) {
        std::lock_guard<std::mutex> lock(csr_graph->weights_mutex);
        column = csr_graph->W_map.at(weight_key);
    }

    std::vector<double> pr_values;
    double kernel_seconds = 0.0;
    int gpu_r = gpu_easygraph::pagerank(
        V,
        E,
        column ? *column : csr_graph->unweighted_W,
        alpha,
        max_iterator,
        threshold,
        pr_values,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::dict result;
    py::dict values;
    const int n = eg_result::rows(*csr_graph, pr_values.size());
    for (int i = 0; i < n; ++i) {
        values[eg_result::label(G_, *csr_graph, i)] = py::float_(pr_values[i]);
    }
    result["values"] = values;
    result["kernel_seconds"] = py::float_(kernel_seconds);
    return result;
#else
    py::dict result;
    result["values"] = _pagerank(G, alpha, max_iterator, threshold, weight);
    result["kernel_seconds"] = py::float_(0.0);
    return result;
#endif
}

py::object _pagerank_gpu_native_dense(py::object G, double alpha, int max_iterator, double threshold, py::object weight) {
#ifdef EASYGRAPH_ENABLE_GPU
    Graph& G_ = G.cast<Graph&>();
    std::string weight_key = weight_to_string(weight);
    if (weight.is_none()) {
        G_.gen_CSR();
    } else {
        G_.gen_CSR(weight_key);
    }
    auto csr_graph = G_.csr_graph;
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr_graph->cache_id);
    const auto& V = csr_graph->V;
    const auto& E = csr_graph->E;
    std::shared_ptr<std::vector<double>> column;
    if (!weight.is_none()) {
        std::lock_guard<std::mutex> lock(csr_graph->weights_mutex);
        column = csr_graph->W_map.at(weight_key);
    }

    std::vector<double> pr_values;
    double kernel_seconds = 0.0;
    int gpu_r = gpu_easygraph::pagerank(
        V,
        E,
        column ? *column : csr_graph->unweighted_W,
        alpha,
        max_iterator,
        threshold,
        pr_values,
        &kernel_seconds
    );
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }

    py::dict result;
    py::array_t<double> values_dense(pr_values.size());
    if (!pr_values.empty()) {
        std::copy(pr_values.begin(), pr_values.end(), values_dense.mutable_data());
    }
    result["values_dense"] = values_dense;
    result["kernel_seconds"] = py::float_(kernel_seconds);
    return result;
#else
    py::dict result;
    result["values_dense"] = py::list();
    result["kernel_seconds"] = py::float_(0.0);
    return result;
#endif
}
