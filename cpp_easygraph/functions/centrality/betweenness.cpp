#include "centrality.h"
#include "host_centrality.h"
#include "../../common/gpu_dispatch.h"
#ifdef EASYGRAPH_ENABLE_GPU
#include <gpu_easygraph.h>
#endif

#ifdef EASYGRAPH_ENABLE_GPU
static py::object invoke_gpu_betweenness_centrality(py::object G, py::object weight,
py::object py_sources, py::object normalized, py::object endpoints) {
    Graph& G_ = G.cast<Graph&>();
    if (!py_sources.is_none() && PyIter_Check(py_sources.ptr()))
        py_sources = py::tuple(py_sources);
    const bool is_directed = G.attr("is_directed")().cast<bool>();
    const eg_centrality::Columns columns(G_, weight);
    auto sources = G_.gen_CSR_sources(py_sources);
    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(columns.csr->cache_id);
    std::vector<double> BC;
    double kernel_seconds = 0.0;
    int gpu_r = gpu_easygraph::betweenness_centrality(columns.csr->V, columns.csr->E,
        columns.costs(), *sources,
        is_directed, normalized.cast<py::bool_>(),
        endpoints.cast<py::bool_>(), weight.is_none(), BC, &kernel_seconds);
    if (gpu_r == gpu_easygraph::EG_UNSUPPORTED_GRAPH)
        return eg_centrality::native(G,weight,py::none(),py_sources,true,
                normalized.cast<bool>(),endpoints.cast<bool>());
    if (gpu_r != gpu_easygraph::EG_GPU_SUCC) {
        // the code below will throw an exception
        py::pybind11_fail(gpu_easygraph::err_code_detail(gpu_r));
    }
    py::array::ShapeContainer ret_shape{(int)BC.size()};
    py::array_t<double> ret(ret_shape, BC.data());
    py::dict out;
    out["values_dense"] = ret;
    out["kernel_seconds"] = py::float_(kernel_seconds);
    return out;
}
#endif


py::object betweenness_centrality(py::object G, py::object weight, py::object cutoff, py::object sources,
py::object normalized, py::object endpoints) {
#ifdef EASYGRAPH_ENABLE_GPU
    if (easygraph::gpu_dispatch_enabled() && cutoff.is_none()) {
        return invoke_gpu_betweenness_centrality(G, weight, sources, normalized, endpoints);
    }
#endif
    return eg_centrality::native(G, weight, cutoff, sources, true, normalized.cast<bool>(), endpoints.cast<bool>());
}
