#include "k_cores.h"
#include "core_rows.h"
#include "../../classes/graph.h"
#include "../../classes/directed_graph.h"
#include "../../common/gpu_dispatch.h"

namespace {

py::object compute_core(py::object input, bool device, bool timed) {
    auto& graph = input.cast<Graph&>();
    auto csr = graph.csr_graph ? graph.csr_graph : graph.gen_CSR();
    const bool directed = py::isinstance<DiGraph>(input);
    py::array_t<int> result(eg_core::size(*csr));
    auto* output = result.mutable_data();
    double seconds = 0.0;
    if (!device) {
        const auto rows = eg_core::rows(*csr, directed);
        py::gil_scoped_release release;
        eg_core::decompose(rows, output);
    }
#ifdef EASYGRAPH_ENABLE_GPU
    else {
        gpu_easygraph::DeviceCsrCacheScope scope(csr->cache_id);
        int status;
        {
            py::gil_scoped_release release;
            status = eg_core::run(*csr, directed, output, &seconds);
        }
        if (status != gpu_easygraph::EG_GPU_SUCC)
            throw std::runtime_error(gpu_easygraph::err_code_detail(status));
    }
#endif
    if (!timed) return result;
    py::dict out;
    out["values_dense"] = result;
    out["kernel_seconds"] = seconds;
    return out;
}

}  // namespace

py::object gpu_core_decomposition(py::object G) {
#ifdef EASYGRAPH_ENABLE_GPU
    return compute_core(G, true, true);
#else
    py::dict out;
    out["values_dense"] = py::list();
    out["kernel_seconds"] = py::float_(0.0);
    return out;
#endif
}

py::object core_decomposition(py::object G) {
#ifdef EASYGRAPH_ENABLE_GPU
    if (easygraph::gpu_dispatch_enabled()) return compute_core(G, true, false);
#endif
    return compute_core(G, false, false);
}

py::object cpu_core_decomposition(py::object G) {
    return compute_core(G, false, false);
}
