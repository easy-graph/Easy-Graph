#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <string>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "centrality.h"
#include "../../common/csr_results.h"

namespace py = pybind11;

namespace {

static std::vector<double> katz_centrality_omp(const CSRGraph& A,
                                               double alpha,
                                               const std::vector<double>& beta,
                                               int max_iters,
                                               double tol,
                                               bool normalize) {
    py::gil_scoped_release release;
    const int n = static_cast<int>(beta.size());
    std::vector<double> x(n, 1.0);      // initial guess
    std::vector<double> x_next(n, 0.0); // next iterate
    // Attenuate before summing, but let opposite scores cancel before amplification.
    const bool amplify = std::abs(alpha) > 1.0;
    const double edge_scale = amplify ? 1.0 : alpha;
    int iter = 0;
    for (; iter < max_iters; ++iter) {
        double error = 0.0;

        // Katz uses A*x, so each row sums its outgoing neighbors.
        #pragma omp parallel for reduction(+ : error) schedule(static) if(n >= 1024)
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int e = A.V[i]; e < A.V[i + 1]; ++e) {
                sum += edge_scale * x[A.E[e]];
            }
            x_next[i] = (amplify ? alpha * sum : sum) + beta[i];
            error += std::abs(x_next[i] - x[i]);
        }

        x.swap(x_next);
        if (error < tol) break;
    }
    if (iter >= max_iters) {
        throw std::runtime_error("Katz centrality failed to converge in " +
                                 std::to_string(max_iters) + " iterations");
    }

    if (normalize) {
        double scale = 0.0;
#if defined(_OPENMP) && _OPENMP >= 201107
        #pragma omp parallel for reduction(max : scale) schedule(static) if(n >= 1024)
#endif
        for (int i = 0; i < n; ++i) {
            scale = std::max(scale, std::abs(x[i]));
        }
        if (scale == 0.0) return x;

        double norm_sq = 0.0;
        #pragma omp parallel for reduction(+ : norm_sq) schedule(static) if(n >= 1024)
        for (int i = 0; i < n; ++i) {
            x[i] /= scale;
            norm_sq += x[i] * x[i];
        }
        const double inv_norm = 1.0 / std::sqrt(norm_sq);
        #pragma omp parallel for schedule(static) if(n >= 1024)
        for (int i = 0; i < n; ++i) {
            x[i] *= inv_norm;
        }
    }

    return x;
}

}  // namespace

py::object cpp_katz_centrality(py::object G,
                              py::object py_alpha,
                              py::object py_beta,
                              py::object py_max_iter,
                              py::object py_tol,
                              py::object py_normalized) {
    Graph& graph = G.cast<Graph&>();

    const double alpha = py_alpha.cast<double>();
    const int max_iter = py_max_iter.cast<int>();
    const double tol = py_tol.cast<double>();
    const bool normalized = py_normalized.cast<bool>();

    const auto csr = graph.gen_CSR();
    const int n = eg_result::rows(*csr);
    if (!n) return py::dict();
    std::vector<double> beta;
    if (py::isinstance<py::dict>(py_beta)) {
        beta.assign(n, 1.0);
        py::dict beta_dict = py_beta.cast<py::dict>();
        for (int i = 0; i < n; ++i) {
            py::object node_obj = eg_result::label(graph, *csr, i);
            if (beta_dict.contains(node_obj)) {
                beta[i] = beta_dict[node_obj].cast<double>();
            }
        }
    } else if (PyNumber_Check(py_beta.ptr())) {
        beta.assign(n, py_beta.cast<double>());
    } else {
        throw py::type_error("beta must be a float/int or a dict");
    }

    const auto scores = katz_centrality_omp(*csr, alpha, beta, max_iter, tol, normalized);
    py::dict result;
    for (int i = 0; i < n; ++i) {
        result[eg_result::label(graph, *csr, i)] = scores[i];
    }

    return result;
}
