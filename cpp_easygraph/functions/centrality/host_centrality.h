#pragma once

#include "../../classes/graph.h"
#include "../../common/utils.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <vector>
#include "../../../gpu_easygraph/functions/centrality/host_paths.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// One contiguous CSR layout serves native graphs, ordinary graph snapshots
// and compact inputs. No worker allocates a second edge list.
namespace eg_centrality {

struct Columns {
    std::shared_ptr<CSRGraph> csr;
    std::shared_ptr<const std::vector<double>> weights;

    Columns(Graph& graph, const py::object& weight) {
        if (weight.is_none()) {
            csr = graph.gen_CSR();
        } else {
            const auto key = weight_to_string(weight);
            csr = graph.gen_CSR(key);
            std::lock_guard<std::mutex> guard(csr->weights_mutex);
            weights = csr->W_map.at(key);
        }
    }

    const std::vector<double>& costs() const {
        return weights ? *weights : csr->unweighted_W;
    }
};

struct Rows {
    std::shared_ptr<const CSRGraph> csr;
    std::shared_ptr<const std::vector<double>> weights;
    const bool ordered;  // Each row has strictly increasing column IDs.
    bool directed, safe_paths = true, byte_costs = true, single_successor = false;
    bool needs_python_bc = false;

    // A power of two maps every edge to an exact tick in [0, 255].
    // Zero selects the ordinary heap. Roundoff-sensitive weights stay on the heap.
    std::uint32_t tick_scale = 1;
    double layer_cost = -1.;  // Costs are either zero or this one increment.

    Rows(std::shared_ptr<const CSRGraph> graph,
         std::shared_ptr<const std::vector<double>> values, bool directed,
         bool sorted_columns = false, double mixed_limit = 0.)
        : csr(std::move(graph)), weights(std::move(values)), ordered(sorted_columns),
          directed(directed) {
        if (csr->E.size() < csr->V.size()) {
            single_successor = true;
            for (std::size_t i = 1; i < csr->V.size(); ++i) {
                if (csr->V[i] - csr->V[i-1] > 1) {
                    single_successor = false;
                    break;
                }
            }
        }
        if (!weights || weights->empty()) {
            weights.reset();
            return;
        }
        if (weights->size() != csr->E.size()) throw py::value_error("Invalid weight count");
        double low = std::numeric_limits<double>::infinity(), high = 0.;
        double positive = 0.;
        for (double w : *weights) {
            if (!std::isfinite(w) || w < 0.)
                throw py::value_error("Shortest paths require finite nonnegative distances");
            if (w > 0. && w != positive) positive = positive == 0. ? w : -1.;
            low = std::min(low,w);
            high = std::max(high,w);
            if (tick_scale) {
                if (high * tick_scale > 255.) {
                    tick_scale = 0;
                } else {
                    double ticks = w * tick_scale;
                    while (ticks != static_cast<int>(ticks)) {
                        if (tick_scale == 65536 || high * tick_scale > 127.5) {
                            tick_scale = 0;
                            break;
                        }
                        tick_scale *= 2;
                        ticks *= 2.;
                    }
                }
            }
        }
        layer_cost = positive;
        byte_costs = tick_scale == 1;
        // A positive single-successor walk has no competing simple paths.
        safe_paths = (single_successor && low > 0.) ||
            low > std::numeric_limits<double>::epsilon() * csr->V.size() * high;
        // Mixed Python weights lose their integer types in this view. If a
        // path can reach 2^52 ticks at scale 65536, try a coarser exact grid.
        // Only competing paths need the original types to resolve ties.
        if (mixed_limit && high >= mixed_limit / 131072. && !(single_successor && low > 0.)) {
            double scale = 1.;
            while (2. * scale * high <= mixed_limit) scale *= 2.;
            needs_python_bc = high > mixed_limit ||
                std::any_of(weights->begin(), weights->end(), [scale](double cost) {
                    return cost * scale != std::trunc(cost * scale);
                });
            // One large edge can make n * max(cost) a very loose bound.
            // A simple path cannot exceed the sum over all nonnegative arcs.
            if (needs_python_bc) {
                double remaining = 0x1p36;
                for (double cost : *weights) {
                    remaining -= std::ceil(cost);
                    if (remaining <= 0.) break;
                }
                needs_python_bc = remaining <= 0.;
            }
        }
        if (low == 1. && high == 1.) weights.reset();
    }

    // Copy a packed cost column directly. Bytes are finite, nonnegative
    // integers, including zero. Track the bounds in the same pass.
    Rows(std::shared_ptr<const CSRGraph> graph, const std::uint8_t* bytes,
         std::size_t count, bool directed, bool sorted_columns = false)
        : Rows(std::move(graph), std::shared_ptr<const std::vector<double>>{}, directed, sorted_columns) {
        if (count != csr->E.size()) throw py::value_error("Invalid weight count");
        if (!count) return;
        auto data = std::make_shared<std::vector<double>>(count);
        std::uint8_t low = 255, high = 0, positive = 255;
        for (std::size_t i = 0; i < count; ++i) {
            const auto w = bytes[i];
            (*data)[i] = w;
            low = std::min(low, w);
            high = std::max(high, w);
            if (w) positive = std::min(positive, w);
        }
        if (high == 0 || positive == high) layer_cost = high;
        if (low != 1 || high != 1) weights = std::move(data);
        safe_paths = low > std::numeric_limits<double>::epsilon() * csr->V.size() * high;
    }

    py::object scores(const py::object& selection, bool bc, bool normalized,
                      bool endpoints, double cutoff = -1., int workers_limit = 0) const {
        return evaluate(selection, bc, normalized, endpoints, cutoff, workers_limit, false);
    }

    py::object pair(const py::object& selection, bool normalized, bool endpoints,
                    int workers_limit = 0) const {
        return evaluate(selection, true, normalized, endpoints, -1., workers_limit, true);
    }

private:
    py::object evaluate(const py::object& selection, bool bc, bool normalized, bool endpoints,
                        double cutoff, int workers_limit, bool paired) const {
        if (workers_limit < 0) throw py::value_error("Worker limit must be nonnegative");
        const int n = static_cast<int>(csr->V.size()-1);
        std::vector<int> ids;
        const bool all = selection.is_none();
        if (!all) {
            ids = selection.cast<std::vector<int>>();
            for (int s : ids)
                if (s < 0 || s >= n) throw py::value_error("Invalid centrality source");
        }
        const auto jobs = all ? std::size_t(n) : ids.size();
        if (bc && jobs && needs_python_bc) return py::none();
        py::array_t<double> output(bc ? std::size_t(n) : jobs);
        auto* result = output.mutable_data();
        py::object extra = py::none();
        double* closeness = nullptr;
        if (paired) {
            py::array_t<double> companion(jobs);
            closeness = companion.mutable_data();
            extra = std::move(companion);
        }
        if (!jobs) {
            if (bc && n) std::fill_n(result, n, 0.);
            if (paired) return py::make_tuple(output, extra);
            return output;
        }
        const double* costs = weights ? weights->data() : nullptr;
        const bool walk = single_successor && (!bc || safe_paths);
        bool needs_reference = false;
        if (cutoff < 0.) cutoff = std::numeric_limits<double>::infinity();
        double scale = 1.;
        if (normalized && n > (endpoints ? 1 : 2))
            scale = 1. / ((endpoints ? double(n) : n-2.) * (n-1.));
        if (!normalized && !directed) scale = 0.5;
        {
            py::gil_scoped_release release;
            // Worker changes distance units only when this source reaches a
            // huge distance. A remote edge must not shrink a tiny local path.
            int threads = 1;
#ifdef _OPENMP
            if (!omp_in_parallel() && jobs > 1) {
                const auto bytes = std::size_t(n) * (walk ? (bc ? 13 : 5)
                    : (costs ? 20 : 8) + (bc ? sizeof(Paths)+16 : 0));
                const auto capacity = std::max<std::size_t>(1,(512u<<20)/std::max<std::size_t>(bytes,1));
                const std::size_t work = (csr->E.size()+n) * jobs;
                threads = int(std::min<std::size_t>({std::size_t(omp_get_max_threads()),
                                                      std::size_t(workers_limit ? workers_limit : 16),
                                                      capacity,jobs,1 + work/6144}));
            }
#endif
            std::vector<Worker> workers;
            workers.reserve(threads);
            for (int tid=0; tid<threads; ++tid) workers.emplace_back(n,bc,costs!=nullptr,tick_scale,walk);
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic,1) if(threads>1)
#endif
            for (std::int64_t i=0; i<static_cast<std::int64_t>(jobs); ++i) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                const int source = all ? int(i) : ids[i];
                auto& w = workers[tid];
                if (w.needs_reference) continue;
                if (walk) {
                    const auto value = w.walk(*csr,costs,source,endpoints,cutoff);
                    if (paired) closeness[i] = value;
                    else if (!bc) result[i] = value;
                } else if (paired) {
                    closeness[i] = costs ? w.run<true,true,true>(*csr,costs,source,endpoints,cutoff,!safe_paths)
                                         : w.run<false,true,true>(*csr,nullptr,source,endpoints,cutoff);
                } else if (bc) {
                    if (costs) w.run<true,true>(*csr,costs,source,endpoints,cutoff,!safe_paths);
                    else w.run<false,true>(*csr,nullptr,source,endpoints,cutoff);
                } else {
                    result[i] = costs ? w.run<true,false>(*csr,costs,source,false,cutoff)
                                      : w.run<false,false>(*csr,nullptr,source,false,cutoff);
                }
            }
            for (const auto& w : workers) needs_reference |= w.needs_reference;
            if (bc && !needs_reference) {
                for (int v=0; v<n; ++v) {
                    double score = 0.;
                    for (const auto& w : workers) score += w.scores[v];
                    result[v] = score * scale;
                }
            }
        }
        if (needs_reference) return py::none();
        if (paired) return py::make_tuple(output, extra);
        return output;
    }
};

inline py::object native(const py::object& object, const py::object& weight,
                         const py::object& cutoff, const py::object& sources,
                         bool bc, bool normalized, bool endpoints,
                         int workers_limit = 0) {
    auto& graph = object.cast<Graph&>();
    const Columns columns(graph, weight);
    const auto& csr = columns.csr;
    Rows rows(csr, columns.weights, object.attr("is_directed")().cast<bool>());
    const double limit = cutoff.is_none() ? -1. : cutoff.cast<double>();
    // Preserve a one-shot source iterator for an exact-distance replay.
    py::object selected = sources;
    if (bc && !rows.safe_paths && PyIter_Check(sources.ptr())) selected = py::tuple(sources);
    py::object ids = py::none();
    if (!selected.is_none()) ids = py::cast(*graph.gen_CSR_sources(selected));
    if (graph.csr_graph != csr) throw std::runtime_error("Graph changed while selecting sources");
    auto result = rows.scores(ids,bc,normalized,endpoints,limit,workers_limit);
    if (graph.csr_graph != csr) throw std::runtime_error("Graph changed during centrality execution");
    if (result.is_none()) {
        if (limit >= 0. || csr->contiguous_zero_based)
            throw py::value_error("Native betweenness requires strictly positive, distinguishable distances");
        return py::module_::import("easygraph.functions.centrality._host")
            .attr("reference")(object, weight, selected, normalized, endpoints);
    }
    return result;
}
} // namespace eg_centrality
