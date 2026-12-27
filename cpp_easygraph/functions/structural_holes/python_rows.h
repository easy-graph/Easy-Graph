#pragma once

#include "mutual.h"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace eg_ego {

// One owner for the ordinary Python graph's host computation and CUDA staging
// arrays. It contains no Python references and never retains computed answers.
struct PythonRows {
    std::shared_ptr<const Rows> rows;
    bool unit = false;

    template<class T>
    static py::array readonly(size_t n, const T* pointer, py::handle owner,
                              size_t stride = sizeof(T)) {
        auto result = py::array_t<T>(
            {static_cast<py::ssize_t>(n)}, {static_cast<py::ssize_t>(stride)},
            pointer, owner);
        result.attr("setflags")(false);
        return result;
    }

    static py::tuple columns(py::object self) {
        const auto& state = self.cast<const PythonRows&>();
        const auto& r = *state.rows;
        auto v = readonly(r.offsets.size(), r.offsets.data(), self);
        auto e = readonly(r.neighbors.size(), r.neighbors.data(), self);
        if (state.unit) return py::make_tuple(v, e, py::none(), py::none(), py::none());
        const auto n = r.scale.size();
        return py::make_tuple(
            v, e, readonly(r.ties.size(), r.ties.data(), self),
            readonly(n, n ? &r.scale.front().sum : nullptr, self, sizeof(Scale)),
            readonly(n, n ? &r.scale.front().maximum : nullptr, self, sizeof(Scale)));
    }

    template <Metric metric, bool simple>
    void compute(const int* ids, size_t count, const int* slots, double* values, int workers) const {
        const auto& r = *rows;
        const View view{r.offsets.data(), r.neighbors.data(), r.ties.data(), r.scale.data()};
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic,16) if(workers > 1)
#endif
        for (std::int64_t row = 0; row < static_cast<std::int64_t>(count); ++row) {
            const size_t i = static_cast<size_t>(row);
            const int v = ids ? ids[i] : static_cast<int>(i);
            const int degree = view.offsets[v+1] - view.offsets[v];
            const auto sums = accumulate<metric, simple>(view, v, 0, 1);
            if (metric == Size || metric == Combined) {
                const auto size = degree ? (simple ? sums.size / degree : sums.size)
                                         : std::numeric_limits<double>::quiet_NaN();
                if (slots[0] >= 0) values[count * slots[0] + i] = size;
                if (slots[1] >= 0) {
                    const auto d = simple ? static_cast<double>(degree) : r.scale[v].sum;
                    values[count * slots[1] + i] = d ? size/d : std::numeric_limits<double>::quiet_NaN();
                }
            }
            if (slots[2] >= 0)
                values[count * slots[2] + i] = finish<Constraint>(degree, sums);
            if (slots[3] >= 0)
                values[count * slots[3] + i] = finish<Hierarchy>(degree, sums);
        }
    }

    template <bool simple>
    void evaluate(const int* ids, size_t count, const int* slots, double* out, int workers) const {
        const bool size = slots[0] >= 0 || slots[1] >= 0;
        if (size && (slots[2] >= 0 || slots[3] >= 0))
            compute<Combined, simple>(ids, count, slots, out, workers);
        else if (size) compute<Size, simple>(ids, count, slots, out, workers);
        else if (slots[3] >= 0) compute<Hierarchy, simple>(ids, count, slots, out, workers);
        else compute<Constraint, simple>(ids, count, slots, out, workers);
    }

    py::array_t<double> scores(const std::vector<std::string>& names,
                               const py::object& selection, int workers = 1) const {
        if (workers < 1) throw py::value_error("Worker limit must be positive");
        int slots[4] = {-1, -1, -1, -1};
        if (names.empty() || names.size() > 4) throw py::value_error("Invalid metric count");
        for (size_t i = 0; i < names.size(); ++i) {
            const auto& name = names[i];
            const int key = name == "effective_size" ? 0 : name == "efficiency" ? 1 :
                            name == "constraint" ? 2 : name == "hierarchy" ? 3 : -1;
            if (key < 0 || slots[key] >= 0) throw py::value_error("Invalid metric name");
            slots[key] = static_cast<int>(i);
        }
        const auto n = rows->offsets.size() - 1;
        std::vector<int> ids;
        if (!selection.is_none()) {
            ids = selection.cast<std::vector<int>>();
            for (int v : ids)
                if (v < 0 || static_cast<size_t>(v) >= n)
                    throw py::value_error("Invalid metric vertex");
        }
        const auto count = selection.is_none() ? n : ids.size();
        py::array_t<double> output({static_cast<py::ssize_t>(names.size()),
                                    static_cast<py::ssize_t>(count)});
        auto* data = output.mutable_data();
        if (count) {
            py::gil_scoped_release release;
#ifdef _OPENMP
            workers = omp_in_parallel() ? 1 : std::min({workers, omp_get_max_threads(),
                static_cast<int>(std::min<size_t>((count + 15) / 16, INT_MAX))});
#endif
            if (unit) evaluate<true>(ids.empty() ? nullptr : ids.data(), count, slots, data, workers);
            else evaluate<false>(ids.empty() ? nullptr : ids.data(), count, slots, data, workers);
        }
        return output;
    }
};

// Mutable undirected graphs share edge data in both directions. Sorting
// their actual rows is sufficient, and no reverse COO or transpose is built.
// Directed graphs need a merge of both orientations to get the tie strength.
inline py::object python_rows(CSRGraph& csr, std::vector<double> data,
                               bool weighted, bool directed, bool sorted = false) {
    auto result = std::make_shared<PythonRows>();
    const size_t n = csr.V.size() - 1;
    {
        py::gil_scoped_release release;
        if (directed) {
            auto values = weighted ? std::make_shared<std::vector<double>>(std::move(data)) : nullptr;
            result->rows = prepare(csr, values, false);
        } else {
            auto r = std::make_shared<Rows>();
            r->offsets.swap(csr.V);
            r->neighbors.swap(csr.E);
            r->ties.swap(data);
            result->unit = !weighted;
            if (weighted) r->scale.resize(n);
            std::vector<std::pair<int, double>> buffer;
            for (size_t v = 0; v < n; ++v) {
                const int start = r->offsets[v], stop = r->offsets[v + 1];
                if (sorted) {
                    if (weighted) {
                        double total = 0., maximum = 0.;
                        for (int j = start; j < stop; ++j) {
                            total += r->ties[j];
                            maximum = std::max(maximum, r->ties[j]);
                        }
                        r->scale[v] = {total, maximum};
                    }
                    continue;
                }
                if (!weighted) {
                    std::sort(r->neighbors.begin() + start, r->neighbors.begin() + stop);
                    continue;
                }
                buffer.clear();
                for (int j = start; j < stop; ++j)
                    buffer.emplace_back(r->neighbors[j], r->ties[j]);
                std::sort(buffer.begin(), buffer.end());
                double total = 0., maximum = 0.;
                for (int j = start; j < stop; ++j) {
                    r->neighbors[j] = buffer[j-start].first;
                    r->ties[j] = buffer[j-start].second;
                    total += r->ties[j];
                    maximum = std::max(maximum, r->ties[j]);
                }
                r->scale[v] = {total, maximum};
            }
            result->rows = r;
        }
    }
    for (const auto& scale : result->rows->scale)
        if (!std::isfinite(scale.sum)) return py::none();
    return py::cast(result);
}

}  // namespace eg_ego
