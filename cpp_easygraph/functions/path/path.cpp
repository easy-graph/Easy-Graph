#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>
#include <queue>
#include <limits>
#include <string>
#include "path.h"
#include "../selected_labels.h"

#include <cmath>
#ifdef EASYGRAPH_ENABLE_GPU
#include <cstdlib>
#include <gpu_easygraph.h>
#endif

#include "../../classes/graph.h"
#include "../../classes/mutation.h"
#include "../../classes/native_attributes.h"
#include "../../common/csr_results.h"
#include "../../common/utils.h"
#include "../../common/gpu_dispatch.h"
#include "../../classes/linkgraph.h"
#include "../../classes/segment_tree.cpp"

namespace eg_path {
std::shared_ptr<const Graph_L> links(Graph& graph, bool directed, const std::string& key,
                                    bool weighted, bool weak) {
    if (graph.node.size() != static_cast<size_t>(graph.id))
        throw std::runtime_error("Inconsistent native node count");
    // A label callback may have prepared a layout during insertion.
    if (graph.linkgraph && graph.linkgraph->n != graph.id) graph.linkgraph.reset();
    return graph.links(directed, key, weighted, weak);
}

static node_t vertex(Graph& graph, int n, py::handle label,
                     const char* role, bool* warned = nullptr) {
    const graph_mutation::Generation before(graph);
    node_t id = 0;
    if (graph.csr_graph && graph.csr_graph->contiguous_zero_based) {
        // Bulk vertices are CSR positions. Reserve zero for a missing label.
        if (PyIndex_Check(label.ptr())) {
            const auto index = PyNumber_AsSsize_t(label.ptr(), nullptr);
            if (PyErr_Occurred()) throw py::error_already_set();
            if (index >= 0 && index < n) id = static_cast<node_t>(index) + 1;
        }
    } else {
        id = native_views::lookup(graph, label);
        if (n != graph.id || graph.node.size() != static_cast<size_t>(n))
            throw std::runtime_error("Graph changed while selecting sources");
    }
    before.check();
    if (id >= 1 && id <= n) return id;
    if (id != 0 || !role)
        throw std::runtime_error("Invalid vertex in native path selection");
    // Direct native calls can bypass the public missing-label check.
    if (!warned || !*warned) {
        py::module_::import("easygraph.functions._node_checks").attr("warn_missing")(label, role);
        if (warned) *warned = true;
        before.check();
    }
    return 0;
}

node_t vertex(Graph& graph, const Graph_L& layout, py::handle label,
              const char* role, bool* warned) {
    return vertex(graph, layout.n, label, role, warned);
}
}  // namespace eg_path

namespace {
// Only settled labels belong to a partial result. A frontier estimate may
// still decrease after we reach the target, even on a positive-weight DAG.
std::vector<double> shortest_paths(const Graph_L& graph, int source, int target,
                                   std::vector<node_t>* order = nullptr,
                                   double radius = std::numeric_limits<double>::infinity(),
                                   double* settled = nullptr) {
    const auto inf = std::numeric_limits<double>::infinity();
    if (settled) {
        std::fill_n(settled, graph.n, inf);
        if (source == target) {
            settled[source - 1] = 0.;
            return {};
        }
    }
    std::vector<double> best(graph.n + 1, inf);
    using Entry = std::tuple<double, int, node_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    best[source] = 0;
    queue.emplace(0, 0, source);
    int ticket = 0;
    while (!queue.empty()) {
        const auto item = queue.top();
        queue.pop();
        const auto d = std::get<0>(item);
        const auto u = std::get<2>(item);
        if (d > best[u]) continue;
        if (order) order->push_back(u);
        if (settled) settled[u - 1] = d;
        if (u == target) break;

        // Each linked list runs backwards. Reserve its tickets in public
        // adjacency order so equal costs settle exactly as in Python.
        const bool stable = (order || target > 0) && graph.is_deg;
        if (stable) ticket += graph.degree[u];
        int next = ticket;
        for (int p = graph.head[u]; p != -1; p = graph.edges[p].next) {
            const auto& edge = graph.edges[p];
            const double candidate = d + edge.w;
            if (candidate < best[edge.to] && candidate <= radius) {
                best[edge.to] = candidate;
                queue.emplace(candidate, stable ? --next : edge.to, edge.to);
            }
        }
    }
    return best;
}
}  // namespace

std::vector<double> _dijkstra(const Graph_L& graph, int source, int target) {
    if (source < 1 || source > graph.n || target > graph.n)
        throw std::runtime_error("Invalid vertex in native path selection");
    if (target <= 0) return shortest_paths(graph, source, target);
    const auto inf = std::numeric_limits<double>::infinity();
    std::vector<double> result(graph.n + 1, inf);
    shortest_paths(graph, source, target, nullptr, inf, result.data() + 1);
    return result;
}

py::dict dijkstra_distances(py::object G, py::object source, const std::string& weight,
                            py::object target, py::object cutoff, bool both) {
    auto& graph = G.cast<Graph&>();
    const auto radius = cutoff.is_none() ? std::numeric_limits<double>::infinity()
                                         : cutoff.cast<double>();
    const auto links = eg_path::links(graph, G.attr("is_directed")().cast<bool>(), weight, true, both);
    links->check_distances();
    // A nested read can replace the cached projection while these links remain valid.
    const graph_mutation::Generation before(graph);
    const auto root = eg_path::vertex(graph, *links, source, "Source node");
    if (!root) return py::dict();
    const auto stop = target.is_none() ? -1 : eg_path::vertex(graph, *links, target, "Target node");
    py::dict result;
    result[source] = 0;
    before.check();
    if (root == stop) return result;
    std::vector<node_t> order;
    const auto distances = shortest_paths(*links, root, stop, &order, radius);
    for (auto u : order) {
        if (u == root) continue;
        result[graph.id_to_node[py::int_(u)]] = distances[u];
        before.check();
    }
    return result;
}

namespace {
py::array_t<double> cpu_rows(const Graph_L& G_l, const std::vector<node_t>& source_ids,
                             node_t target_id) {
    const int num_sources = static_cast<int>(source_ids.size());
    const int n = G_l.n;
    py::array_t<double> result({num_sources, n});
    if (!n || !num_sources) return result;
    auto* output = result.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic) if(num_sources > 1)
        for (int i = 0; i < num_sources; ++i) {
            auto* row = output + static_cast<size_t>(i) * n;
            if (!source_ids[i]) {
                std::fill_n(row, n, std::numeric_limits<double>::quiet_NaN());
            } else if (target_id > 0) {
                shortest_paths(G_l, source_ids[i], target_id, nullptr,
                               std::numeric_limits<double>::infinity(), row);
            } else {
                const auto distances = shortest_paths(G_l, source_ids[i], target_id);
                std::copy(distances.begin() + 1, distances.end(), row);
            }
        }
    }
    return result;
}

#ifdef EASYGRAPH_ENABLE_GPU
// The device may process equal distances in parallel. Restore the public
// discovery order along tight edges. Only targets need this extra pass.
void project_target(const CSRGraph& csr, const Graph_L* links,
                    const std::vector<double>* weights, int source, int target,
                    double* distances) {
    const int n = eg_result::rows(csr);
    if (!std::isfinite(distances[target])) return;
    using Entry = std::tuple<double, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    std::vector<unsigned char> state(n);
    queue.emplace(0., 0, source);
    state[source] = 1;
    int ticket = 0;
    while (!queue.empty()) {
        const auto item = queue.top();
        queue.pop();
        const int u = std::get<2>(item);
        state[u] = 2;
        if (u == target) break;
        auto visit = [&](int v, double w, int rank) {
            if (!state[v] && std::isfinite(distances[v]) &&
                distances[u] + w == distances[v]) {
                queue.emplace(distances[v], rank, v);
                state[v] = 1;
            }
        };
        if (links) {
            // Mutable graphs have one-based native IDs and reverse links.
            ticket += links->degree[u + 1];
            int next = ticket;
            for (int e = links->head[u + 1]; e != -1; e = links->edges[e].next)
                visit(links->edges[e].to - 1, links->edges[e].w, --next);
        } else {
            for (int e = csr.V[u]; e < csr.V[u + 1]; ++e)
                visit(csr.E[e], weights ? (*weights)[e] : 1., ++ticket);
        }
    }
    if (state[target] != 2)
        throw std::runtime_error("The returned target distance has no shortest path");
    for (int u = 0; u < n; ++u)
        if (state[u] != 2) distances[u] = std::numeric_limits<double>::infinity();
}

// Move the completed host vector into a NumPy owner. No controller, graph
// or CUDA allocation needs to survive the call. A later query cannot alias it.
py::array_t<double> host_rows(std::vector<double>&& values, int count, int n) {
    py::array::ShapeContainer shape{count, n};
    if (values.empty()) return py::array_t<double>(shape);
    using Buffer = std::vector<double>;
    std::unique_ptr<Buffer> storage(new Buffer(std::move(values)));
    double* data = storage->data();
    py::capsule owner(storage.get(), [](void* p) { delete static_cast<Buffer*>(p); });
    storage.release();
    return py::array_t<double>(shape, data, owner);
}

py::dict run_cuda_paths(py::object G, const std::shared_ptr<CSRGraph>& csr,
                        const std::string* weight, const std::vector<int>& sources,
                        int stop, bool dense, bool bellman = false) {
    auto& graph = G.cast<Graph&>();
    const int n = eg_result::rows(*csr);
    if (sources.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw py::value_error("Too many sources");
    const int count = static_cast<int>(sources.size());
    std::shared_ptr<std::vector<double>> weights;
    if (weight) {
        std::lock_guard<std::mutex> lock(csr->weights_mutex);
        weights = csr->W_map.at(*weight);
        if (csr->checked_distances != weights) {
            bool nonnegative = true;
            for (double cost : *weights) {
                if (!std::isfinite(cost))
                    throw py::value_error("Dijkstra requires finite nonnegative weights. BellmanFord requires finite weights.");
                if (cost < 0) nonnegative = false;
            }
            csr->nonnegative_distances = nonnegative;
            csr->checked_distances = weights;
        }
        if (!bellman && !csr->nonnegative_distances)
            throw py::value_error("Dijkstra requires finite nonnegative weights. Use BellmanFord for signed weights.");
    }
    std::shared_ptr<const Graph_L> links;
    if (!bellman && stop >= 0 && !csr->contiguous_zero_based)
        links = eg_path::links(graph, G.attr("is_directed")().cast<bool>(),
                               weight ? *weight : std::string(), weight != nullptr);
    if (graph.csr_graph != csr || (links && links->n != n))
        throw std::runtime_error("Graph changed while preparing shortest paths");

    gpu_easygraph::DeviceCsrCacheScope device_cache_scope(csr->cache_id);
    std::vector<double> values;
    double seconds = 0.;
    if (count) {
        // BFS finishes the target level. Dijkstra keeps ties and checks
        // only overflows that can affect the requested prefix.
        int rc;
        if (bellman) {
            rc = gpu_easygraph::sssp_bellman_ford(
                csr->V, csr->E, weights ? *weights : csr->unweighted_W, sources, stop, values, &seconds);
        } else if (weights) {
            rc = gpu_easygraph::sssp_dijkstra(csr->V, csr->E, *weights, sources, stop, values, &seconds);
        } else {
            rc = gpu_easygraph::sssp_unweighted_bfs(csr->V, csr->E, sources, stop, values, &seconds);
        }
        if (rc != gpu_easygraph::EG_GPU_SUCC)
            py::pybind11_fail(gpu_easygraph::err_code_detail(rc));
    }
    if (values.size() != sources.size() * static_cast<size_t>(n))
        throw std::runtime_error("Incomplete distance matrix");
    py::dict out, mappings;
    for (int i = 0; i < count; ++i) {
        auto* row = values.data() + static_cast<size_t>(i) * n;
        if (!bellman && stop >= 0)
            project_target(*csr, links.get(), weights.get(), sources[i], stop, row);
        if (!dense) {
            py::dict dist;
            for (int j = 0; j < n; ++j)
                if (std::isfinite(row[j])) dist[eg_result::label(graph, *csr, j)] = row[j];
            mappings[eg_result::label(graph, *csr, sources[i])] = dist;
        }
    }
    if (dense) out["values_dense"] = host_rows(std::move(values), count, n);
    else out["values"] = mappings;
    out["kernel_seconds"] = seconds;
    return out;
}

py::dict cuda_paths(py::object G, py::object labels, py::object weight,
                    py::object target, bool dense, bool bellman = false) {
    auto& graph = G.cast<Graph&>();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    const auto csr = weighted ? graph.gen_CSR(key) : graph.gen_CSR();
    if (!labels.is_none() && !PyTuple_CheckExact(labels.ptr())) {
        labels = easygraph::selected_labels(labels);
        if (graph.csr_graph != csr)
            throw std::runtime_error("Graph changed while selecting sources");
    }
    const auto sources = graph.gen_CSR_sources(labels);
    const auto stop = eg_result::target_index(graph, target);
    return run_cuda_paths(G, csr, weighted ? &key : nullptr, *sources, stop, dense, bellman);
}

py::object cuda_rows(py::object G, const std::shared_ptr<CSRGraph>& csr,
                     const std::string* weight, const std::vector<node_t>& ids, node_t target) {
    // Native CSR row i holds vertex i + 1, also used by project_target.
    const int stop = target > 0 ? target - 1 : -1;
    std::vector<int> sources;
    sources.reserve(ids.size());
    for (auto id : ids)
        if (id) sources.push_back(id - 1);
    auto out = run_cuda_paths(G, csr, weight, sources, stop, true);
    if (sources.size() == ids.size()) return out["values_dense"];

    // Expand only mixed or missing batches. Valid rows retain their device order.
    const auto rows = out["values_dense"].cast<py::array_t<double>>();
    const int n = eg_result::rows(*csr);
    py::array_t<double> result({static_cast<int>(ids.size()), n});
    if (!n) return result;
    const auto* input = rows.data();
    auto* output = result.mutable_data();
    for (auto id : ids) {
        if (id) {
            std::copy_n(input, n, output);
            input += n;
        } else {
            std::fill_n(output, n, std::numeric_limits<double>::quiet_NaN());
        }
        output += n;
    }
    return result;
}
#endif
}  // namespace

py::object _dijkstra_multisource(py::object G, py::object sources, py::object weight, py::object target) {
#ifdef EASYGRAPH_ENABLE_GPU
    if (easygraph::gpu_dispatch_enabled()) return cuda_paths(G, sources, weight, target, false);
#endif
    return dijkstra_rows(G, sources, weight, target);
}

// Public GraphC calls always return dense rows, including mixed-source
// queries. The lower-level timing APIs retain their original envelopes.
py::object dijkstra_rows(py::object G, py::object sources, py::object weight, py::object target) {
    auto& graph = G.cast<Graph&>();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    std::shared_ptr<const Graph_L> layout;
#ifdef EASYGRAPH_ENABLE_GPU
    if (!easygraph::gpu_dispatch_enabled())
#endif
    {
        layout = eg_path::links(graph, G.attr("is_directed")().cast<bool>(), key, weighted);
        layout->check_distances();
    }
    const graph_mutation::Generation before(graph);
    const int n = graph.id;
    // A target hash can mutate the source list too. Snapshot before either lookup.
    const bool all_rows = sources.is_none() && !layout;
    const auto labels = all_rows ? py::list() : easygraph::selected_labels(sources.is_none() ? G : sources);
    before.check();
    if (labels.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw py::value_error("Too many sources");
    const auto stop = target.is_none() ? -1 : eg_path::vertex(graph, n, target, "Target node");
    std::vector<node_t> ids(all_rows ? n : labels.size());
    if (all_rows) {
        std::iota(ids.begin(), ids.end(), 1);
    } else {
        bool warned = false;
        for (size_t i = 0; i < labels.size(); ++i)
            ids[i] = eg_path::vertex(graph, n, labels[i], "Source node", &warned);
    }
#ifdef EASYGRAPH_ENABLE_GPU
    if (!layout) {
        const auto csr = weighted ? graph.gen_CSR(key) : graph.gen_CSR();
        return cuda_rows(G, csr, weighted ? &key : nullptr, ids, stop);
    }
#endif
    return cpu_rows(*layout, ids, stop);
}

py::object _dijkstra_multisource_gpu_dense(py::object G, py::object sources, py::object weight, py::object target) {
#ifdef EASYGRAPH_ENABLE_GPU
    return cuda_paths(G, sources, weight, target, true);
#else
    py::dict out;
    out["values_dense"] = dijkstra_rows(G, sources, weight, target);
    out["kernel_seconds"] = 0.;
    return out;
#endif
}

py::object _bellman_ford_multisource_gpu_dense(py::object G, py::object py_sources, py::object weight, py::object target) {
#ifdef EASYGRAPH_ENABLE_GPU
    return cuda_paths(G, py_sources, weight, target, true, true);
#else
    py::pybind11_fail("EasyGraph GPU Bellman-Ford backend is not built");
#endif
}


namespace {
struct RoundedSum {};

// On signed paths a lost low bit can hide a cycle or survive cancellation.
// Subtract the larger operand (FastTwoSum) to recover the lost low bits.
inline double roundoff(double a, double b, double sum) {
    return std::abs(a) >= std::abs(b) ? (a - sum) + b : (b - sum) + a;
}

inline bool improve(double& best, double a, double b, bool check, bool* inexact = nullptr) {
    const double sum = a + b;
    if (check && sum <= best && std::isfinite(b) &&
        (!std::isfinite(sum) || roundoff(a, b, sum) != 0.)) {
        // Floyd reuses the matrix, so stop before writing a rounded shortcut.
        if (!inexact) throw RoundedSum{};
        *inexact = true;
    }
    if (sum >= best) return false;
    best = sum;
    return true;
}

// Every finite double is an integer multiple of the smallest subnormal.
// Use Python integers only after an inexact relaxation, with the GIL held.
// An empty handle denotes an unreachable vertex.
constexpr int scale = std::numeric_limits<double>::digits -
                      std::numeric_limits<double>::min_exponent;

py::object units(double cost) {
    if (!std::isfinite(cost)) return {};
    if (cost == 0.) return py::int_(0);
    int exponent;
    std::frexp(cost, &exponent);
    const int shift = std::max(0, exponent - std::numeric_limits<double>::min_exponent);
    const auto mantissa = static_cast<std::int64_t>(std::ldexp(cost, scale - shift));
    return py::int_(mantissa).attr("__lshift__")(shift);
}

bool improve(py::object& best, const py::object& a, const py::object& b, bool) {
    if (!b) return false;
    auto sum = a + b;
    if (best && sum >= best) return false;
    best = std::move(sum);
    return true;
}

bool improve(py::object& best, const py::object& a, double b, bool check, bool*) {
    return improve(best, a, units(b), check);
}

double rounded(const py::object& value, const py::object& denominator) {
    try {
        return (value / denominator).cast<double>();
    } catch (const py::error_already_set& error) {
        if (!error.matches(PyExc_OverflowError)) throw;
        return value < py::int_(0) ? -INFINITY : INFINITY;
    }
}

void round_distances(const std::vector<py::object>& exact, double* out) {
    const auto denominator = units(1.);
    for (size_t i = 0; i < exact.size(); ++i)
        if (exact[i]) out[i] = rounded(exact[i], denominator);
}

inline bool unreachable(double d) { return d == INFINITY; }
inline bool unreachable(const py::object& d) { return !d; }

template <bool check, class Cost>
void spfa_queue(const Graph_L& G_l, node_t start, std::vector<Cost>& dis) {
    const int N = G_l.n;
    bool negative = false, inexact = false;
    std::vector<int> length(N + 1);
    std::vector<unsigned char> pending(N + 1);
    std::queue<node_t> queue;
    queue.push(start);
    pending[start] = 1;
    while (!queue.empty()) {
        const auto u = queue.front();
        queue.pop();
        pending[u] = 0;
        for (int p = G_l.head[u]; p != -1; p = G_l.edges[p].next) {
            const auto& edge = G_l.edges[p];
            const auto v = edge.to;
            const bool changed = improve(dis[v], dis[u], edge.w, check, &inexact);
            if (check) {
                // A reachable negative edge can occur before or after the loss.
                negative |= edge.w < 0.;
                if (negative && inexact) throw RoundedSum{};
            }
            // Follow an overflowing prefix once: it may lead to a negative edge.
            if (!changed && !(check && !length[v] && unreachable(dis[v]))) continue;
            if ((length[v] = length[u] + 1) >= N)
                throw py::value_error("Reachable negative weight cycle");
            if (!pending[v]) {
                queue.push(v);
                pending[v] = 1;
            }
        }
    }
}

template <bool check, class Cost>
void floyd_rows(Cost* d, size_t n, const Cost& zero, const std::vector<size_t>* block = nullptr) {
    const size_t count = block ? block->size() : n;
    for (size_t p = 0; p < count; ++p) {
        const size_t k = block ? (*block)[p] : p;
        const auto* via = d + k * n;
        if (via[k] < zero) throw py::value_error("Negative weight cycle detected");
        for (size_t i = 0; i < n; ++i) {
            auto* row = d + i * n;
            const auto first = row[k];
            if (i == k || unreachable(first)) continue;
            for (size_t j = 0; j < n; ++j)
                improve(row[j], first, via[j], check);
        }
    }
}
}  // namespace

void eg_path::DistanceSum::add(const double* distances, size_t count, const py::object* wide,
                               bool signed_weights) {
    size_t i = 0;
    if (!wide && !exact) {
        for (; i < count; ++i) {
            const double next = value + distances[i];
            if (!std::isfinite(next)) break;
            const double error = roundoff(value, distances[i], next);
            // Cancellation across signed pairs can expose even subnormal bits.
            if (signed_weights && error != 0.) break;
            correction += error;
            value = next;
        }
    }
    if (i == count) return;

    py::gil_scoped_acquire acquire;
    for (; i < count; ++i) {
        if (wide ? !wide[i] : !std::isfinite(distances[i])) {
            connected = false;
            return;
        }
        if (!exact) exact = units(value) + units(correction);
        exact = exact + (wide ? wide[i] : units(distances[i]));
    }
}

double eg_path::DistanceSum::mean(int n) const {
    const auto pairs = static_cast<std::int64_t>(n) * (n - 1);
    if (exact) return rounded(exact, units(1.) * py::int_(pairs));
    // Include the division remainder before rounding the correction (e.g. 6 * 0.1).
    const double mean = value / pairs;
    if (correction == 0.) return mean;
    return mean + (std::fma(-mean, static_cast<double>(pairs), value) + correction) / pairs;
}

std::vector<double> eg_path::spfa(const Graph_L& graph, node_t start, DistanceSum* total) {
    if (!graph.finite) throw py::value_error("Distances must be finite");
    std::vector<double> dis(graph.n + 1, INFINITY);
    dis[start] = 0.;
    try {
        py::gil_scoped_release release;
        if (graph.nonnegative) {
            spfa_queue<false>(graph, start, dis);
            // For an average a reachable path may exceed DBL_MAX even when
            // the final mean fits. Only exact labels distinguish it from a gap.
            if (total && std::find(dis.begin() + 1, dis.end(), INFINITY) != dis.end())
                throw RoundedSum{};
        } else {
            spfa_queue<true>(graph, start, dis);
        }
        if (total) total->add(dis.data() + 1, graph.n, nullptr, !graph.nonnegative);
    } catch (const RoundedSum&) {
        std::vector<py::object> exact(dis.size());
        exact[start] = py::int_(0);
        spfa_queue<false>(graph, start, exact);
        if (total) {
            total->add(nullptr, graph.n, exact.data() + 1);
            return {};
        }
        round_distances(exact, dis.data());
    }
    return dis;
}

void eg_path::floyd(double* d, size_t n, bool checked, DistanceSum* total) {
    py::gil_scoped_release release;
    if (!checked) {
        floyd_rows<false>(d, n, 0.);
        if (total) total->add(d, n * n);
        return;
    }

    // Paths cannot cross weak components. Keep the original pivot order
    // within each one and the contiguous inner loop on the native matrix.
    std::vector<unsigned char> seen(n);
    std::vector<size_t> block;
    for (size_t root = 0; root < n; ++root) {
        if (seen[root]) continue;
        seen[root] = 1;
        block.assign(1, root);
        bool negative = false;
        for (size_t p = 0; p < block.size(); ++p) {
            const size_t i = block[p];
            for (size_t j = 0; j < n; ++j) {
                negative |= d[i * n + j] < 0.;
                if (!seen[j] && (!unreachable(d[i * n + j]) || !unreachable(d[j * n + i]))) {
                    seen[j] = 1;
                    block.push_back(j);
                }
            }
        }
        if (total && block.size() != n) {
            total->connected = false;
            return;
        }
        std::sort(block.begin(), block.end());
        if (!negative && !total) {
            floyd_rows<false>(d, n, 0., &block);
            continue;
        }
        // The average caller also requests checks for possible path overflow.
        try {
            floyd_rows<true>(d, n, 0., &block);
            if (total) total->add(d, n * n, nullptr, negative);
        } catch (const RoundedSum&) {
            py::gil_scoped_acquire acquire;
            std::vector<py::object> exact;
            exact.reserve(block.size() * block.size());
            for (auto i : block)
                for (auto j : block) exact.push_back(units(d[i * n + j]));
            floyd_rows<false>(exact.data(), block.size(), units(0.));
            if (total) {
                total->add(nullptr, n * n, exact.data());
                return;
            }
            const auto denominator = units(1.);
            size_t p = 0;
            for (auto i : block) {
                for (auto j : block) {
                    const auto& cost = exact[p++];
                    if (cost) d[i * n + j] = rounded(cost, denominator);
                }
            }
        }
    }
}

py::object _spfa(py::object G, py::object source, py::object weight) {
    Graph& graph = G.cast<Graph&>();
    const bool directed = G.attr("is_directed")().cast<bool>();
    const auto layout = eg_path::links(graph, directed, weight_to_string(weight), !weight.is_none());
    const auto start = eg_path::vertex(graph, *layout, source, "Source node");
    if (!start) return py::list();
    const auto distances = eg_path::spfa(*layout, start);
    py::list result;
    for (int i = 1; i <= layout->n; ++i) result.append(distances[i]);
    return result;
}


namespace {

using SpanningEdges = std::unordered_map<node_t, std::unordered_map<node_t, weight_t>>;

weight_t spanning_weight(const edge_attr_dict_factory& attr, const std::string& key) {
    const auto it = attr.find(key);
    return it == attr.end() ? 1 : it->second;
}

// Internal node IDs may have gaps after removals. Iteration order is also
// the historical tie breaker for Prim, independent of the labels' types.
struct SpanningNodes {
    std::vector<node_t> ids;
    std::unordered_map<node_t, std::size_t> index;

    explicit SpanningNodes(const node_dict_factory& nodes) {
        ids.reserve(nodes.size());
        index.reserve(nodes.size());
        for (const auto& node : nodes) {
            index.emplace(node.first, ids.size());
            ids.push_back(node.first);
        }
    }

    py::dict materialize(Graph& graph, const SpanningEdges& edges) const {
        // Native index edits detach the label dictionary while a reader holds it.
        const auto labels = graph.id_to_node;
        py::dict result;
        for (const auto id : ids) {
            py::dict neighbors;
            const auto row = edges.find(id);
            if (row != edges.end()) {
                for (const auto& edge : row->second) {
                    neighbors[labels[py::cast(edge.first)]] = edge.second;
                }
            }
            result[labels[py::cast(id)]] = neighbors;
        }
        return result;
    }
};

}  // namespace

py::object Prim(py::object G, py::object weight) {
    Graph& graph = G.cast<Graph&>();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    const SpanningNodes nodes(graph.node);
    SpanningEdges chosen;
    const auto count = nodes.ids.size();
    if (count == 0) return py::dict();

    // Compare by weight, then by source selection time and destination
    // iteration order, exactly as the previous nested scans did.
    using Entry = std::tuple<weight_t, std::size_t, std::size_t, node_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    std::vector<bool> selected(count, false);
    std::vector<weight_t> best(count, std::numeric_limits<weight_t>::infinity());
    std::size_t current = 0;
    for (std::size_t step = 0; step < count; ++step) {
        selected[current] = true;
        const node_t u = nodes.ids[current];
        const auto row = graph.adj.find(u);
        if (row != graph.adj.end()) {
            for (const auto& neighbor : row->second) {
                const auto target = nodes.index.at(neighbor.first);
                if (selected[target]) continue;
                const auto cost = weighted ? spanning_weight(neighbor.second, key) : 1.;
                if (cost < best[target]) {
                    best[target] = cost;
                    heap.emplace(cost, step, target, u);
                }
            }
        }
        while (!heap.empty() && selected[std::get<2>(heap.top())]) heap.pop();
        if (heap.empty()) break;  // Keep the original first-component contract.
        const auto& edge = heap.top();
        current = std::get<2>(edge);
        chosen[std::get<3>(edge)][nodes.ids[current]] = std::get<0>(edge);
        heap.pop();
    }
    return nodes.materialize(graph, chosen);
}

py::object Kruskal(py::object G, py::object weight) {
    Graph& graph = G.cast<Graph&>();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    const SpanningNodes nodes(graph.node);
    SpanningEdges chosen;
    using Edge = std::pair<std::pair<node_t, node_t>, weight_t>;
    std::vector<Edge> edges;
    // Retain both orientations for the native sort's tie order.
    for (const auto u : nodes.ids) {
        const auto row = graph.adj.find(u);
        if (row == graph.adj.end()) continue;
        // A copied hash row can iterate differently from the original on
        // libc++. Keep the existing order when equal-weight trees compete.
        const auto ordered = row->second;
        for (const auto& v : ordered) {
            const auto cost = weighted ? spanning_weight(v.second, key) : 1.;
            edges.emplace_back(std::make_pair(u, v.first), cost);
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
        // Keep a strict weak order when the weight is NaN.
        if (a.second != a.second) return false;
        return b.second != b.second || a.second < b.second;
    });

    std::vector<std::size_t> parent(nodes.ids.size()), sizes(nodes.ids.size(), 1);
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    const auto root = [&parent](std::size_t i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    auto components = nodes.ids.size();
    for (const auto& edge : edges) {
        const auto u = edge.first.first;
        const auto v = edge.first.second;
        auto a = root(nodes.index.at(u));
        auto b = root(nodes.index.at(v));
        if (a == b) continue;
        if (sizes[a] < sizes[b]) std::swap(a, b);
        parent[b] = a;
        sizes[a] += sizes[b];
        chosen[u][v] = edge.second;
        if (--components == 1) break;
    }
    return nodes.materialize(graph, chosen);
}

py::object Floyd(py::object G, py::object weight) {
    const auto& graph = G.cast<Graph&>();
    const bool weighted = !weight.is_none();
    const auto key = weighted ? weight_to_string(weight) : std::string();
    const SpanningNodes nodes(graph.node);
    const auto n = nodes.ids.size();
    if (n && n > std::vector<double>().max_size() / n)
        throw py::value_error("Distance matrix is too large");

    const auto inf = std::numeric_limits<double>::infinity();
    std::vector<double> d(n * n, inf);
    std::vector<py::object> labels(n);
    bool negative = false;
    for (std::size_t i = 0; i < n; ++i) {
        const auto u = nodes.ids[i];
        labels[i] = graph.id_to_node[py::int_(u)];
        d[i * n + i] = 0.;
        for (const auto& edge : graph.adj.at(u)) {
            const auto cost = weighted ? spanning_weight(edge.second, key) : 1.;
            if (!std::isfinite(cost)) throw py::value_error("Distances must be finite");
            negative |= cost < 0.;
            auto& value = d[i * n + nodes.index.at(edge.first)];
            value = std::min(value, cost);
        }
    }
    eg_path::floyd(d.data(), n, negative);
    py::dict result;
    for (std::size_t i = 0; i < n; ++i) {
        py::dict row;
        for (std::size_t j = 0; j < n; ++j) row[labels[j]] = d[i * n + j];
        result[labels[i]] = row;
    }
    return result;
}
