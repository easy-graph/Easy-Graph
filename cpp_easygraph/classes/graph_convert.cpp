#include "directed_graph.h"
#include "graph.h"
#include "native_views.h"

#include "../common/utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <iterator>
#include <mutex>
#include <numeric>
#include <sstream>

namespace {

// A custom mapping may keep its entries outside the base dict, even
// when it inherits from dict (e.g. the implicit node domain of a bulk MST).
template <typename Visit>
void visit_items(py::handle mapping, Visit visit) {
    if (PyDict_CheckExact(mapping.ptr())) {
        for (auto item : py::reinterpret_borrow<py::dict>(mapping))
            visit(item.first, item.second);
        return;
    }
    for (py::handle item : mapping.attr("items")()) {
        py::tuple pair(py::reinterpret_borrow<py::object>(item));
        if (pair.size() != 2)
            throw py::value_error("Mapping items must contain key/value pairs");
        visit(pair[0], pair[1]);
    }
}

edge_attr_dict_factory attrs_from_python(py::handle obj) {
    edge_attr_dict_factory attrs;
    visit_items(obj, [&](py::handle name, py::handle data) {
        try {
            // Convert before map insertion: under C++11 operand evaluation
            // order, operator[] could otherwise insert zero before cast throws.
            const weight_t value = data.cast<weight_t>();
            py::object key = py::reinterpret_borrow<py::object>(name);
            attrs[weight_to_string(key)] = value;
        } catch (const std::exception&) {
            // EasyGraph permits arbitrary metadata. GPU kernels only consume
            // numeric edge/node attributes, so nonnumeric metadata is ignored.
        }
    });
    return attrs;
}

void copy_common_graph_attrs(Graph& out, py::object G) {
    try {
        out.graph.attr("update")(G.attr("graph"));
    } catch (const std::exception&) {
    }
}

void build_graph(Graph& out, py::handle nodes, py::handle adj, adj_dict_factory* pred) {
    auto ensure_node = [&](py::handle label, py::handle data) -> node_t {
        if (out.node_to_id.contains(label)) return out.node_to_id[label].cast<node_t>();
        if (out.id == std::numeric_limits<node_t>::max())
            throw py::value_error("Too many vertices for a native graph");
        const node_t id = ++out.id;
        out.id_to_node[py::int_(id)] = label;
        out.node_to_id[label] = id;
        out.node[id] = attrs_from_python(data);
        out.adj.emplace(id, adj_attr_dict_factory{});
        if (pred) pred->emplace(id, adj_attr_dict_factory{});
        return id;
    };
    visit_items(nodes, ensure_node);
    py::dict empty;
    visit_items(adj, [&](py::handle source, py::handle row) {
        const auto u = ensure_node(source, empty);
        visit_items(row, [&](py::handle target, py::handle data) {
            const auto v = ensure_node(target, empty);
            if (!pred && out.adj.at(u).count(v)) return;
            const auto attrs = attrs_from_python(data);
            out.adj[u][v] = attrs;
            if (pred || u != v) (pred ? *pred : out.adj).at(v)[u] = attrs;
        });
    });
    out.drop_cache();
}

template <typename T>
void read_exact_vector(
    const std::string& path,
    std::vector<T>& out,
    std::size_t expected_items) {
    static_assert(std::is_trivially_copyable<T>::value, "raw CSR types must be POD");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw py::value_error("cannot open CSR file: " + path);
    }
    const std::streamoff size = input.tellg();
    const std::uint64_t expected_bytes =
        static_cast<std::uint64_t>(expected_items) * sizeof(T);
    if (size < 0 || static_cast<std::uint64_t>(size) != expected_bytes) {
        std::ostringstream oss;
        oss << "CSR file size mismatch for " << path << ": expected "
            << expected_bytes << " bytes, found " << size;
        throw py::value_error(oss.str());
    }
    out.resize(expected_items);
    input.seekg(0, std::ios::beg);
    constexpr std::size_t chunk_bytes = 1ULL << 30;
    std::size_t copied = 0;
    char* dst = reinterpret_cast<char*>(out.data());
    while (copied < expected_bytes) {
        const std::size_t count = static_cast<std::size_t>(
            std::min<std::uint64_t>(chunk_bytes, expected_bytes - copied));
        input.read(dst + copied, static_cast<std::streamsize>(count));
        if (input.gcount() != static_cast<std::streamsize>(count)) {
            throw py::value_error("short read while loading CSR file: " + path);
        }
        copied += count;
    }
}

std::string required_projection_path(
    const py::dict& spec,
    const char* key) {
    if (!spec.contains(key)) {
        throw py::value_error(
            std::string("undirected projection is missing ") + key);
    }
    const std::string value = py::cast<std::string>(spec[key]);
    if (value.empty()) {
        throw py::value_error(
            std::string("undirected projection path is empty: ") + key);
    }
    return value;
}

void validate_projection_half(
    const char* name,
    const std::vector<int>& offsets,
    const std::vector<int>& indices,
    std::int64_t num_nodes,
    bool lower_half) {
    if (offsets.size() != static_cast<std::size_t>(num_nodes) + 1 ||
        offsets.empty() || offsets.front() != 0 ||
        offsets.back() != static_cast<int>(indices.size())) {
        throw py::value_error(
            std::string("invalid undirected projection ") + name +
            " offsets");
    }
    int previous_offset = 0;
    for (std::int64_t source = 0; source < num_nodes; ++source) {
        const int begin = offsets[static_cast<std::size_t>(source)];
        const int end = offsets[static_cast<std::size_t>(source) + 1];
        if (begin < previous_offset || end < begin ||
            end > static_cast<int>(indices.size())) {
            throw py::value_error(
                std::string("nonmonotonic undirected projection ") + name +
                " offsets");
        }
        int previous_target = -1;
        for (int position = begin; position < end; ++position) {
            const int target = indices[static_cast<std::size_t>(position)];
            const bool endpoint_order_valid =
                lower_half ? target > source : target < source;
            if (target < 0 || target >= num_nodes ||
                !endpoint_order_valid || target <= previous_target) {
                throw py::value_error(
                    std::string("invalid or duplicate edge in undirected ") +
                    "projection " + name);
            }
            previous_target = target;
        }
        previous_offset = end;
    }
}

bool projection_rank_less(
    int source,
    int target,
    const std::vector<int>& degree) {
    const int source_degree = degree[static_cast<std::size_t>(source)];
    const int target_degree = degree[static_cast<std::size_t>(target)];
    return source_degree < target_degree ||
        (source_degree == target_degree && source < target);
}

void validate_projection_edges(const UndirectedProjection& p, const CSRGraph& csr) {
    const std::vector<double>* weights = nullptr;
    if (!p.weight_key.empty()) {
        const auto found = csr.W_map.find(p.weight_key);
        if (found == csr.W_map.end())
            throw py::value_error("Projection weight key is missing from the source CSR");
        weights = found->second.get();
    }
    // Each lower entry is visited first at its smaller endpoint, then in
    // transpose order at its larger endpoint. One bit records a matching arc.
    std::vector<int> next(p.lower_V.begin(), p.lower_V.end() - 1);
    std::vector<bool> matched(p.lower_E.size());
    const bool ordered = csr.simple_sorted_topology;
    std::vector<int> position(ordered ? 0 : csr.node_count, -1);
    for (int u = 0; u < csr.node_count; ++u) {
        // Merge sorted rows directly. For arbitrary neighbor order, index
        // just this row. Earlier offsets are below its start.
        const int start = csr.V[u], stop = csr.V[u + 1];
        int remaining = stop - start;
        if (!ordered) {
            for (int j = start; j < stop; ++j) {
                const int v = csr.E[j];
                if (v == u) --remaining;
                else position[v] = j;
            }
        }
        int forward = p.forward_V[u];
        const int end = p.forward_V[u + 1];
        if (end < forward || end > p.unique_edge_count)
            throw py::value_error("Invalid undirected projection forward offsets");
        auto visit = [&](int v, int edge) {
            if (projection_rank_less(u, v, p.degree) &&
                (forward == end || p.forward_E[forward++] != v))
                throw py::value_error("Invalid edge in undirected projection forward CSR");
            const int j = ordered ? stop - remaining : position[v];
            if (j < start || j >= stop || csr.E[j] != v) return;
            --remaining;
            // MST keeps the cheaper reciprocal arc. The proposed weight
            // must occur in the source and must not exceed either cost.
            if (weights && (*weights)[j] < p.lower_W[edge])
                throw py::value_error("Projection weights differ from the source CSR");
            if (!weights || (*weights)[j] == p.lower_W[edge]) matched[edge] = true;
        };
        for (int j = p.upper_V[u]; j < p.upper_V[u + 1]; ++j) {
            const int v = p.upper_E[j];
            const int edge = next[v]++;
            if (edge >= p.lower_V[v + 1] || p.lower_E[edge] != u)
                throw py::value_error("Undirected projection halves contain different edges");
            visit(v, edge);
            if (!matched[edge])
                throw py::value_error("Projection edge or weight differs from the source CSR");
        }
        for (int j = p.lower_V[u]; j < p.lower_V[u + 1]; ++j)
            visit(p.lower_E[j], j);
        if (forward != end)
            throw py::value_error("Unexpected edge in undirected projection forward CSR");
        if (remaining)
            throw py::value_error("Undirected projection is missing an edge of the source CSR");
    }
}

void validate_loaded_projection(
    const std::shared_ptr<UndirectedProjection>& projection,
    const CSRGraph& csr, bool validate) {
    const auto num_nodes = csr.node_count;
    const std::int64_t unique_edge_count = projection->unique_edge_count;
    const bool endpoint_offsets_valid =
        !projection->lower_V.empty() &&
        !projection->upper_V.empty() &&
        !projection->forward_V.empty() &&
        projection->lower_V.front() == 0 &&
        projection->upper_V.front() == 0 &&
        projection->forward_V.front() == 0 &&
        projection->lower_V.back() == unique_edge_count &&
        projection->upper_V.back() == unique_edge_count &&
        projection->forward_V.back() == unique_edge_count;
    if (!endpoint_offsets_valid) {
        throw py::value_error(
            "undirected projection offsets do not end at unique_edge_count");
    }

    if (!projection->lower_W.empty() &&
        (projection->weight_key.empty() ||
         !std::all_of(projection->lower_W.begin(), projection->lower_W.end(),
                      [](double value) { return std::isfinite(value); })))
        throw py::value_error("Projection weights must be finite and have a non-empty key");
    if (!validate) {
        // Omit the equality checks, never the bounds used by kernels.
        auto bounded = [num_nodes](const std::vector<int>& offsets,
                                   const std::vector<int>& indices) {
            return std::is_sorted(offsets.begin(), offsets.end()) &&
                std::all_of(indices.begin(), indices.end(),
                            [num_nodes](int u) { return u >= 0 && u < num_nodes; });
        };
        if (!bounded(projection->lower_V, projection->lower_E) ||
            !bounded(projection->upper_V, projection->upper_E) ||
            !bounded(projection->forward_V, projection->forward_E) ||
            std::any_of(projection->degree.begin(), projection->degree.end(),
                        [num_nodes](int degree) { return degree < 0 || degree >= num_nodes; }))
            throw py::value_error("Invalid undirected projection bounds");
    } else {
        validate_projection_half("lower half", projection->lower_V,
                                 projection->lower_E, num_nodes, true);
        validate_projection_half("upper half", projection->upper_V,
                                 projection->upper_E, num_nodes, false);
        std::int64_t degree_sum = 0;
        for (std::int64_t node = 0; node < num_nodes; ++node) {
            const int degree =
                projection->degree[static_cast<std::size_t>(node)];
            const std::int64_t expected_degree =
                static_cast<std::int64_t>(
                    projection->lower_V[
                        static_cast<std::size_t>(node) + 1]) -
                projection->lower_V[static_cast<std::size_t>(node)] +
                static_cast<std::int64_t>(
                    projection->upper_V[
                        static_cast<std::size_t>(node) + 1]) -
                projection->upper_V[static_cast<std::size_t>(node)];
            if (degree < 0 || degree != expected_degree) {
                throw py::value_error(
                    "undirected projection degree differs from half views");
            }
            degree_sum += degree;
        }
        if (degree_sum != 2 * unique_edge_count) {
            throw py::value_error(
                "undirected projection degree sum does not equal 2|E|");
        }
        validate_projection_edges(*projection, csr);
    }
}

void load_undirected_projection(
    const py::object& projection_spec,
    const std::shared_ptr<CSRGraph>& csr,
    std::int64_t num_nodes,
    bool validate) {
    if (projection_spec.is_none()) {
        return;
    }
    if (!py::isinstance<py::dict>(projection_spec)) {
        throw py::type_error(
            "undirected_projection must be a dictionary or None");
    }
    const py::dict spec =
        py::reinterpret_borrow<py::dict>(projection_spec);
    if (!spec.contains("unique_edge_count")) {
        throw py::value_error(
            "undirected projection is missing unique_edge_count");
    }
    const std::int64_t unique_edge_count =
        py::cast<std::int64_t>(spec["unique_edge_count"]);
    if (unique_edge_count < 0 ||
        unique_edge_count >= std::numeric_limits<int>::max()) {
        throw py::value_error(
            "undirected projection unique_edge_count exceeds int32");
    }

    auto projection = std::make_shared<UndirectedProjection>();
    projection->unique_edge_count = unique_edge_count;
    read_exact_vector<int>(
        required_projection_path(spec, "lower_V_path"),
        projection->lower_V,
        static_cast<std::size_t>(num_nodes) + 1);
    read_exact_vector<int>(
        required_projection_path(spec, "lower_E_path"),
        projection->lower_E,
        static_cast<std::size_t>(unique_edge_count));
    read_exact_vector<int>(
        required_projection_path(spec, "upper_V_path"),
        projection->upper_V,
        static_cast<std::size_t>(num_nodes) + 1);
    read_exact_vector<int>(
        required_projection_path(spec, "upper_E_path"),
        projection->upper_E,
        static_cast<std::size_t>(unique_edge_count));
    read_exact_vector<int>(
        required_projection_path(spec, "degree_path"),
        projection->degree,
        static_cast<std::size_t>(num_nodes));
    read_exact_vector<int>(
        required_projection_path(spec, "forward_V_path"),
        projection->forward_V,
        static_cast<std::size_t>(num_nodes) + 1);
    read_exact_vector<int>(
        required_projection_path(spec, "forward_E_path"),
        projection->forward_E,
        static_cast<std::size_t>(unique_edge_count));
    if (spec.contains("weights_path")) {
        read_exact_vector<double>(
            required_projection_path(spec, "weights_path"),
            projection->lower_W,
            static_cast<std::size_t>(unique_edge_count));
        projection->weight_key = spec.contains("weight_key")
            ? py::cast<std::string>(spec["weight_key"])
            : std::string("weight");
    }

    validate_loaded_projection(projection, *csr, validate);
    csr->undirected_projection = projection;
}

struct BulkLayout {
    int loops = 0;
    bool ordered = true;
};

void validate_loaded_csr(
    const std::shared_ptr<CSRGraph>& csr, std::int64_t num_nodes,
    std::int64_t num_entries, BulkLayout& layout, bool implicit_unit_weights) {
    if (csr->V.empty() || csr->V.front() != 0 || csr->V.back() != num_entries) {
        throw py::value_error("invalid CSR offsets: first offset must be zero and final offset must equal num_entries");
    }
    // Even a trusted layout must be safe to slice and pass to a kernel.
    int previous = 0;
    for (std::size_t i = 0; i < csr->V.size(); ++i) {
        const int offset = csr->V[i];
        if (offset < previous || offset < 0 || offset > num_entries) {
            throw py::value_error("invalid CSR offsets: offsets must be monotonic and in range");
        }
        previous = offset;
    }
    std::vector<int> scratch;
    for (std::int64_t source = 0; source < num_nodes; ++source) {
        bool ordered = true;
        int previous_target = -1;
        for (int edge = csr->V[static_cast<std::size_t>(source)];
             edge < csr->V[static_cast<std::size_t>(source) + 1];
             ++edge) {
            const int dst = csr->E[static_cast<std::size_t>(edge)];
            if (dst < 0 || dst >= num_nodes) {
                throw py::value_error(
                    "invalid CSR index: endpoint is outside "
                    "[0, num_nodes)");
            }
            layout.loops += dst == source;
            if (dst <= previous_target) ordered = false;
            previous_target = dst;
        }
        if (!ordered) {
            // Preserve the caller's BFS order. Sort only the row under test.
            layout.ordered = false;
            scratch.assign(csr->E.begin() + csr->V[source], csr->E.begin() + csr->V[source + 1]);
            std::sort(scratch.begin(), scratch.end());
            if (std::adjacent_find(scratch.begin(), scratch.end()) != scratch.end())
                throw py::value_error("Bulk CSR requires unique destinations in each row");
        }
    }
    csr->simple_sorted_topology = layout.ordered && !layout.loops;

    csr->contiguous_zero_based = true;
    csr->implicit_unit_weights = implicit_unit_weights;
    csr->node_count = num_nodes;
}

std::shared_ptr<CSRGraph> load_csr_files(
    const std::string& offsets_path,
    const std::string& indices_path,
    const std::string& weights_path,
    const std::string& weight_key,
    std::int64_t num_nodes,
    std::int64_t num_entries,
    BulkLayout& layout) {
    static_assert(sizeof(int) == 4, "EGGPU bulk CSR requires 32-bit int");
    if (num_nodes < 0 || num_nodes >= std::numeric_limits<int>::max()) {
        throw py::value_error("num_nodes exceeds the signed 32-bit EGGPU CSR limit");
    }
    if (num_entries < 0 || num_entries >= std::numeric_limits<int>::max()) {
        throw py::value_error("num_entries exceeds the signed 32-bit EGGPU CSR limit");
    }

    auto csr = std::make_shared<CSRGraph>();
    read_exact_vector<int>(
        offsets_path,
        csr->V,
        static_cast<std::size_t>(num_nodes) + 1);
    read_exact_vector<int>(
        indices_path,
        csr->E,
        static_cast<std::size_t>(num_entries));
    if (!weights_path.empty()) {
        if (weight_key.empty()) {
            throw py::value_error("weight_key must be non-empty when weights_path is provided");
        }
        auto weights = std::make_shared<std::vector<double>>();
        read_exact_vector<double>(
            weights_path,
            *weights,
            static_cast<std::size_t>(num_entries));
        for (std::size_t i = 0; i < weights->size(); ++i) {
            if (!std::isfinite((*weights)[i])) {
                throw py::value_error("bulk CSR weights must be finite");
            }
        }
        csr->W_map[weight_key] = weights;
    }

    validate_loaded_csr(csr, num_nodes, num_entries, layout, weights_path.empty());
    return csr;
}


// Array imports require an exact native-endian, C-contiguous dtype.  They
// deliberately do not force-cast or alias caller-owned storage.
template <typename T>
py::array checked_csr_array(const py::handle& value, const char* name) {
    if (!py::isinstance<py::array>(value) ||
        !py::array_t<T, py::array::c_style>::check_(value)) {
        throw py::type_error(std::string(name) +
            " must be a native-endian C-contiguous array of the exact CSR dtype");
    }
    const py::array array = py::reinterpret_borrow<py::array>(value);
    if (array.ndim() != 1) {
        throw py::value_error(std::string(name) + " must have one dimension");
    }
    return array;
}

template <typename T>
void copy_csr_array(const py::handle& value, const char* name,
                    std::size_t count, std::vector<T>& out) {
    const py::array array = checked_csr_array<T>(value, name);
    if (static_cast<std::size_t>(array.size()) != count) {
        throw py::value_error(std::string(name) + " has an incorrect element count");
    }
    out.resize(count);
    if (count != 0) std::memcpy(out.data(), array.data(), count * sizeof(T));
}

template <typename T>
py::array_t<T> copy_csr_vector(const std::vector<T>& values) {
    py::array_t<T> result(static_cast<py::ssize_t>(values.size()));
    if (!values.empty()) {
        std::memcpy(result.mutable_data(), values.data(), values.size() * sizeof(T));
    }
    return result;
}

void load_projection_arrays(const py::object& projection_spec,
    const std::shared_ptr<CSRGraph>& csr, std::int64_t num_nodes, bool validate) {
    if (projection_spec.is_none()) return;
    if (!py::isinstance<py::dict>(projection_spec)) {
        throw py::type_error("undirected_projection must be a dictionary or None");
    }
    const py::dict spec = py::reinterpret_borrow<py::dict>(projection_spec);
    if (!spec.contains("unique_edge_count")) {
        throw py::value_error("undirected projection is missing unique_edge_count");
    }
    const std::int64_t edge_count = py::cast<std::int64_t>(spec["unique_edge_count"]);
    if (edge_count < 0 || edge_count >= std::numeric_limits<int>::max()) {
        throw py::value_error("undirected projection unique_edge_count exceeds int32");
    }
    auto projection = std::make_shared<UndirectedProjection>();
    projection->unique_edge_count = edge_count;
    const std::size_t n = static_cast<std::size_t>(num_nodes);
    const std::size_t m = static_cast<std::size_t>(edge_count);
    auto load = [&](const char* key, std::size_t count, std::vector<int>& out) {
        if (!spec.contains(key)) {
            throw py::value_error(std::string("undirected projection is missing ") + key);
        }
        copy_csr_array<int>(spec[key], key, count, out);
    };
    load("lower_V", n + 1, projection->lower_V);
    load("lower_E", m, projection->lower_E);
    load("upper_V", n + 1, projection->upper_V);
    load("upper_E", m, projection->upper_E);
    load("degree", n, projection->degree);
    load("forward_V", n + 1, projection->forward_V);
    load("forward_E", m, projection->forward_E);
    if (spec.contains("weights")) {
        projection->weight_key = spec.contains("weight_key")
            ? py::cast<std::string>(spec["weight_key"]) : std::string("weight");
        // cpp_graph_csr_arrays exports an empty column and key for unit edges.
        copy_csr_array<double>(spec["weights"], "projection weights",
                               projection->weight_key.empty() ? 0 : m, projection->lower_W);
    }
    validate_loaded_projection(projection, *csr, validate);
    csr->undirected_projection = projection;
}

std::shared_ptr<CSRGraph> load_csr_arrays(const py::array& offsets,
    const py::array& indices, BulkLayout& layout, const py::object& weights,
    const std::string& weight_key) {
    static_assert(sizeof(int) == 4, "EGGPU bulk CSR requires 32-bit int");
    const py::array checked_offsets = checked_csr_array<int>(offsets, "offsets");
    const py::array checked_indices = checked_csr_array<int>(indices, "indices");
    const std::int64_t n = checked_offsets.size() - 1;
    const std::int64_t m = checked_indices.size();
    if (n < 0 || n >= std::numeric_limits<int>::max()) {
        throw py::value_error("num_nodes exceeds the signed 32-bit EGGPU CSR limit");
    }
    if (m < 0 || m >= std::numeric_limits<int>::max()) {
        throw py::value_error("num_entries exceeds the signed 32-bit EGGPU CSR limit");
    }
    auto csr = std::make_shared<CSRGraph>();
    copy_csr_array<int>(checked_offsets, "offsets", static_cast<std::size_t>(n) + 1, csr->V);
    copy_csr_array<int>(checked_indices, "indices", static_cast<std::size_t>(m), csr->E);
    if (!weights.is_none()) {
        if (weight_key.empty()) {
            throw py::value_error("weight_key must be non-empty when weights are provided");
        }
        auto values = std::make_shared<std::vector<double>>();
        copy_csr_array<double>(weights, "weights", static_cast<std::size_t>(m), *values);
        for (double value : *values) {
            if (!std::isfinite(value)) throw py::value_error("bulk CSR weights must be finite");
        }
        csr->W_map[weight_key] = values;
    }
    validate_loaded_csr(csr, n, m, layout, weights.is_none());
    return csr;
}

template <typename T>
py::array_t<T> readonly_view(const std::vector<T>& values, const py::capsule& owner) {
    // A null pointer asks NumPy to allocate a writable, owning array.
    static const T empty{};
    py::array_t<T> view(static_cast<py::ssize_t>(values.size()),
                        values.empty() ? &empty : values.data(), owner);
    view.attr("setflags")(false);
    return view;
}

py::capsule csr_owner(const std::shared_ptr<CSRGraph>& csr) {
    using Owner = std::shared_ptr<CSRGraph>;
    return py::capsule(new Owner(csr), [](void* p) { delete static_cast<Owner*>(p); });
}

py::object graph_with_bulk_csr(const std::shared_ptr<CSRGraph>& csr, bool directed,
                               const BulkLayout& layout) {
    // A bulk graph has no node or edge dictionaries. Its Python subclass
    // reads the same immutable CSR as the kernels. Slices may outlive it.
    auto types = py::module_::import("easygraph.classes._csr_view");
    auto result = types.attr(directed ? "BulkDiGraph" : "BulkGraph")();
    auto& out = result.cast<Graph&>();
    out.csr_graph = csr;
    out.id = static_cast<node_t>(csr->node_count);
    out.dirty_nodes = false;
    out.dirty_adj = false;
    out.linkgraph.reset();
    auto owner = csr_owner(csr);
    py::object costs = py::none();
    py::object key = py::none();
    if (!csr->W_map.empty()) {
        const auto& item = *csr->W_map.begin();
        key = py::str(item.first);
        costs = readonly_view(*item.second, owner);
    }
    result.attr("_bind")(readonly_view(csr->V, owner), readonly_view(csr->E, owner),
                         costs, key, directed, layout.ordered, layout.loops);
    return result;
}

// gen_CSR emits sorted, unique rows with signed 32-bit offsets. The
// snapshot builder calls this only for loop-free directed graphs. All three
// layouts have at most as many entries as the original, even when 2|E| would
// not fit a single signed CSR. Reuse the final arrays as temporary storage.
std::shared_ptr<UndirectedProjection> build_logical_undirected_projection(
    const CSRGraph& csr) {
    const int n = static_cast<int>(csr.node_count);
    auto p = std::make_shared<UndirectedProjection>();
    auto& rows = p->upper_V;
    auto& col = p->upper_E;
    auto& split = p->forward_V;
    auto& cursor = p->degree;

    // Transpose only arcs that point from a larger ID to a smaller ID.
    // Visiting source rows in ascending order gives a sorted transpose.
    rows.assign(n + 1, 0);
    split.resize(n + 1);
    for (int u = 0; u < n; ++u) {
        int j = csr.V[u];
        while (j < csr.V[u+1] && csr.E[j] < u) {
            ++rows[csr.E[j]+1];
            ++j;
        }
        split[u] = j;
    }
    std::partial_sum(rows.begin(), rows.end(), rows.begin());
    col.resize(rows.back());
    cursor.assign(rows.begin(), rows.end() - 1);
    for (int u = 0; u < n; ++u)
        for (int j = csr.V[u]; j < split[u]; ++j)
            col[cursor[csr.E[j]]++] = u;

    // Union each sorted suffix and its reverse arcs. A reciprocal pair
    // contributes exactly one entry to the row of its smaller endpoint.
    auto& lower = p->lower_E;
    p->lower_V.resize(n + 1);
    lower.reserve(csr.E.size());
    for (int u = 0; u < n; ++u) {
        std::set_union(csr.E.begin() + split[u], csr.E.begin() + csr.V[u+1],
                       col.begin() + rows[u], col.begin() + rows[u+1],
                       std::back_inserter(lower));
        p->lower_V[u+1] = static_cast<int>(lower.size());
    }
    p->unique_edge_count = static_cast<std::int64_t>(lower.size());
    if (lower.size() < lower.capacity() - lower.capacity()/4)
        lower.shrink_to_fit();

    // Stable transpose of all unique pairs. The two halves are already
    // ordered relative to one another: smaller IDs, then larger ones.
    std::fill(rows.begin(), rows.end(), 0);
    for (int v : lower) ++rows[v+1];
    std::partial_sum(rows.begin(), rows.end(), rows.begin());
    col.resize(lower.size());
    std::copy(rows.begin(), rows.end()-1, cursor.begin());
    for (int u = 0; u < n; ++u) {
        const int begin = p->lower_V[u], end = p->lower_V[u+1];
        for (int j = begin; j < end; ++j)
            col[cursor[lower[j]]++] = u;
        // No later row can have this u as its larger endpoint.
        p->degree[u] = (rows[u+1] - rows[u]) + (end - begin);
    }

    p->forward_E.reserve(lower.size());
    p->forward_V[0] = 0;
    for (int u = 0; u < n; ++u) {
        auto orient = [&](int v) {
            if (projection_rank_less(u, v, p->degree))
                p->forward_E.push_back(v);
        };
        for (int j = rows[u]; j < rows[u+1]; ++j) orient(col[j]);
        for (int j = p->lower_V[u]; j < p->lower_V[u+1]; ++j) orient(lower[j]);
        p->forward_V[u+1] = static_cast<int>(p->forward_E.size());
    }
    return p;
}

}  // namespace

py::tuple Graph::gpu_csr(const py::object& weight) {
    const auto key = weight.is_none() ? std::string{} : weight_to_string(weight);
    const auto csr = weight.is_none() ? gen_CSR() : gen_CSR(key);
    auto owner = csr_owner(csr);
    py::object values = py::none();
    if (!weight.is_none()) {
        std::shared_ptr<const std::vector<double>> column;
        {
            std::lock_guard<std::mutex> guard(csr->weights_mutex);
            column = csr->W_map.at(key);
        }
        values = readonly_view(*column, owner);
    }
    return py::make_tuple(readonly_view(csr->V, owner), readonly_view(csr->E, owner), values);
}

py::object cpp_graph_from_easygraph(py::object G, bool directed) {
    // Lazy forests can report their edge count before _adj has any rows.
    auto materialize = py::getattr(G, "_materialize_lazy_edges", py::none());
    if (!materialize.is_none()) materialize();
    const py::object nodes = G.attr("_node"), adj = G.attr("_adj");
    py::object factory = directed ? py::type::of<DiGraph>() : py::type::of<Graph>();
    // Use the same private builder as Graph.cpp() for ordinary graphs.
    // Direction overrides, custom mappings and labels keep their original
    // conversion rules. No Python module is imported during extension init.
    const auto modules = py::module_::import("sys").attr("modules").cast<py::dict>();
    const auto origin = directed ? "easygraph.classes.directed_graph"
                                 : "easygraph.classes.graph";
    if (modules.contains(origin) && modules.contains("easygraph.classes.graph")) {
        const auto cls = py::getattr(modules[origin], directed ? "DiGraph" : "Graph", py::none());
        if (py::type::of(G).is(cls)) {
            const auto attrs = modules["easygraph.classes.graph"].attr("_CacheAwareEdgeAttrDict");
            if (PyDict_CheckExact(nodes.ptr()) && PyDict_CheckExact(adj.ptr())) {
                py::object result = native_views::from_python(
                    factory, py::reinterpret_borrow<py::dict>(nodes),
                    py::reinterpret_borrow<py::dict>(adj), attrs);
                if (!result.is_none()) {
                    copy_common_graph_attrs(result.cast<Graph&>(), G);
                    return result;
                }
            }
        }
    }
    auto result = factory();
    auto& out = result.cast<Graph&>();
    copy_common_graph_attrs(out, G);
    build_graph(out, nodes, adj, directed ? &result.cast<DiGraph&>().pred : nullptr);
    return result;
}

py::object cpp_egmgpu_freeze_graph_snapshot(py::object G) {
    // This entry point is invoked during request submission while the GIL is
    // held.  It copies the mutable Python graph, then completes every topology
    // view needed by single/request workers before the object is published.
    const bool directed = G.attr("is_directed")().cast<bool>();
    py::object native = cpp_graph_from_easygraph(G, directed);
    Graph& graph = native.cast<Graph&>();
    const std::shared_ptr<CSRGraph> csr = graph.gen_CSR();
    if (directed && csr->simple_sorted_topology) {
        csr->undirected_projection = build_logical_undirected_projection(*csr);
    }
    return native;
}

py::object cpp_graph_from_csr_files(
    const std::string& offsets_path,
    const std::string& indices_path,
    std::int64_t num_nodes,
    std::int64_t num_entries,
    bool directed,
    bool validate,
    const std::string& weights_path,
    const std::string& weight_key,
    const py::object& undirected_projection) {
    BulkLayout layout;
    auto csr = load_csr_files(
        offsets_path,
        indices_path,
        weights_path,
        weight_key,
        num_nodes,
        num_entries,
        layout);
    load_undirected_projection(
        undirected_projection, csr, num_nodes, validate);
    return graph_with_bulk_csr(csr, directed, layout);
}


py::object cpp_graph_from_csr_arrays(const py::array& offsets,
    const py::array& indices, bool directed, bool validate,
    const py::object& weights, const std::string& weight_key,
    const py::object& undirected_projection) {
    BulkLayout layout;
    auto csr = load_csr_arrays(offsets, indices, layout, weights, weight_key);
    load_projection_arrays(undirected_projection, csr, csr->node_count, validate);
    return graph_with_bulk_csr(csr, directed, layout);
}

// Count incidences straight into the result. In particular, do not widen
// all 32-bit endpoints into a temporary array of platform indices.
py::array_t<double> bulk_degrees(const Graph& graph, bool weighted,
                                 bool incoming, bool outgoing) {
    const auto csr = graph.csr_graph;
    if (!csr || !csr->contiguous_zero_based || (weighted && csr->W_map.empty()))
        throw py::value_error("Expected an immutable bulk CSR with the requested weights");
    const bool directed = dynamic_cast<const DiGraph*>(&graph) != nullptr;
    const auto* costs = weighted ? csr->W_map.begin()->second->data() : nullptr;
    const auto n = csr->node_count;
    py::array_t<double> result(n);
    auto* degrees = result.mutable_data();
    {
        py::gil_scoped_release release;
        std::fill_n(degrees, n, 0.0);
        if (directed && incoming) {
            for (std::size_t j = 0; j < csr->E.size(); ++j)
                degrees[csr->E[j]] += costs ? costs[j] : 1.0;
        }
        if (outgoing) {
            const bool count_loops = !directed && !csr->simple_sorted_topology;
            for (int u = 0; u < n; ++u) {
                const int start = csr->V[u], end = csr->V[u + 1];
                double value = costs ? 0.0 : end - start;
                if (costs || count_loops) {
                    for (int j = start; j < end; ++j) {
                        if (costs) value += costs[j];
                        if (count_loops && csr->E[j] == u) value += costs ? costs[j] : 1.0;
                    }
                }
                degrees[u] += value;
            }
        }
    }
    result.attr("setflags")(false);
    return result;
}

py::dict cpp_graph_csr_arrays(const Graph& graph) {
    const auto csr = graph.csr_graph;
    if (!csr) throw py::value_error("graph has no materialized CSR");
    py::dict result;
    result["offsets"] = copy_csr_vector(csr->V);
    result["indices"] = copy_csr_vector(csr->E);
    result["num_nodes"] = csr->node_count;
    result["implicit_unit_weights"] = csr->implicit_unit_weights;
    result["simple_sorted_topology"] = csr->simple_sorted_topology;
    // Hold the columns without holding the mutex across NumPy calls.
    decltype(csr->W_map) columns;
    {
        std::lock_guard<std::mutex> guard(csr->weights_mutex);
        columns = csr->W_map;
    }
    py::dict weights;
    for (const auto& item : columns) weights[py::str(item.first)] = copy_csr_vector(*item.second);
    result["weights"] = weights;
    result["undirected_projection"] = py::none();
    if (csr->undirected_projection) {
        const auto& p = csr->undirected_projection;
        py::dict projection;
        projection["unique_edge_count"] = p->unique_edge_count;
        projection["lower_V"] = copy_csr_vector(p->lower_V);
        projection["lower_E"] = copy_csr_vector(p->lower_E);
        projection["upper_V"] = copy_csr_vector(p->upper_V);
        projection["upper_E"] = copy_csr_vector(p->upper_E);
        projection["degree"] = copy_csr_vector(p->degree);
        projection["forward_V"] = copy_csr_vector(p->forward_V);
        projection["forward_E"] = copy_csr_vector(p->forward_E);
        projection["weights"] = copy_csr_vector(p->lower_W);
        projection["weight_key"] = p->weight_key;
        result["undirected_projection"] = projection;
    }
    return result;
}

py::dict cpp_graph_undirected_projection_info(const Graph& graph) {
    py::dict info;
    const auto& projection =
        graph.csr_graph ? graph.csr_graph->undirected_projection : nullptr;
    info["loaded"] = py::bool_(projection != nullptr);
    if (!projection) {
        return info;
    }
    info["unique_edge_count"] =
        py::int_(projection->unique_edge_count);
    info["lower_V_size"] = py::int_(projection->lower_V.size());
    info["lower_E_size"] = py::int_(projection->lower_E.size());
    info["upper_V_size"] = py::int_(projection->upper_V.size());
    info["upper_E_size"] = py::int_(projection->upper_E.size());
    info["degree_size"] = py::int_(projection->degree.size());
    info["forward_V_size"] = py::int_(projection->forward_V.size());
    info["forward_E_size"] = py::int_(projection->forward_E.size());
    info["lower_W_size"] = py::int_(projection->lower_W.size());
    info["weight_key"] = py::str(projection->weight_key);
    return info;
}
