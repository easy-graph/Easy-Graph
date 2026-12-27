#include "motif.h"

#include "../../classes/graph.h"

#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Rates = std::vector<double>;

Rates probabilities(int k, const py::object& cut) {
    if (k <= 0) throw py::value_error("k must be positive");
    if (!py::isinstance<py::list>(cut)) throw py::type_error("cut_prob must be a list");
    if (py::len(cut) != static_cast<std::size_t>(k))
        throw py::value_error("cut_prob must contain one probability per level");
    Rates rates;
    for (auto item : cut) {
        const double rate = py::cast<double>(item);
        if (!(0 <= rate && rate <= 1))
            throw py::value_error("each probability must be between 0 and 1");
        rates.push_back(rate);
    }
    return rates;
}

// ESU with one reversible linked list of candidates. A vertex belongs to
// the earliest path level that discovered it. Siblings share the tail, so
// no traversal copies a neighborhood or a set of partial results.
std::uint64_t enumerate(py::object owner, int k, py::list* output,
                        const Rates& rates = {}, unsigned seed = 42) {
    if (k <= 0) throw py::value_error("k must be positive");
    auto& graph = owner.cast<Graph&>();
    if (static_cast<std::size_t>(k) > graph.node.size()) return 0;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> draw;
    auto keep = [&](std::size_t depth) {
        return rates.empty() || draw(rng) < rates[depth];
    };
    if (k == 1) {
        std::uint64_t count = 0;
        for (auto item : graph.id_to_node) {
            if (!keep(0)) continue;
            ++count;
            if (output) {
                py::set one;
                one.add(item.second);
                output->append(one);
            }
        }
        return count;
    }

    const auto adj = graph.links(owner.attr("is_directed")().cast<bool>(), "", false, true);
    const int n = adj->n;
    // Snapshot the label references in native row order before producing
    // any Python sets. Integer IDs are internal, labels need not be numbers.
    std::vector<py::object> labels;
    if (output) {
        labels.resize(n + 1);
        for (int i = 1; i <= n; ++i) labels[i] = graph.id_to_node[py::int_(i)];
    }

    struct Frame {
        int first;
        std::size_t start;
    };
    std::vector<Frame> stack;
    std::vector<int> path, added, next(n + 1, -1);
    std::uint64_t count = 0;
    for (int root = 1; root <= n - k + 1; ++root) {
        if (!keep(0)) continue;
        auto push = [&](int v, int first) {
            const auto start = added.size();
            for (int e = adj->head[v]; e != -1; e = adj->edges[e].next) {
                const int u = adj->edges[e].to;
                if (u <= root || next[u] != -1) continue;
                next[u] = first;
                first = u;
                added.push_back(u);
            }
            stack.push_back({first, start});
            path.push_back(v);
        };
        push(root, 0);
        while (!stack.empty()) {
            auto& frame = stack.back();
            const int u = frame.first;
            if (!u) {
                while (added.size() > frame.start) {
                    next[added.back()] = -1;
                    added.pop_back();
                }
                stack.pop_back();
                path.pop_back();
                continue;
            }
            frame.first = next[u];
            if (!keep(path.size())) continue;
            if (path.size() + 1 < static_cast<std::size_t>(k)) {
                push(u, frame.first);
                continue;
            }
            if (count == std::numeric_limits<std::uint64_t>::max())
                throw std::overflow_error("motif count exceeds uint64");
            ++count;
            if (output) {
                py::set motif;
                for (int v : path) motif.add(labels[v]);
                motif.add(labels[u]);
                output->append(motif);
            }
        }
    }
    return count;
}
}  // namespace

py::list cpp_enumerate_subgraph(py::object G, int k) {
    py::list output;
    enumerate(G, k, &output);
    return output;
}

py::int_ cpp_count_enumerate_subgraph(py::object G, int k) {
    return py::int_(enumerate(G, k, nullptr));
}

py::list cpp_random_enumerate_subgraph_with_seed(
        py::object G, int k, py::object cut_prob, int seed) {
    py::list output;
    enumerate(G, k, &output, probabilities(k, cut_prob), seed);
    return output;
}

py::list cpp_random_enumerate_subgraph(py::object G, int k, py::object cut_prob) {
    return cpp_random_enumerate_subgraph_with_seed(G, k, cut_prob, 42);
}
