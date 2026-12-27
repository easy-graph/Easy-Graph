#include "louvain.h"
#include "../../classes/graph.h"
#include "../../common/utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

using namespace std;

namespace {

const int MAX_ITERATIONS = 50;

struct Strength {
    double out, in;
};

double optimize_level(const Graph_L& graph, vector<int>& membership, double resolution,
                      mt19937& rng, bool parallel) {
    const int n = graph.n;
    iota(membership.begin(), membership.end(), 0);
    Graph_L incoming(graph.is_directed ? n : 0);
    if (graph.is_directed) {
        incoming.edges.reserve(graph.edges.size());
        for (int u = 1; u <= n; ++u) {
            for (int e = graph.head[u]; e != -1; e = graph.edges[e].next) {
                const auto& edge = graph.edges[e];
                incoming.add_weighted_edge(edge.to, u, edge.w);
            }
        }
    }

    vector<Strength> node(n + 1);
    double norm = 0.0;
    #pragma omp parallel for if(parallel) reduction(+:norm)
    for (int u = 1; u <= n; ++u) {
        double out = 0.0, in = 0.0;
        for (int e = graph.head[u]; e != -1; e = graph.edges[e].next)
            out += graph.edges[e].w;
        if (graph.is_directed) {
            for (int e = incoming.head[u]; e != -1; e = incoming.edges[e].next)
                in += incoming.edges[e].w;
        }
        node[u] = {out, graph.is_directed ? in : out};
        norm += out;
    }
    if (norm <= 0.0) return 0.0;
    // Strengths are fractions of the total arc weight (m directed, 2m undirected).
    for (auto& strength : node) {
        strength.out /= norm;
        strength.in /= norm;
    }
    vector<Strength> totals = node;

    vector<int> order(n), touched;
    iota(order.begin(), order.end(), 1);
    vector<double> incident(n + 1);
    vector<char> seen(n + 1, 0);
    const double roundoff = 4 * numeric_limits<double>::epsilon() * max(1.0, abs(resolution));
    bool changed = false;
    // A move changes both community totals and the next vertex's neighbors.
    // Commit moves in order, with parallel read-only passes on either side.
    for (int pass = 0; pass < MAX_ITERATIONS; ++pass) {
        shuffle(order.begin(), order.end(), rng);
        bool moved = false;
        for (int u : order) {
            const Strength k = node[u];
            if (k.out == 0.0 && k.in == 0.0) continue;
            // Both insertion terms scale with this node's share of the graph.
            const double tolerance = roundoff * (abs(k.out) + abs(k.in));
            const int old = membership[u];
            touched.clear();
            incident[old] = 0.0;
            auto collect = [&](const Graph_L& links, double factor) {
                for (int e = links.head[u]; e != -1; e = links.edges[e].next) {
                    const auto& edge = links.edges[e];
                    if (edge.to == u) continue;  // Loops stay internal on every move.
                    const int c = membership[edge.to];
                    if (!seen[c]) {
                        seen[c] = 1;
                        touched.push_back(c);
                        incident[c] = 0.0;
                    }
                    incident[c] += factor * edge.w;
                }
            };
            collect(graph, graph.is_directed ? 1.0 : 2.0);
            if (graph.is_directed) collect(incoming, 1.0);

            const Strength remaining = {totals[old].out - k.out, totals[old].in - k.in};
            auto gain = [&](int c, const Strength& target) {
                return incident[c] / norm - resolution * (k.out * target.in + k.in * target.out);
            };
            double best_gain = gain(old, remaining);
            int best = old;
            for (int c : touched) {
                seen[c] = 0;
                if (c == old) continue;
                const double candidate = gain(c, totals[c]);
                if (candidate > best_gain + tolerance) {
                    best_gain = candidate;
                    best = c;
                }
            }
            if (best != old) {
                totals[old] = remaining;
                totals[best].out += k.out;
                totals[best].in += k.in;
                membership[u] = best;
                moved = true;
            }
        }
        if (!moved) break;
        changed = true;
    }
    if (!changed) return 0.0;

    // Each level starts with singletons. Only pairs of distinct nodes in
    // the same group change Q. Cancel loops before summing to keep tiny gains.
    double inside = 0.0, expected = 0.0;
    #pragma omp parallel for if(parallel) reduction(+:inside,expected)
    for (int u = 1; u <= n; ++u) {
        const int c = membership[u];
        for (int e = graph.head[u]; e != -1; e = graph.edges[e].next) {
            const auto& edge = graph.edges[e];
            if (edge.to != u && membership[edge.to] == c) inside += edge.w;
        }
        expected += node[u].out * (totals[c].in - node[u].in);
    }
    return inside / norm - resolution * expected;
}

struct SuperEdge {
    int u, v;
    double w;
};

shared_ptr<const Graph_L> graph_compress(const Graph_L& graph, const vector<int>& membership,
                                         int count) {
    vector<SuperEdge> edges;
    edges.reserve(graph.e);
    for (int u = 1; u <= graph.n; ++u) {
        for (int e = graph.head[u]; e != -1; e = graph.edges[e].next) {
            const auto& edge = graph.edges[e];
            edges.push_back({membership[u], membership[edge.to], edge.w});
        }
    }
    sort(edges.begin(), edges.end(), [](const SuperEdge& a, const SuperEdge& b) {
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    auto compressed = make_shared<Graph_L>(count, graph.is_directed, graph.is_deg);
    for (size_t i = 0; i < edges.size();) {
        SuperEdge edge = edges[i++];
        while (i < edges.size() && edges[i].u == edge.u && edges[i].v == edge.v)
            edge.w += edges[i++].w;
        compressed->add_weighted_edge(edge.u, edge.v, edge.w);
    }
    return compressed;
}

py::object louvain(py::object G, py::object weight, double threshold, double resolution,
                   bool parallel) {
    Graph& graph = G.cast<Graph&>();
    if (graph.csr_graph && graph.csr_graph->contiguous_zero_based && graph.csr_graph->node_count)
        throw py::value_error("Native Louvain does not support bulk CSR graphs.");
    auto current = graph.links(G.attr("is_directed")().cast<bool>(),
                               weight_to_string(weight), !weight.is_none());
    const int n = current->n;
    vector<int> membership(n + 1);
    iota(membership.begin(), membership.end(), 0);
    int count = n;
    mt19937 rng(random_device{}());
    for (int level = 0; level < 100 && count > 1 && current->e; ++level) {
        vector<int> labels(count + 1);
        const double gain = optimize_level(*current, labels, resolution, rng,
                                           parallel && count >= 1024);
        if (gain <= 0.0) break;

        vector<int> dense(count + 1, 0);
        int next_count = 0;
        for (int u = 1; u <= count; ++u) {
            int& id = dense[labels[u]];
            if (!id) id = ++next_count;
            labels[u] = id;
        }
        #pragma omp parallel for if(parallel && n >= 1024)
        for (int u = 1; u <= n; ++u)
            membership[u] = labels[membership[u]];
        count = next_count;
        if (count == 1 || gain <= threshold) break;
        current = graph_compress(*current, labels, count);
    }

    vector<py::set> groups(count);
    for (int u = 1; u <= n; ++u)
        groups[membership[u] - 1].add(graph.id_to_node[py::int_(u)]);
    return py::cast(groups);
}

}  // namespace

py::object cpp_louvain_communities_serial(py::object G, py::object weight, py::object threshold, py::object resolution) {
    return louvain(G, weight, threshold.cast<double>(), resolution.cast<double>(), false);
}

py::object cpp_louvain_communities(py::object G, py::object weight, py::object threshold, py::object resolution) {
    return louvain(G, weight, threshold.cast<double>(), resolution.cast<double>(), true);
}
