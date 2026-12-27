#include "greedy_modularity.h"
#include "indexed_heap.h"
#include "../../classes/graph.h"
#include "../../common/utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

using namespace std;

py::object cpp_greedy_modularity_communities(py::object G, py::object weight) {
    Graph& G_ = G.cast<Graph&>();
    if (G_.csr_graph && G_.csr_graph->contiguous_zero_based && G_.csr_graph->node_count)
        throw py::value_error("Native greedy modularity does not support bulk CSR graphs.");
    if (G.attr("is_directed")().cast<bool>()) {
        throw py::value_error("greedy_modularity_communities currently only supports undirected graphs (Graph class). "
                             "For directed graphs, please use other community detection algorithms.");
    }

    const auto layout = G_.links(false, weight_to_string(weight), !weight.is_none());
    const auto& GL = *layout;
    const int n = GL.n;
    vector<double> degree(n, 0.0);
    for (int u = 1; u <= n; ++u) {
        for (int e = GL.head[u]; e != -1; e = GL.edges[e].next)
            degree[u - 1] += GL.edges[e].w;
    }
    // Graph_L stores two arcs per undirected edge, including loops.
    const double norm = accumulate(degree.begin(), degree.end(), 0.0);
    if (norm == 0.0) {
        py::list result;
        for (int u = 1; u <= n; ++u) {
            py::set comm;
            comm.add(G_.id_to_node[py::int_(u)]);
            result.append(comm);
        }
        return result;
    }

    vector<int> parent(n);
    iota(parent.begin(), parent.end(), 0);
    vector<map<int, double>> neighbors(n);
    IndexedMaxHeap heap(n);
    auto gain = [&](int i, int j, double w) {
        const double observed = w / norm;
        const double expected = (degree[i] / norm) * (degree[j] / norm);
        // Allow for rounding in the two terms, without an absolute gain cutoff.
        const double error = 4 * numeric_limits<double>::epsilon() * max(abs(observed), abs(expected));
        return abs(observed - expected) <= error ? 0.0 : 2.0 * (observed - expected);
    };
    auto add_pair = [&](int i, int j, double w) {
        neighbors[i][j] = neighbors[j][i] = w;
        heap.push(gain(i, j, w), i, j);
    };
    // A loop-free leaf has gain 2*w*(norm - hub_degree)/norm^2. With
    // nonnegative weights only the heaviest leaf per hub needs a heap entry.
    vector<int> next_leaf(n, -1), leaves;
    for (int u = 1; u <= n; ++u) {
        const int i = u - 1;
        leaves.clear();
        for (int e = GL.head[u]; e != -1; e = GL.edges[e].next) {
            const int v = GL.edges[e].to;
            if (GL.nonnegative && GL.degree[u] != GL.degree[v]) {
                if (GL.degree[u] == 1) continue;
                if (GL.degree[v] == 1) {
                    leaves.push_back(v - 1);
                    continue;
                }
            }
            if (u < v) add_pair(i, v - 1, GL.edges[e].w);
        }
        if (leaves.empty()) continue;
        if (!GL.unit)
            sort(leaves.begin(), leaves.end(), [&](int a, int b) { return degree[a] > degree[b]; });
        for (size_t k = 1; k < leaves.size(); ++k)
            next_leaf[leaves[k - 1]] = leaves[k];
        add_pair(i, leaves.front(), degree[leaves.front()]);
    }

    while (!heap.empty() && heap.top().dq > 0.0) {
        const auto best = heap.pop();
        const int i = best.i, j = best.j;
        parent[j] = i;
        degree[i] += degree[j];
        neighbors[i].erase(j);
        neighbors[j].erase(i);
        // Redirect both ends before refreshing all gains incident on i.
        for (const auto& edge : neighbors[j]) {
            const int k = edge.first;
            heap.remove(j, k);
            neighbors[k].erase(j);
            double& weight_ik = neighbors[i][k];
            weight_ik += edge.second;
            neighbors[k][i] = weight_ik;
        }
        neighbors[j].clear();
        // Either endpoint can be the leaf. Its successor now faces the
        // merged community, even if the hub has changed representatives.
        const int next = next_leaf[i] >= 0 ? next_leaf[i] : next_leaf[j];
        if (next >= 0) {
            next_leaf[i] = -1;
            neighbors[i][next] = neighbors[next][i] = degree[next];
        }
        for (const auto& edge : neighbors[i]) {
            heap.push(gain(i, edge.first, edge.second), i, edge.first);
        }
    }

    // Each parent precedes its children (i < j). Reuse its dense group
    // index so only surviving communities need to be sorted.
    vector<vector<int>> groups(n);
    int count = 0;
    for (int i = 0; i < n; ++i) {
        parent[i] = parent[i] == i ? count++ : parent[parent[i]];
        groups[parent[i]].push_back(i + 1);
    }
    groups.resize(count);
    stable_sort(groups.begin(), groups.end(), [](const vector<int>& a, const vector<int>& b) {
        return a.size() > b.size();
    });
    py::list result;
    for (const auto& group : groups) {
        py::set comm;
        for (int u : group) comm.add(G_.id_to_node[py::int_(u)]);
        result.append(comm);
    }
    return result;
}
