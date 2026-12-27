#pragma once

#include "../../common/common.h"
#include <algorithm>
#include <vector>

py::object strongly_connected_components(py::object G);
py::object strongly_connected_components_iteration_impl(py::object G);

namespace eg_scc {
// Iterative Tarjan search. first(u) returns a cursor for u. next(u, cursor)
// advances it, returning the next vertex or -1. The emitted range remains
// valid only during the callback. Both native layouts use zero-based IDs here.
template <class First, class Next, class Emit>
void components(int n, First first, Next next, Emit emit) {
    struct Frame { int vertex, cursor; };
    std::vector<int> index(n), low(n), members;
    std::vector<Frame> stack;
    int clock = 0;
    auto discover = [&](int u) {
        index[u] = low[u] = ++clock;
        members.push_back(u);
        stack.push_back({u, first(u)});
    };
    for (int start = 0; start < n; ++start) {
        if (index[start]) continue;
        discover(start);
        while (!stack.empty()) {
            const int u = stack.back().vertex;
            const int v = next(u, stack.back().cursor);
            if (v >= 0) {
                if (!index[v]) discover(v);
                else if (index[v] > 0) low[u] = std::min(low[u], index[v]);
                continue;
            }
            stack.pop_back();
            if (!stack.empty()) {
                const int parent = stack.back().vertex;
                low[parent] = std::min(low[parent], low[u]);
            }
            if (index[u] != low[u]) continue;
            auto begin = members.size();
            do {
                index[members[--begin]] = -1;  // Finished vertices cannot lower an ancestor.
            } while (members[begin] != u);
            emit(members.data() + begin, members.data() + members.size());
            members.resize(begin);
        }
    }
}
}  // namespace eg_scc
