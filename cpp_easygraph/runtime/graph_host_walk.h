#pragma once

// CPU fallbacks for compact workflows. All work without the GIL reads the
// same immutable, checked CSR snapshot used for centrality, never NumPy input.
#include "../functions/centrality/host_centrality.h"
#include "../functions/components/strongly_connected.h"
#include "graph_host_rank.h"
#include "egmgpu_host_partitions.h"
#include <atomic>
#include <future>
#include <thread>
#include <utility>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <memory>
#include <vector>
#include <pybind11/numpy.h>

namespace eg_walk {
namespace py = pybind11;
using eg_centrality::Rows;

inline int root(std::int32_t* parent, int v) {
    while (v != parent[v]) {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    return v;
}

inline void single_rows(const Rows& view, std::int32_t* labels, int n) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    // On a path or cycle the only edge in a row needs one
    // union. A later, untouched root can link immediately.
    auto join = [labels](int u, int v) {
        const int a = labels[u], b = labels[v];
        if (a == b) return;
        // Parents strictly decrease. A root cannot be an ancestor
        // of a smaller label, so linking it to that label is enough.
        const int high = std::max(a, b), low = std::min(a, b);
        if (labels[high] == high) {
            labels[high] = low;
            return;
        }
        const int r = root(labels, a);
        const int s = root(labels, b);
        labels[std::max(r, s)] = std::min(r, s);
    };
    if (cols.size() == static_cast<std::size_t>(n)) {
        for (int u = 0; u < n; ++u) join(u, cols[u]);
    } else {
        for (int u = 0; u < n; ++u) {
            if (offsets[u] < offsets[u+1]) join(u, cols[offsets[u]]);
        }
    }
}

// If rows form forward runs ending in an earlier run or their own
// cycle, a run's minimum is already final. Each later row has just one
// successor, so it cannot merge two completed components.
inline bool label_runs(const Rows& view, std::int32_t* labels, int n) {
    const auto& cols = view.csr->E;
    if (!view.single_successor || cols.size() != static_cast<std::size_t>(n))
        return false;
    for (int begin = 0; begin < n;) {
        int end = begin;
        while (cols[end] == end + 1) ++end;  // Valid IDs are smaller than n.
        const int next = cols[end];
        if (next > end) return false;  // General union pass resets every label.
        const int label = next < begin ? labels[next] : begin;
        std::fill(labels + begin, labels + end + 1, label);
        begin = end + 1;
    }
    return true;
}

// A first row containing every other vertex proves connectivity. Check
// its contents even for callers supplying non-canonical CSR directly.
inline bool covers_all(const Rows& view, int n) {
    const auto& cols = view.csr->E;
    if (view.csr->V[1] < n-1 || cols.empty()) return false;
    const int skip = cols[0] == 0;
    if (view.csr->V[1] < (n-1) + skip) return false;
    for (int u = 1; u < n; ++u) {
        if (cols[(u-1) + skip] != u) return false;
    }
    return true;
}

// Induction on vertex IDs. A new vertex joins the connected prefix
// through any edge to that prefix, or through its immediate predecessor.
// A failed witness says nothing about connectivity. The full union pass
// below remains necessary even if just one vertex is unaccounted for.
inline int connected_prefix(const Rows& view, int n) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    if (view.single_successor || cols.size() < static_cast<std::size_t>(n-1)) return 0;
    if (!view.directed && view.ordered) {
        // Symmetric sorted rows expose every backward edge via the first column.
        int u = 1;
        while (u < n && offsets[u] < offsets[u+1] && cols[offsets[u]] < u) ++u;
        return u;
    }
    for (int u = 1; u < n; ++u) {
        const int first = offsets[u];
        if (first < offsets[u+1] && cols[first] < u) continue;
        int j = offsets[u-1];
        while (j < first && cols[j] != u) ++j;
        if (j == first) return u;
    }
    return n;
}

inline bool seed_rows(const Rows& view, int n) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    if (cols.size() / n >= 3) return true;
    // A sparse graph can still have many rows pointing to an early hub.
    // Avoid a separate pass if most first neighbors cannot seed a union.
    if (n < 128 || cols.size() <= static_cast<std::size_t>(n)) return false;
    int hits = 0;
    const int stride = n / 128;
    for (int i = 0; i < 128; ++i) {
        const int u = i * stride + stride / 2;
        hits += offsets[u] < offsets[u+1] && cols[offsets[u]] < u;
    }
    return hits >= 96;
}

inline py::array_t<std::int32_t> strong_labels(const Rows& view) {
    const auto& row = view.csr->V;
    const auto& col = view.csr->E;
    const int n = static_cast<int>(row.size() - 1);
    py::array_t<std::int32_t> result(n);
    auto* labels = result.mutable_data();
    {
        py::gil_scoped_release unlocked;
        eg_scc::components(n,
            [&](int u) { return row[u]; },
            [&](int u, int& pos) { return pos == row[u + 1] ? -1 : col[pos++]; },
            [&](const int* first, const int* last) {
                const int root = *std::min_element(first, last);
                while (first != last) labels[*first++] = root;
            });
    }
    return result;
}

inline py::array_t<std::int32_t> weak_labels(const Rows& view) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    const int n = static_cast<int>(offsets.size() - 1);
    py::array_t<std::int32_t> result(n);
    if (!n) return result;
    auto* labels = result.mutable_data();
    {
        py::gil_scoped_release unlocked;
        if (label_runs(view, labels, n)) return result;
        int prefix = covers_all(view, n) ? n : connected_prefix(view, n);
        int sets = n;
        if (prefix == n || prefix >= 32) {
            std::fill_n(labels, prefix, 0);
            if (prefix == n) return result;
            sets -= prefix-1;
        } else {
            prefix = 0;
        }
        // On fuller rows the first (smallest) neighbor often connects the
        // vertex to a tree already seen. Hook only to an earlier vertex so
        // this initial pass reads initialized roots and never creates cycles.
        const bool seeded = prefix || seed_rows(view, n);
        if (seeded) {
            for (int u = prefix; u < n; ++u) {
                const int v = offsets[u] < offsets[u+1] ? cols[offsets[u]] : u;
                labels[u] = v < u ? labels[v] : u;
                sets -= v < u;
            }
        } else {
            std::iota(labels, labels + n, 0);
        }
        if (sets > 1 && !cols.empty()) {
            if (view.single_successor) {
                single_rows(view, labels, n);
            } else {
                // Edges leaving the prefix can still merge it with a later
                // component. Skip an entire row only when its maximum
                // proves that every destination is already in the prefix.
                int first = 0;
                if (view.ordered && prefix > 1) {
                    while (first < prefix) {
                        const int end = offsets[first+1];
                        if (end != offsets[first] && cols[end-1] >= prefix) break;
                        ++first;
                    }
                }
                for (int u = first; u < n && sets > 1; ++u) {
                    int r = root(labels, u);
                    for (int j = offsets[u]; j < offsets[u+1]; ++j) {
                        const int v = cols[j];
                        int s = labels[v];
                        if (r == s) continue;
                        if (labels[s] != s) {
                            s = root(labels, v);
                            if (s == r) continue;
                        }
                        const int hi = std::max(r, s);
                        r = std::min(r, s);
                        labels[hi] = r;
                        labels[v] = r;
                        if (--sets == 1) break;
                    }
                }
            }
            // Each non-root points to a smaller ID, so a single forward
            // pass resolves every vertex to its minimum component member.
            if (sets == 1) {
                std::fill_n(labels, n, 0);
            } else {
                for (int i = 0; i < n; ++i) labels[i] = labels[labels[i]];
            }
        }
    }
    return result;
}

inline bool interval_rows(const Rows& view, int n) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    if (!view.ordered || cols.size() / n < 24) return false;
    int runs = 0;
    for (int i = 0; i < 16; ++i) {
        const int u = i * (n / 16) + n / 32;
        const int start = offsets[u], end = offsets[u+1];
        runs += end-start >= 8 && cols[end-1] - cols[start] == end-start-1;
    }
    return runs >= 4;
}

// On dense sorted rows a single interval can certify that every
// destination in another row was already visited. Only extend it
// after processing a row with no gaps. Unsorted graphs never use it.
template<class T>
inline void interval_bfs(const Rows& view, int n, int source, T absent, T* dist,
                         std::unique_ptr<int[]>& queue) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    if (!queue) queue.reset(new int[n]);
    std::fill_n(dist, n, absent);
    dist[source] = 0;
    queue[0] = source;
    int tail = 1, low = n, high = -1;
    for (int head = 0; head < tail; ++head) {
        const int u = queue[head];
        const int begin = offsets[u], end = offsets[u+1];
        if (begin == end) continue;
        const int a = cols[begin], b = cols[end-1];
        if (low <= a && b <= high) continue;
        const T next = dist[u] + 1;
        for (int j = begin; j < end; ++j) {
            const int v = cols[j];
            if (dist[v] == absent) {
                dist[v] = next;
                queue[tail++] = v;
            }
        }
        if (tail == n) break;
        if (b-a == end-begin-1) {
            if (a <= high+1 && b+1 >= low) {
                low = std::min(low, a);
                high = std::max(high, b);
            } else {
                low = a;
                high = b;
            }
        }
    }
}

// The caller transfers a complete BFS frontier. In the compact case
// it can start above level zero, after widening the finite labels.
template<bool append_candidate, class T>
inline int expand_queue(const Rows& view, int n, int head, int tail,
                        T absent, T* dist, int* queue) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    for (; head < tail; ++head) {
        const int u = queue[head];
        const T next = dist[u] + 1;
        for (int j = offsets[u]; j < offsets[u+1]; ++j) {
            const int v = cols[j];
            const T previous = dist[v];
            if (append_candidate) {
                const bool fresh = previous == absent;
                dist[v] = fresh ? next : previous;
                queue[tail] = v;
                tail += fresh;
            } else if (previous == absent) {
                dist[v] = next;
                queue[tail++] = v;
            }
        }
        if (tail == n) break;
    }
    return tail;
}

// Preserve discovery order for Python dictionaries. The frozen rows keep
// each adjacency list in insertion order, including for weighted layouts.
inline py::dict ordered_hops(const Rows& view, const py::tuple& labels,
                             int source, py::handle key) {
    const int n = static_cast<int>(view.csr->V.size()) - 1;
    if (source < 0 || source >= n || labels.size() != size_t(n))
        throw py::value_error("Invalid BFS indices");
    std::unique_ptr<int[]> queue(new int[n]);
    std::vector<int> dist(n, -1);
    queue[0] = source;
    dist[source] = 0;
    int tail;
    {
        py::gil_scoped_release release;
        tail = expand_queue<false>(view, n, 0, 1, -1, dist.data(), queue.get());
    }
    py::dict answer;
    py::int_ hops(0);
    answer[key] = hops;
    for (int i = 1, level = 0; i < tail; ++i) {
        const auto v = queue[i];
        if (level != dist[v]) {
            level = dist[v];
            hops = py::int_(level);
        }
        answer[labels[v]] = hops;
    }
    return answer;
}

template<bool append_candidate, bool layered, class T>
inline void breadth_first(const Rows& view, int n, int source, T absent, T* dist,
                         std::unique_ptr<int[]>& queue) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    std::fill_n(dist, n, absent);
    dist[source] = 0;
    if (view.single_successor) {
        int u = source;
        int depth = 0;
        if (cols.size() == static_cast<std::size_t>(n)) {
            // Every row has exactly one entry. Follow it without loading
            // two row pointers or depending on the previous distance store.
            for (;;) {
                u = cols[u];
                if (dist[u] != absent) break;
                dist[u] = T(++depth);
            }
        } else {
            while (offsets[u] < offsets[u+1]) {
                u = cols[offsets[u]];
                if (dist[u] != absent) break;
                dist[u] = T(++depth);
            }
        }
        return;
    }
    // Each vertex joins once. One spare slot lets the branch-free loop write
    // a candidate even after the final discovery in the current row.
    if (!queue) queue.reset(new int[static_cast<std::size_t>(n) + 1]);
    queue[0] = source;
    if (!layered) {
        expand_queue<append_candidate>(view, n, 0, 1, absent, dist, queue.get());
        return;
    }
    int tail = 1, head = 0;
    for (int level = 1; head < tail; ++level) {
        const int stop = tail;
        for (; head < stop; ++head) {
            const int u = queue[head];
            const T next = T(level);
            auto visit = [&](int j) {
                const int v = cols[j];
                if (dist[v] == absent) {
                    dist[v] = next;
                    queue[tail++] = v;
                }
            };
            const int first = offsets[u], last = offsets[u+1];
            if (last - first == 4) {
                visit(first);
                visit(first + 1);
                visit(first + 2);
                visit(first + 3);
            } else {
                for (int j = first; j < last; ++j) visit(j);
            }
        }
        if (tail == n) break;
    }
}

// Short, local rows tend to revisit a nearby vertex from the same level.
// This bounded sample only changes how a full BFS visits a row.
inline bool local_rows(const Rows& view, int n) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    if (n < 1024 || cols.size() / n < 2 || cols.size() / n > 12) return false;
    const int radius = n / 8;
    int nearby = 0;
    for (int i = 0; i < 16; ++i) {
        const int u = i * (n / 16) + n / 32;
        const int start = offsets[u], end = offsets[u+1];
        if (end - start < 2) continue;
        nearby += std::abs(cols[start] - u) < radius;
        nearby += std::abs(cols[end - 1] - u) < radius;
    }
    return nearby >= 24;
}

template<class T>
inline void unit_distances(const Rows& view, int n, int source, T absent, T* dist,
                           std::unique_ptr<int[]>& queue) {
    if (interval_rows(view, n)) {
        interval_bfs(view, n, source, absent, dist, queue);
    } else if (local_rows(view, n)) {
        breadth_first<false, true>(view, n, source, absent, dist, queue);
    } else if (view.directed && view.csr->E.size() / n < 24 && n <= (1 << 19)) {
        // Avoid unpredictable branches on sparse, directed inputs.
        breadth_first<true, false>(view, n, source, absent, dist, queue);
    } else {
        breadth_first<false, false>(view, n, source, absent, dist, queue);
    }
}

// A broad irregular neighborhood benefits from byte labels. On larger
// scattered graphs even long thin waves can continue in 32-bit integers.
// The sample changes only how we traverse rows, never which ones we visit.
inline bool compact_walk(const Rows& view, int n) {
    if (n < (1 << 17) || n > (1 << 20) || view.single_successor) return false;
    const auto m = view.csr->E.size();
    if (m < 2u * n || m >= 24u * n) return false;
    if (view.directed && m >= 12u * n) return false;
    const bool large = n >= (1 << 19);
    const bool local = local_rows(view, n);
    if (local && !large) return false;
    if (large && !local) return true;
    const auto& start = view.csr->V;
    int low = n, high = 0;
    for (int i = 0; i < 64; ++i) {
        const auto u = i * (n / 64) + n / 128;
        const int degree = start[u + 1] - start[u];
        low = std::min(low, degree);
        high = std::max(high, degree);
        const auto d = std::uint64_t(degree) * n;
        if (5 * d <= 3 * m || 2 * d >= 3 * m) return true;
    }
    // An undirected row is also a list of potential parents. A wide
    // frontier can stop at the first parent even on low-variance inputs.
    if (local) return false;
    return !view.directed && high - low > 1;
}

// Start a small component with one visited bit per vertex. The back half
// of the queue can hold distances until the search needs a larger frontier.
// Finish a whole level before promoting. No visited edge needs a replay.
inline void sparse_prefix(const Rows& view, int n, int& head, int& tail,
                          unsigned char* seen, int* queue) {
    const auto& row = view.csr->V;
    const auto& col = view.csr->E;
    int* depth = queue + n / 2;
    std::fill_n(seen, (n + 7) / 8, static_cast<unsigned char>(0));
    seen[queue[0] >> 3] = static_cast<unsigned char>(1u << (queue[0] & 7));
    depth[0] = 0;
    while (head < tail && tail < n / 128 && tail - head <= 64) {
        const int end = tail;
        // n >= 2^19. Even the final level can add at most 4096 rows.
        for (int i = head; i < end; ++i)
            if (row[queue[i]+1] - row[queue[i]] > 64) return;
        for (; head < end; ++head) {
            const int u = queue[head];
            for (int j = row[u]; j < row[u+1]; ++j) {
                const int v = col[j];
                auto& word = seen[v >> 3];
                const unsigned mask = 1u << (v & 7);
                if (word & mask) continue;
                word = static_cast<unsigned char>(word | mask);
                queue[tail] = v;
                depth[tail++] = depth[head] + 1;
            }
        }
    }
}

// Sparse directed walks expand queued outgoing rows. For undirected
// CSR, an edge is also an incoming edge. When the frontier is wide,
// each unvisited vertex can instead stop at its first parent in the
// previous layer (Beamer et al., SC 2012). The byte labels record which
// layer is complete, so discoveries never propagate twice in one step.
template<bool Symmetric>
inline int small_labels(const Rows& view, int n, int source, double* out,
                         unsigned char* hops, int* queue,
                         std::unique_ptr<std::int32_t[]>& wide, bool probe) {
    const auto& row = view.csr->V;
    const auto& col = view.csr->E;
    constexpr unsigned char absent = 255;
    queue[0] = source;
    int head = 0, tail = 1, level = 1;
    const auto inf = std::numeric_limits<double>::infinity();
    const int* prefix = queue + n/2;
    if (probe) {
        sparse_prefix(view, n, head, tail, hops, queue);
        if (head == tail) {
            std::fill_n(out, n, inf);
            for (int i = 0; i < tail; ++i) out[queue[i]] = prefix[i];
            return 0;
        }
        level = prefix[head] + 1;
        if (level < absent) {
            std::fill_n(hops, n, absent);
            for (int i = 0; i < tail; ++i)
                hops[queue[i]] = static_cast<unsigned char>(prefix[i]);
            probe = false;
        }
    } else {
        hops[source] = 0;
    }
    for (; level < absent && head < tail && tail < n; ++level) {
        const int end = tail;
        // A wide but slowly growing wave can leave most rows unseen.
        // Do not rescan those rows until the frontier is also substantial
        // relative to the remaining vertices.
        const int width = end - head;
        if (Symmetric && width >= n / 4 && 2 * width >= n - tail) {
            for (int v = 0; v < n; ++v) {
                if (hops[v] != absent) continue;
                for (int j = row[v]; j < row[v+1]; ++j) {
                    if (hops[col[j]] == level - 1) {
                        hops[v] = static_cast<unsigned char>(level);
                        queue[tail++] = v;
                        break;
                    }
                }
            }
            head = end;
            continue;
        }
        for (; head < end; ++head) {
            const int u = queue[head];
            for (int j = row[u]; j < row[u+1]; ++j) {
                const int v = col[j];
                const auto old = hops[v];
                const bool fresh = old == absent;
                hops[v] = fresh ? static_cast<unsigned char>(level) : old;
                queue[tail] = v;
                tail += fresh;
            }
        }
    }
    // An unfinished search at or beyond depth 254 needs wider labels.
    // The last layer is still in the queue. Its parents stay marked,
    // so this never restarts the traversal or repeats an edge.
    if (head < tail && tail < n && n >= (1 << 19)) {
        if (!wide) wide.reset(new std::int32_t[n]);
        constexpr std::int32_t unseen = -1;
        if (probe) {
            std::fill_n(wide.get(), n, unseen);
            for (int i = 0; i < tail; ++i) wide[queue[i]] = prefix[i];
        } else if (tail < n / 64) {
            std::fill_n(wide.get(), n, unseen);
            for (int i = 0; i < tail; ++i) wide[queue[i]] = hops[queue[i]];
        } else {
            for (int v = 0; v < n; ++v) wide[v] = hops[v] == absent ? unseen : hops[v];
        }
        if (!Symmetric && n <= (1 << 19))
            tail = expand_queue<true>(view, n, head, tail, unseen, wide.get(), queue);
        else
            tail = expand_queue<false>(view, n, head, tail, unseen, wide.get(), queue);
        if (tail == n) {
            for (int v = 0; v < n; ++v) out[v] = wide[v];
        } else {
            for (int v = 0; v < n; ++v) out[v] = wide[v] == unseen ? inf : double(wide[v]);
        }
        // A direct transition from the bitmap did not create byte
        // labels. The next source must initialize the bitmap again.
        return probe ? 0 : tail;
    }
    if (tail < n / 128) {
        std::fill_n(out, n, inf);
        for (int i = 0; i < tail; ++i) out[queue[i]] = hops[queue[i]];
    } else {
        for (int v = 0; v < n; ++v)
            out[v] = hops[v] == absent ? inf : double(hops[v]);
    }
    // Never use the sentinel as a finite distance. Continue from the
    // unfinished layer directly in the double output for long paths.
    if (tail == n || head == tail) return tail;
    if (!Symmetric && n <= (1 << 19))
        return expand_queue<true>(view, n, head, tail, inf, out, queue);
    else
        return expand_queue<false>(view, n, head, tail, inf, out, queue);
}

inline void next_source() {
    // Preserve cancellation between rows of a large multi-source request.
    py::gil_scoped_acquire hold;
    if (PyErr_CheckSignals() != 0) throw py::error_already_set();
}

// A full search drains the queue. The next row can reuse its storage,
// including the inverse positions, without copying or resetting a history.
// Zero-cost edges stay in this layer. Every positive edge advances
// exactly one layer. Use repeated addition so that even non-dyadic
// increments have the same rounding as an ordinary relaxation.
inline void layered_costs(const Rows& view, int n, int source, double* dist,
                          std::vector<int>& active, std::vector<int>& later) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    const auto* costs = view.weights->data();
    std::fill_n(dist, n, std::numeric_limits<double>::infinity());
    dist[source] = 0.;
    active.push_back(source);
    double here = 0.;
    while (!active.empty()) {
        const double next = here + view.layer_cost;
        do {
            const int v = active.back();
            active.pop_back();
            if (dist[v] < here) continue;  // Improved via a zero-cost edge.
            for (int j = offsets[v]; j < offsets[v+1]; ++j) {
                const int w = cols[j];
                const bool free = costs[j] == 0.;
                const double candidate = free ? here : next;
                if (candidate < dist[w]) {
                    dist[w] = candidate;
                    (free ? active : later).push_back(w);
                }
            }
        } while (!active.empty());
        active.swap(later);
        here = next;
    }
}

// At most one outgoing arc per vertex. There is only one simple
// path to follow. Stop at a sink, a cycle or an overflowing sum.
inline void single_costs(const Rows& view, int n, int source, double* dist) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    const auto* costs = view.weights->data();
    const bool full = cols.size() == static_cast<std::size_t>(n);
    std::fill_n(dist, n, std::numeric_limits<double>::infinity());
    double d = 0.;
    for (int v = source; d < dist[v];) {
        dist[v] = d;
        const int j = full ? v : offsets[v];
        if (!full && j == offsets[v+1]) break;
        d += costs[j];
        v = cols[j];
    }
}

using eg_centrality::TickQueue;

inline py::dict result_dict(Py_ssize_t count) {
#if !defined(PYPY_VERSION) && !defined(GRAALVM_PYTHON) && !defined(Py_LIMITED_API)
    auto result = py::reinterpret_steal<py::dict>(_PyDict_NewPresized(count));
    if (!result) throw py::error_already_set();
    return result;
#else
    return py::dict();
#endif
}

// Use the known-hash setter only on the CPython Linux wheel ABIs
// verified for this fast path. All other builds use PyDict_SetItem.
#if defined(__linux__) && PY_VERSION_HEX >= 0x030A0000 && PY_VERSION_HEX < 0x030D0000 \
    && !defined(PYPY_VERSION) && !defined(GRAALVM_PYTHON) && !defined(Py_LIMITED_API)
#define EASYGRAPH_PATH_KNOWN_HASH
#endif

// One immutable graph, weight column and source settle ties in the same
// order. Keep IDs and, for numbered graphs, a reference to the existing
// label tuple. Never retain distances or output dictionaries.
struct PathOrder {
    int n;
    std::vector<int> ids;

#ifdef EASYGRAPH_PATH_KNOWN_HASH
    // Check each vertex ID against the actual hash once. Only exact
    // ints in an exact tuple are eligible. Hold the tuple itself so that
    // a different set of labels can never pass by address reuse.
    py::object numbered;

    bool known_hashes(const py::tuple& labels) {
        if (!numbered) {
            numbered = py::none();
            if (!PyTuple_CheckExact(labels.ptr()) || ids.size() != std::size_t(n))
                return false;
            for (int v = 0; v < n; ++v) {
                auto* label = PyTuple_GET_ITEM(labels.ptr(), v);
                if (!PyLong_CheckExact(label) || PyObject_Hash(label) != v) return false;
            }
            numbered = labels;
        }
        return numbered.is(labels);
    }
#endif

    py::object apply(const py::tuple& labels, py::handle key, const py::array& values,
                     bool integral) {
        if (labels.size() != std::size_t(n) || values.ndim() != 1 || values.size() != n ||
            !(values.flags() & py::array::c_style) || !py::array_t<double>::check_(values))
            return py::none();
        // A source alias may run Python on insertion. Freeze the row first.
        std::unique_ptr<double[]> distance(new double[n]);
        std::memcpy(distance.get(), values.data(), n * sizeof(double));
        if (distance[ids.front()] != 0.) return py::none();
        if (ids.size() != std::size_t(n) &&
            std::count_if(distance.get(), distance.get() + n, [](double x) {
                return std::isfinite(x);
            }) != static_cast<std::ptrdiff_t>(ids.size())) return py::none();
#ifdef EASYGRAPH_PATH_KNOWN_HASH
        if (known_hashes(labels)) return project<true>(labels, key, distance.get(), integral);
#endif
        return project<false>(labels, key, distance.get(), integral);
    }

    template<bool known>
    py::object project(const py::tuple& labels, py::handle key, const double* distance,
                       bool integral) const {
        auto answer = result_dict(ids.size());
        double last = distance[ids.front()];
        py::object items[4];
        std::size_t mask = 0;
        items[0] = py::reinterpret_steal<py::object>(
            integral ? PyLong_FromLong(0) : PyFloat_FromDouble(last));
        // Hash the exact query object even when the stored label is an int.
        if (!items[0] || PyDict_SetItem(answer.ptr(), key.ptr(), items[0].ptr()) < 0)
            throw py::error_already_set();
        const auto size = ids.size();
        for (std::size_t i = 1; i < size; ++i) {
            const int v = ids[i];
            const double d = distance[v];
            if (d != last) {
                if (!std::isfinite(d) || d < last || (integral && d != std::floor(d)))
                    return py::none();
                // One shared float serializes reference-count updates during
                // dict copies and teardown. Rotate four equal floats for long
                // ties. The lookahead never replaces a distance check.
                mask = !integral && i + 15 < size && distance[ids[i + 15]] == d ? 3 : 0;
                for (std::size_t j = 0; j <= mask; ++j) {
                    auto* scalar = integral ? PyLong_FromDouble(d) : PyFloat_FromDouble(d);
                    if (!scalar) throw py::error_already_set();
                    items[j] = py::reinterpret_steal<py::object>(scalar);
                }
                last = d;
            }
            auto* label = PyTuple_GET_ITEM(labels.ptr(), v);
            auto* value = items[i & mask].ptr();
#ifdef EASYGRAPH_PATH_KNOWN_HASH
            if (known) {
                if (_PyDict_SetItem_KnownHash(answer.ptr(), label, value, v) < 0)
                    throw py::error_already_set();
                continue;
            }
#endif
            if (PyDict_SetItem(answer.ptr(), label, value) < 0)
                throw py::error_already_set();
        }
        return std::move(answer);
    }
};

#undef EASYGRAPH_PATH_KNOWN_HASH

// A completed distance row already fixes each priority. Only the first
// incident edge attaining it may enqueue that vertex. FIFO ties preserve
// the public settlement order, including zero-cost edges. No relaxation.
inline std::unique_ptr<PathOrder> path_order(const Rows& view, int source,
                                              const py::array& values, bool weighted) {
    const auto& row = view.csr->V;
    const int n = static_cast<int>(row.size() - 1);
    const auto scale = weighted ? view.tick_scale : 1u;
    if (!scale || source < 0 || source >= n || values.ndim() != 1 || values.size() != n ||
        !(values.flags() & py::array::c_style) || !py::array_t<double>::check_(values))
        return nullptr;
    // This walk holds the GIL and calls no Python code. The later projection
    // owns a copy before it hashes any Python key.
    if (reinterpret_cast<std::uintptr_t>(values.data()) % alignof(double)) return nullptr;
    const auto* distance = static_cast<const double*>(values.data());
    if (distance[source] != 0.) return nullptr;
    int finite = 0;
    for (int i = 0; i < n; ++i) finite += std::isfinite(distance[i]);
    const auto* costs = weighted && view.weights ? view.weights->data() : nullptr;
    std::vector<unsigned char> seen(n);
    seen[source] = 1;
    TickQueue queue(n);
    queue.start(source);
    std::unique_ptr<PathOrder> order(new PathOrder());
    order->n = n;
    order->ids.reserve(finite);
    int pending = finite - 1;
    while (queue.queued) {
        const auto u = queue.pop_oldest();
        const double d = distance[u];
        order->ids.push_back(u);
        for (int i = row[u]; pending && i < row[u+1]; ++i) {
            const int v = view.csr->E[i];
            if (seen[v]) continue;
            const double next = d + (costs ? costs[i] : 1.);
            if (next == distance[v]) {
                seen[v] = 1;
                queue.improve(v, next, std::numeric_limits<double>::infinity(), scale);
                --pending;
            }
        }
    }
    if (pending) return nullptr;
    return order;
}

inline py::object project_distances(const Rows& view, const py::tuple& labels,
                                    int source, py::handle key, const py::array& values,
                                    bool weighted, bool integral) {
    if (integral && weighted) return py::none();
    auto order = path_order(view, source, values, weighted);
    if (!order) return py::none();
    return order->apply(labels, key, values, integral);
}

template<bool integral, bool ordered = false>
inline void tick_costs(const Rows& view, int n, int source, double* dist, TickQueue& q,
                       std::vector<int>* order = nullptr, int target = -1) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    const auto* costs = view.weights->data();
    const auto inf = std::numeric_limits<double>::infinity();
    const double scale = integral ? 1. : view.tick_scale;
    // A dictionary query may finish in a small component. Initialize each
    // block before its first lookup. Dense output still needs every entry.
    constexpr int block = 256;
    const bool lazy = ordered && n >= 4096;
    std::vector<unsigned char> ready;
    auto prepare = [&](int v) {
        const int slot = v / block;
        if (ready[slot]) return;
        const int begin = slot * block;
        std::fill_n(dist + begin, std::min(block, n - begin), inf);
        ready[slot] = 1;
    };
    if (lazy) {
        ready.resize(1 + (n - 1) / block);
        prepare(source);
    } else {
        std::fill_n(dist, n, inf);
    }
    dist[source] = 0.;
    q.start(source);
    while (q.queued) {
        const int v = ordered ? q.pop_oldest() : q.pop();
        if (ordered) {
            order->push_back(v);
            if (v == target) break;
        }
        const double d = dist[v];
        for (int j = offsets[v]; j < offsets[v+1]; ++j) {
            const int w = cols[j];
            if (lazy) prepare(w);
            const double candidate = d + costs[j], old = dist[w];
            if (candidate < old) {
                dist[w] = candidate;
                q.improve(w, candidate, old, scale);
            }
        }
    }
}

// A dictionary exposes the settlement order, including zero-cost ties.
// For byte weights the same 256 buckets as centrality work if equal
// distances leave each bucket in insertion order.
inline py::object ordered_lengths(const Rows& view, const py::tuple& labels,
                                  int source, int target, py::handle key) {
    const int n = static_cast<int>(view.csr->V.size()) - 1;
    if (!view.weights || !view.byte_costs) return py::none();
    if (source < 0 || source >= n || target < -1 || target >= n || labels.size() != size_t(n))
        throw py::value_error("Invalid shortest path indices");
    std::unique_ptr<double[]> dist(new double[n]);
    std::vector<int> order;
    {
        py::gil_scoped_release release;
        TickQueue queue(n);
        tick_costs<true, true>(view, n, source, dist.get(), queue, &order, target);
    }
    py::dict answer;
    if (key.is_none()) key = PyTuple_GET_ITEM(labels.ptr(), source);
    answer[key] = py::int_(0);
    for (std::size_t i = 1; i < order.size(); ++i) {
        const int v = order[i];
        answer[labels[v]] = py::int_(static_cast<std::int64_t>(dist[v]));
    }
    return answer;
}

inline void shortest(const Rows& view, int n, int source, double* dist,
                     eg_centrality::Frontier& frontier) {
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    const auto* costs = view.weights->data();
    std::fill_n(dist, n, std::numeric_limits<double>::infinity());
    dist[source] = 0.;
    frontier.put(source, dist);
    while (!frontier.heap.empty()) {
        const int v = frontier.take(dist);
        const double d = dist[v];
        for (int j = offsets[v]; j < offsets[v+1]; ++j) {
            const int w = cols[j];
            const double candidate = d + costs[j];
            // Costs are finite and nonnegative. An overflow cannot improve a
            // label, so it cannot enter a queue.
            const double old = dist[w];
            if (candidate < old) {
                dist[w] = candidate;
                frontier.put(w, dist, old);
            }
        }
    }
}

// Source rows write disjoint slices of the final NumPy allocation. Use
// the host partition limits for substantial batches, including builds
// without OpenMP. Never create a Python or CUDA object in a helper.
inline std::size_t source_width(const Rows& view, std::size_t count, bool weighted,
                                bool shared) {
    if (count < 2) return 1;
#ifdef _OPENMP
    if (omp_in_parallel()) return 1;
#endif
    const auto n = view.csr->V.size() - 1, m = view.csr->E.size();
    // Saturate before multiplying. Short irregular undirected walks
    // amortize thread startup at a lower traffic threshold.
    constexpr std::size_t limit = 4u << 20;
    const auto bytes = std::min(n, limit) * 12 +
        std::min(m, limit) * (weighted && view.weights ? 12 : 4);
    const auto floor = shared ? limit/4 : limit;
    if (!bytes || count <= (floor-1)/bytes) return 1;
    // At most 64 MiB of estimated additional frontier storage, including
    // two growing vectors on zero/constant-weight graphs. The output
    // allocation and the caller's own frontier are necessary either way.
    if (n >= limit) return 1;
    const auto extra = (64u << 20) / (n*16 + 8192);
    const auto tasks = std::min(count, 1 + extra);
    const auto cap = std::min(tasks, easygraph::egmgpu::host_worker_cap(4));
    if (cap <= 1) return 1;
    return std::max<std::size_t>(1, std::min<std::size_t>(cap, std::thread::hardware_concurrency()));
}

struct SourceRows {
    std::size_t first, count;
    std::atomic<std::size_t>* cursor;
    bool caller;

    std::size_t next(std::size_t i) const {
        const auto row = cursor ? cursor->fetch_add(1, std::memory_order_relaxed) : i+1;
        if (caller && row < count) next_source();
        return row;
    }
};

template<class Function>
inline void source_batches(std::size_t count, std::size_t width, Function solve) {
    if (width <= 1) {
        solve(SourceRows{0, count, nullptr, true});
        return;
    }
    // Keep row zero for the caller. Join every helper before returning
    // or unwinding, including on Python interruption and allocation errors.
    std::atomic<std::size_t> cursor(1);
    auto consume = [&](bool caller) {
        const auto first = caller ? 0 : cursor.fetch_add(1, std::memory_order_relaxed);
        if (first >= count) return;
        try {
            solve(SourceRows{first, count, &cursor, caller});
        } catch (...) {
            cursor.store(count, std::memory_order_relaxed);
            throw;
        }
    };
    std::vector<std::future<void>> workers;
    workers.reserve(width-1);
    for (std::size_t i = 1; i < width; ++i) {
        try {
            workers.emplace_back(std::async(std::launch::async, consume, false));
        } catch (const std::system_error&) {
            break;  // Remaining rows are still covered by the caller.
        }
    }
    consume(true);
    for (auto& worker : workers) worker.get();
    next_source();
}

// One bit per source. Reached includes vertices marked for the NEXT
// level, so multiple parents never enqueue a bit twice. Keep current
// and pending masks separate even when a vertex belongs to both levels.
inline void tiled_sources(const Rows& view, int n, const int* ids,
                          std::size_t count, double* dest, bool caller) {
    using Bits = std::uint32_t;
    const auto& offsets = view.csr->V;
    const auto& cols = view.csr->E;
    std::vector<Bits> seen(n), front(n), next(n);
    std::unique_ptr<int[]> active(new int[n]), later(new int[n]);
    std::fill_n(dest, count * n, std::numeric_limits<double>::infinity());
    int size = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const int v = ids[i];
        if (!front[v]) active[size++] = v;
        seen[v] |= Bits(1) << i;
        front[v] = seen[v];
        dest[i*n + v] = 0.;
    }
    for (int level = 1; size; ++level) {
        int tail = 0;
        for (int i = 0; i < size; ++i) {
            const int u = active[i];
            const Bits mask = front[u];
            front[u] = 0;
            for (int j = offsets[u]; j < offsets[u+1]; ++j) {
                const int v = cols[j];
                const Bits fresh = mask & ~seen[v];
                if (fresh) {
                    seen[v] |= fresh;
                    if (!next[v]) later[tail++] = v;
                    next[v] |= fresh;
                }
            }
        }
        for (int i = 0; i < tail; ++i) {
            const int v = later[i];
            Bits fresh = next[v];
            while (fresh) {
#if defined(__clang__) || defined(__GNUC__)
                const auto bit = __builtin_ctz(fresh);
#else
                unsigned bit = 0;
                while (!(fresh & (Bits(1) << bit))) ++bit;
#endif
                dest[std::size_t(bit)*n + v] = level;
                fresh &= fresh - 1;
            }
        }
        size = tail;
        front.swap(next);
        active.swap(later);
        if (caller && (level & 127)==0) next_source();
    }
}

inline py::array_t<double> cost_rows(const Rows& view, const int* ids, std::size_t count,
                                     bool weighted, bool matrix) {
    const int n = static_cast<int>(view.csr->V.size() - 1);
    for (std::size_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= n) throw py::index_error("Source outside CSR graph");
    }
    const auto max_items = std::numeric_limits<py::ssize_t>::max() / sizeof(double);
    if (n && count > max_items / n) throw py::value_error("Too many path results");
    std::vector<py::ssize_t> shape;
    if (matrix) shape.push_back(static_cast<py::ssize_t>(count));
    shape.push_back(n);
    py::array_t<double> output(shape);
    if (!count) return output;
    auto* dest = output.mutable_data();
    const auto inf = std::numeric_limits<double>::infinity();
    {
        py::gil_scoped_release unlocked;
        const auto arcs = view.csr->E.size();
        const bool shared = count >= 8 && !view.directed && !(weighted && view.weights)
            && n >= 2048 && n <= (1 << 19) && arcs >= 3u * n && arcs < 24u * n
            && !local_rows(view, n);
        const auto threads = source_width(view, count, weighted, shared);
        // Bit-parallel BFS. Keep at least 12 origins per participating
        // worker. In small, local or narrow batches, independent walks
        // need less scratch space and usually finish sooner.
        if (shared && count >= 12 * threads) {
            // Bound the extra scratch in the helper threads to 64 MiB.
            const auto width = std::min<std::size_t>(threads, 1 + (64u << 20) / (20u * n));
            const auto groups = std::max((count + 31) / 32, width);
            const auto block = count / groups, extra = count % groups;
            source_batches(groups, width, [&](SourceRows rows) {
                for (auto i = rows.first; i < groups; i = rows.next(i)) {
                    const auto first = i * block + std::min(i, extra);
                    tiled_sources(view, n, ids + first, block + (i < extra),
                                  dest + first * n, rows.caller);
                }
            });
        } else if (!(weighted && view.weights) && compact_walk(view, n)) {
            const auto& offsets = view.csr->V;
            auto sink = [&](std::size_t slot) {
                const int u = ids[slot];
                return offsets[u] == offsets[u+1];
            };
            // Start nonempty walks first. Keep output slots independent of
            // execution order, including repeated and unreachable sources.
            std::vector<std::size_t> order;
            if (view.directed && threads > 1 && count > threads) {
                std::size_t first = 0;
                while (first < count && !sink(first)) ++first;
                if (first + 1 < count) {
                    order.reserve(count);
                    for (std::size_t i = 0; i < count; ++i)
                        if (i < first || !sink(i)) order.push_back(i);
                    for (std::size_t i = first; i < count; ++i)
                        if (sink(i)) order.push_back(i);
                }
            }
            source_batches(count, threads, [&](SourceRows rows) {
                std::unique_ptr<unsigned char[]> labels(new unsigned char[n]);
                std::unique_ptr<int[]> queue(new int[n + 1]);
                std::unique_ptr<std::int32_t[]> wide;
                int touched = 0;
                const auto walk = view.directed ? small_labels<false> : small_labels<true>;
                for (std::size_t i = rows.first; i < count; i = rows.next(i)) {
                    const auto slot = order.empty() ? i : order[i];
                    auto* out = dest + slot*n;
                    if (sink(slot)) {
                        std::fill_n(out, n, inf);
                        out[ids[slot]] = 0.;
                        continue;
                    }
                    // Each visited vertex appears once in the previous queue.
                    // Reuse it to reset a small disconnected component.
                    const bool probe = touched == 0 && n >= (1 << 19);
                    if (touched && touched < n / 128) {
                        for (int j = 0; j < touched; ++j) labels[queue[j]] = 255;
                    } else if (!probe) {
                        std::fill_n(labels.get(), n, static_cast<unsigned char>(255));
                    }
                    touched = walk(view, n, ids[slot], out, labels.get(), queue.get(), wide, probe);
                }
            });
        } else {
            source_batches(count, threads, [&](SourceRows rows) {
                if (weighted && view.weights && view.single_successor) {
                    for (std::size_t i = rows.first; i < count; i = rows.next(i)) {
                        single_costs(view, n, ids[i], dest + i*n);
                    }
                } else if (weighted && view.weights && view.layer_cost >= 0.) {
                    std::vector<int> active, later;
                    for (std::size_t i = rows.first; i < count; i = rows.next(i)) {
                        layered_costs(view, n, ids[i], dest + i*n, active, later);
                    }
                } else if (weighted && view.weights && view.tick_scale) {
                    TickQueue queue(n);
                    for (std::size_t i = rows.first; i < count; i = rows.next(i)) {
                        if (view.byte_costs) tick_costs<true>(view, n, ids[i], dest + i*n, queue);
                        else tick_costs<false>(view, n, ids[i], dest + i*n, queue);
                    }
                } else if (weighted && view.weights) {
                    eg_centrality::Frontier frontier(n, true);
                    for (std::size_t i = rows.first; i < count; i = rows.next(i)) {
                        shortest(view, n, ids[i], dest + i*n, frontier);
                    }
                } else {
                    std::unique_ptr<int[]> queue;
                    // Use the compact integer traversal for small undirected
                    // graphs. Convert unreachable vertices after the walk.
                    std::unique_ptr<std::int32_t[]> hops;
                    if (!view.directed && n <= (1 << 15) && !view.single_successor
                        && view.csr->E.size() / n < 24) hops.reset(new std::int32_t[n]);
                    for (std::size_t i = rows.first; i < count; i = rows.next(i)) {
                        auto* dist = dest + i*n;
                        if (!hops) {
                            unit_distances(view, n, ids[i], inf, dist, queue);
                        } else {
                            unit_distances(view, n, ids[i], std::int32_t(-1), hops.get(), queue);
                            for (int v = 0; v < n; ++v) {
                                dist[v] = hops[v] < 0 ? inf : double(hops[v]);
                            }
                        }
                    }
                }
            });
        }
    }
    return output;
}

inline py::array_t<double> distance_rows(const Rows& view, const std::vector<int>& ids,
                                         bool weighted) {
    return cost_rows(view, ids.data(), ids.size(), weighted, true);
}

inline py::array distances(const Rows& view, int source, bool weighted, bool hops) {
    if (!hops) return cost_rows(view, &source, 1, weighted, false);
    const int n = static_cast<int>(view.csr->V.size() - 1);
    if (source < 0 || source >= n) throw py::index_error("Source outside CSR graph");
    py::array_t<std::int32_t> output(n);
    auto* dest = output.mutable_data();
    {
        py::gil_scoped_release unlocked;
        std::unique_ptr<int[]> queue;
        unit_distances(view, n, source, std::int32_t(-1), dest, queue);
    }
    return output;
}
}  // namespace eg_walk
