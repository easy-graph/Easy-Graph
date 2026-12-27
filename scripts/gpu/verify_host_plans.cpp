// CPU-only checks for native graph partition plans. Build command in docs/gpu/verification.md.
#include "partitioned_bfs_plan.h"
#include "partitioned_host_index.h"
#include "partitioned_wcc_plan.h"
#include "wcc_label_wire.h"
#include "wcc_pinned_route_pool.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using namespace gpu_easygraph::runtime;

void check(bool condition) {
    if (!condition) throw std::runtime_error("Unexpected partition result");
}

template<class Function>
void rejects(Function call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid partition was accepted");
}

void test_wire_width() {
    constexpr std::uint64_t limit = std::uint64_t{1} << 32;
    check(wcc_label_wire_bytes(nullptr, limit, true) == 4);
    check(wcc_label_wire_bytes("auto", limit + 1, true) == 8);
    check(wcc_label_wire_bytes("u32", limit, true) == 4);
    check(wcc_label_wire_bytes("u64", 10, true) == 8);
    check(wcc_label_wire_bytes(nullptr, 10, false) == 8);
    rejects([&]() { wcc_label_wire_bytes("u32", limit + 1, true); });
    rejects([&]() { wcc_label_wire_bytes("u16", limit, true); });
}

void test_wcc_reverse_arcs() {
    using Check = WccReverseCheck;
    // Interleaved owners, a gap in each route, and an unused halo.
    std::vector<WccHostPartition> p(2);
    for (int d = 0; d < 2; ++d) {
        p[d].partition_id = d;
        p[d].device_id = 1 - d;
        p[d].owned_vertex_count = 4;
        p[d].owners = std::vector<int>{d, d, d, d, 1-d, 1-d, 1-d};
    }
    p[0].local_to_global = std::vector<std::uint64_t>{0, 2, 4, 6, 1, 5, 7};
    p[1].local_to_global = std::vector<std::uint64_t>{1, 3, 5, 7, 0, 4, 6};
    p[0].offsets = std::vector<int>{0, 3, 3, 4, 4};
    p[0].indices = std::vector<int>{1, 4, 5, 4};
    p[1].offsets = std::vector<int>{0, 2, 2, 3, 3};
    p[1].indices = std::vector<int>{4, 5, 4};
    auto build = [&](Check mode) { return build_partitioned_wcc_plan(p, 8, mode); };
    check(build(Check::Cuts).cut_counts == std::vector<std::uint64_t>({3, 3}));
    rejects([&] { build(Check::All); });  // One-way local arc.
    p[0].indices.set(0, 0);
    build(Check::All);
    p[1].indices = std::vector<int>{5, 4, 4};  // Unordered reverse row.
    build(Check::Cuts);
    p[0].indices.set(0, 4);  // A single reverse covers parallel copies.
    build(Check::Cuts);
    p[1].offsets = std::vector<int>{0, 2, 2, 4, 4};
    p[1].indices = std::vector<int>{4, 5, 4, 4};
    build(Check::Cuts);  // Same totals, different multiplicities.

    p[0].indices.set(2, 6);  // Still four cuts each way, now missing a reverse.
    check(build(Check::None).reverse_check_seconds == 0.0);
    rejects([&] { build(Check::Cuts); });
    rejects([&] { build(Check::All); });
    p[0].indices.set(2, 5);
    p[0].offsets = std::vector<int>{0, 2, 3, 4, 4};  // Source absent on peer.
    rejects([&] { build(Check::Cuts); });
    p[0].offsets = std::vector<int>{0, 3, 3, 4, 4};
    p[0].indices.set(3, 7);
    rejects([&] { build(Check::Cuts); });
    p[0].indices.set(3, 4);
    p[0].owners.set(4, 0);
    rejects([&] { build(Check::Cuts); });

    // Exercise the prefetch queue across a row boundary and its partial
    // tail, with both small and large adjacency arrays.
    for (int copies : {64, 1 << 19}) {
        for (auto& part : p) {
            part.owners.set(4, 1 - part.partition_id);
            part.offsets = std::vector<int>{0, copies, copies, copies + 1, copies + 1};
            std::vector<int> indices(copies, 4);
            indices.push_back(5);
            part.indices = std::move(indices);
        }
        build(Check::Cuts);
        p[1].indices.set(copies, 4);
        rejects([&] { build(Check::Cuts); });
    }

    // A flat check would borrow the next row's first remote edge.
    for (auto& part : p) {
        const int d = part.partition_id;
        part.owned_vertex_count = 2;
        part.owners = std::vector<int>{d, d, 1-d, 1-d};
        part.local_to_global = d ? std::vector<std::uint64_t>{1, 3, 0, 2}
                                 : std::vector<std::uint64_t>{0, 2, 1, 3};
        part.offsets = std::vector<int>{0, 0, 2};
        part.indices = std::vector<int>{3, 2};
    }
    rejects([&] { build_partitioned_wcc_plan(p, 4, Check::Cuts); });
}

struct FakeBuffer {
    std::size_t capacity;
    explicit FakeBuffer(std::size_t bytes) : capacity(bytes) {}
    std::size_t size() const { return capacity; }
};

void test_index_range() {
    using easygraph::egmgpu::HostIndexValidation;
    using easygraph::egmgpu::ImmutableHostArray;
    constexpr const char* error = "invalid endpoint";
    const std::size_t large = static_cast<std::size_t>(INT_MAX) + 1U;
    for (int n : {0, 1, 7, 8, 17, 255, 256, 257, 264, 4099}) {
        std::vector<int> data(n);
        for (int i = 0; i < n; ++i) data[i] = (i * 53) % 23;
        ImmutableHostArray<int> original(data);
        HostIndexValidation::require(original, large, error);
        if (!n) {
            HostIndexValidation::require(original, 0, error);
            continue;
        }
        const int peak = *std::max_element(data.begin(), data.end());
        auto indices = original;
        rejects([&] { HostIndexValidation::require(indices, peak, error); });
        for (int owned : {0, 1, 11, 22, 23, 24}) {
            const std::uint64_t cuts = std::count_if(
                data.begin(), data.end(), [owned](int id) { return id >= owned; });
            check(HostIndexValidation::count_cuts(indices, owned, 24, error) == cuts);
        }
        check(HostIndexValidation::count_cuts(indices, large, large, error) == 0);
        for (int pos : {0, n / 2, n - 1}) {
            indices.set(pos, -1);
            rejects([&] { HostIndexValidation::require(indices, large + 1U, error); });
            rejects([&] { HostIndexValidation::count_cuts(indices, 1, 24, error); });
            indices.set(pos, INT_MAX);
            HostIndexValidation::require(indices, large, error);
            rejects([&] { HostIndexValidation::require(indices, large - 1U, error); });
            indices.set(pos, INT_MIN);
            rejects([&] { HostIndexValidation::require(indices, 24, error); });
            indices.set(pos, data[pos]);
            HostIndexValidation::require(indices, peak + 1U, error);
            HostIndexValidation::require(original, peak + 1U, error);
        }
    }
}

// Model the two device kernels and their two exchanges, using no information
// about global components. Include the return trip for one-way cut edges.
std::vector<std::uint64_t> exchange(const PartitionedWccPlan& plan) {
    std::vector<std::vector<int>> roots;
    std::vector<std::vector<std::uint64_t>> labels;
    for (const auto& p : plan.partitions) {
        std::vector<int> parent(p.local_to_global.size());
        std::iota(parent.begin(), parent.end(), 0);
        auto find = [&](int a) {
            while (a != parent[a]) a = parent[a];
            return a;
        };
        for (std::size_t u = 0; u < p.owned_vertex_count; ++u) {
            for (int e = p.offsets[u]; e < p.offsets[u+1]; ++e) {
                const int a = find(static_cast<int>(u)), b = find(p.indices[e]);
                parent[std::max(a, b)] = std::min(a, b);
            }
        }
        for (auto& id : parent) id = find(id);
        roots.push_back(parent);
        labels.emplace_back(p.local_to_global.begin(), p.local_to_global.end());
    }
    bool done = false;
    for (std::size_t round = 0; !done && round <= plan.vertex_count; ++round) {
        done = true;
        for (int reply = 0; reply < 2; ++reply) {
            const auto published = labels;
            for (auto& route : plan.routes) {
                const auto s = route.source_rank, d = route.destination_rank;
                for (std::size_t i = 0; i < route.size(); ++i) {
                    const int a = roots[s][route.source_owned_local_ids[i]];
                    const int b = roots[d][route.destination_halo_local_ids[i]];
                    const auto from = reply ? published[d][b] : published[s][a];
                    auto& to = reply ? labels[s][a] : labels[d][b];
                    if (from < to) {
                        done = false;
                        to = from;
                    }
                }
            }
        }
    }
    check(done);
    std::vector<std::uint64_t> out(plan.vertex_count);
    for (const auto& p : plan.partitions) {
        const int id = p.partition_id;
        for (std::size_t i = 0; i < p.owned_vertex_count; ++i)
            out[p.local_to_global[i]] = labels[id][roots[id][i]];
    }
    return out;
}

void run(int n, int count, int seed) {
    std::mt19937 random(seed);
    std::vector<std::vector<int>> edges(n);
    std::vector<int> owner(n);
    for (int i = 0; i < n; ++i) {
        owner[i] = seed % 2 ? i * count / n : i % count;
        if (i + 1 < n && seed % 3 == 0) edges[i+1].push_back(i);
        if (seed % 3 == 1 && i % 4 != 2) {
            for (int j = 0; j < seed % 8; ++j) edges[i].push_back(random() % n);
        }
        if (seed % 3 == 2) edges[i].push_back(i);
    }

    std::vector<BfsHostPartition> bfs(count);
    std::vector<WccHostPartition> wcc(count);
    std::vector<std::uint64_t> cuts(count);
    for (int d = 0; d < count; ++d) {
        std::set<int> halo;
        std::vector<std::uint64_t> global;
        for (int u = 0; u < n; ++u) if (owner[u] == d) {
            global.push_back(u);
            for (int v : edges[u]) if (owner[v] != d) {
                ++cuts[d];
                halo.insert(v);
            }
        }
        auto& b = bfs[d];
        auto& w = wcc[d];
        b.partition_id = w.partition_id = d;
        b.device_id = w.device_id = count - 1 - d;
        b.owned_vertex_count = w.owned_vertex_count = global.size();
        global.insert(global.end(), halo.begin(), halo.end());
        std::vector<int> local(n, -1), owners, idx, row(1, 0);
        for (std::size_t i = 0; i < global.size(); ++i) {
            local[global[i]] = static_cast<int>(i);
            owners.push_back(owner[global[i]]);
        }
        for (std::size_t i = 0; i < b.owned_vertex_count; ++i) {
            for (int v : edges[global[i]]) idx.push_back(local[v]);
            row.push_back(static_cast<int>(idx.size()));
        }
        b.local_to_global = w.local_to_global = std::move(global);
        b.indices = w.indices = std::move(idx);
        b.offsets = w.offsets = std::move(row);
        b.owners = w.owners = std::move(owners);
    }
    const auto a = build_partitioned_bfs_plan(bfs, n);
    const auto b = build_partitioned_wcc_plan(wcc, n);
    check(a.boundary_adjacency_count == std::accumulate(cuts.begin(), cuts.end(), std::uint64_t{0}));
    check(b.cut_counts == cuts && a.route_capacity == b.halo_value_count);
    check(exchange(b) == partitioned_wcc_reference(b));
    WccPinnedRoutePool<FakeBuffer> routes;
    rejects([&]() { routes.ensure(b, 2); });
    check(routes.ensure(b, 4) == 4 * b.halo_value_count);
    check(routes.retained_bytes == 4 * b.halo_value_count);
    check(routes.ensure(b, 8) == 8 * b.halo_value_count);
    const auto allocations = routes.allocation_count;
    check(routes.ensure(b, 4) == 4 * b.halo_value_count);
    check(allocations == routes.allocation_count);
    check(routes.retained_bytes == 8 * b.halo_value_count);
    for (int d = 0; d < count; ++d) {
        check(a.partitions[d].indices.shares_with(b.partitions[d].indices));
        for (std::size_t j = 0; j < bfs[d].owned_vertex_count; ++j)
            check(a.owner_local(bfs[d].local_to_global[j]) == j);
        if (bfs[d].indices.empty()) continue;
        // The original graph may change or be dropped while the plan lives.
        bfs[d].indices.set(0, -1);
        wcc[d].indices.set(0, static_cast<int>(wcc[d].owners.size()));
        check(a.partitions[d].indices[0] >= 0 && a.partitions[d].indices.shares_with(b.partitions[d].indices));
        rejects([&]() { build_partitioned_bfs_plan(bfs, n); });
        rejects([&]() { build_partitioned_wcc_plan(wcc, n); });
        break;
    }
    bfs.clear();
    wcc.clear();
    for (int source : {0, n-1}) {
        std::vector<std::int64_t> dist(n, -1);
        std::vector<int> todo(1, source);
        dist[source] = 0;
        for (std::size_t j = 0; j < todo.size(); ++j) {
            const int u = todo[j];
            for (int v : edges[u]) if (dist[v] < 0) {
                dist[v] = dist[u] + 1;
                todo.push_back(v);
            }
        }
        check(dist == partitioned_bfs_reference(a, source));
    }
}
}  // namespace

int main() {
    test_index_range();
    test_wire_width();
    test_wcc_reverse_arcs();
    int trials = 0;
    for (int n : {1, 3, 7, 31, 65, 138})
        for (int d : {1, 2, 3, 4, 8})
            for (int seed = 0; seed < 24; ++seed) {
                run(n, d, seed);
                ++trials;
            }
    std::cout << trials << " host partition checks passed\n";
}
