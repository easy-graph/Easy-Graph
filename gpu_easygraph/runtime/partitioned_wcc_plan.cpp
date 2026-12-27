#include "partitioned_host_index.h"
#include "partitioned_wcc_plan.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gpu_easygraph {
namespace runtime {

void prepare_wcc_output_gather_index(PartitionedWccPlan& plan) {
    const auto start = std::chrono::steady_clock::now();
    plan.output_source_for_global.resize(static_cast<std::size_t>(plan.vertex_count));
    for (std::size_t rank = 0; rank < plan.partitions.size(); ++rank) {
        const auto& partition = plan.partitions[rank];
        if (rank > UINT32_MAX || partition.owned_vertex_count > UINT32_MAX)
            throw std::overflow_error("WCC output index exceeds packed uint32 owner/local protocol");
        for (std::size_t local = 0; local < partition.owned_vertex_count; ++local)
            plan.output_source_for_global[partition.local_to_global[local]] =
                (static_cast<std::uint64_t>(rank) << 32) | static_cast<std::uint64_t>(local);
    }
    plan.output_index_build_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now()-start).count();
}
namespace {

std::size_t checked_size(std::uint64_t value, const char* context) {
    if (value > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error(context);
    }
    return static_cast<std::size_t>(value);
}

std::size_t find_owned_local(
    const WccHostPartition& partition, std::uint64_t global_id) {
    return lookup_owned_vertex(partition, global_id, "WCC halo global ID is absent from its owner");
}

// With two ranks, every halo belongs to the same peer. The validated
// incoming route maps the dense halo suffix to peer rows in that order.
// The opposite route gives each source's exact local ID on the peer.
bool match_pair_cuts(const PartitionedWccPlan& plan, std::size_t rank, int* cursor) {
    const auto& part = plan.partitions[rank];
    const auto& peer = plan.partitions[1 - rank];
    const auto& sources = plan.route(rank, 1 - rank);
    const auto& targets = plan.route(1 - rank, rank).source_owned_local_ids;
    const auto& offsets = peer.offsets.view();
    const auto& indices = peer.indices.view();
    const int limit = offsets.back();
    for (std::size_t h = 0; h < targets.size(); ++h) {
        const std::size_t row = targets[h];
        int j = offsets[row];
        while (j < offsets[row + 1] &&
               static_cast<std::size_t>(indices[j]) < peer.owned_vertex_count) ++j;
        cursor[h] = j;
    }

    // Overlap scattered peer reads across short rows with a fixed 512 B queue.
    struct Claim { int position, expected; };
    constexpr std::size_t depth = 64;
    Claim pending[depth];
    std::size_t checked = 0;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const std::size_t row = sources.source_owned_local_ids[i];
        const int expected = sources.destination_halo_local_ids[i];
        for (int e = part.offsets[row]; e < part.offsets[row + 1]; ++e) {
            const std::size_t local = part.indices[e];
            if (local < part.owned_vertex_count) continue;
            // Keep only the dense cursor array hot. Guard each load by
            // the array limit, then check monotone row bounds in sequence.
            int& next = cursor[local - part.owned_vertex_count];
            if (next >= limit) return false;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(indices.data() + next);
#endif
            auto& slot = pending[checked % depth];
            if (checked >= depth && indices[slot.position] != slot.expected) return false;
            slot = Claim{next++, expected};
            ++checked;
        }
    }
    for (std::size_t i = 0; i < std::min(checked, depth); ++i)
        if (indices[pending[i].position] != pending[i].expected) return false;
    for (std::size_t h = 0; h < targets.size(); ++h)
        if (cursor[h] > offsets[static_cast<std::size_t>(targets[h]) + 1])
            return false;
    // Each routed source occurs once. Any omitted cut came from a vertex
    // absent from the peer's halo and therefore cannot have a reverse arc.
    return checked == plan.cut_counts[rank];
}

double require_reverse_arcs(const PartitionedWccPlan& plan, WccReverseCheck check,
                            std::vector<int>& cursor) {
    if (check == WccReverseCheck::None ||
        (check == WccReverseCheck::Cuts && !plan.halo_value_count)) return 0.0;
    const auto start_time = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_time).count();
    };
    if (check == WccReverseCheck::Cuts && plan.partitions.size() == 2 &&
        plan.cut_counts[0] && plan.cut_counts[0] == plan.cut_counts[1]) {
        // Each match consumes a different position on the opposite side.
        // Equal counts turn this injection into a bijection, so one pass
        // proves both directions. Choose the smaller cursor table.
        const std::size_t rank = plan.route(1, 0).size() <= plan.route(0, 1).size() ? 0 : 1;
        if (match_pair_cuts(plan, rank, cursor.data())) return elapsed();
        // Unordered cuts, interspersed local arcs and parallel copies can
        // defeat the linear match. Recheck from scratch before rejecting.
    }
    // Reuse the ownership scratch space. With range partitions and rows in
    // global ID order, each reverse row advances monotonically in one pass.
    std::fill(cursor.begin(), cursor.end(), 0);
    for (const auto& part : plan.partitions) {
        if (check == WccReverseCheck::Cuts && !plan.cut_counts[part.partition_id]) continue;
        for (std::size_t row = 0; row < part.owned_vertex_count; ++row) {
            const auto source = part.local_to_global[row];
            for (int edge = part.offsets[row]; edge < part.offsets[row + 1]; ++edge) {
                const std::size_t local = part.indices[edge];
                const bool owned = local < part.owned_vertex_count;
                if (owned && (check == WccReverseCheck::Cuts || local == row)) continue;
                const auto target = part.local_to_global[local];
                const auto& peer = plan.partitions[part.owners[local]];
                const auto other = owned ? local : find_owned_local(peer, target);
                const auto first = peer.indices.begin() + peer.offsets[other];
                const auto last = peer.indices.begin() + peer.offsets[other + 1];
                const auto start = first + cursor[target];
                const auto matches = [&](int id) { return peer.local_to_global[id] == source; };
                auto reverse = std::find_if(start, last, matches);
                if (reverse == last) {
                    // Files may have unordered rows or interleaved owners.
                    reverse = std::find_if(first, start, matches);
                    if (reverse == start)
                        throw std::invalid_argument("undirected WCC requires a reverse arc");
                }
                // A single reverse arc also covers parallel copies.
                cursor[target] = static_cast<int>(reverse - first);
            }
        }
    }
    return elapsed();
}

std::uint64_t find_root(
    std::vector<std::uint64_t>* parent, std::uint64_t vertex) {
    std::uint64_t current = vertex;
    while ((*parent)[static_cast<std::size_t>(current)] != current) {
        current = (*parent)[static_cast<std::size_t>(current)];
    }
    while ((*parent)[static_cast<std::size_t>(vertex)] != vertex) {
        const std::uint64_t next = (*parent)[static_cast<std::size_t>(vertex)];
        (*parent)[static_cast<std::size_t>(vertex)] = current;
        vertex = next;
    }
    return current;
}

}  // namespace

std::size_t WccHaloRoute::size() const {
    return source_owned_local_ids.size();
}

const WccHaloRoute& PartitionedWccPlan::route(
    std::size_t source_rank, std::size_t destination_rank) const {
    const std::size_t count = partitions.size();
    if (source_rank >= count || destination_rank >= count) {
        throw std::out_of_range("WCC route rank is out of range");
    }
    return routes[source_rank * count + destination_rank];
}

PartitionedWccPlan build_partitioned_wcc_plan(
    const std::vector<WccHostPartition>& partitions,
    std::uint64_t vertex_count, WccReverseCheck reverse_check) {
    if (vertex_count == 0 || partitions.empty()) {
        throw std::invalid_argument(
            "partitioned WCC requires a nonempty graph and at least one partition");
    }
    const std::size_t global_count = checked_size(
        vertex_count, "WCC vertex count exceeds host address space");
    std::vector<std::uint64_t> cuts(partitions.size(), 0);
    std::vector<int> owner(global_count, -1);
    std::vector<int> devices;
    devices.reserve(partitions.size());

    for (std::size_t rank = 0; rank < partitions.size(); ++rank) {
        const WccHostPartition& partition = partitions[rank];
        if (partition.partition_id != static_cast<int>(rank) ||
            partition.device_id < 0 ||
            std::find(devices.begin(), devices.end(), partition.device_id) !=
                devices.end()) {
            throw std::invalid_argument(
                "WCC partition IDs must be contiguous and devices distinct");
        }
        devices.push_back(partition.device_id);
        const std::size_t local_count = partition.local_to_global.size();
        if (local_count && local_count - 1U > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("WCC local IDs exceed int32 capacity");
        if (partition.owned_vertex_count > local_count ||
            partition.owners.size() != local_count ||
            partition.offsets.size() != partition.owned_vertex_count + 1U ||
            partition.offsets.empty() || partition.offsets.front() != 0 ||
            partition.offsets.back() < 0 ||
            static_cast<std::size_t>(partition.offsets.back()) !=
                partition.indices.size()) {
            throw std::invalid_argument("WCC partition cardinalities are inconsistent");
        }
        if (partition.owned_vertex_count == 0 &&
            (local_count != 0 || !partition.indices.empty() ||
             partition.offsets.view() != std::vector<int>(1U, 0))) {
            throw std::invalid_argument(
                "empty WCC partition must contain only the zero CSR offset");
        }
        for (std::size_t row = 1; row < partition.offsets.size(); ++row) {
            if (partition.offsets[row] < partition.offsets[row - 1U]) {
                throw std::invalid_argument("WCC offsets must be monotone");
            }
        }
        if (!std::is_sorted(
                partition.local_to_global.begin(),
                partition.local_to_global.begin() +
                    static_cast<std::ptrdiff_t>(partition.owned_vertex_count))) {
            throw std::invalid_argument("WCC owned global IDs must be sorted");
        }
        std::uint64_t previous_halo = 0;
        bool have_halo = false;
        for (std::size_t local = 0; local < local_count; ++local) {
            const std::uint64_t global = partition.local_to_global[local];
            if (global >= vertex_count || partition.owners[local] < 0 ||
                static_cast<std::size_t>(partition.owners[local]) >=
                    partitions.size()) {
                throw std::invalid_argument("WCC local vertex metadata is invalid");
            }
            if (local < partition.owned_vertex_count) {
                if (partition.owners[local] != partition.partition_id ||
                    owner[static_cast<std::size_t>(global)] != -1) {
                    throw std::invalid_argument(
                        "WCC owned vertices are not a disjoint cover");
                }
                owner[static_cast<std::size_t>(global)] = partition.partition_id;
            } else {
                if (partition.owners[local] == partition.partition_id ||
                    (have_halo && global <= previous_halo)) {
                    throw std::invalid_argument(
                        "WCC halo IDs must be remote and strictly increasing");
                }
                previous_halo = global;
                have_halo = true;
            }
        }
        cuts[rank] = validate_partition_targets(
            partition.indices, partition.owned_vertex_count, local_count,
            "WCC local edge endpoint is out of range");
    }
    if (std::find(owner.begin(), owner.end(), -1) != owner.end()) {
        throw std::invalid_argument("WCC partitions do not own every global vertex");
    }

    PartitionedWccPlan plan;
    plan.vertex_count = vertex_count;
    plan.partitions = partitions;
    plan.cut_counts = std::move(cuts);
    plan.halo_value_count = 0;
    const std::size_t count = partitions.size();
    // Empty routes can also share their immutable storage.
    plan.routes.assign(count * count, WccHaloRoute{});
    for (std::size_t destination = 0; destination < count; ++destination) {
        const WccHostPartition& partition = partitions[destination];
        std::vector<std::vector<int> > owner_ids(count), halo_ids(count);
        for (std::size_t local = partition.owned_vertex_count;
             local < partition.local_to_global.size(); ++local) {
            const std::size_t source = static_cast<std::size_t>(
                partition.owners[local]);
            if (owner[static_cast<std::size_t>(
                    partition.local_to_global[local])] !=
                static_cast<int>(source)) {
                throw std::invalid_argument(
                    "WCC halo owner disagrees with global ownership");
            }
            const std::size_t owner_local = find_owned_local(
                partitions[source], partition.local_to_global[local]);
            owner_ids[source].push_back(static_cast<int>(owner_local));
            halo_ids[source].push_back(static_cast<int>(local));
            ++plan.halo_value_count;
        }
        // Freeze each pair once. Upload descriptors share both arrays.
        for (std::size_t source = 0; source < count; ++source) {
            WccHaloRoute& route = plan.routes[source * count + destination];
            route.source_rank = static_cast<int>(source);
            route.destination_rank = static_cast<int>(destination);
            if (owner_ids[source].empty()) continue;
            route.source_owned_local_ids = std::move(owner_ids[source]);
            route.destination_halo_local_ids = std::move(halo_ids[source]);
        }
    }
    plan.reverse_check_seconds = require_reverse_arcs(plan, reverse_check, owner);
    return plan;
}

std::vector<std::uint64_t> partitioned_wcc_reference(
    const PartitionedWccPlan& plan) {
    // Revalidate rather than trusting a caller-constructed plan.
    const PartitionedWccPlan checked = build_partitioned_wcc_plan(
        plan.partitions, plan.vertex_count);
    const std::size_t count = checked_size(
        checked.vertex_count, "WCC result exceeds host address space");
    std::vector<std::uint64_t> parent(count);
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        parent[vertex] = static_cast<std::uint64_t>(vertex);
    }
    for (std::size_t rank = 0; rank < checked.partitions.size(); ++rank) {
        const WccHostPartition& partition = checked.partitions[rank];
        for (std::size_t row = 0; row < partition.owned_vertex_count; ++row) {
            const std::uint64_t source = partition.local_to_global[row];
            for (int edge = partition.offsets[row];
                 edge < partition.offsets[row + 1U]; ++edge) {
                const std::uint64_t destination = partition.local_to_global[
                    static_cast<std::size_t>(partition.indices[
                        static_cast<std::size_t>(edge)])];
                std::uint64_t source_root = find_root(&parent, source);
                std::uint64_t destination_root = find_root(&parent, destination);
                if (source_root != destination_root) {
                    const std::uint64_t low = std::min(
                        source_root, destination_root);
                    const std::uint64_t high = std::max(
                        source_root, destination_root);
                    parent[static_cast<std::size_t>(high)] = low;
                }
            }
        }
    }
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        parent[vertex] = find_root(&parent, static_cast<std::uint64_t>(vertex));
    }
    return parent;
}

}  // namespace runtime
}  // namespace gpu_easygraph
