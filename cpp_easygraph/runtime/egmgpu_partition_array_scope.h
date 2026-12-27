#pragma once

#include "egmgpu_partition_loader.h"
#include "egmgpu_sha256.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace easygraph {
namespace egmgpu {

// The worker group is sorted by logical device id, while CSR ranks follow
// the manifest. They have equal membership but need not have equal order.
inline std::vector<int> partition_devices(
    const MultiPartitionGraph& graph, const std::vector<int>& sorted_group) {
    std::vector<int> ranks;
    for (const auto& part : graph.partitions()) ranks.push_back(part.device_id);
    std::vector<int> check(ranks);
    std::sort(check.begin(), check.end());
    if (check != sorted_group)
        throw std::invalid_argument("partition manifest and worker device sets differ");
    return ranks;
}

template <typename Task>
std::vector<Task> in_worker_order(const std::vector<int>& ranks, std::vector<Task> tasks) {
    if (tasks.size() != ranks.size())
        throw std::invalid_argument("each rank needs exactly one worker task");
    if (std::is_sorted(ranks.begin(), ranks.end())) return tasks;
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < ranks.size(); ++i) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return ranks[a] < ranks[b];
    });
    std::vector<Task> result;
    result.reserve(order.size());
    for (auto i : order) result.push_back(std::move(tasks[i]));
    return result;
}

// Topology and weight digests intentionally exclude physical placement.
// Include the assignment in host-plan cache keys to prevent a permutation
// from reusing the original workers' descriptors.
inline std::string partition_placement_suffix(const MultiPartitionGraph& graph) {
    const auto& p = graph.partitions();
    if (std::is_sorted(p.begin(), p.end(), [](const PartitionCSR& a, const PartitionCSR& b) {
            return a.device_id < b.device_id;
        })) return "";
    std::string result = ":rank-devices";
    for (const auto& part : p) result += ":" + std::to_string(part.device_id);
    return result;
}

inline std::string partition_ownership_compatibility_for_arrays(
    const MultiPartitionGraph& graph,
    int partition_id,
    const std::vector<int>& devices,
    const std::string& local_to_global_sha256,
    const std::string& owners_sha256,
    std::size_t owned_vertex_count,
    std::size_t local_vertex_count) {
    std::string result = "ownership-v1|" + graph.ownership_encoding() +
        "|partition=" + std::to_string(partition_id) +
        "|owned=" + std::to_string(owned_vertex_count) +
        "|local=" + std::to_string(local_vertex_count) +
        "|local-to-global=" + local_to_global_sha256 +
        "|owners=" + owners_sha256 + "|devices=";
    for (std::size_t index = 0; index < devices.size(); ++index) {
        if (index) result += ",";
        result += std::to_string(devices[index]);
    }
    return result;
}

inline std::string partition_ownership_compatibility(
    const MultiPartitionGraph& graph,
    int partition_id,
    const std::vector<int>& devices) {
    const PartitionCSR& partition = graph.partitions().at(
        static_cast<std::size_t>(partition_id));
    return partition_ownership_compatibility_for_arrays(
        graph, partition_id, devices, partition.local_to_global_sha256,
        partition.owners_sha256,
        static_cast<std::size_t>(partition.owned_vertex_count),
        partition.local_to_global.size());
}

inline std::string partition_topology_compatibility(
    const MultiPartitionGraph& graph,
    int partition_id,
    const std::vector<int>& devices) {
    // The signed manifest includes the *weight key* in topology_sha256.
    // A weighted and a topology-only request can therefore have different
    // manifest signatures while using the very same immutable CSR bytes.
    // Match physical inputs by validated layout and both array hashes.
    // Logical views and weight patches still use the full graph signature.
    const auto& part = graph.partitions().at(static_cast<std::size_t>(partition_id));
    return partition_ownership_compatibility(graph, partition_id, devices) +
        "|orientation=" + graph.view_orientation() +
        "|csr-i32-v2=" + part.offsets_sha256 + ":" + part.indices_sha256;
}

inline std::string partition_weight_compatibility(
    const MultiPartitionGraph& graph,
    int partition_id,
    const std::vector<int>& devices) {
    return partition_topology_compatibility(graph, partition_id, devices) +
        "|topology=" + graph.topology_signature() + "|weight-key=" + graph.weight_key() +
        "|weight=" + graph.weight_signature();
}

inline std::string sha256_bytes(const void* data, std::size_t bytes) {
    Sha256 digest;
    if (bytes != 0U) {
        digest.update(static_cast<const unsigned char*>(data), bytes);
    }
    return digest.final_hex();
}

template <typename T>
std::string sha256_vector(const std::vector<T>& values) {
    return sha256_bytes(
        values.empty() ? nullptr : &values[0], values.size() * sizeof(T));
}

}  // namespace egmgpu
}  // namespace easygraph
