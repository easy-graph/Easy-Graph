#pragma once

#include "../../cpp_easygraph/runtime/immutable_host_array.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace gpu_easygraph {
namespace runtime {

struct WccPartitionUpload;

// Host-only description consumed by both the native binding and the compact
// correctness test.  Local IDs [0, owned_vertex_count) are owner state; the
// remaining IDs are immutable halo identities.
struct WccHostPartition {
    int partition_id;
    int device_id;
    std::size_t owned_vertex_count;
    easygraph::egmgpu::ImmutableHostArray<int> offsets;
    easygraph::egmgpu::ImmutableHostArray<int> indices;
    easygraph::egmgpu::ImmutableHostArray<std::uint64_t> local_to_global;
    easygraph::egmgpu::ImmutableHostArray<int> owners;
};

// One owner-to-halo route.  Values packed from source_owned_local_ids on the
// source worker are scattered to destination_halo_local_ids on the
// destination worker in the same order.
struct WccHaloRoute {
    int source_rank;
    int destination_rank;
    easygraph::egmgpu::ImmutableHostArray<int> source_owned_local_ids;
    easygraph::egmgpu::ImmutableHostArray<int> destination_halo_local_ids;

    std::size_t size() const;
};

struct PartitionedWccPlan {
    std::uint64_t vertex_count;
    std::vector<WccHostPartition> partitions;
    // Row-major [source_rank * partition_count + destination_rank].
    std::vector<WccHaloRoute> routes;
    std::uint64_t halo_value_count;
    std::vector<std::uint64_t> cut_counts;
    std::vector<std::shared_ptr<const WccPartitionUpload> > prepared_uploads;
    // Optional immutable host-output index, allocated only by tiled assembly.
    // [global ID] = (owner rank << 32) | owner-local ID. GPU state is unchanged.
    std::vector<std::uint64_t> output_source_for_global;
    double output_index_build_seconds = 0.0;
    // Wall time within host plan construction, including any exact retry.
    double reverse_check_seconds = 0.0;

    const WccHaloRoute& route(
        std::size_t source_rank, std::size_t destination_rank) const;
};

void prepare_wcc_output_gather_index(PartitionedWccPlan& plan);

// Replica union and the host oracle process both endpoints of every arc.
// Owner-to-halo exchange needs reverse cuts, and unique-edge union also
// skips one orientation of local edges.
enum class WccReverseCheck { None, Cuts, All };

// Validates exact global ownership, strict empty partitions, local CSR, and
// owner metadata, then derives deduplicated owner-directed halo routes.
PartitionedWccPlan build_partitioned_wcc_plan(
    const std::vector<WccHostPartition>& partitions,
    std::uint64_t vertex_count,
    WccReverseCheck reverse_check = WccReverseCheck::None);

// Deterministic host oracle used for small-graph correctness validation.  It
// treats every materialized arc as an undirected relation and returns the
// minimum global vertex ID of each component.
std::vector<std::uint64_t> partitioned_wcc_reference(
    const PartitionedWccPlan& plan);

}  // namespace runtime
}  // namespace gpu_easygraph
