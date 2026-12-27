#ifndef EGMGPU_PAGERANK_CUSPARSE_TRANSPOSE_H
#define EGMGPU_PAGERANK_CUSPARSE_TRANSPOSE_H
#include "partitioned_pagerank_reference.h"
#include <limits>
namespace easygraph { namespace egmgpu { template<class> class ImmutableHostArray; }}

namespace gpu_easygraph { namespace runtime {
// Transfer volume and peak temporary allocation for the original
// preparation. None of these buffers survive the call.
struct PageRankDigestMetrics {
    std::uint64_t h2d_bytes = 0, d2h_bytes = 0, peak_bytes = 0;
    std::size_t chunks = 0;
    std::uint64_t reused_bytes = 0;
};

bool digest_page_rank_blocks(int device, const void* host, std::size_t pages,
                             void* hashes, std::uint64_t limit,
                             PageRankDigestMetrics& metrics);

// Each source rank transposes only its own rows. Temporary allocations
// are per-device. Devices follow request order, independent of physical IDs.
struct RangeTransposeMetrics {
    const char* declined = nullptr;
    std::size_t workers = 0;
    std::size_t windows = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t d2h_bytes = 0;
    std::uint64_t largest_peak = 0;
    std::uint64_t total_peak_bound = 0;
    std::uint64_t smallest_allowance = 0;
    std::uint64_t largest_workspace = 0;
    double convert_seconds = 0.;
    double assemble_seconds = 0.;
    double total_seconds = 0.;
};

std::vector<PageRankHostPartition> build_range_page_rank_borrowed(
    const std::vector<PageRankOutgoingView>& outgoing,
    std::uint64_t vertex_count, bool materialize_unit_weights,
    const std::vector<int>& devices, RangeTransposeMetrics& metrics,
    std::uint64_t limit_bytes);

// A one-call handoff from a complete transpose to its upload plan. Only
// final, unmodified columns can supply leaves. No graph or GPU pointers
// are retained in the session. A tail is always hashed on the host.
struct ConvertedPageDigests {
    struct Column {
        const void* host = nullptr;
        std::size_t size = 0;
        std::vector<unsigned char> hashes;
    };
    bool indices = true, weights = true;
    Column source, weight;
    PageRankDigestMetrics metrics;
};

struct PageRankCuSparseTransposeMetrics {
    double digest_seconds = 0.0;
    double metadata_and_denominator_seconds = 0.0;
    std::uint64_t transient_pinned_host_bytes = 0;
    bool borrowed_index_validation = false;
    // Elapsed time in the allocator, including any overlap. The exposed
    // part alone contributes to the sum of nonoverlapping phases.
    double host_csc_allocation_seconds = 0.0;
    double host_csc_exposed_seconds = 0.0;
    bool host_prepare_async = false;
    double context_handle_stream_seconds = 0.0;
    double device_array_allocation_seconds = 0.0;
    double h2d_wall_seconds = 0.0;
    double workspace_plan_allocation_seconds = 0.0;
    double conversion_synchronized_wall_seconds = 0.0;
    double d2h_wall_seconds = 0.0;
    double device_release_seconds = 0.0;
    double total_seconds = 0.0;
    std::uint64_t workspace_bytes = 0;
    std::uint64_t temporary_explicit_device_peak_bytes = 0;
    std::uint64_t h2d_bytes = 0;
    std::uint64_t d2h_bytes = 0;
    int logical_device = -1;
    int cusparse_version = 0;
    bool conversion_performed = false;
    std::uint64_t scratch_allowance_bytes = 0;
    const char* declined = nullptr;
};
// Complete host CSR -> host CSC. Temporary device storage is released before
// return. No global CUDA setting or persistent graph/device cache is modified.
std::vector<PageRankHostPartition> build_whole_contiguous_page_rank_cusparse_borrowed(
    const std::vector<PageRankOutgoingView>& outgoing,
    std::uint64_t vertex_count, bool materialize_unit_weights, int logical_device,
    PageRankCuSparseTransposeMetrics* metrics, bool automatic = false,
    std::uint64_t limit_bytes = std::numeric_limits<std::uint64_t>::max(),
    ConvertedPageDigests* digests = nullptr, bool overlap_host = false,
    const ::easygraph::egmgpu::ImmutableHostArray<int>* indices = nullptr);
std::vector<PageRankHostPartition> build_whole_contiguous_page_rank_cusparse(
    const std::vector<PageRankOutgoingPartition>& outgoing,
    std::uint64_t vertex_count, bool materialize_unit_weights, int logical_device,
    PageRankCuSparseTransposeMetrics* metrics);
}}
#endif
