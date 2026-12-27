#pragma once

#include "../../cpp_easygraph/runtime/host_index_validation.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gpu_easygraph {
namespace runtime {

// Local indices are the owned prefix followed by remote vertices. The
// caller validates ownership for every vertex once. Checking endpoints and
// counting cut edges can then use a single sequential scan of the indices,
// with no random owner loads. The validation applies even on a one-rank graph.
inline std::uint64_t validate_partition_targets(
    const easygraph::egmgpu::ImmutableHostArray<int>& indices,
    std::size_t owned, std::size_t local_count, const char* reason) {
    return easygraph::egmgpu::HostIndexValidation::count_cuts(
        indices, owned, local_count, reason);
}

// A range partition gives an O(1) candidate. Check the actual global ID
// before using it. Sorted, non-contiguous owners retain the exact search.
template<class Partition>
inline std::size_t lookup_owned_vertex(
    const Partition& p, std::uint64_t global_id, const char* reason) {
    const auto& ids = p.local_to_global;
    const std::size_t n = p.owned_vertex_count;
    if (n && global_id >= ids.front()) {
        const auto offset = global_id - ids.front();
        if (offset < n && ids[static_cast<std::size_t>(offset)] == global_id)
            return static_cast<std::size_t>(offset);
    }
    const auto end = ids.begin() + static_cast<std::ptrdiff_t>(n);
    const auto found = std::lower_bound(ids.begin(), end, global_id);
    if (found == end || *found != global_id) throw std::invalid_argument(reason);
    return static_cast<std::size_t>(found - ids.begin());
}

}  // namespace runtime
}  // namespace gpu_easygraph
