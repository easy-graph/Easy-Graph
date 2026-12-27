#pragma once

#include "partitioned_pagerank_reference.h"
#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace gpu_easygraph { namespace runtime {

// One stable owner-grouped scatter plan serves CPU staging, GPU gather,
// peer copies and serial verification. Destination IDs are absolute local
// indices. The source IDs refer to the owner's prefix, never to its halo.
struct PageRankHaloMap {
    std::vector<int> source, destination;
    std::vector<std::size_t> offsets;
};

// Build an optional bounded inverse once, shared by all destinations.
// Contiguous ownership needs no extra storage. For sparse remote traffic
// the binary-search fallback costs less than scanning every owner.
class PageRankOwnerIndex {
    std::vector<int> slot_;
    std::uint64_t lower_ = 0;
public:
    PageRankOwnerIndex() = default;
    explicit PageRankOwnerIndex(const std::vector<PageRankHostPartition>& parts) {
        std::uint64_t lo = std::numeric_limits<std::uint64_t>::max(), hi = 0;
        std::size_t targets = 0;
        bool gaps = false;
        for (const auto& p : parts) {
            const auto n = p.owned_vertex_count;
            if (n > p.local_to_global.size() ||
                p.local_to_global.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("Invalid PageRank ownership extent");
            targets += p.local_to_global.size() - n;
            if (!n) continue;
            const auto start = p.local_to_global.front(), stop = p.local_to_global[n - 1];
            if (stop < start) throw std::invalid_argument("Invalid PageRank range");
            lo = std::min(lo, start);
            hi = std::max(hi, stop);
            gaps = gaps || stop - start != n - 1;
        }
        // At most 64 MiB of temporary memory. Do not form hi-lo+1
        // until the full span is known to fit, even for 64-bit IDs.
        if (!gaps || targets < 4096 || hi - lo >= (1U << 24) ||
            targets <= (hi - lo) / 8U)
            return;
        try {
            slot_.assign(static_cast<std::size_t>(hi - lo) + 1U, -1);
        } catch (const std::bad_alloc&) {
            return;
        }
        lower_ = lo;
        for (const auto& p : parts) {
            for (std::size_t i = 0; i < p.owned_vertex_count; ++i) {
                const auto offset = p.local_to_global[i] - lo;
                if (offset >= slot_.size() || slot_[offset] != -1)
                    throw std::invalid_argument("Overlapping PageRank owner sets");
                slot_[offset] = static_cast<int>(i);
            }
        }
    }

    std::size_t suggest(std::uint64_t global, std::uint64_t first) const {
        if (slot_.empty()) return static_cast<std::size_t>(global - first);
        const auto index = global - lower_;
        return index < slot_.size() ? static_cast<std::size_t>(slot_[index]) :
                                     std::numeric_limits<std::size_t>::max();
    }
    std::size_t resolve(const PageRankHostPartition& owner, std::uint64_t global) const {
        const auto count = owner.owned_vertex_count;
        const auto start = owner.local_to_global.begin();
        // An explicit ownership map may still have a contiguous prefix.
        const auto index = count ? suggest(global, *start) : count;
        if (index < count && start[index] == global) return index;
        const auto past = start + static_cast<std::ptrdiff_t>(count);
        const auto found = std::lower_bound(start, past, global);
        if (found == past || *found != global)
            throw std::logic_error("PageRank halo owner lookup failed");
        return static_cast<std::size_t>(found - start);
    }
    std::size_t scratch_bytes() const { return slot_.size()*sizeof(int); }
};

inline PageRankHaloMap build_page_rank_halo_map(
    const std::vector<PageRankHostPartition>& parts, std::size_t rank,
    const PageRankOwnerIndex& index_hint) {
    const auto& part = parts.at(rank);
    const auto first = part.owned_vertex_count;
    const auto end = part.local_to_global.size();
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (first > end || end > limit || part.owners.size() != end)
        throw std::invalid_argument("Invalid PageRank halo layout");
    PageRankHaloMap map;
    map.offsets.resize(parts.size() + 1U, 0U);
    if (first == end) return map;
    for (auto local = first; local < end; ++local) {
        const auto owner = static_cast<std::size_t>(part.owners[local]);
        if (owner >= parts.size() || owner == rank)
            throw std::invalid_argument("Invalid PageRank halo owner");
        ++map.offsets[owner + 1U];
    }
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].owned_vertex_count > parts[i].local_to_global.size() ||
            parts[i].owned_vertex_count > limit)
            throw std::invalid_argument("Invalid PageRank ownership extent");
        map.offsets[i + 1U] += map.offsets[i];
    }
    map.source.resize(end - first);
    map.destination.resize(end - first);
    auto position = map.offsets;
    for (auto local = first; local < end; ++local) {
        const auto owner = static_cast<std::size_t>(part.owners[local]);
        const auto& other = parts[owner];
        const auto index = index_hint.resolve(other, part.local_to_global[local]);
        const auto slot = position[owner]++;
        map.source[slot] = static_cast<int>(index);
        map.destination[slot] = static_cast<int>(local);
    }
    return map;
}

}}  // namespace gpu_easygraph::runtime
