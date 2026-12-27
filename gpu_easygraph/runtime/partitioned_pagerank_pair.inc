// Two source ranks can transpose independent edge blocks without a global
// per-edge route lookup. Each remote local ID belongs to exactly one peer.
// Called after the general metadata validation in the packed builder.
namespace {

bool use_pair_cursors(const std::vector<PageRankOutgoingView>& outgoing) {
    if (outgoing.size() != 2) return false;
    const char* setting = std::getenv("EGGPU_PAGERANK_PAIR_TRANSPOSE");
    if (setting && std::string(setting) == "0") return false;
    for (const auto& p : outgoing) {
        const auto n = p.owned_vertex_count;
        if (p.local_to_global.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            return false;
        for (std::size_t x = n; x < p.local_to_global.size(); ++x) {
            if (p.owners[x] == p.partition_id ||
                (x > n && p.local_to_global[x] <= p.local_to_global[x - 1]))
                return false;
        }
    }
    return true;
}

template <typename F>
void each_source_rank(bool parallel, F&& function) {
    if (parallel) {
        std::future<void> first;
        try {
            first = std::async(std::launch::async, [&function] { function(0); });
        } catch (const std::system_error&) {
            // No additional thread was started. The caller can run both ranks.
        }
        if (first.valid()) {
            function(1);
            first.get();
            return;
        }
    }
    function(0);
    function(1);
}

void transpose_with_pair_cursors(
    const std::vector<PageRankOutgoingView>& outgoing,
    std::vector<std::size_t>& global_owned_local,
    std::vector<PageRankHostPartition>& result,
    bool store_weights,
    std::uint64_t owner_bytes, std::uint64_t device_bytes,
    std::chrono::steady_clock::time_point started,
    std::chrono::steady_clock::time_point metadata_end,
    PackedRouteTransposeTimings* timings) {
    using Clock = std::chrono::steady_clock;
    constexpr auto limit = std::numeric_limits<int>::max();
    const auto* threads = std::getenv("OMP_NUM_THREADS");
    const bool parallel = (!threads || std::string(threads) != "1") &&
        std::min(outgoing[0].outgoing_destinations.size(),
                 outgoing[1].outgoing_destinations.size()) >= 262144;
    std::vector<int> cursor[2];
    std::vector<std::uint64_t> halo[2];
    bool scale_rows[2] = {};
    for (int d = 0; d < 2; ++d) {
        cursor[d].resize(outgoing[d].local_to_global.size(), 0);
    }
    const auto ready = Clock::now();
    each_source_rank(parallel, [&](int d) {
        const auto& p = outgoing[d];
        const int n = static_cast<int>(p.owned_vertex_count);
        const bool weighted = !p.outgoing_weights.empty();
        auto& counts = cursor[d];
        auto& sends = halo[d];
        for (int row = 0; row < n; ++row) {
            bool remote = false;
            const int lo = p.outgoing_offsets[row], hi = p.outgoing_offsets[row + 1];
            double sum = 0;
            for (int j = lo; j < hi; ++j) {
                const int col = p.outgoing_destinations[j];
                if (static_cast<std::size_t>(col) >= counts.size())
                    throw std::invalid_argument("outgoing PageRank edge has invalid endpoint or weight");
                // Each source rank stores at most INT_MAX edges in total.
                ++counts[col];
                remote |= col >= n;
                if (weighted) {
                    const double w = p.outgoing_weights[j];
                    if (!std::isfinite(w) || w < 0.0)
                        throw std::invalid_argument("outgoing PageRank edge has invalid endpoint or weight");
                    sum += w;
                }
            }
            if (!std::isfinite(sum)) {
                sum = page_rank_overflow_total(p.outgoing_weights, lo, hi);
                scale_rows[d] = true;
            }
            result[d].owned_out_weight[row] = weighted ? sum : static_cast<double>(hi - lo);
            if (remote) sends.push_back(p.local_to_global[row]);
        }
    });
    const auto counted = Clock::now();
    const std::uint64_t local_bytes = global_owned_local.capacity() * sizeof(std::size_t);
    const std::uint64_t halos = (halo[0].capacity()+halo[1].capacity()) * sizeof(std::uint64_t);
    // A given destination row has two disjoint runs in the same order as the
    // general scatter. Rank 0 writes its prefix and rank 1 its suffix.
    for (int d = 0; d < 2; ++d) {
        auto& dst = result[d];
        auto& offsets = dst.incoming_offsets;
        const auto& remote = outgoing[1-d];
        const auto& ids = halo[1-d];
        if (ids.size() > static_cast<std::size_t>(limit) - dst.owned_vertex_count)
            throw std::overflow_error("PageRank local vertex domain exceeds int32 capacity");
        dst.local_to_global.insert(dst.local_to_global.end(), ids.begin(), ids.end());
        dst.owners.insert(dst.owners.end(), ids.size(), 1-d);
        std::vector<std::uint64_t>().swap(halo[1-d]);
        std::copy_n(cursor[d].begin(), dst.owned_vertex_count, offsets.begin()+1);
        for (auto h = remote.owned_vertex_count; h < remote.local_to_global.size(); ++h) {
            const auto row = global_owned_local[remote.local_to_global[h]];
            const int additional = cursor[1-d][h];
            if (offsets[row+1] > limit - additional)
                throw std::overflow_error("PageRank incoming row exceeds int32 capacity");
            offsets[row+1] += additional;
        }
        for (std::size_t i = 0; i < dst.owned_vertex_count; ++i) {
            if (offsets[i+1] > limit - offsets[i])
                throw std::overflow_error("PageRank incoming partition exceeds int32 capacity");
            offsets[i+1] += offsets[i];
        }
        dst.incoming_sources.resize(offsets.back());
        if (store_weights) dst.incoming_weights.resize(offsets.back());
    }
    for (int d = 0; d < 2; ++d) {
        const auto& src = outgoing[d];
        for (std::size_t j = 0; j < cursor[d].size(); ++j) {
            const auto row = global_owned_local[src.local_to_global[j]];
            const auto& offsets = result[src.owners[j]].incoming_offsets;
            cursor[d][j] = d == 0 ? offsets[row] : offsets[row+1] - cursor[d][j];
        }
    }
    std::vector<std::size_t>().swap(global_owned_local);
    const auto allocated = Clock::now();
    each_source_rank(parallel, [&](int d) {
        const auto& p = outgoing[d];
        const int n = static_cast<int>(p.owned_vertex_count);
        const int first_remote = static_cast<int>(result[1-d].owned_vertex_count);
        auto& pos = cursor[d];
        auto& local = result[d];
        auto& other = result[1-d];
        int sent = 0;
        for (int row = 0; row < n; ++row) {
            bool remote = false;
            for (int j = p.outgoing_offsets[row]; j < p.outgoing_offsets[row+1]; ++j) {
                const int col = p.outgoing_destinations[j];
                const int k = pos[col]++;
                const bool foreign = col >= n;
                auto& target = foreign ? other : local;
                target.incoming_sources[k] = foreign ? first_remote + sent : row;
                if (store_weights) target.incoming_weights[k] = outgoing_weight_at(p, j);
                remote |= foreign;
            }
            sent += remote;
        }
        if (static_cast<std::size_t>(sent) != other.local_to_global.size() - other.owned_vertex_count)
            throw std::logic_error("PageRank outgoing halo mismatch");
    });
    if (scale_rows[0] || scale_rows[1]) finish_page_rank_scaling(result);
    if (timings) {
        const auto finished = Clock::now();
        auto seconds = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double>(b-a).count();
        };
        const std::uint64_t cursors = (cursor[0].capacity()+cursor[1].capacity()) * sizeof(int);
        const auto metadata = device_bytes + local_bytes + owner_bytes;
        const auto ready_bytes = device_bytes + local_bytes + cursors;
        const auto peak = ready_bytes + halos;
        timings->pair_cursors = true;
        timings->metadata_seconds = seconds(started, metadata_end);
        timings->route_preparation_seconds = seconds(metadata_end, ready);
        timings->degree_and_halo_count_seconds = seconds(ready, counted);
        timings->prefix_halo_sort_allocation_seconds = seconds(counted, allocated);
        timings->scatter_seconds = seconds(allocated, finished);
        timings->inner_total_seconds = seconds(started, finished);
        timings->route_temporary_bytes = cursors;
        timings->route_build_peak_temporary_payload_bytes = std::max(metadata, ready_bytes);
        timings->count_scratch_temporary_bytes = halos;
        timings->scatter_temporary_payload_bytes = device_bytes + cursors;
        timings->prefix_peak_temporary_payload_bytes = peak;
        timings->packed_boundary_peak_temporary_payload_bytes = std::max(metadata, peak);
        // Both growing remote lists can temporarily hold an old buffer.
        timings->temporary_payload_upper_bound_bytes = std::max(metadata, peak + halos);
    }
}

}  // namespace
