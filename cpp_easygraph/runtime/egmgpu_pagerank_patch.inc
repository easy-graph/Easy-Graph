// Included in egmgpu_partitioned_pagerank.cpp after the host plan definitions.
// This path relies only on native f64 commits. A commit cannot change topology.
// A different parent, device group, layout or ambiguous arc must go through
// the normal verified transpose. Never modify the plan held by another reader.
using gpu_easygraph::runtime::ExactWeightPatch;
using easygraph::egmgpu::PageRankRowEdit;
using easygraph::egmgpu::page_rank_weight;

bool is_pull_parent(const MultiPartitionGraph& base, const MultiPartitionGraph& target) {
    if (target.snapshot_origin() != "native_memory") return false;
    const auto& commit = target.native_commit_profile();
    return base.graph_id() == commit.base_graph_id &&
           base.view_signature() == commit.base_view_signature &&
           base.generation() + 1U == target.generation() &&
           base.topology_signature() == target.topology_signature() &&
           base.weight_key() == target.weight_key() &&
           base.partitions().size() == target.partitions().size();
}

void set_pull_identity(PartitionDeviceUpload& upload, const MultiPartitionGraph& graph) {
    upload.graph_identity = graph_identity(graph.graph_id());
    upload.graph_identity_text = graph.graph_id();
    upload.generation = graph.generation();
    upload.view_signature = graph.view_signature() + ":pagerank-pull-incoming";
}

// An incoming row is ordered by (source owner, global source), not
// by local ID. Interleave independent searches within a small fixed tile.
struct IncomingLookup {
    const PageRankHostPartition *layout;
    const PartitionDeviceUpload *upload;
    int receiver, lo, hi, end;
    std::pair<int, std::uint64_t> key;

    std::pair<int, std::uint64_t> order(int slot) const {
        const int local = upload->indices[slot];
        return {layout->owners[local], layout->local_to_global[local]};
    }

    bool advance() {
        if (lo == hi) return false;
        const auto mid = lo + (hi - lo) / 2;
        if (order(mid) < key) lo = mid + 1;
        else hi = mid;
        return lo != hi;
    }

    // Parallel arcs may have distinct weights. Require a unique match.
    bool found() const {
        return lo < end && order(lo) == key &&
               (lo + 1 == end || order(lo + 1) != key);
    }
};

// Invert a batch of validated CSR slots. Interleave the independent
// searches at each depth so a miss on one row need not stall the next.
// Repeated offsets correspond to empty rows: take the *last* <= slot.
template<class Offsets>
void locate_patch_rows(const Offsets& offsets, const std::vector<int>& slots,
                       std::vector<int>& rows) {
    rows.resize(slots.size(), 0);
    const auto* ptr = offsets.data();
    constexpr std::size_t tile = 32;
    for (std::size_t b = 0; b < slots.size(); b += tile) {
        const auto end = std::min(b + tile, slots.size());
        // The first offset is zero and the final sentinel exceeds every
        // slot. On an odd split the shorter side may keep a known sentinel.
        std::size_t width = offsets.size() - 1;
        while (width > 1) {
            const int half = static_cast<int>(width / 2);
            for (std::size_t i = b; i < end; ++i) {
                const int mid = rows[i] + half;
                if (ptr[mid] <= slots[i]) rows[i] = mid;
            }
            width -= half;
        }
    }
}

// Layouts created from a manifest or an in-memory CSR may become dynamic
// only after the first update. Promote the new copy without mutating a
// reader's parent. A static scan incurs no automatic row hashing cost.
void enable_row_versions(PartitionDeviceUpload& upload, const MultiPartitionGraph& graph) {
    if (!graph.weighted() || !upload.total_digest.empty() || upload.owned_out_weight.empty())
        return;
    const char* setting = std::getenv("EGGPU_PAGERANK_ROW_SUMS");
    if (setting ? std::string(setting) != "1" :
        upload.owned_vertex_count < (1U << 17) || graph.snapshot_origin() != "native_memory")
        return;
    upload.total_anchor = easygraph::egmgpu::sha256_vector(upload.owned_out_weight.view());
    upload.total_digest = upload.total_anchor;
}

// Only the rows touched by a native absolute commit can change their
// outgoing totals. A retained reader keeps its immutable old totals.
// The new packet stores each changed sum once, even for many edited edges
// from the same source.
template<class Part>
void patch_outgoing_totals(PartitionDeviceUpload& upload, const Part& part,
                           const Part& original, const std::vector<int>& touched,
                           const std::vector<PageRankRowEdit>& edits,
                           bool exact_sums, bool allow_sparse) {
    upload.total_patch.reset();
    if (touched.empty()) return;
    std::shared_ptr<ExactWeightPatch> packet;
    if (!upload.total_digest.empty()) packet = std::make_shared<ExactWeightPatch>();
    auto& totals = upload.owned_out_weight;
    auto record = [&](int row, double value) {
        if (!(value >= 0.0 && std::isfinite(value)))
            throw std::invalid_argument("Invalid PageRank row total");
        const double before = totals[row];
        if (std::memcmp(&before, &value, sizeof(value)) == 0) return;
        if (before == 0.0) {
            if (!upload.dangling_count)
                throw std::logic_error("PageRank dangling count underflow");
            --upload.dangling_count;
        }
        if (value == 0.0) ++upload.dangling_count;
        if (!packet) {
            totals.set(row, value);
            return;
        }
        packet->positions.push_back(row);
        packet->values.push_back(value);
    };
    if (exact_sums) {
        // Byte-valued differences and even a complete row's intermediate
        // sums fit into 40 bits under the int32 CSR bound. Group in any
        // order without changing the FP64 answer.
        std::vector<std::pair<int, int>> changes;
        changes.reserve(touched.size());
        const auto& delta = part.native_weight_patch;
        for (std::size_t i = 0; i < touched.size(); ++i) {
            int before = static_cast<int>(original.weights_float64[delta->positions[i]]);
            changes.emplace_back(touched[i], static_cast<int>(delta->values[i]) - before);
        }
        // A swap within a row must not detach an unchanged total column.
        if (!std::is_sorted(touched.begin(), touched.end()))
            std::sort(changes.begin(), changes.end());
        for (std::size_t i = 0; i < changes.size();) {
            int row = changes[i].first;
            std::int64_t difference = 0;
            do {
                difference += changes[i++].second;
            } while (i < changes.size() && changes[i].first == row);
            record(row, totals[row] + static_cast<double>(difference));
        }
    } else {
        for (const auto& edit : edits) record(edit.row, edit.total);
    }
    if (!packet || packet->positions.empty()) return;
    packet->base_sha256 = upload.total_digest;
    const auto copied = totals.apply(packet->positions, packet->values, allow_sparse);
    if (copied)
        upload.total_anchor = easygraph::egmgpu::sha256_vector(totals.view());
    std::uint64_t encoded = 0;
    upload.total_digest = totals.sparse()
        ? totals.overlay_identity<easygraph::egmgpu::Sha256>(upload.total_anchor, encoded)
        : upload.total_anchor;
    packet->target_sha256 = upload.total_digest;
    upload.total_patch = packet;
}

std::shared_ptr<PreparedPullState> patch_pull_state(
    const std::shared_ptr<MultiPartitionGraph>& graph, const PreparedPullState& parent,
    int colocated_device) {
    if (parent.preparation_method != "transpose" ||
        (parent.transpose_engine != "cpu" && parent.transpose_engine != "cusparse"))
        return {};
    const auto start = SteadyClock::now();
    const auto& parts = graph->partitions();
    const auto& original = parent.graph_owner->partitions();
    std::vector<std::shared_ptr<ExactWeightPatch>> packets(parts.size());
    std::vector<std::vector<int>> rows(parts.size());
    std::vector<std::vector<PageRankRowEdit>> edits(parts.size());
    std::size_t scaled_rows = parent.scaled_rows;
    bool exact_sums = parent.byte_sums && graph->certified_byte_weights();
    constexpr std::size_t tile = 32;
    std::size_t skew_limit = 0;
    for (std::size_t rank = 0; rank < parts.size(); ++rank) {
        const auto& part = parts[rank];
        if (!part.has_vertex_range || part.weight_type != PartitionWeightType::kFloat64 ||
            part.vertex_end - part.vertex_begin != part.owned_vertex_count ||
            part.offsets_sha256 != original[rank].offsets_sha256 ||
            part.indices_sha256 != original[rank].indices_sha256 ||
            part.local_to_global_sha256 != original[rank].local_to_global_sha256 ||
            part.owners_sha256 != original[rank].owners_sha256 ||
            part.device_id != original[rank].device_id) return {};
        const auto& delta = part.native_weight_patch;
        if (!delta) {
            if (part.weights_sha256 != original[rank].weights_sha256 &&
                !part.weights_float64.shares_with(original[rank].weights_float64)) return {};
            continue;
        }
        const auto changes = delta->positions.size();
        if (delta->base_weight_sha256 != original[rank].weights_sha256 ||
            delta->target_weight_sha256 != part.weights_sha256 ||
            changes != delta->values.size()) return {};
        // A single sender may need the extra tile only after row rescaling.
        if (changes == graph->native_commit_profile().changed_positions)
            skew_limit = std::min<std::uint64_t>(tile, graph->adjacency_count() / 256U);
        if (changes > std::max(part.indices.size() / 4U, skew_limit)) return {};
        if (exact_sums) exact_sums = easygraph::egmgpu::page_rank_byte_sums_safe(delta->values);
    }
    // Translate sparse absolute positions once. Do not build a reverse map
    // with one extra integer per edge just to apply a handful of updates.
    std::size_t row_bytes = 0;
    for (std::size_t sender = 0; sender < parts.size(); ++sender) {
        const auto& part = parts[sender];
        const auto& delta = part.native_weight_patch;
        if (!delta) continue;
        locate_patch_rows(part.offsets, delta->positions, rows[sender]);
        if (!exact_sums) {
            int previous = -1;
            for (int row : rows[sender]) {
                if (row != previous)
                    row_bytes += (part.offsets[row + 1] - part.offsets[row]) * sizeof(double);
                previous = row;
            }
        }
    }
    if (!exact_sums) {
        easygraph::egmgpu::host_partition_tasks(parts.size(), row_bytes, [&](std::size_t rank) {
            const auto& part = parts[rank];
            auto distinct = rows[rank];
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            edits[rank].reserve(distinct.size());
            for (int row : distinct)
                edits[rank].push_back(easygraph::egmgpu::page_rank_row_edit(
                    row, part.offsets[row], part.offsets[row + 1],
                    original[rank].weights_float64, part.weights_float64, parent.scaled_rows != 0));
        });
    }
    for (std::size_t sender = 0; sender < parts.size(); ++sender) {
        const auto& part = parts[sender];
        const auto& delta = part.native_weight_patch;
        if (!delta) continue;
        const auto& before = original[sender].weights_float64;
        const auto& after = part.weights_float64;
        const auto& changed = edits[sender];
        bool projected = false;
        for (const auto& edit : changed) {
            scaled_rows -= edit.before_shift != 0;
            scaled_rows += edit.after_shift != 0;
            projected |= edit.before_shift || edit.after_shift;
        }
        const auto limit = std::max(part.indices.size() / 4U, skew_limit);
        IncomingLookup lookups[tile];
        double previous[tile], replacement[tile];
        std::size_t length = 0, count = 0;
        auto flush = [&]() {
            bool active;
            do {
                active = false;
                for (std::size_t j = 0; j < length; ++j) active |= lookups[j].advance();
            } while (active);
            for (std::size_t j = 0; j < length; ++j) {
                const auto& search = lookups[j];
                const auto& upload = *search.upload;
                if (!search.found() || std::memcmp(&upload.weights[search.lo],
                        &previous[j], sizeof(double)) != 0) return false;
                auto& packet = packets[search.receiver];
                if (!packet) {
                    packet = std::make_shared<ExactWeightPatch>();
                    packet->base_sha256 = upload.weights_sha256;
                }
                packet->positions.push_back(search.lo);
                packet->values.push_back(replacement[j]);
            }
            length = 0;
            return true;
        };
        auto append = [&](int source, int edge, double old_value, double new_value) {
            if (std::memcmp(&old_value, &new_value, sizeof(double)) == 0) return true;
            if (++count > limit) return false;
            const int dst = part.indices[edge];
            const int receiver = part.owners[dst];
            const auto dest = part.local_to_global[dst];
            const auto& owner = parts[receiver];
            if (dest < owner.vertex_begin || dest >= owner.vertex_end) return false;
            const auto& upload = parent.uploads[receiver];
            const auto row = static_cast<std::size_t>(dest - owner.vertex_begin);
            const int end = upload.offsets[row + 1U];
            lookups[length] = {&parent.geometry->partitions[receiver], &upload,
                               receiver, upload.offsets[row], end, end,
                               {static_cast<int>(sender), part.local_to_global[source]}};
            previous[length] = old_value;
            replacement[length++] = new_value;
            return length != tile || flush();
        };
        for (std::size_t i = 0; i < delta->positions.size(); ++i) {
            const int row = rows[sender][i], edge = delta->positions[i];
            int shift = 0;
            if (projected) {
                const auto edit = std::lower_bound(changed.begin(), changed.end(), row,
                    [](const PageRankRowEdit& e, int r) { return e.row < r; });
                if (edit->before_shift != edit->after_shift) continue;
                shift = edit->after_shift;
            }
            if (!append(row, edge, page_rank_weight(before[edge], shift),
                        page_rank_weight(delta->values[i], shift))) return {};
        }
        // A new exponent also changes unedited arcs to other receivers.
        if (projected) for (const auto& edit : changed) {
            if (edit.before_shift == edit.after_shift) continue;
            for (int i = part.offsets[edit.row]; i < part.offsets[edit.row + 1]; ++i)
                if (!append(edit.row, i, page_rank_weight(before[i], edit.before_shift),
                            page_rank_weight(after[i], edit.after_shift))) return {};
        }
        if (length && !flush()) return {};
    }
    auto next = std::make_shared<PreparedPullState>();
    const auto mapped = SteadyClock::now();
    next->graph_owner = graph;
    next->host_transpose_method = "exact_weight_patch";
    next->preparation_method = parent.preparation_method;
    next->host_weight_storage = parent.host_weight_storage;
    next->device_metadata_policy = parent.device_metadata_policy;
    next->host_transpose_policy = parent.host_transpose_policy;
    next->transpose_request = parent.transpose_request;
    next->transpose_reason = "exact_weight_patch";
    next->transpose_engine = parent.transpose_engine;
    next->host_incoming_weight_bytes = parent.host_incoming_weight_bytes;
    next->geometry = parent.geometry;
    next->scaled_rows = scaled_rows;
    next->byte_sums = exact_sums;
    next->uploads = parent.uploads;
    next->weight_blocks = parent.weight_blocks;
    if (exact_sums) {
        for (const auto& row : rows) next->exact_sum_edits += row.size();
    }
    const auto cloned = SteadyClock::now();
    std::vector<unsigned char> dangling(parts.size(), 0);
    std::vector<std::uint64_t> detached(parts.size(), 0);
    const char* option = std::getenv("EGGPU_PAGERANK_SPARSE_HOST");
    const std::string sparse_policy = option ? option : "1";
    if (sparse_policy != "0" && sparse_policy != "1")
        throw std::invalid_argument("EGGPU_PAGERANK_SPARSE_HOST must be 0 or 1");
    next->upload_workers = easygraph::egmgpu::host_partition_tasks(
        parts.size(), next->host_incoming_weight_bytes, [&](std::size_t rank) {
        auto& upload = next->uploads[rank];
        set_pull_identity(upload, *graph);
        if (scaled_rows) upload.view_signature += ":pr-row-scale-v1";
        if (parent.transpose_engine == "cusparse") upload.view_signature += ":cusparse-transpose-v11";
        if (colocated_device >= 0) upload.view_signature += ":serial-colocated";
        const auto& part = parts[rank];
        enable_row_versions(upload, *graph);
        patch_outgoing_totals(upload, part, original[rank], rows[rank], edits[rank],
                              exact_sums, sparse_policy == "1");
        dangling[rank] = upload.dangling_count != 0;
        auto& packet = packets[rank];
        upload.native_weight_patch = packet;  // Drop any previous version's packet.
        auto& index = next->weight_blocks.at(rank);
        index.mark_reuse();
        if (!packet) return;
        detached[rank] = upload.weights.apply(
            packet->positions, packet->values, sparse_policy == "1");
        upload.weights_sha256 = index.enabled() ?
            index.refresh_committed(upload.weights, packet->positions,
                                    graph->native_commit_profile().overlay_requested) :
            upload.weights.sha256<easygraph::egmgpu::Sha256>();
        packet->target_sha256 = upload.weights_sha256;
    });
    next->has_dangling = std::find(dangling.begin(), dangling.end(), 1) != dangling.end();
    for (std::size_t rank = 0; rank < parts.size(); ++rank) {
        const auto& upload = next->uploads[rank];
        const auto& previous = parent.uploads[rank];
        if (upload.offsets.shares_with(previous.offsets))
            next->shared_csr_payload += upload.offsets.payload_bytes();
        if (upload.indices.shares_with(previous.indices))
            next->shared_csr_payload += upload.indices.payload_bytes();
        if (upload.halo_source_local.shares_with(previous.halo_source_local))
            next->shared_halo_payload += upload.halo_source_local.payload_bytes();
        if (upload.halo_destination_local.shares_with(previous.halo_destination_local))
            next->shared_halo_payload += upload.halo_destination_local.payload_bytes();
        next->detached_weights_payload += detached[rank];
    }
    next->incoming_view_seconds = elapsed_seconds(start, mapped);
    next->halo_plan_seconds = elapsed_seconds(mapped, cloned);
    next->upload_plan_seconds = elapsed_seconds(cloned, SteadyClock::now());
    return next;
}
