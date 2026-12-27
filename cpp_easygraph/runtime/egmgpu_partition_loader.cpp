#include "egmgpu_partition_loader.h"
#include "host_index_validation.h"
#include "egmgpu_sha256.h"
#include "egmgpu_host_weights.h"
#include "egmgpu_verified_stream.h"
#include "egmgpu_host_partitions.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>

namespace easygraph {
namespace egmgpu {
namespace {

typedef std::chrono::steady_clock ImportClock;

double elapsed(const ImportClock::time_point& start) {
    return std::chrono::duration<double>(ImportClock::now() - start).count();
}

const std::uint64_t kMaxLocalEntries = (std::uint64_t(1) << 31) - 1;
const std::uint64_t kMaxLocalVertices = std::uint64_t(1) << 31;

bool host_is_little_endian() {
    const std::uint16_t value = 1;
    return *reinterpret_cast<const unsigned char*>(&value) == 1;
}

bool is_sha256(const std::string& value) {
    return value.size() == 64 &&
           value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

template <typename T>
T byte_swap(T value) {
    unsigned char input[sizeof(T)];
    unsigned char output[sizeof(T)];
    std::memcpy(input, &value, sizeof(T));
    for (std::size_t index = 0; index < sizeof(T); ++index) {
        output[index] = input[sizeof(T) - 1 - index];
    }
    std::memcpy(&value, output, sizeof(T));
    return value;
}

std::size_t checked_size(std::uint64_t count, std::size_t item_size,
                         const std::string& context) {
    const std::uint64_t maximum =
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    if (item_size == 0 || count > maximum / item_size) {
        throw std::overflow_error(context + " does not fit host address space");
    }
    return static_cast<std::size_t>(count);
}

template <typename T>
std::vector<T> read_array(const std::string& path, std::uint64_t count,
                          const std::string& expected_sha256,
                          const std::string& context, bool verify_sha256,
                          PartitionImportProfile* partition_profile,
                          std::size_t session_ranks, bool byte_weights = false,
                          int (*certify)(const T*, std::size_t, const char*) = nullptr,
                          std::vector<std::uint8_t>* packed = nullptr) {
    partition_profile->arrays.emplace_back();
    ArrayImportProfile& profile = partition_profile->arrays.back();
    profile.partition_id = partition_profile->partition_id;
    profile.name = context;
    profile.path = path;
    profile.count = count;
    profile.item_bytes = sizeof(T);
    const ImportClock::time_point total_start = ImportClock::now();
    ImportClock::time_point phase_start = total_start;
    if (!is_sha256(expected_sha256)) {
        throw std::invalid_argument(context + " has an invalid expected SHA-256");
    }
    const std::size_t host_count = checked_size(count, sizeof(T), context);
    std::ifstream stream(path.c_str(), std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open " + context + ": " + path);
    }
    const std::streamoff observed = stream.tellg();
    const std::uint64_t expected = count * static_cast<std::uint64_t>(sizeof(T));
    const auto stored = byte_weights ? count : expected;
    if (byte_weights && (!std::is_same<T, double>::value || sizeof(T) != 8 ||
                         !std::numeric_limits<double>::is_iec559)) {
        throw std::invalid_argument("Byte storage requires binary64 weights");
    }
    if (observed < 0 || static_cast<std::uint64_t>(observed) != stored) {
        throw std::runtime_error(context + " byte size changed after validation");
    }
    stream.seekg(0, std::ios::beg);
    profile.open_size_seconds = elapsed(phase_start);
    phase_start = ImportClock::now();
    std::vector<T> values;
    bool checked = false;
    if (byte_weights || (session_ranks && verify_sha256 && expected >= (8U << 20))) {
        // Honor both thread limits across partitions and within each one.
        const auto slots = host_partition_width(8, expected);
        const bool parallel = session_ranks && expected >= (32U << 20)
            && session_ranks <= slots / 2;
        VerifiedReadTimes t;
        if (packed && certify && verify_sha256 && host_count >= (1U << 20) &&
            host_is_little_endian() && std::is_same<T, double>::value && sizeof(T) == 8 &&
            std::numeric_limits<double>::is_iec559 && (byte_weights || Sha256::accelerated())) {
            read_weight_stream(stream, host_count, byte_weights, expected_sha256,
                               context, t, values, *packed, certify, parallel);
            partition_profile->max_u8 = t.max_u8;
            checked = true;
        } else if (byte_weights) {
            values = read_verified<T, std::uint8_t>(
                stream, host_count, parallel, expected_sha256, context, t,
                verify_sha256, !host_is_little_endian());
            partition_profile->max_u8 = t.max_u8;
        } else {
            // Check the exact imported bytes while the digest worker is
            // busy. Big-endian hosts need the post-swap scan below.
            const auto scan = parallel && host_is_little_endian() ? certify : nullptr;
            values = read_verified<T>(stream, host_count, parallel, expected_sha256,
                                      context, t, true, false, scan);
            if (scan) {
                checked = true;
                partition_profile->max_u8 = t.max_u8;
            }
        }
        profile.streamed = true;
        profile.parallel_sha256 = t.parallel;
        profile.hash_work_seconds = t.worker_time;
        profile.allocation_seconds = t.reserve;
        profile.read_seconds = t.read;
        profile.sha256_seconds = t.digest;
        profile.bytes_read = stored;
        profile.bytes_hashed = verify_sha256 ? expected : 0;
    } else {
        values.resize(host_count);
        profile.allocation_seconds = elapsed(phase_start);
        phase_start = ImportClock::now();
        if (expected != 0) {
            stream.read(reinterpret_cast<char*>(&values[0]),
                        static_cast<std::streamsize>(expected));
            if (!stream || static_cast<std::uint64_t>(stream.gcount()) != expected) {
                throw std::runtime_error("short read from " + context);
            }
        }
        profile.read_seconds = elapsed(phase_start);
        profile.bytes_read = expected;
        if (verify_sha256) {
            phase_start = ImportClock::now();
            Sha256 digest;
            if (expected != 0) {
                digest.update(reinterpret_cast<const unsigned char*>(&values[0]),
                              static_cast<std::size_t>(expected));
            }
            if (digest.final_hex() != expected_sha256) {
                throw std::runtime_error(context + " SHA-256 changed after validation");
            }
            profile.sha256_seconds = elapsed(phase_start);
            profile.bytes_hashed = expected;
        }
    }
    phase_start = ImportClock::now();
    if (!host_is_little_endian()) {
        profile.bytes_swapped = expected;
        for (std::size_t index = 0; index < values.size(); ++index) {
            values[index] = byte_swap(values[index]);
        }
    }
    profile.endian_seconds = elapsed(phase_start);
    phase_start = ImportClock::now();
    stream.close();
    profile.close_seconds = elapsed(phase_start);
    profile.total_seconds = elapsed(total_start);
    if (certify && !checked && !byte_weights) {
        phase_start = ImportClock::now();
        partition_profile->max_u8 = certify(
            values.data(), values.size(), "Weights must be finite nonnegative f64");
        partition_profile->structural_seconds += elapsed(phase_start);
    }
    return values;
}

void validate_orientation(const MultiPartitionLoadSpec& spec) {
    const bool directed_orientation =
        spec.view_orientation == "outgoing" ||
        spec.view_orientation == "incoming";
    if (!directed_orientation && spec.view_orientation != "undirected") {
        throw std::invalid_argument("unsupported graph-view orientation");
    }
    if (spec.directed != directed_orientation) {
        throw std::invalid_argument(
            "graph directedness disagrees with graph-view orientation");
    }
    if (!spec.weighted && !spec.weight_key.empty()) {
        throw std::invalid_argument("unweighted graph view has a weight key");
    }
    if (!is_sha256(spec.view_signature) ||
        !is_sha256(spec.topology_signature)) {
        throw std::invalid_argument("graph and view signatures must be SHA-256");
    }
    if ((spec.weighted && !is_sha256(spec.weight_signature)) ||
        (!spec.weighted && !spec.weight_signature.empty())) {
        throw std::invalid_argument(
            "weight signature is inconsistent with graph weightedness");
    }
}

PartitionCSR load_partition(const PartitionLoadSpec& spec,
                            std::size_t partition_count, bool graph_weighted,
                            bool verify_sha256, PartitionImportProfile* profile,
                            bool session_admission) {
    const ImportClock::time_point total_start = ImportClock::now();
    profile->partition_id = spec.partition_id;
    profile->arrays.reserve(6);
    if (spec.partition_id < 0 || spec.device_id < 0) {
        throw std::invalid_argument("partition and device IDs must be nonnegative");
    }
    if (spec.owned_vertex_count == 0 &&
        (spec.halo_vertex_count != 0 || spec.adjacency_count != 0 ||
         spec.cut_edge_count != 0)) {
        throw std::invalid_argument(
            "an empty partition must have zero halo, adjacency, and cut-edge counts");
    }
    if (spec.adjacency_count > kMaxLocalEntries) {
        throw std::invalid_argument("partition adjacency count exceeds int32 CSR");
    }
    if (spec.owned_vertex_count > kMaxLocalVertices ||
        spec.halo_vertex_count >
            kMaxLocalVertices - spec.owned_vertex_count) {
        throw std::invalid_argument("partition local vertex count exceeds int32 IDs");
    }
    if (spec.cut_edge_count > spec.adjacency_count) {
        throw std::invalid_argument("partition cut-edge count exceeds adjacency count");
    }
    if (spec.has_vertex_range &&
        spec.vertex_end - spec.vertex_begin != spec.owned_vertex_count) {
        throw std::invalid_argument("partition range size is inconsistent");
    }

    PartitionCSR result;
    result.partition_id = spec.partition_id;
    result.device_id = spec.device_id;
    result.owned_vertex_count = spec.owned_vertex_count;
    result.halo_vertex_count = spec.halo_vertex_count;
    result.adjacency_count = spec.adjacency_count;
    result.cut_edge_count = spec.cut_edge_count;
    result.ownership_encoding = spec.ownership_encoding;
    result.has_vertex_range = spec.has_vertex_range;
    result.vertex_begin = spec.vertex_begin;
    result.vertex_end = spec.vertex_end;
    profile->metadata_seconds = elapsed(total_start);
    const auto session_ranks = session_admission ? partition_count : 0;
    result.offsets = read_array<std::int32_t>(
        spec.offsets_path, spec.owned_vertex_count + 1, spec.offsets_sha256,
        "partition offsets", verify_sha256, profile, session_ranks);
    result.offsets_sha256 = spec.offsets_sha256;
    result.indices = read_array<std::int32_t>(
        spec.indices_path, spec.adjacency_count, spec.indices_sha256,
        "partition indices", verify_sha256, profile, session_ranks);
    result.indices_sha256 = spec.indices_sha256;
    const std::uint64_t local_count =
        spec.owned_vertex_count + spec.halo_vertex_count;
    result.local_to_global = read_array<std::uint64_t>(
        spec.local_to_global_path, local_count, spec.local_to_global_sha256,
        "partition local-to-global map", verify_sha256, profile, session_ranks);
    result.local_to_global_sha256 = spec.local_to_global_sha256;
    result.owners = read_array<std::int32_t>(
        spec.owners_path, local_count, spec.owners_sha256, "partition owner map", verify_sha256, profile, session_ranks);
    result.owners_sha256 = spec.owners_sha256;
    if (spec.ownership_encoding == "explicit") {
        result.owned_global_ids = read_array<std::uint64_t>(
            spec.owned_global_ids_path, spec.owned_vertex_count,
            spec.owned_global_ids_sha256, "partition explicit owner IDs", verify_sha256, profile, session_ranks);
        result.owned_global_ids_sha256 = spec.owned_global_ids_sha256;
    } else if (spec.ownership_encoding != "range") {
        throw std::invalid_argument("partition has an unsupported ownership encoding");
    }
    result.weight_type = spec.weight_type;
    result.weights_sha256 = spec.weights_sha256;
    if (spec.weight_type == PartitionWeightType::kNone &&
        (!spec.weights_path.empty() || !spec.weights_sha256.empty())) {
        throw std::invalid_argument(
            "unweighted partition carries stale weight-array metadata");
    }
    if (spec.weight_type == PartitionWeightType::kFloat32) {
        if (session_admission)
            throw std::invalid_argument("Unsupported manifest dtype for session weights");
        result.weights_float32 = read_array<float>(
            spec.weights_path, spec.adjacency_count, spec.weights_sha256,
            "partition float32 weights", verify_sha256, profile, session_ranks);
        const ImportClock::time_point weights_start = ImportClock::now();
        for (float weight : result.weights_float32) {
            if (!std::isfinite(weight)) {
                throw std::invalid_argument("partition weights must be finite");
            }
        }
        profile->structural_seconds += elapsed(weights_start);
    } else if (spec.weight_type == PartitionWeightType::kFloat64) {
        std::vector<std::uint8_t> packed;
        result.weights_float64 = read_array<double>(
            spec.weights_path, spec.adjacency_count, spec.weights_sha256,
            "partition float64 weights", verify_sha256, profile, session_ranks,
            spec.byte_weights, session_admission ? certify_host_weights : nullptr, &packed);
        if (!packed.empty()) result.weights_float64 = WeightColumn::from_bytes(std::move(packed));
        // Byte storage and session weights were certified in read_array.
        if (!spec.byte_weights && !session_admission) {
            const ImportClock::time_point weights_start = ImportClock::now();
            for (const double weight : result.weights_float64.view()) {
                if (!std::isfinite(weight))
                    throw std::invalid_argument("partition weights must be finite");
            }
            profile->structural_seconds += elapsed(weights_start);
        }
    } else if (graph_weighted) {
        throw std::invalid_argument("weighted graph partition has no weight array");
    }
    const ImportClock::time_point structural_start = ImportClock::now();
    if (!graph_weighted && spec.weight_type != PartitionWeightType::kNone) {
        throw std::invalid_argument("unweighted graph partition declares weights");
    }

    if (result.offsets.empty() || result.offsets[0] != 0) {
        throw std::invalid_argument("partition offsets must start at zero");
    }
    for (std::size_t index = 1; index < result.offsets.size(); ++index) {
        if (result.offsets[index] < result.offsets[index - 1]) {
            throw std::invalid_argument("partition offsets must be monotone");
        }
    }
    if (static_cast<std::uint64_t>(result.offsets.back()) !=
        result.adjacency_count) {
        throw std::invalid_argument("partition final offset is inconsistent");
    }
    const auto cuts = HostIndexValidation::count_cuts(
        result.indices, result.owned_vertex_count, local_count,
        "partition local index is out of range");
    if (cuts != result.cut_edge_count) {
        throw std::invalid_argument("partition cut-edge count disagrees with CSR indices");
    }
    for (std::size_t index = 0; index < result.owners.size(); ++index) {
        if (result.owners[index] < 0 ||
            static_cast<std::size_t>(result.owners[index]) >= partition_count) {
            throw std::invalid_argument("partition owner ID is out of range");
        }
        if (index < spec.owned_vertex_count &&
            result.owners[index] != spec.partition_id) {
            throw std::invalid_argument("owned vertex names a different owner");
        }
    }
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(spec.owned_vertex_count); ++index) {
        const std::uint64_t expected_global =
            spec.ownership_encoding == "range"
                ? spec.vertex_begin + static_cast<std::uint64_t>(index)
                : result.owned_global_ids[index];
        if (result.local_to_global[index] != expected_global) {
            throw std::invalid_argument(
                "partition owned prefix disagrees with ownership metadata");
        }
        if (index != 0 && spec.ownership_encoding == "explicit" &&
            result.owned_global_ids[index] <= result.owned_global_ids[index - 1]) {
            throw std::invalid_argument(
                "explicit partition owner IDs must be strictly increasing");
        }
    }
    profile->structural_seconds += elapsed(structural_start);
    profile->total_seconds = elapsed(total_start);
    return result;
}

// Called after all positions have been checked against their partition.
// Neither path changes packet order. Eight bytes of scratch per update
// suffice even when a whole graph is much larger than the edit batch.
bool distinct_positions(const std::vector<PartitionCSR>& parts,
                        const std::vector<AbsoluteWeightSet>& edits) {
    constexpr auto maximum = std::numeric_limits<std::uint32_t>::max();
    if (edits.size() >= 64 && edits.size() <= maximum / 2 && parts.size() <= 64) {
        std::uint32_t starts[64];
        std::uint64_t total = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            starts[i] = static_cast<std::uint32_t>(total);
            if (parts[i].adjacency_count > maximum - total) {
                total = std::uint64_t(maximum) + 1;
                break;
            }
            total += parts[i].adjacency_count;
        }
        if (total <= maximum) {
            // A dense batch can mark one bit per arc within the same bound.
            const auto words = (total + 63) / 64;
            if (words <= edits.size()) {
                std::vector<std::uint64_t> bits(words, 0);
                for (const auto& change : edits) {
                    const auto key = starts[change.partition_id] +
                                     static_cast<std::uint32_t>(change.position);
                    auto& word = bits[key >> 6];
                    const auto bit = std::uint64_t(1) << (key & 63);
                    if (word & bit) return false;
                    word |= bit;
                }
                return true;
            }
            // For sparse batches, store a complete key and compare it on
            // every collision. Zero is empty, so valid keys are 1..total.
            const auto size = static_cast<std::uint32_t>(2 * edits.size());
            std::vector<std::uint32_t> table(size, 0);
            bool crowded = false;
            for (const auto& change : edits) {
                const auto key = starts[change.partition_id] +
                                 static_cast<std::uint32_t>(change.position) + 1u;
                const auto mixed = std::uint32_t(key * 2654435769u);
                auto slot = static_cast<std::uint32_t>((std::uint64_t(mixed) * size) >> 32);
                unsigned probes = 0;
                while (table[slot] && table[slot] != key) {
                    if (++probes > 64) {
                        crowded = true;
                        break;
                    }
                    if (++slot == size) slot = 0;
                }
                if (crowded) break;
                if (table[slot]) return false;
                table[slot] = key;
            }
            if (!crowded) return true;
        }
    }
    // Small batches, very large layouts or long probe runs.
    std::vector<std::uint64_t> keys;
    keys.reserve(edits.size());
    for (const auto& change : edits)
        keys.push_back((std::uint64_t(change.partition_id) << 32) |
                       std::uint64_t(change.position));
    std::sort(keys.begin(), keys.end());
    return std::adjacent_find(keys.begin(), keys.end()) == keys.end();
}

}  // namespace

PartitionLoadSpec::PartitionLoadSpec()
    : partition_id(-1),
      device_id(-1),
      owned_vertex_count(0),
      halo_vertex_count(0),
      adjacency_count(0),
      cut_edge_count(0),
      has_vertex_range(false),
      vertex_begin(0),
      vertex_end(0),
      weight_type(PartitionWeightType::kNone) {}

MultiPartitionLoadSpec::MultiPartitionLoadSpec()
    : manifest_validated(false),
      import_policy("full"),
      generation(0),
      directed(false),
      weighted(false),
      vertex_count(0),
      edge_count(0),
      adjacency_count(0) {}

std::uint64_t PartitionCSR::local_vertex_count() const {
    return owned_vertex_count + halo_vertex_count;
}

bool PartitionCSR::weighted() const {
    return weight_type != PartitionWeightType::kNone;
}

MultiPartitionGraph::MultiPartitionGraph(const MultiPartitionLoadSpec& spec)
    : graph_id_(spec.graph_id),
      generation_(spec.generation),
      directed_(spec.directed),
      weighted_(spec.weighted),
      view_orientation_(spec.view_orientation),
      weight_key_(spec.weight_key),
      view_signature_(spec.view_signature),
      topology_signature_(spec.topology_signature),
      weight_signature_(spec.weight_signature),
      vertex_count_(spec.vertex_count),
      edge_count_(spec.edge_count),
      adjacency_count_(spec.adjacency_count),
      ownership_encoding_(spec.ownership_encoding) {
    const ImportClock::time_point native_start = ImportClock::now();
    const ImportClock::time_point metadata_start = native_start;
    if (spec.import_policy != "full" && spec.import_policy != "structural") {
        throw std::invalid_argument("import_policy must be full or structural");
    }
    import_profile_.policy = spec.import_policy;
    import_profile_.manifest_metadata_seconds = spec.manifest_metadata_seconds;
    import_profile_.manifest_projection_seconds = spec.manifest_projection_seconds;
    import_profile_.partitions.resize(spec.partitions.size());
    const bool verify_sha256 = spec.import_policy == "full";
    if (spec.session_admission && !verify_sha256)
        throw std::invalid_argument("Native session inputs require full verification");
    if (!spec.manifest_validated) {
        throw std::invalid_argument(
            "native partition loader requires a validated manifest");
    }
    if (graph_id_.empty()) {
        throw std::invalid_argument("graph ID must be nonempty");
    }
    if (edge_count_ > adjacency_count_) {
        throw std::invalid_argument("edge count exceeds materialized adjacency count");
    }
    if (spec.partitions.empty()) {
        throw std::invalid_argument("at least one partition is required");
    }
    if (ownership_encoding_ != "range" && ownership_encoding_ != "explicit") {
        throw std::invalid_argument("unsupported ownership encoding");
    }
    validate_orientation(spec);

    std::uint64_t owned_total = 0;
    std::uint64_t adjacency_total = 0;
    std::set<std::int32_t> devices;
    std::uint64_t expected_range_begin = 0;
    partitions_.reserve(spec.partitions.size());
    import_profile_.global_metadata_seconds = elapsed(metadata_start);
    for (std::size_t index = 0; index < spec.partitions.size(); ++index) {
        ImportClock::time_point counts_start = ImportClock::now();
        const PartitionLoadSpec& partition_spec = spec.partitions[index];
        if (partition_spec.partition_id != static_cast<std::int32_t>(index)) {
            throw std::invalid_argument("partition IDs must be contiguous from zero");
        }
        if (!devices.insert(partition_spec.device_id).second) {
            throw std::invalid_argument("each partition must target a distinct device");
        }
        if (partition_spec.ownership_encoding != ownership_encoding_) {
            throw std::invalid_argument(
                "partition ownership encoding disagrees with the manifest");
        }
        if (ownership_encoding_ == "range") {
            if (!partition_spec.has_vertex_range ||
                partition_spec.vertex_begin != expected_range_begin) {
                throw std::invalid_argument("range partitions do not form a cover");
            }
            expected_range_begin = partition_spec.vertex_end;
        }
        import_profile_.global_counts_seconds += elapsed(counts_start);
    }
    // Independent imports may overlap only for verified session admissions.
    // Keep direct/diagnostic import ordering intact. No partially loaded
    // partition can escape the constructor if any reader rejects its bytes.
    const auto read_begin = ImportClock::now();
    partitions_.resize(spec.partitions.size());
    import_profile_.partition_workers = host_partition_tasks(
        spec.partitions.size(), spec.session_admission && adjacency_count_ >= (1U << 19)
            ? (4U << 20) : 0U, [&](std::size_t index) {
            partitions_[index] = load_partition(
                spec.partitions[index], spec.partitions.size(), weighted_, verify_sha256,
                &import_profile_.partitions[index], spec.session_admission);
        });
    import_profile_.partitions_wall_seconds = elapsed(read_begin);
    certified_max_u8_ = spec.session_admission && weighted_ ? 0 : -1;
    for (std::size_t index = 0; index < partitions_.size(); ++index) {
        const auto counts_start = ImportClock::now();
        const auto& partition = partitions_[index];
        const auto maximum = import_profile_.partitions[index].max_u8;
        if (certified_max_u8_ >= 0)
            certified_max_u8_ = maximum < 0 ? -1 : std::max(certified_max_u8_, maximum);
        if (partition.owned_vertex_count > vertex_count_ - owned_total ||
            partition.adjacency_count > adjacency_count_ - adjacency_total) {
            throw std::invalid_argument("partition counts exceed global counts");
        }
        owned_total += partition.owned_vertex_count;
        adjacency_total += partition.adjacency_count;
        import_profile_.global_counts_seconds += elapsed(counts_start);
    }
    const ImportClock::time_point cover_start = ImportClock::now();
    if (owned_total != vertex_count_ || adjacency_total != adjacency_count_) {
        throw std::invalid_argument("partition counts do not match global counts");
    }
    if (ownership_encoding_ == "range" && expected_range_begin != vertex_count_) {
        throw std::invalid_argument("range partitions do not cover all vertices");
    }

    if (ownership_encoding_ == "explicit") {
        typedef std::pair<std::uint64_t, std::size_t> OwnedCursor;
        std::priority_queue<OwnedCursor, std::vector<OwnedCursor>,
                            std::greater<OwnedCursor> > queue;
        std::vector<std::size_t> positions(partitions_.size(), 0);
        for (std::size_t partition = 0; partition < partitions_.size(); ++partition) {
            if (!partitions_[partition].owned_global_ids.empty()) {
                queue.push(OwnedCursor(
                    partitions_[partition].owned_global_ids[0], partition));
            }
        }
        std::uint64_t expected_global = 0;
        while (!queue.empty()) {
            const OwnedCursor current = queue.top();
            queue.pop();
            if (current.first != expected_global) {
                throw std::invalid_argument(
                    "explicit ownership does not exactly cover global vertices");
            }
            ++expected_global;
            const std::size_t partition = current.second;
            ++positions[partition];
            if (positions[partition] <
                partitions_[partition].owned_global_ids.size()) {
                queue.push(OwnedCursor(
                    partitions_[partition].owned_global_ids[positions[partition]],
                    partition));
            }
        }
        if (expected_global != vertex_count_) {
            throw std::invalid_argument(
                "explicit ownership does not cover every global vertex");
        }
    }

    import_profile_.global_cover_seconds = elapsed(cover_start);
    const ImportClock::time_point halo_start = ImportClock::now();
    for (std::size_t partition_index = 0;
         partition_index < partitions_.size(); ++partition_index) {
        const PartitionCSR& partition = partitions_[partition_index];
        std::uint64_t previous_halo = 0;
        bool have_halo = false;
        for (std::size_t local_id = 0;
             local_id < partition.local_to_global.size(); ++local_id) {
            const std::uint64_t global_id = partition.local_to_global[local_id];
            if (global_id >= vertex_count_) {
                throw std::invalid_argument(
                    "partition local-to-global ID exceeds the graph domain");
            }
            // load_partition already checked the owned prefix and its rank;
            // the disjoint cover above establishes its unique global owner.
            if (local_id < partition.owned_vertex_count) continue;
            // A halo only needs membership in its declared owner. Disjointness
            // makes searching every other partition redundant.
            const std::int32_t actual_owner = partition.owners[local_id];
            const PartitionCSR& owner = partitions_[static_cast<std::size_t>(actual_owner)];
            const bool member = ownership_encoding_ == "range"
                ? owner.vertex_begin <= global_id && global_id < owner.vertex_end
                : std::binary_search(owner.owned_global_ids.begin(),
                                     owner.owned_global_ids.end(), global_id);
            if (!member) {
                throw std::invalid_argument(
                    "partition owner map disagrees with global ownership");
            }
            if (local_id >= partition.owned_vertex_count) {
                if (actual_owner == partition.partition_id ||
                    (have_halo && global_id <= previous_halo)) {
                    throw std::invalid_argument(
                        "partition halo must be remote and strictly increasing");
                }
                previous_halo = global_id;
                have_halo = true;
            }
        }
    }
    import_profile_.global_halo_seconds = elapsed(halo_start);
    import_profile_.native_total_seconds = elapsed(native_start);
}

const std::string& MultiPartitionGraph::graph_id() const { return graph_id_; }
std::uint64_t MultiPartitionGraph::generation() const { return generation_; }
bool MultiPartitionGraph::directed() const { return directed_; }
bool MultiPartitionGraph::weighted() const { return weighted_; }
const std::string& MultiPartitionGraph::view_orientation() const {
    return view_orientation_;
}
const std::string& MultiPartitionGraph::weight_key() const { return weight_key_; }
const std::string& MultiPartitionGraph::view_signature() const {
    return view_signature_;
}
const std::string& MultiPartitionGraph::topology_signature() const {
    return topology_signature_;
}
const std::string& MultiPartitionGraph::weight_signature() const {
    return weight_signature_;
}
std::uint64_t MultiPartitionGraph::vertex_count() const { return vertex_count_; }
std::uint64_t MultiPartitionGraph::edge_count() const { return edge_count_; }
std::uint64_t MultiPartitionGraph::adjacency_count() const {
    return adjacency_count_;
}
const std::string& MultiPartitionGraph::ownership_encoding() const {
    return ownership_encoding_;
}
const std::vector<PartitionCSR>& MultiPartitionGraph::partitions() const {
    return partitions_;
}

const GraphImportProfile& MultiPartitionGraph::import_profile() const {
    return import_profile_;
}

const NativeWeightCommitProfile& MultiPartitionGraph::native_commit_profile() const {
    return native_commit_profile_;
}

const std::string& MultiPartitionGraph::snapshot_origin() const {
    return snapshot_origin_;
}

std::shared_ptr<MultiPartitionGraph> MultiPartitionGraph::commit_absolute_weights(
    const std::shared_ptr<MultiPartitionGraph>& base,
    const std::string& new_id, const std::vector<AbsoluteWeightSet>& updates,
    const std::function<std::pair<std::string, std::string>(const MultiPartitionGraph&)>& signer,
    const std::function<std::string(const std::shared_ptr<MultiPartitionGraph>&,
                                    const unsigned char*, std::size_t)>& payload_hasher,
    const std::function<std::string(const WeightColumn&)>& sparse_hasher,
    bool overlay_identity) {
    const auto begin = ImportClock::now();
    if (!base || !base->weighted_ || !signer)
        throw std::invalid_argument("memory commit requires a registered weighted base and internal signer");
    if (new_id.empty() || new_id == base->graph_id_ || new_id.find('\0') != std::string::npos)
        throw std::invalid_argument("memory commit requires a distinct nonempty graph ID");
    if (base->generation_ == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("snapshot generation overflow");
    if (!host_is_little_endian() || sizeof(double) != 8 || !std::numeric_limits<double>::is_iec559)
        throw std::invalid_argument("memory commit currently requires little-endian IEEE f64");
    for (std::size_t rank = 0; rank < base->partitions_.size(); ++rank) {
        const auto& part = base->partitions_[rank];
        if (part.partition_id != static_cast<std::int32_t>(rank) ||
            part.weight_type != PartitionWeightType::kFloat64 ||
            part.weights_float64.size() != part.adjacency_count)
            throw std::invalid_argument("memory commit preserves f64 partition geometry only");
    }
    bool increasing = true;
    std::uint64_t previous = 0;
    int maximum = base->certified_max_u8_;
    for (const auto& update : updates) {
        if (update.partition_id < 0 || static_cast<std::size_t>(update.partition_id) >= base->partitions_.size() ||
            update.position < 0 || static_cast<std::uint64_t>(update.position) >= base->partitions_[update.partition_id].adjacency_count ||
            update.position > std::numeric_limits<int>::max())
            throw std::invalid_argument("memory commit position outside partition");
        // Validate even after losing the certificate. DAZ can make either
        // sign of a subnormal compare equal to zero.
        const int high = certify_host_weights(
            &update.value, 1, "memory commit requires finite nonnegative f64 values");
        if (maximum >= 0)
            maximum = high < 0 ? -1 : std::max(maximum, high);
        const auto key = (std::uint64_t(update.partition_id) << 32) +
                         std::uint64_t(update.position) + 1;
        increasing &= key > previous;
        previous = key;
    }
    if (!increasing && !distinct_positions(base->partitions_, updates))
        throw std::invalid_argument("duplicate absolute-set position");
    const double validation_seconds = elapsed(begin);
    const char* policy=std::getenv("EGGPU_HOST_SNAPSHOT_STORAGE");
    // Immutable arrays detach only on the first write. Share topology and
    // unchanged payloads across versions unless explicitly benchmarking deep copies.
    const std::string storage_policy=policy?policy:"shared";
    if(storage_policy!="deep" && storage_policy!="shared")
        throw std::invalid_argument("EGGPU_HOST_SNAPSHOT_STORAGE requires deep or shared");
    const bool shared=storage_policy=="shared";
    auto phase = ImportClock::now();
    // Copy metadata and immutable array handles; no whole-parent graph chain.
    auto target = std::make_shared<MultiPartitionGraph>(*base);
    target->certified_max_u8_ = maximum;
    target->native_commit_profile_ = NativeWeightCommitProfile();
    auto& profile = target->native_commit_profile_;
    profile.host_storage_policy=storage_policy;
    profile.validation_seconds=validation_seconds;
    profile.base_graph_id=base->graph_id_;
    profile.base_view_signature=base->view_signature_;
    profile.requested_positions=updates.size();
    target->graph_id_=new_id;
    target->generation_=base->generation_+1;
    target->snapshot_origin_="native_memory";
    target->import_profile_=GraphImportProfile();
    target->import_profile_.policy="native_memory_absolute_set";
    std::vector<std::shared_ptr<NativeWeightPatch> > packets(target->partitions_.size());
    for(auto& part:target->partitions_) {
        part.native_weight_patch.reset();
        if(!shared) {
            // Same-binary control: reproduce the original full payload copy.
            part.offsets=part.offsets.deep_clone();
            part.indices=part.indices.deep_clone();
            part.local_to_global=part.local_to_global.deep_clone();
            part.owners=part.owners.deep_clone();
            part.owned_global_ids=part.owned_global_ids.deep_clone();
            part.weights_float32=part.weights_float32.deep_clone();
            part.weights_float64=part.weights_float64.deep_clone();
            profile.copied_array_payload_bytes+=
                part.offsets.payload_bytes()+part.indices.payload_bytes()+part.local_to_global.payload_bytes()+
                part.owners.payload_bytes()+part.owned_global_ids.payload_bytes()+part.weights_float32.payload_bytes()+part.weights_float64.payload_bytes();
        } else {
            profile.shared_topology_payload_bytes+=part.offsets.payload_bytes()+part.indices.payload_bytes()+
                part.local_to_global.payload_bytes()+part.owners.payload_bytes()+part.owned_global_ids.payload_bytes();
        }
    }
    profile.clone_seconds=elapsed(phase);
    phase=ImportClock::now();
    std::vector<std::size_t> additions(packets.size(), 0);
    for(const auto& update:updates) {
        const auto& part=target->partitions_[update.partition_id];
        bool replaced;
        const double& value = part.weights_float64.lookup(
            static_cast<std::size_t>(update.position), replaced);
        if(std::memcmp(&value,&update.value,sizeof(double))==0)continue;
        if (!replaced) ++additions[update.partition_id];
        auto& packet=packets[update.partition_id];
        if(!packet) {
            packet.reset(new NativeWeightPatch());
            packet->base_weight_sha256=base->partitions_[update.partition_id].weights_sha256;
        }
        packet->positions.push_back(static_cast<int>(update.position));
        packet->values.push_back(update.value);
        ++profile.changed_positions;
    }
    profile.apply_seconds=elapsed(phase);
    std::vector<std::size_t> changed;
    for(std::size_t rank=0;rank<packets.size();++rank) {
        auto& part=target->partitions_[rank];
        if(!packets[rank]) {
            if(shared)profile.shared_unchanged_weight_payload_bytes+=part.weights_float32.payload_bytes()+part.weights_float64.payload_bytes();
            continue;
        }
        profile.weight_bytes_hashed += part.weights_float64.payload_bytes();
        changed.push_back(rank);
    }
    phase = ImportClock::now();
    // Preserve immutable outgoing FP64 values. For a large,
    // sparsely edited column, only the sorted replacements need new storage.
    // Use contiguous input for the deep-copy control and for legacy callbacks
    // without a streaming counterpart.
    const auto* placement = std::getenv("EGGPU_HOST_SPARSE_WEIGHTS");
    const std::string sparse_policy = placement ? placement : "1";
    if (sparse_policy != "0" && sparse_policy != "1")
        throw std::invalid_argument("EGGPU_HOST_SPARSE_WEIGHTS must be 0 or 1");
    const bool trusted = base->import_profile_.policy == "full" ||
        base->import_profile_.policy == "memory_csr" ||
        base->native_commit_profile_.verified_weight_base;
    const bool use_anchor = trusted && overlay_identity;
    const bool overlay = shared && (!payload_hasher || sparse_hasher) && sparse_policy == "1";
    std::vector<unsigned char> applied(packets.size(), 0);
    std::vector<std::uint64_t> detached(changed.size(), 0);
    profile.weight_copy_workers = host_partition_tasks(
        changed.size(), profile.weight_bytes_hashed, [&](std::size_t i) {
            const auto rank = changed[i];
            auto& weights = target->partitions_[rank].weights_float64;
            const auto& packet = *packets[rank];
            // A verified base can avoid a full hash. When merging, count
            // only new slots against the growth allowance. Rewriting or
            // restoring an old slot does not grow the overlay. apply()
            // still enforces the cumulative 1/64 limit after the merge.
            const auto count = packet.positions.size();
            const bool bounded = use_anchor
                ? weights.payload_bytes() >= (64U << 10) && count <= weights.size() / 64U &&
                  (!weights.sparse() || additions[rank] <= weights.size() / 256U)
                : weights.payload_bytes() >= (4U << 20) && count <= weights.size() / 256U;
            if (overlay && bounded) {
                detached[i] = weights.apply(packet.positions, packet.values, true);
                applied[rank] = 1;
            } else {
                detached[i] = weights.detach();
            }
        });
    for (const auto bytes : detached) profile.copied_array_payload_bytes += bytes;
    profile.clone_seconds += elapsed(phase);
    phase = ImportClock::now();
    for (auto rank : changed) {
        auto& weights = target->partitions_[rank].weights_float64;
        if (applied[rank]) {
            if (weights.sparse()) ++profile.weight_overlay_changed_partitions;
            continue;
        }
        for (std::size_t i = 0; i < packets[rank]->positions.size(); ++i)
            weights.set(packets[rank]->positions[i], packets[rank]->values[i]);
    }
    for (const auto& part : target->partitions_) {
        const auto& weights = part.weights_float64;
        profile.weight_overlay_bytes += weights.overlay_bytes();
        if (weights.sparse()) profile.weight_overlay_base_bytes += weights.payload_bytes();
    }
    profile.apply_seconds += elapsed(phase);
    phase=ImportClock::now();
    // Preserve a flat digest on file payloads and the default memory path.
    // A verified anchor is valid exactly as long as the immutable base
    // storage survives. A dense detach always starts a fresh flat identity.
    profile.verified_weight_base = trusted;
    profile.overlay_requested = overlay_identity;
    std::vector<std::size_t> hash_ranks;
    std::vector<std::uint64_t> encoded_bytes(packets.size(), 0);
    std::vector<unsigned char> restore(packets.size(), 0);
    for (std::size_t rank = 0; rank < packets.size(); ++rank) {
        auto& part = target->partitions_[rank];
        const auto& parent = base->partitions_[rank];
        const auto& weights = part.weights_float64;
        const bool same_base = trusted && weights.base_id() == parent.weights_float64.base_id();
        const std::string anchor = !same_base ? std::string() :
            parent.weights_float64.sparse() ? parent.weight_anchor_sha256 : parent.weights_sha256;
        part.weight_anchor_sha256 = weights.sparse() ? anchor : std::string();
        const bool derived = overlay_identity && !part.weight_anchor_sha256.empty();
        const bool reencode = part.overlay_identity != derived;
        part.overlay_identity = derived;
        if (derived) ++profile.overlay_columns;
        if (!packets[rank] && !reencode) continue;
        // Removing the last override recovers the verified flat payload.
        restore[rank] = overlay_identity && !weights.sparse() && same_base &&
                        parent.weights_float64.sparse() && !anchor.empty();
        if (restore[rank]) part.weights_sha256 = anchor;
        hash_ranks.push_back(rank);
    }
    const auto total_changed = profile.weight_bytes_hashed;
    profile.weight_bytes_hashed = 0;
    for (auto rank : hash_ranks) {
        const auto& part = target->partitions_[rank];
        if (!part.overlay_identity && !restore[rank])
            profile.weight_bytes_hashed += part.weights_float64.payload_bytes();
    }
    // A Python payload callback can own interpreter state. Keep callbacks
    // serialized and parallelize only independent native digest streams.
    profile.weight_hash_workers = host_partition_tasks(
        hash_ranks.size(), payload_hasher ? 0U : total_changed,
        [&](std::size_t index) {
        const auto rank = hash_ranks[index];
        auto& part = target->partitions_[rank];
        const std::size_t bytes=part.weights_float64.size()*sizeof(double);
        if (part.overlay_identity) {
            part.weights_sha256 = part.weights_float64.overlay_identity<Sha256>(
                part.weight_anchor_sha256, encoded_bytes[rank]);
        } else if (restore[rank]) {
            // Its already verified base identity was recovered above.
        } else if (payload_hasher) {
            part.weights_sha256 = (part.weights_float64.sparse() || part.weights_float64.packed())
                ? sparse_hasher(part.weights_float64)
                : payload_hasher(target,
                    reinterpret_cast<const unsigned char*>(part.weights_float64.data()), bytes);
            if (!is_sha256(part.weights_sha256))
                throw std::invalid_argument("internal memory commit hasher returned invalid SHA-256");
        } else {
            part.weights_sha256 = part.weights_float64.sha256<Sha256>();
        }
        if (!packets[rank]) return;
        packets[rank]->parent_storage_ = base->partitions_[rank].weights_float64.storage_id();
        packets[rank]->target_ = part.weights_float64;
        packets[rank]->target_weight_sha256=part.weights_sha256;
        part.native_weight_patch=packets[rank];
    });
    for (auto bytes : encoded_bytes) profile.overlay_identity_bytes += bytes;
    if (!hash_ranks.empty()) profile.weight_hash_seconds += elapsed(phase);
    profile.packet_payload_bytes = profile.changed_positions * (sizeof(int) + sizeof(double));
    phase = ImportClock::now();
    const auto signatures = signer(*target);
    if (!is_sha256(signatures.first) || !is_sha256(signatures.second))
        throw std::invalid_argument("internal memory commit signer returned invalid content identity");
    target->weight_signature_ = signatures.first;
    target->view_signature_ = signatures.second;
    profile.signature_seconds = elapsed(phase);
    profile.total_seconds = elapsed(begin);
    return target;
}

std::shared_ptr<MultiPartitionGraph> load_multi_partition_graph(
    const MultiPartitionLoadSpec& spec) {
    return std::shared_ptr<MultiPartitionGraph>(new MultiPartitionGraph(spec));
}

const char* partition_weight_type_name(PartitionWeightType type) {
    switch (type) {
        case PartitionWeightType::kNone:
            return "none";
        case PartitionWeightType::kFloat32:
            return "float32";
        case PartitionWeightType::kFloat64:
            return "float64";
    }
    return "unknown";
}

}  // namespace egmgpu
}  // namespace easygraph
