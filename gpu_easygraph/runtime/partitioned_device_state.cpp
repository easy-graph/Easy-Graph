#include "../../cpp_easygraph/runtime/host_index_validation.h"
#include "partitioned_device_state.h"
#include "device_allocation_observer.h"
#include "../../cpp_easygraph/runtime/egmgpu_weight_transfer_cache.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <map>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gpu_easygraph {
namespace runtime {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorName(status) << " ("
            << cudaGetErrorString(status) << ")";
    throw std::runtime_error(message.str());
}

using ProfileClock = std::chrono::steady_clock;

// Retry just the failed allocation, preserving the uploads already completed.
// Each pass consumes idle entries on this worker. A shared view can disappear
// without freeing any bytes until the catalog drops its last reference.
cudaError_t allocate_partition(void** data, std::size_t bytes, int device,
                               DeviceAllocation::ReclaimIdle reclaim_idle) {
    for (;;) {
        const auto status = cudaMalloc(data, bytes);
        if (status != cudaErrorMemoryAllocation) return status;
        const auto last = cudaGetLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation) return last;
        const auto before = device_allocation_observation(device).freed_bytes;
        do {
            ManagedEvictRecord receipt;
            shared_device_array_catalog().release_managed_idle(receipt);
            const bool reclaimed = receipt.idle_catalog_released_bytes ||
                (reclaim_idle && reclaim_idle()) ||
                partitioned_device_state_registry().reclaim_idle();
            if (!reclaimed) return status;
        } while (device_allocation_observation(device).freed_bytes == before);
    }
}

struct UploadProfileEvents {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    UploadProfileEvents() {
        check_cuda(cudaEventCreate(&begin), "create upload profile begin event");
        const cudaError_t status = cudaEventCreate(&end);
        if (status != cudaSuccess) {
            cudaEventDestroy(begin);
            begin = nullptr;
            check_cuda(status, "create upload profile end event");
        }
    }
    ~UploadProfileEvents() {
        if (end) cudaEventDestroy(end);
        if (begin) cudaEventDestroy(begin);
    }
};

thread_local DeviceStateProfile state_profile;
thread_local std::unique_ptr<UploadProfileEvents> upload_profile_events;

double profile_elapsed(const ProfileClock::time_point& begin) {
    return std::chrono::duration<double>(ProfileClock::now() - begin).count();
}

void copy_host_to_device(
    void* destination, const void* source, std::size_t bytes,
    const char* operation) {
    if (!state_profile.enabled) {
        check_cuda(cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice), operation);
        return;
    }
    if (!upload_profile_events) upload_profile_events.reset(new UploadProfileEvents());
    UploadProfileEvents& events = *upload_profile_events;
    check_cuda(cudaEventRecord(events.begin, nullptr), "record upload profile begin");
    const ProfileClock::time_point begin = ProfileClock::now();
    const cudaError_t status = cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    const double wall = profile_elapsed(begin);
    check_cuda(status, operation);
    check_cuda(cudaEventRecord(events.end, nullptr), "record upload profile end");
    check_cuda(cudaEventSynchronize(events.end), "complete upload profile event");
    float milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&milliseconds, events.begin, events.end),
               "read upload profile elapsed time");
    state_profile.h2d_wall_seconds += wall;
    state_profile.h2d_device_seconds += static_cast<double>(milliseconds) / 1000.0;
    state_profile.h2d_bytes += static_cast<std::uint64_t>(bytes);
    ++state_profile.h2d_count;
}

void check_current_device(int expected, const char* operation) {
    int current = -1;
    check_cuda(cudaGetDevice(&current), operation);
    if (current != expected) {
        throw std::runtime_error(
            "partition device state must be accessed by its fixed worker");
    }
}

template <typename T>
std::shared_ptr<DeviceAllocation> copy_to_device(
    int device_id, const std::vector<T>& source, const char* operation) {
    if (source.empty()) return std::shared_ptr<DeviceAllocation>();
    const std::size_t bytes = source.size() * sizeof(T);
    std::shared_ptr<DeviceAllocation> allocation(
        new DeviceAllocation(device_id, bytes));
    copy_host_to_device(allocation->data(), source.data(), bytes, operation);
    return allocation;
}

std::size_t allocation_bytes(const std::shared_ptr<DeviceAllocation>& allocation) {
    return allocation ? allocation->bytes() : 0U;
}

std::size_t allocation_bytes(const std::shared_ptr<SharedDeviceArray>& allocation) {
    return allocation ? allocation->bytes() : 0U;
}

}  // namespace

void begin_device_state_profile(bool enabled) {
    upload_profile_events.reset();
    state_profile = DeviceStateProfile();
    state_profile.enabled = enabled;
}

DeviceStateProfile end_device_state_profile() {
    const DeviceStateProfile result = state_profile;
    state_profile = DeviceStateProfile();
    upload_profile_events.reset();
    return result;
}

PartitionDeviceUpload::PartitionDeviceUpload()
    : partition_id(-1),
      device_id(-1),
      graph_identity(0),
      generation(0),
      owned_vertex_count(0),
      device_metadata_policy("full"),
      local_vertex_count(0) {}

DeviceAllocation::DeviceAllocation(int device_id, std::size_t bytes)
    : DeviceAllocation(device_id, bytes, false, nullptr) {}

std::unique_ptr<DeviceAllocation> DeviceAllocation::try_scratch(
    int device_id, std::size_t bytes) {
    std::unique_ptr<DeviceAllocation> result(
        new DeviceAllocation(device_id, bytes, true, nullptr));
    if (!result->data()) return {};
    return result;
}

DeviceAllocation::DeviceAllocation(
    int device_id, std::size_t bytes, bool optional, ReclaimIdle reclaim_idle)
    : device_id_(device_id), pointer_(nullptr), bytes_(bytes) {
    if (device_id_ < 0 || bytes_ == 0) {
        throw std::invalid_argument(
            "device allocation requires a device and nonzero size");
    }
    check_current_device(device_id_, "cudaGetDevice before partition allocation");
    ProfileClock::time_point begin;
    if (state_profile.enabled) begin = ProfileClock::now();
    const cudaError_t status = optional ? cudaMalloc(&pointer_, bytes_) :
        allocate_partition(&pointer_, bytes_, device_id_, reclaim_idle);
    if (optional && status == cudaErrorMemoryAllocation) {
        const cudaError_t last = cudaGetLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation)
            check_cuda(last, "allocate optional weight scratch");
        pointer_ = nullptr;
        return;
    }
    check_cuda(status, "cudaMalloc partition state");
    if (state_profile.enabled) {
        state_profile.malloc_wall_seconds += profile_elapsed(begin);
        state_profile.malloc_bytes += static_cast<std::uint64_t>(bytes_);
        ++state_profile.malloc_count;
    }
    try {
        allocation_generation_ = observe_device_allocation(device_id_, pointer_, bytes_);
    } catch (...) {
        cudaFree(pointer_);
        pointer_ = nullptr;
        throw;
    }
}

DeviceAllocation::~DeviceAllocation() {
    if (!pointer_) return;
    int previous = -1;
    const cudaError_t get_status = cudaGetDevice(&previous);
    if (get_status == cudaSuccess && previous != device_id_) {
        if (cudaSetDevice(device_id_) != cudaSuccess) { observe_device_free(device_id_, pointer_, false); return; }
    }
    // cudaMalloc on another worker can reuse this address before we publish
    // the result of cudaFree. Make only that address wait for the outcome.
    begin_observed_device_free(device_id_, pointer_, allocation_generation_);
    const cudaError_t free_status = cudaFree(pointer_);
    observe_device_free(device_id_, pointer_, free_status == cudaSuccess);
    if (get_status == cudaSuccess && previous != device_id_) {
        cudaSetDevice(previous);
    }
}

void* DeviceAllocation::data() const { return pointer_; }
std::size_t DeviceAllocation::bytes() const { return bytes_; }
int DeviceAllocation::device_id() const { return device_id_; }

extern "C" cudaError_t eggpu_dynamic_expand_f64(double*,const unsigned char*,std::size_t,int);
extern "C" cudaError_t eggpu_dynamic_scatter_f64(double*,const int*,const double*,std::size_t);
namespace {
struct DynamicMirror {
    SharedArrayKey key;
    easygraph::egmgpu::WeightColumn values;
    bool shared = false;
    std::weak_ptr<SharedDeviceArray> device;
};
thread_local std::map<std::string,DynamicMirror> dynamic_mirrors;
using TransferCounters = std::map<std::string,std::uint64_t>;
thread_local TransferCounters dynamic_counters;
// Derived row totals are not input edge weights. Preserve the existing
// counters for edge traffic, including in the sparse device scatter.
thread_local TransferCounters total_counters;
thread_local std::string worker_weight_route;
thread_local easygraph::egmgpu::WeightTransferCache transfer_cache;
std::string dynamic_route() {
    if (!worker_weight_route.empty()) return worker_weight_route;
    const char* value=std::getenv("EGGPU_DYNAMIC_WEIGHT_ROUTE");
    const std::string route=value ? value : "persistent_full";
    if(route!="persistent_full" && route!="lazy_sparse_cow" && route!="lease_sparse")
        throw std::invalid_argument("invalid dynamic weight route");
    return route;
}
void scatter_packet(void* target, const DeviceAllocation& packet,
                    const std::vector<int>& positions,
                    const std::vector<double>& values, TransferCounters& counters) {
    // Place doubles first so both arrays remain naturally aligned, even
    // when the packet contains an odd number of positions.
    auto* weights = static_cast<double*>(packet.data());
    auto* slots = reinterpret_cast<int*>(weights + values.size());
    copy_host_to_device(slots, positions.data(), positions.size() * sizeof(int),
                        "upload dynamic positions");
    copy_host_to_device(weights, values.data(), values.size() * sizeof(double),
                        "upload dynamic values");
    check_cuda(eggpu_dynamic_scatter_f64(static_cast<double*>(target), slots, weights,
                                        values.size()), "launch dynamic sparse patch");
    check_cuda(cudaStreamSynchronize(nullptr), "complete dynamic sparse patch");
    counters["patch_h2d_bytes"] += packet.bytes();
    counters["patch_logical_write_bytes"] += values.size() * sizeof(double);
    counters["patch_packets"]++;
    counters["patch_positions"] += positions.size();
    counters["peak_packet_device_bytes"] = std::max(
        counters["peak_packet_device_bytes"], std::uint64_t(packet.bytes()));
}

void sparse_patch(void* target, int device, const std::vector<int>& positions,
                  const std::vector<double>& values, TransferCounters& counters) {
    if (positions.empty()) return;
    DeviceAllocation packet(device, positions.size() * (sizeof(int) + sizeof(double)));
    scatter_packet(target, packet, positions, values, counters);
}

void copy_byte_weights(void* target, const easygraph::egmgpu::WeightColumn& column,
                       bool base_only, const char* operation) {
    easygraph::egmgpu::visit_byte_weight_chunks(column, base_only,
        [&](std::size_t i, const double* block, std::size_t count) {
            copy_host_to_device(static_cast<double*>(target) + i, block,
                                count * sizeof(double), operation);
        });
}

// Restore FP64 on the device. A scratch refusal falls back to a complete
// host reconstruction of the requested version, including every patch.
std::size_t upload_weight_base(DeviceAllocation& output,
    const easygraph::egmgpu::WeightColumn& column, const double* base,
    const char* operation) {
    using Status = easygraph::egmgpu::WeightTransferCache::Status;
    const auto bytes = output.bytes();
    const auto n = column.size();
    // Explicit cache policies retain their first-miss semantics.
    const bool direct = column.packed() && !transfer_cache.budget();
    if (direct || (bytes >= (4U << 20) && transfer_cache.budget() >= n/2 + n%2)) {
        const auto value = direct
            ? easygraph::egmgpu::WeightTransferCache::Result{Status::First, column.byte_base(), n, -1}
            : transfer_cache.lookup(column);
        if (value.status == Status::Encoded)
            dynamic_counters["transfer_encoded_host_bytes"] += value.bytes;
        if (value.status == Status::Invalid)
            ++dynamic_counters["transfer_inexact_bypasses"];
        if (value.status == Status::NoSpace)
            ++dynamic_counters["transfer_host_misses"];
        if (value.data) {
            const bool paired = value.origin >= 0;
            const auto chunk = std::min<std::size_t>(value.bytes, 8U << 20);
            auto page = DeviceAllocation::try_scratch(output.device_id(),chunk);
            if (page) {
                auto* target = static_cast<double*>(output.data());
                auto* packed = static_cast<unsigned char*>(page->data());
                const std::size_t codes = paired ? 2 : 1;
                for (std::size_t i=0; i<value.bytes; i+=chunk) {
                    const auto size = std::min(value.bytes-i,chunk);
                    const auto offset = i*codes;
                    const auto count = std::min(n-offset,size*codes);
                    copy_host_to_device(packed,value.data+i,size,"upload packed weights");
                    check_cuda(eggpu_dynamic_expand_f64(target+offset,packed,count,value.origin),
                               "launch exact FP64 weight restoration");
                }
                check_cuda(cudaStreamSynchronize(nullptr),"complete FP64 weight restoration");
                dynamic_counters["transfer_saved_h2d_bytes"] += bytes-value.bytes;
                dynamic_counters["transfer_packed_h2d_bytes"] += value.bytes;
                if (paired) {
                    dynamic_counters["transfer_pair_bytes"] += value.bytes;
                    dynamic_counters["transfer_paired_values"] += n;
                }
                ++dynamic_counters["transfer_packed_uploads"];
                if (value.status == Status::Hit) ++dynamic_counters["transfer_cache_hits"];
                return value.bytes;
            }
            ++dynamic_counters["transfer_scratch_misses"];
        }
    }
    if (base) copy_host_to_device(output.data(), base, bytes, operation);
    else if (column.packed() && !direct) copy_byte_weights(output.data(), column, true, operation);
    else return 0;
    return bytes;
}

// With no prior device copy, the most recent incremental packet cannot
// reconstruct a version. Upload the immutable base, then apply *every*
// replacement in its sorted overlay before publishing the allocation.
// A miss transfers some additional bytes but avoids a full host allocation
// and copy. Small, dense and low-headroom cases keep the ordinary path.
std::size_t reload_overlay(DeviceAllocation& output,
                    const easygraph::egmgpu::WeightColumn& column) {
    const auto bytes = output.bytes();
    const auto extra = column.overlay_bytes();
    if (bytes < (4U << 20) || !extra || extra > bytes / 32 || extra > (32U << 20))
        return 0;
    auto scratch = DeviceAllocation::try_scratch(output.device_id(), extra);
    if (!scratch) {
        ++dynamic_counters["weight_reload_scratch_misses"];
        return 0;
    }
    std::size_t sent = 0;
    auto restore = [&](const double* base, const std::vector<int>& slots,
                       const std::vector<double>& values) {
        sent = upload_weight_base(output,column,base,"reload immutable weight base");
        if (!sent) return false;
        scatter_packet(output.data(), *scratch, slots, values, dynamic_counters);
        dynamic_counters["weight_reload_base_bytes"] += sent;
        dynamic_counters["weight_reload_overlay_bytes"] += extra;
        return true;
    };
    if (column.packed()) {
        column.visit_replacements([&](const std::vector<int>& slots, const std::vector<double>& values) {
            return restore(nullptr, slots, values);
        });
    } else {
        column.restore_overlay(restore);
    }
    return sent;
}
}
void set_worker_transfer_cache(std::size_t bytes) {
    transfer_cache.reset(bytes);
}
void set_worker_weight_route(const std::string& route) {
    if (route != "persistent_full" && route != "lazy_sparse_cow" && route != "lease_sparse")
        throw std::invalid_argument("invalid dynamic weight route");
    // Dynamic weights on large graphs routinely exceed the legacy 512 MiB
    // catalog. Budget separately on each selected worker, using the free
    // bytes at session entry, without reserving memory. A user-supplied
    // ceiling, including zero, always wins. Boundary retention controls
    // still apply to the union of catalog, view and workspace allocations.
    const char* cap = std::getenv("EGMGPU_SHARED_DEVICE_CACHE_BYTES");
    auto& catalog = shared_device_array_catalog();
    if (!cap || !*cap) {
        std::size_t available = 0, total = 0;
        check_cuda(cudaMemGetInfo(&available, &total), "query free bytes for shared input catalog");
        catalog.set_budget_bytes(std::min(available, total) / 2U);
    }
    dynamic_counters["shared_device_cache_budget_bytes"] = catalog.stats().budget_bytes;
    transfer_cache.reset(0);
    worker_weight_route = route;
}
std::map<std::string,std::uint64_t> dynamic_weight_counters() {
    auto result=dynamic_counters;
    for (const auto& item : total_counters)
        result.emplace("rank_sum_" + item.first, item.second);
    std::uint64_t logical = 0, shared = 0;
    // Inventory is a query boundary on this worker. Release host handles
    // as soon as the associated device view and catalog entry are gone.
    for (auto it = dynamic_mirrors.begin(); it != dynamic_mirrors.end();) {
        if (it->second.device.expired()) {
            it = dynamic_mirrors.erase(it);
            continue;
        }
        logical += it->second.values.payload_bytes();
        if (it->second.shared) shared += it->second.values.payload_bytes();
        ++it;
    }
    transfer_cache.purge();
    result["transfer_cache_bytes"] = transfer_cache.used();
    result["transfer_cache_limit"] = transfer_cache.budget();
    result["host_mirror_live_bytes"] = logical;
    result["host_mirror_shared_bytes"] = shared;
    result["abi_version"]=1;
    return result;
}
std::shared_ptr<SharedDeviceArray> upload_verified_shared_device_array(
    int device_id, SharedArrayKind kind, const std::string& verified_sha256,
    const std::string& compatibility, const void* source, std::size_t bytes,
    const char* operation, SharedArrayAcquireResult* acquisition,
    const ExactWeightPatch* native_patch,
    const easygraph::egmgpu::WeightColumn* column, bool compact) {
    // The uploader supplies the physical encoding explicitly. A user-defined
    // weight key containing "u8" cannot change the interpreted byte width.
    using easygraph::egmgpu::WeightColumn;
    const bool totals = kind == SharedArrayKind::PageRankTotals;
    const bool weighted = totals || kind == SharedArrayKind::Weights;
    auto& counters = totals ? total_counters : dynamic_counters;
    if (column && (!weighted || compact ||
                   column->payload_bytes() != bytes ||
                   ((column->sparse() || column->packed()) ? source != nullptr :
                    (bytes && source != column->data()))))
        throw std::invalid_argument("Invalid shared weight column");
    const WeightColumn* overlay = column && column->sparse() ? column : nullptr;
    if(bytes==0U) {
        if(source)throw std::invalid_argument("zero-byte array has host storage");
        if(acquisition)*acquisition=SharedArrayAcquireResult();
        return std::shared_ptr<SharedDeviceArray>();
    }
    if (!source && !overlay && !(column && column->packed()))
        throw std::invalid_argument("null shared array host storage");
    // The common exact-packet + retained-device path never needs the full
    // array. All fallback paths can reconstruct the target independently.
    auto copy_full = [&](void* target, const char* label) {
        if (column && column->packed()) {
            copy_byte_weights(target, *column, false, label);
        } else if (overlay) {
            const auto assembled = overlay->materialize();
            counters["host_overlay_materialized_bytes"] += bytes;
            copy_host_to_device(target, assembled.data(), bytes, label);
        } else {
            copy_host_to_device(target, source, bytes, label);
        }
    };
    SharedArrayKey key;key.device_id=device_id;key.kind=kind;
    key.sha256=verified_sha256;key.compatibility=compatibility;key.bytes=bytes;
    const std::string route=dynamic_route();
    // Only actual f64 layouts are eligible. Compact U8 remains a full upload.
    const bool eligible=weighted && bytes%sizeof(double)==0 &&
        !compact;
    const std::string slot = std::to_string(static_cast<int>(kind)) + "|" +
        compatibility + "|bytes=" + std::to_string(bytes);
    auto mirror=dynamic_mirrors.find(slot);
    bool used_native_packet=false;
    auto update_mirror=[&](const SharedArrayAcquireResult& acquired) {
        if(!eligible || route=="persistent_full")return;
        // Mirrors are useful only while the device base still exists.
        for (auto it = dynamic_mirrors.begin(); it != dynamic_mirrors.end();) {
            if (it != mirror && it->second.device.expired()) it = dynamic_mirrors.erase(it);
            else ++it;
        }
        if(dynamic_mirrors.size()>=64 && mirror==dynamic_mirrors.end())dynamic_mirrors.erase(dynamic_mirrors.begin());
        DynamicMirror& updated=dynamic_mirrors[slot];
        if(!(updated.key==key) || updated.values.size()!=bytes/sizeof(double)) {
            // A WeightColumn owns its base and optional sorted delta.
            // Hold both by value. A later mutation must detach, including
            // when the original snapshot goes out of scope.
            updated.shared = column != nullptr;
            if (column) {
                updated.values = *column;
                counters["host_mirror_shared_bindings"]++;
                counters["host_mirror_avoided_copy_bytes"] +=
                    used_native_packet ? native_patch->values.size()*sizeof(double) : bytes;
            } else {
                const auto* begin = static_cast<const double*>(source);
                updated.values = std::vector<double>(begin, begin + bytes / sizeof(double));
                counters["host_mirror_copy_bytes"] += bytes;
            }
        } else counters["host_mirror_copy_skips"]++;
        updated.key=key;updated.device=acquired.array;
    };
    // A content-addressed hit already owns the exact requested value bytes.
    // Do not construct and then discard an unrelated historical dirty packet.
    SharedArrayAcquireResult existing=shared_device_array_catalog().find_existing(key);
    if(existing.array) {
        if(weighted) {
            counters["weight_cache_hits"]++;
            counters["weight_cache_hit_before_diff"]++;
        }
        update_mirror(existing);
        if(acquisition)*acquisition=existing;
        return existing.array;
    }
    const char* dense_setting=std::getenv("EGGPU_DENSE_WEIGHT_LEASE");
    const std::string dense_policy=dense_setting ? dense_setting : "0";
    if (dense_policy!="0" && dense_policy!="1")
        throw std::invalid_argument("EGGPU_DENSE_WEIGHT_LEASE must be 0 or 1");
    const bool allow_dense_lease=dense_policy=="1";
    bool has_previous=false;
    bool sparse=false;
    std::vector<int> positions;std::vector<double> values;
    SharedArrayKey previous;
    if(eligible && route!="persistent_full" && mirror!=dynamic_mirrors.end() &&
        !(mirror->second.key==key) && !mirror->second.device.expired()) {
        const auto start=ProfileClock::now();
        const std::size_t n=bytes/sizeof(double);
        if(n>std::size_t(std::numeric_limits<int>::max()))throw std::invalid_argument("dynamic f64 array exceeds int32 positions");
        if(native_patch) {
            ++counters["native_packet_candidates"];
            if(native_patch->target_sha256!=key.sha256 || native_patch->positions.size()!=native_patch->values.size())
                throw std::invalid_argument("native packet target identity or shape mismatch");
            if(native_patch->base_sha256==mirror->second.key.sha256 && mirror->second.key.device_id==device_id &&
               mirror->second.values.size()==n) {
                // The producer is native immutable-base construction. This
                // consumer still checks its target values and exact base key.
                for(std::size_t i=0;i<native_patch->positions.size();++i) {
                    const int position=native_patch->positions[i];
                    if(position<0 || static_cast<std::size_t>(position)>=n ||
                       std::memcmp(column ? &(*column)[position] :
                                        &static_cast<const double*>(source)[position],
                                   &native_patch->values[i],sizeof(double))!=0)
                        throw std::invalid_argument("native packet position/value mismatch");
                }
                positions=native_patch->positions;values=native_patch->values;
                used_native_packet=true;++counters["native_packet_exact_base_accepted"];
                counters["native_packet_validated_positions"]+=positions.size();
            } else ++counters["native_packet_base_mismatch_rejected"];
        }
        if(!used_native_packet) {
            std::size_t inspected = 0;
            if (column) {
                inspected = column->differences(mirror->second.values, n / 4U, positions, values);
            } else {
                const auto* incoming = static_cast<const double*>(source);
                while (inspected < n && positions.size() <= n / 4U) {
                    const auto i = inspected++;
                    if (std::memcmp(&incoming[i], &mirror->second.values[i], sizeof(double)) != 0) {
                        positions.push_back(static_cast<int>(i));
                        values.push_back(incoming[i]);
                    }
                }
            }
            counters["host_diff_bytes"] += inspected * sizeof(double);
            counters["host_diff_nanoseconds"]+=std::uint64_t(profile_elapsed(start)*1e9);
        } else counters["native_packet_validation_nanoseconds"]+=std::uint64_t(profile_elapsed(start)*1e9);
        sparse=positions.size()<=n/4;
        previous=mirror->second.key;
        has_previous=true;
    }
    SharedArrayAcquireResult result;
    // Exclusivity permits overwriting storage independently of density.
    // Density selects sparse scatter versus full H2D; a live reader denies both.
    if(has_previous && route=="lease_sparse" && (sparse || allow_dense_lease)) {
        if(!sparse)++counters["dense_lease_candidates"];
        result=shared_device_array_catalog().reuse_idle(previous,key,
          [&](void* target) {
            check_cuda(cudaDeviceSynchronize(),"complete readers before dynamic lease");
            if(sparse) sparse_patch(target,device_id,positions,values,counters);
            else {
                copy_full(target, "overwrite exclusive dense weights");
                counters["weight_full_h2d_bytes"]+=bytes;
                ++counters["weight_full_uploads"];
                counters["dense_lease_h2d_bytes"]+=bytes;
            }
          });
        if(result.array) {
            counters["lease_reuses"]++;
            counters["lease_reused_bytes"]+=bytes;
            if(!sparse) {
                ++counters["dense_lease_reuses"];
                counters["dense_lease_reused_bytes"]+=bytes;
            }
        } else {
            counters["lease_denied_nonexclusive_or_missing"]++;
            if(!sparse)++counters["dense_lease_denied_nonexclusive_or_missing"];
        }
    }
    if(!result.array)result=shared_device_array_catalog().acquire(key,
      [&](const SharedArrayKey& requested) {
        std::shared_ptr<DeviceAllocation> allocation(new DeviceAllocation(device_id,bytes));
        auto old=sparse ? mirror->second.device.lock() : std::shared_ptr<SharedDeviceArray>();
        if(old && old->key()==previous) {
            check_cuda(cudaMemcpy(allocation->data(),old->data(),bytes,cudaMemcpyDeviceToDevice),"clone immutable dynamic weights");
            counters["cow_d2d_bytes"]+=bytes;counters["cow_copies"]++;
            sparse_patch(allocation->data(),device_id,positions,values,counters);
        } else {
            std::size_t sent = 0;
            if (column && !totals && route != "persistent_full") {
                if (overlay) sent = reload_overlay(*allocation,*overlay);
                else sent = upload_weight_base(*allocation, *column,
                    static_cast<const double*>(source), operation);
            }
            if (!sent) {
                copy_full(allocation->data(), operation);
                sent = bytes;
            }
            if(weighted) {
                counters["weight_full_h2d_bytes"] += sent;
                ++counters["weight_full_uploads"];
            }
        }
        std::shared_ptr<void> owner=allocation;
        return std::make_shared<SharedDeviceArray>(requested,allocation->data(),owner);
      });
    if(weighted && result.cache_hit)counters["weight_cache_hits"]++;
    update_mirror(result);
    if(acquisition)*acquisition=result;
    return result.array;
}

namespace {
// Full keeps its previous state identity. The projected view receives its
// own view/workspace key even when the caller supplies the same graph view.
std::string page_rank_projection_signature(const PartitionDeviceUpload& upload) {
    const auto signature = upload.total_digest.empty()
        ? upload.view_signature : upload.view_signature + ":pr-sums-v1";
    if (upload.device_metadata_policy == "full") return signature;
    if (upload.device_metadata_policy == "pull_only")
        return signature + ":pr-device-metadata=pull_only-v13";
    throw std::invalid_argument("PageRank device metadata policy must be full or pull_only");
}
}  // namespace

ResidentPartitionView::ResidentPartitionView(const PartitionDeviceUpload& upload)
    : managed_owner_id_(new_managed_owner_id("pr", "view", upload.device_id)),
      state_key_(
          upload.graph_identity,
      upload.generation,
          stable_signature64(page_rank_projection_signature(upload)),
          DeviceGroup(upload.device_group),
          GraphLayout::Partitioned),
      orientation_(upload.orientation),
      graph_identity_text_(upload.graph_identity_text),
      view_signature_text_(page_rank_projection_signature(upload)),
      device_metadata_policy_(upload.device_metadata_policy),
      resident_bytes_(0),
      shared_array_count_(0U) {
    std::memset(&view_, 0, sizeof(view_));
}

std::shared_ptr<ResidentPartitionView> ResidentPartitionView::upload(
    const PartitionDeviceUpload& upload) {
    std::shared_ptr<ResidentPartitionView> state(
        new ResidentPartitionView(upload));
    state->initialize(upload);
    // Pageable H2D cudaMemcpy can return after host staging but before DMA.
    // Publish only a complete immutable view to nonblocking worker streams.
    check_cuda(cudaStreamSynchronize(nullptr), "complete PageRank view upload");
    return state;
}

ResidentPartitionView::~ResidentPartitionView() {}

void ResidentPartitionView::initialize(const PartitionDeviceUpload& upload) {
    const bool full_metadata = upload.device_metadata_policy == "full";
    // Existing full upload callers derive this extent from the complete map.
    const std::size_t local_count = full_metadata
        ? upload.local_to_global.size() : upload.local_vertex_count;
    if (upload.partition_id < 0 || upload.device_id < 0 ||
        upload.graph_identity_text.empty() || upload.view_signature.empty() ||
        upload.device_group.empty() ||
        std::find(upload.device_group.begin(), upload.device_group.end(),
                  upload.device_id) == upload.device_group.end() ||
        (upload.orientation != "incoming" &&
         upload.orientation != "undirected") ||
        local_count < upload.owned_vertex_count ||
        (full_metadata && upload.owners.size() != local_count) ||
        (!full_metadata && (!upload.local_to_global.empty() || !upload.owners.empty())) ||
        upload.offsets.size() != upload.owned_vertex_count + 1U ||
        (!upload.weights.empty() && upload.indices.size() != upload.weights.size()) ||
        upload.owned_out_weight.size() != upload.owned_vertex_count ||
        (upload.owned_vertex_count == 0 &&
         (local_count != 0U || !upload.local_to_global.empty() || !upload.owners.empty() ||
          !upload.indices.empty() || !upload.weights.empty()))) {
        throw std::invalid_argument("invalid partition device upload");
    }
    if (upload.offsets.front() != 0 || upload.offsets.back() < 0 ||
        static_cast<std::size_t>(upload.offsets.back()) != upload.indices.size()) {
        throw std::invalid_argument("invalid partition device CSR offsets");
    }
    easygraph::egmgpu::HostIndexValidation::require(
        upload.indices, local_count, "partition device CSR index is out of range");
    check_current_device(upload.device_id, "cudaGetDevice before partition upload");
    if (!upload.topology_compatibility.empty()) {
        SharedArrayAcquireResult topology_array;
        shared_offsets_ = upload_verified_shared_device_array(
            upload.device_id, SharedArrayKind::Offsets, upload.offsets_sha256,
            upload.topology_compatibility, upload.offsets.data(),
            upload.offsets.size() * sizeof(int), "share PageRank CSR offsets", &topology_array);
        if (shared_offsets_) { shared_array_stats_.add(topology_array); ++shared_array_count_; }
        shared_indices_ = upload_verified_shared_device_array(
            upload.device_id, SharedArrayKind::Indices, upload.indices_sha256,
            upload.topology_compatibility, upload.indices.empty() ? nullptr : upload.indices.data(),
            upload.indices.size() * sizeof(int), "share PageRank CSR indices", &topology_array);
        if (shared_indices_) { shared_array_stats_.add(topology_array); ++shared_array_count_; }
    } else {
        offsets_ = copy_to_device(
            upload.device_id, upload.offsets.view(), "copy partition offsets");
        indices_ = copy_to_device(
            upload.device_id, upload.indices.view(), "copy partition indices");
    }
    SharedArrayAcquireResult acquired_weights;
    weights_ = upload_verified_shared_device_array(
        upload.device_id, SharedArrayKind::Weights, upload.weights_sha256,
        upload.weight_compatibility,
        upload.weights.empty() || upload.weights.sparse() || upload.weights.packed()
            ? nullptr : upload.weights.dense().data(),
        upload.weights.size() * sizeof(double), "share PageRank weights",
        &acquired_weights, upload.native_weight_patch.get(),
        &upload.weights);
    if (weights_) { shared_array_stats_.add(acquired_weights); ++shared_array_count_; }
    if (full_metadata) {
        SharedArrayAcquireResult acquired;
        local_to_global_ = upload_verified_shared_device_array(
            upload.device_id, SharedArrayKind::LocalToGlobal,
            upload.local_to_global_sha256, upload.ownership_compatibility,
            upload.local_to_global.empty() ? nullptr : upload.local_to_global.data(),
            upload.local_to_global.size() * sizeof(std::uint64_t),
            "copy shared partition local-to-global map", &acquired);
        if (local_to_global_) {
            shared_array_stats_.add(acquired);
            ++shared_array_count_;
        }
        owners_ = upload_verified_shared_device_array(
            upload.device_id, SharedArrayKind::Owners, upload.owners_sha256,
            upload.ownership_compatibility,
            upload.owners.empty() ? nullptr : upload.owners.data(),
            upload.owners.size() * sizeof(int),
            "copy shared partition owners", &acquired);
        if (owners_) {
            shared_array_stats_.add(acquired);
            ++shared_array_count_;
        }
    }
    if (!upload.total_digest.empty()) {
        const auto& sums = upload.owned_out_weight;
        SharedArrayAcquireResult acquired;
        shared_out_weight_ = upload_verified_shared_device_array(
            upload.device_id, SharedArrayKind::PageRankTotals, upload.total_digest,
            upload.weight_compatibility + ":out-sums-f64-v1",
            sums.sparse() ? nullptr : sums.data(), sums.payload_bytes(),
            "copy PageRank outgoing totals", &acquired, upload.total_patch.get(), &sums);
        if (shared_out_weight_) {
            shared_array_stats_.add(acquired);
            ++shared_array_count_;
        }
    } else {
        owned_out_weight_ = copy_to_device(
            upload.device_id, upload.owned_out_weight.view(),
            "copy partition outgoing weights");
    }
    pagerank_heavy_rows_ = copy_to_device(
        upload.device_id, upload.pagerank_heavy_rows, "copy PageRank heavy row list");
    halo_source_local_ = copy_to_device(
        upload.device_id, upload.halo_source_local.view(), "copy PageRank halo sources");
    halo_destination_local_ = copy_to_device(
        upload.device_id, upload.halo_destination_local.view(), "copy PageRank halo destinations");

    view_.partition_id = upload.partition_id;
    view_.device_id = upload.device_id;
    view_.owned_vertex_count = upload.owned_vertex_count;
    view_.local_vertex_count = local_count;
    view_.adjacency_count = upload.indices.size();
    view_.offsets = shared_offsets_ ? static_cast<int*>(shared_offsets_->data())
        : (offsets_ ? static_cast<int*>(offsets_->data()) : nullptr);
    view_.indices = shared_indices_ ? static_cast<int*>(shared_indices_->data())
        : (indices_ ? static_cast<int*>(indices_->data()) : nullptr);
    view_.weights = weights_ ? static_cast<double*>(weights_->data()) : nullptr;
    view_.local_to_global = local_to_global_
        ? static_cast<std::uint64_t*>(local_to_global_->data()) : nullptr;
    view_.owners = owners_ ? static_cast<int*>(owners_->data()) : nullptr;
    view_.owned_out_weight = shared_out_weight_
        ? static_cast<double*>(shared_out_weight_->data())
        : (owned_out_weight_ ? static_cast<double*>(owned_out_weight_->data()) : nullptr);
    view_.pagerank_heavy_rows = pagerank_heavy_rows_
        ? static_cast<int*>(pagerank_heavy_rows_->data()) : nullptr;
    view_.pagerank_heavy_row_count = upload.pagerank_heavy_rows.size();
    view_.halo_source_local = halo_source_local_
        ? static_cast<int*>(halo_source_local_->data()) : nullptr;
    view_.halo_destination_local = halo_destination_local_
        ? static_cast<int*>(halo_destination_local_->data()) : nullptr;
    resident_bytes_ = allocation_bytes(offsets_) + allocation_bytes(indices_) +
        allocation_bytes(weights_) + allocation_bytes(local_to_global_) +
        allocation_bytes(owners_) + allocation_bytes(owned_out_weight_) +
        allocation_bytes(shared_out_weight_) + allocation_bytes(pagerank_heavy_rows_) +
        allocation_bytes(halo_source_local_) + allocation_bytes(halo_destination_local_) +
        allocation_bytes(shared_offsets_) + allocation_bytes(shared_indices_);
}

const StateKey& ResidentPartitionView::state_key() const { return state_key_; }
const std::string& ResidentPartitionView::orientation() const {
    return orientation_;
}
const std::string& ResidentPartitionView::graph_identity_text() const {
    return graph_identity_text_;
}
const std::string& ResidentPartitionView::view_signature_text() const {
    return view_signature_text_;
}
const std::string& ResidentPartitionView::device_metadata_policy() const {
    return device_metadata_policy_;
}
const PartitionDeviceView& ResidentPartitionView::view() const { return view_; }
std::size_t ResidentPartitionView::resident_bytes() const {
    return resident_bytes_.load(std::memory_order_relaxed);
}
const SharedArrayCallStats& ResidentPartitionView::shared_array_stats() const {
    return shared_array_stats_;
}
std::size_t ResidentPartitionView::shared_array_count() const {
    return shared_array_count_;
}
bool ResidentPartitionView::cacheable() const {
    // The complete view owns every array, including catalog-bypass arrays.
    // Catalog admission governs cross-view sharing, not this view's lifetime.
    // Retention/release remains governed by registry LRU and the byte controller.
    return true;
}

PartitionWorkspace::PartitionWorkspace(int device_id)
    : managed_owner_id_(new_managed_owner_id("pr", "workspace", device_id)),
      device_id_(device_id) {
    if (device_id_ < 0) {
        throw std::invalid_argument("partition workspace requires a device");
    }
}

RetainedSparseHaloMaps ResidentPartitionView::ensure_sparse_halo_maps(
    const std::string& plan_key,const std::vector<int>& source,
    const std::vector<int>& packed,cudaStream_t stream) {
    check_current_device(view_.device_id,"retained sparse halo mapping worker");
    if (plan_key.empty() || source.size()!=packed.size() || source.size()>static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid retained sparse mapping identity/shape");
    if (!sparse_halo_plan_key_.empty() && sparse_halo_plan_key_!=plan_key)
        throw std::invalid_argument("retained sparse map belongs to another immutable plan");
    RetainedSparseHaloMaps result;
    if (sparse_halo_plan_key_==plan_key) {
        if (source.size()!=sparse_halo_count_) throw std::invalid_argument("retained sparse map count changed");
        result.cache_hit=true;
    } else {
        // Only an internal, fully validated immutable host plan reaches this
        // path. Validate first construction, then publish after both transfers.
        for (std::size_t i=0;i<source.size();++i)
            if (source[i]<0 || static_cast<std::size_t>(source[i])>=view_.owned_vertex_count || packed[i]!=static_cast<int>(i))
                throw std::invalid_argument("retained sparse map index mismatch");
        const std::size_t bytes=source.size()*sizeof(int);
        if (bytes>(std::numeric_limits<std::size_t>::max()-resident_bytes())/2U)
            throw std::overflow_error("retained sparse map capacity overflow");
        std::string key_copy=plan_key;
        std::shared_ptr<DeviceAllocation> a,b;
        if (bytes) {
            a.reset(new DeviceAllocation(view_.device_id,bytes));b.reset(new DeviceAllocation(view_.device_id,bytes));
            check_cuda(cudaMemcpyAsync(a->data(),source.data(),bytes,cudaMemcpyHostToDevice,stream),"upload retained sparse source map");
            check_cuda(cudaMemcpyAsync(b->data(),packed.data(),bytes,cudaMemcpyHostToDevice,stream),"upload retained sparse packed map");
            check_cuda(cudaStreamSynchronize(stream),"publish retained sparse maps");
        }
        sparse_halo_source_.swap(a);sparse_halo_packed_.swap(b);sparse_halo_plan_key_.swap(key_copy);
        sparse_halo_count_=source.size();
        resident_bytes_.fetch_add(2U*bytes, std::memory_order_relaxed);
        result.new_bytes=result.h2d_bytes=2U*bytes;
    }
    result.source=sparse_halo_source_ ? static_cast<const int*>(sparse_halo_source_->data()) : nullptr;
    result.packed=sparse_halo_packed_ ? static_cast<const int*>(sparse_halo_packed_->data()) : nullptr;
    result.bytes=allocation_bytes(sparse_halo_source_)+allocation_bytes(sparse_halo_packed_);
    return result;
}

std::size_t PartitionWorkspace::grow(
    std::shared_ptr<DeviceAllocation>& buffer, std::size_t bytes) {
    const auto old = allocation_bytes(buffer);
    if (bytes <= old) return 0U;
    buffer.reset(new DeviceAllocation(device_id_, bytes));
    // Publish each successful growth, even if a later allocation fails.
    // Readers collecting metrics must never inspect the swapping rank buffers.
    capacity_bytes_.fetch_add(bytes - old, std::memory_order_relaxed);
    return bytes;
}

std::size_t PartitionWorkspace::ensure_sparse_send_capacity(std::size_t count) {
    check_current_device(device_id_,"retained sparse send workspace worker");
    if (count>std::numeric_limits<std::size_t>::max()/sizeof(double)) throw std::overflow_error("sparse send capacity overflow");
    return grow(sparse_send_, count * sizeof(double));
}
double* PartitionWorkspace::sparse_send() const {return sparse_send_ ? static_cast<double*>(sparse_send_->data()) : nullptr;}
std::size_t PartitionWorkspace::sparse_send_capacity_bytes() const {return allocation_bytes(sparse_send_);}

void PartitionWorkspace::ensure(
    std::size_t local_vertex_count, std::size_t owned_vertex_count,
    std::size_t elements) {
    if (elements > static_cast<std::size_t>(-1) / sizeof(double) - 2U)
        throw std::overflow_error("PageRank reduction size overflow");
    // Every claimant invalidates older continuations, including serial
    // execution, a failed initialization and a query that never converges.
    if (lease_epoch_ == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("PageRank workspace epoch exhausted");
    ++lease_epoch_;
    check_current_device(device_id_, "cudaGetDevice before workspace allocation");
    const std::size_t owned_bytes = owned_vertex_count * sizeof(double);
    grow(current_rank_, owned_bytes);
    grow(next_rank_, owned_bytes);
    grow(local_contribution_, local_vertex_count * sizeof(double));
    // Grow both control scalars and the ordered reduction in a single allocation.
    grow(scalars_, (2U + elements) * sizeof(double));
}

std::size_t PartitionWorkspace::sum_capacity() const {
    return scalars_ ? scalars_->bytes() / sizeof(double) - 2U : 0U;
}

int PartitionWorkspace::device_id() const { return device_id_; }
double* PartitionWorkspace::current_rank() const {
    return current_rank_ ? static_cast<double*>(current_rank_->data()) : nullptr;
}
double* PartitionWorkspace::next_rank() const {
    return next_rank_ ? static_cast<double*>(next_rank_->data()) : nullptr;
}
double* PartitionWorkspace::local_contribution() const {
    return local_contribution_
        ? static_cast<double*>(local_contribution_->data())
        : nullptr;
}
double* PartitionWorkspace::scalars() const {
    return static_cast<double*>(scalars_->data());
}
void PartitionWorkspace::advance_rank() {
    current_rank_.swap(next_rank_);
}
std::size_t PartitionWorkspace::capacity_bytes() const {
    return capacity_bytes_.load(std::memory_order_relaxed);
}

bool PartitionedDeviceStateRegistry::RegistryKey::operator==(
    const RegistryKey& other) const {
    return partition_id == other.partition_id && state == other.state;
}

std::size_t PartitionedDeviceStateRegistry::RegistryKeyHash::operator()(
    const RegistryKey& key) const {
    std::size_t seed = StateKeyHash()(key.state);
    seed ^= std::hash<int>()(key.partition_id) +
        static_cast<std::size_t>(0x9e3779b9U) + (seed << 6U) + (seed >> 2U);
    return seed;
}

bool PartitionedDeviceStateRegistry::leased(const RegistryKey& key) const {
    const auto view = views_.find(key);
    const auto workspace = workspaces_.find(key);
    return (view != views_.end() && view->second.use_count() > 1) ||
           (workspace != workspaces_.end() && workspace->second.use_count() > 1);
}

void PartitionedDeviceStateRegistry::touch_and_trim(
    const RegistryKey& key, std::size_t capacity) {
    const auto found = std::find(lru_.begin(), lru_.end(), key);
    if (found != lru_.end()) lru_.erase(found);
    lru_.push_back(key);
    trim(capacity);
}

void PartitionedDeviceStateRegistry::trim(std::size_t capacity) {
    // Keep leased owners in the inventory and in their original LRU order.
    for (auto item = lru_.begin(); item != lru_.end() && lru_.size() > capacity;) {
        if (leased(*item)) {
            ++item;
            continue;
        }
        workspaces_.erase(*item);
        views_.erase(*item);
        item = lru_.erase(item);
    }
}

bool PartitionedDeviceStateRegistry::reclaim_idle() {
    // A snapshot leases the immutable view alone. Its scratch can go first,
    // without severing any view or catalog ownership.
    for (const auto& key : lru_) {
        auto work = workspaces_.find(key);
        if (work != workspaces_.end() && work->second.use_count() == 1) {
            workspaces_.erase(work);
            return true;
        }
    }
    if (!lru_.empty()) {
        const auto size = lru_.size();
        trim(size - 1U);
        if (lru_.size() < size) return true;
    }
    if (pooled_workspace_ && pooled_workspace_.use_count() == 1) {
        pooled_workspace_.reset();
        return true;
    }
    return false;
}

std::vector<std::shared_ptr<ResidentPartitionView> >
PartitionedDeviceStateRegistry::hold_graph_views(
    const std::string& graph_id, std::uint64_t generation) const {
    std::vector<std::shared_ptr<ResidentPartitionView> > held;
    for (const auto& item : views_) {
        if (item.second->graph_identity_text() == graph_id &&
            item.second->state_key().generation == generation)
            held.push_back(item.second);
    }
    return held;
}

std::shared_ptr<ResidentPartitionView> PartitionedDeviceStateRegistry::acquire(
    const PartitionDeviceUpload& upload,
    bool* cache_hit,
    SharedArrayCallStats* shared_stats) {
    const std::size_t capacity = partition_state_cache_capacity();
    const std::string projection_signature = page_rank_projection_signature(upload);
    const RegistryKey key{
        StateKey(
            upload.graph_identity,
            upload.generation,
            stable_signature64(projection_signature),
            DeviceGroup(upload.device_group),
            GraphLayout::Partitioned),
        upload.partition_id};
    std::unordered_map<
        RegistryKey,
        std::shared_ptr<ResidentPartitionView>,
        RegistryKeyHash>::iterator found = views_.find(key);
    if (found != views_.end()) {
        if (found->second->graph_identity_text() == upload.graph_identity_text &&
            found->second->orientation() == upload.orientation &&
            found->second->view_signature_text() == projection_signature) {
            if (cache_hit) *cache_hit = true;
            if (shared_stats) {
                shared_stats->hits = found->second->shared_array_count();
                shared_stats->new_bytes = 0U;
                shared_stats->retained_bytes =
                    shared_device_array_catalog().stats().retained_bytes;
                shared_stats->all_retained = true;
            }
            std::shared_ptr<ResidentPartitionView> result = found->second;
            touch_and_trim(key, capacity);
            return result;
        }
        // A 64-bit signature collision must never alias two physical views.
        if (leased(key))
            throw std::logic_error("PageRank state hash collision with a leased view");
        evict(key.state, key.partition_id);
    }
    // A dynamic weight base may live only in the old view on catalog bypass.
    // Give the uploader a chance to reuse it before retiring that view.
    std::shared_ptr<ResidentPartitionView> built;
    if (lru_.size() < capacity || !upload.weights.empty() || !upload.total_digest.empty())
        built = ResidentPartitionView::upload(upload);
    // Supersede only idle versions. A snapshot reader must still appear
    // as an owner of every shared allocation until its lease ends.
    for (auto item = views_.begin(); item != views_.end();) {
        const auto& prior = *item++;
        const StateKey& state = prior.first.state;
        if (prior.first.partition_id == upload.partition_id &&
            state.graph_identity == upload.graph_identity &&
            state.device_group == key.state.device_group &&
            state.view_signature == key.state.view_signature &&
            state.generation < upload.generation &&
            prior.second->graph_identity_text() == upload.graph_identity_text &&
            prior.second->view_signature_text() == projection_signature &&
            prior.second->orientation() == upload.orientation)
            evict(state, upload.partition_id);
    }
    if (!built) {
        trim(capacity - 1U);
        built = ResidentPartitionView::upload(upload);
    }
    // The local lease protects this partition even if all older ones are busy.
    views_.emplace(key, built);
    touch_and_trim(key, capacity);
    if (cache_hit) *cache_hit = false;
    if (shared_stats) {
        *shared_stats = built->shared_array_stats();
        shared_stats->retained_bytes =
            shared_device_array_catalog().stats().retained_bytes;
    }
    return built;
}

std::shared_ptr<PartitionWorkspace> PartitionedDeviceStateRegistry::workspace(
    const std::shared_ptr<ResidentPartitionView>& view,
    std::size_t reduction_elements) {
    return rank_workspace(view, reduction_elements, false);
}

std::shared_ptr<PartitionWorkspace> PartitionedDeviceStateRegistry::rank_workspace(
    const std::shared_ptr<ResidentPartitionView>& view,
    std::size_t reduction_elements, bool continue_on_device) {
    if (!view) throw std::invalid_argument("workspace requires a resident view");
    const auto local = view->view().local_vertex_count;
    const auto owned = view->view().owned_vertex_count;
    // A resident sequence opts into one managed workspace per GPU. An
    // explicitly chosen policy still wins, including forced per-view.
    if (managed_workspace_per_worker() ||
        (continue_on_device && !std::getenv("EGMGPU_WORKSPACE_POLICY"))) {
        if (!pooled_workspace_) {
            pooled_workspace_.reset(new PartitionWorkspace(view->view().device_id));
        } else if (pooled_workspace_.use_count() != 1) {
            // A caller may hold another partition on this worker (serial2), or
            // a prior lease may still be live. Never alias its mutable state.
            ++managed_pool_fallbacks_;
            std::shared_ptr<PartitionWorkspace> transient(new PartitionWorkspace(view->view().device_id));
            transient->ensure(local, owned, reduction_elements);
            return transient;
        } else {
            ++managed_pool_reuses_;
        }
        // Hold the lease before allocating so pressure cannot reclaim it.
        auto workspace = pooled_workspace_;
        workspace->ensure(local, owned, reduction_elements);
        return workspace;
    }
    const RegistryKey key{view->state_key(), view->view().partition_id};
    const auto resident = views_.find(key);
    if (resident == views_.end() || resident->second != view) {
        std::shared_ptr<PartitionWorkspace> transient(
            new PartitionWorkspace(view->view().device_id));
        transient->ensure(local, owned, reduction_elements);
        return transient;
    }
    std::shared_ptr<PartitionWorkspace>& entry = workspaces_[key];
    if (!entry) {
        entry.reset(new PartitionWorkspace(view->view().device_id));
    }
    auto workspace = entry;
    workspace->ensure(local, owned, reduction_elements);
    return workspace;
}

void PartitionedDeviceStateRegistry::evict(
    const StateKey& key, int partition_id) {
    const RegistryKey registry_key{key, partition_id};
    if (leased(registry_key)) return;
    views_.erase(registry_key);
    workspaces_.erase(registry_key);
    for (std::deque<RegistryKey>::iterator item = lru_.begin();
         item != lru_.end();) {
        if (*item == registry_key) item = lru_.erase(item);
        else ++item;
    }
}

void PartitionedDeviceStateRegistry::clear() {
    pooled_workspace_.reset();
    views_.clear();
    workspaces_.clear();
    lru_.clear();
    // Full worker clear drops the catalog last. Its weak references can
    // still be live here, but no device reader needs the host mirrors.
    dynamic_mirrors.clear();
    transfer_cache.purge();
}

std::size_t PartitionedDeviceStateRegistry::resident_view_count() const {
    return views_.size();
}
std::size_t PartitionedDeviceStateRegistry::workspace_count() const {
    return workspaces_.size() + (pooled_workspace_ ? 1U : 0U);
}

PartitionedDeviceStateRegistry& partitioned_device_state_registry() {
    static thread_local PartitionedDeviceStateRegistry registry;
    return registry;
}

std::uint64_t stable_signature64(const std::string& value) {
    const std::uint64_t offset = UINT64_C(1469598103934665603);
    const std::uint64_t prime = UINT64_C(1099511628211);
    std::uint64_t hash = offset;
    for (std::size_t index = 0; index < value.size(); ++index) {
        hash ^= static_cast<unsigned char>(value[index]);
        hash *= prime;
    }
    return hash;
}


void ResidentPartitionView::append_managed_allocations(
    ManagedStateInventory& inventory, const ManagedOwnerRecord& owner) const {
    inventory.owner(owner);
    inventory.add(offsets_, owner.owner_id, "pr.offsets", false);
    inventory.add(indices_, owner.owner_id, "pr.indices", false);
    inventory.add(shared_offsets_, owner.owner_id, "pr.shared_offsets", true);
    inventory.add(shared_indices_, owner.owner_id, "pr.shared_indices", true);
    inventory.add(weights_, owner.owner_id, "pr.weights", true);
    inventory.add(local_to_global_, owner.owner_id, "pr.local_to_global", true);
    inventory.add(owners_, owner.owner_id, "pr.owners", true);
    inventory.add(owned_out_weight_, owner.owner_id, "pr.owned_out_weight", false);
    inventory.add(shared_out_weight_, owner.owner_id, "pr.shared_out_weight", true);
    inventory.add(pagerank_heavy_rows_, owner.owner_id, "pr.pagerank_heavy_rows", false);
    inventory.add(halo_source_local_, owner.owner_id, "pr.halo_source_local", false);
    inventory.add(halo_destination_local_, owner.owner_id, "pr.halo_destination_local", false);
    inventory.add(sparse_halo_source_,owner.owner_id,"pr.sparse_send_source_map",false);
    inventory.add(sparse_halo_packed_,owner.owner_id,"pr.sparse_send_packed_map",false);
}

void PartitionWorkspace::append_managed_allocations(
    ManagedStateInventory& inventory, const ManagedOwnerRecord& owner) const {
    inventory.owner(owner);
    inventory.add(current_rank_, owner.owner_id, "pr.workspace.current_rank");
    inventory.add(next_rank_, owner.owner_id, "pr.workspace.next_rank");
    inventory.add(local_contribution_, owner.owner_id, "pr.workspace.local_contribution");
    inventory.add(scalars_, owner.owner_id, "pr.workspace.scalars");
    inventory.add(sparse_send_,owner.owner_id,"pr.workspace.sparse_send");
}

void PartitionedDeviceStateRegistry::append_managed_inventory(ManagedStateInventory& inventory) const {
    for (const auto& entry : views_) {
        const auto& view = entry.second;
        ManagedOwnerRecord owner;
        owner.owner_id = view->managed_owner_id();
        owner.kind = "view"; owner.algorithm = "pr";
        owner.device_id = inventory.device_id;
        owner.graph_id = view->graph_identity_text();
        owner.partition_id = entry.first.partition_id;
        owner.generation = entry.first.state.generation;
        owner.active_leases = view.use_count() - 1U;
        view->append_managed_allocations(inventory, owner);
    }
    for (const auto& entry : workspaces_) {
        const auto& workspace = entry.second;
        ManagedOwnerRecord owner;
        owner.owner_id = workspace->managed_owner_id();
        owner.kind = "workspace"; owner.algorithm = "pr";
        owner.policy = "per_view"; owner.device_id = inventory.device_id;
        owner.partition_id = entry.first.partition_id;
        owner.generation = entry.first.state.generation;
        const auto view = views_.find(entry.first);
        if (view != views_.end()) {
            owner.graph_id = view->second->graph_identity_text();
            owner.parent_owner_id = view->second->managed_owner_id();
        }
        owner.active_leases = workspace.use_count() - 1U;
        workspace->append_managed_allocations(inventory, owner);
    }
    if (pooled_workspace_) {
        ManagedOwnerRecord owner;
        owner.owner_id = pooled_workspace_->managed_owner_id();
        owner.kind = "workspace"; owner.algorithm = "pr";
        owner.policy = "per_worker"; owner.device_id = inventory.device_id;
        owner.active_leases = pooled_workspace_.use_count() - 1U;
        pooled_workspace_->append_managed_allocations(inventory, owner);
    }
    inventory.counters["pr_pool_reuses"] = managed_pool_reuses_;
    inventory.counters["pr_pool_active_fallbacks"] = managed_pool_fallbacks_;
}

void PartitionedDeviceStateRegistry::managed_evict(const std::set<std::string>& requested,
    bool release_workspaces, ManagedEvictRecord& receipt) {
    for (auto item = views_.begin(); item != views_.end();) {
        const std::string id = item->second->managed_owner_id();
        if (!requested.count(id)) { ++item; continue; }
        const auto workspace = workspaces_.find(item->first);
        if (item->second.use_count() != 1 ||
            (workspace != workspaces_.end() && workspace->second.use_count() != 1)) {
            receipt.skipped_active.push_back(id); ++item; continue;
        }
        if (workspace != workspaces_.end()) {
            receipt.released_workspaces.push_back(workspace->second->managed_owner_id());
            workspaces_.erase(workspace);
        }
        const RegistryKey key = item->first;
        for (auto lru = lru_.begin(); lru != lru_.end();) {
            if (*lru == key) lru = lru_.erase(lru); else ++lru;
        }
        receipt.removed.push_back(id);
        item = views_.erase(item);
    }
    for (auto item = workspaces_.begin(); item != workspaces_.end();) {
        const std::string id = item->second->managed_owner_id();
        if (!release_workspaces && !requested.count(id)) { ++item; continue; }
        if (item->second.use_count() != 1) {
            receipt.skipped_active.push_back(id); ++item; continue;
        }
        receipt.released_workspaces.push_back(id);
        item = workspaces_.erase(item);
    }
    if (pooled_workspace_ &&
        (release_workspaces || requested.count(pooled_workspace_->managed_owner_id()))) {
        if (pooled_workspace_.use_count() == 1) {
            receipt.released_workspaces.push_back(pooled_workspace_->managed_owner_id());
            pooled_workspace_.reset();
        } else {
            receipt.skipped_active.push_back(pooled_workspace_->managed_owner_id());
        }
    }
}

}  // namespace runtime
}  // namespace gpu_easygraph
