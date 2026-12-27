#include "partitioned/sssp_partitioned.cuh"

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <climits>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace gpu_easygraph {
namespace partitioned {
namespace {

__device__ std::uint64_t bucket_of(double distance, double delta) {
    if (!isfinite(distance)) return kSsspNoBucket;
    const double quotient = floor(distance / delta);
    if (quotient >= static_cast<double>(kSsspNoBucket - 1U)) {
        return kSsspNoBucket - 1U;
    }
    return static_cast<std::uint64_t>(quotient);
}

template <bool UseNativeMin>
__device__ bool atomic_min_nonnegative(double* address, double value) {
    unsigned long long* raw = reinterpret_cast<unsigned long long*>(address);
    unsigned long long observed = *raw;
    if constexpr (UseNativeMin) {
        // Epoch values only decrease from +inf or +0. A stale larger observed
        // value can cause extra work, but cannot suppress a true improvement.
        // This predicate also rejects +inf and NaN candidates.
        if (!(value < __longlong_as_double(observed))) return false;
        // Nonnegative finite FP64 and +inf have the same unsigned bit order.
        // Canonicalize signed zero before encoding it as an unsigned integer.
        const double canonical = value == 0.0 ? 0.0 : value;
        const unsigned long long incoming =
            static_cast<unsigned long long>(__double_as_longlong(canonical));
        const unsigned long long previous = atomicMin(raw, incoming);
        return incoming < previous;
    } else {
        while (value < __longlong_as_double(observed)) {
            const unsigned long long previous = atomicCAS(
                raw, observed, __double_as_longlong(value));
            if (previous == observed) return true;
            observed = previous;
        }
        return false;
    }
}

__global__ void initialize_kernel(
    double* distances,
    int* settled,
    int* r_flags,
    std::size_t count,
    int source_local, int* initial_frontier) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        // The owner thread initializes its own source distance as well.
        distances[index] = static_cast<int>(index) == source_local
            ? 0.0 : INFINITY;
        if (initial_frontier && static_cast<int>(index) == source_local)
            initial_frontier[0] = source_local;
        settled[index] = 0;
        r_flags[index] = 0;
    }
}

// Only a strict improvement can win a claim. All producers have finished
// before this kernel is launched, and each local vertex occurs at most once.
__global__ void advance_future_kernel(
    const double* distances, const int* future, const int* future_count,
    int* frontier, int* frontier_count, std::uint64_t bucket, double delta) {
    const std::size_t size = *future_count;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < size; i += blockDim.x * gridDim.x) {
        const int vertex = future[i];
        if (bucket_of(distances[vertex], delta) == bucket)
            frontier[atomicAdd(frontier_count, 1)] = vertex;
    }
}

__global__ void select_bucket_kernel(
    const double* distances,
    const int* settled,
    int* frontier,
    int* frontier_count,
    std::size_t count,
    std::uint64_t bucket,
    double delta) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && settled[index] == 0 &&
        bucket_of(distances[index], delta) == bucket) {
        const int position = atomicAdd(frontier_count, 1);
        frontier[position] = static_cast<int>(index);
    }
}

__global__ void reset_candidates_kernel(double* values, std::size_t count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) values[index] = INFINITY;
}

template <bool UseNativeMin, typename Weight, bool DirectQueue>
__global__ void relax_edges_kernel(
    const int* offsets,
    const int* indices,
    const Weight* weights,
    const int* owners,
    const int* halo_route_slots,
    double* distances,
    const int* settled,
    const int* frontier,
    std::size_t frontier_count,
    int* next_flags,
    int* r_flags,
    double* remote_candidates,
    std::size_t owned_count,
    int partition_id,
    std::uint64_t current_bucket,
    double delta,
    bool light, SsspNextFrontier next) {
    const std::size_t frontier_index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (frontier_index >= frontier_count) return;
    const int source = frontier[frontier_index];
    if (source < 0 || static_cast<std::size_t>(source) >= owned_count ||
        (!next.future && settled[source] != 0)) {
        return;
    }
    if (light && !next.future) atomicExch(r_flags + source, 1);
    const double source_distance = distances[source];
    for (int edge = offsets[source]; edge < offsets[source + 1]; ++edge) {
        const double weight = static_cast<double>(weights[edge]);
        if ((weight <= delta) != light) continue;
        const double candidate = source_distance + weight;
        if (!isfinite(candidate)) continue;
        const int target = indices[edge];
        if (owners[target] == partition_id) {
            if (target < 0 || static_cast<std::size_t>(target) >= owned_count ||
                (!next.future && settled[target] != 0)) {
                continue;
            }
            if (atomic_min_nonnegative<UseNativeMin>(distances + target, candidate) &&
                light) {
                enqueue_sssp_improvement<DirectQueue>(
                    target, bucket_of(candidate, delta) == current_bucket, next_flags, next);
            }
        } else {
            const int slot = halo_route_slots[target];
            if (slot >= 0) {
                atomic_min_nonnegative<UseNativeMin>(remote_candidates + slot, candidate);
            }
        }
    }
}

template <typename Wire>
__device__ Wire encode_sssp_wire(int owner, double distance);
template <>
__device__ gpu_easygraph::runtime::SsspRelaxation encode_sssp_wire<gpu_easygraph::runtime::SsspRelaxation>(int owner,double distance) {
    gpu_easygraph::runtime::SsspRelaxation out;
    out.owner_local_id=owner; out.reserved=0; out.distance=distance; return out;
}
template <>
__device__ gpu_easygraph::runtime::SsspRelaxationU32 encode_sssp_wire<gpu_easygraph::runtime::SsspRelaxationU32>(int owner,double distance) {
    gpu_easygraph::runtime::SsspRelaxationU32 out;
    out.owner_local_id=owner; out.distance=static_cast<std::uint32_t>(distance); return out;
}

template <typename Wire>
__global__ void compact_route_kernel(
    const double* candidates,
    const int* owner_local_ids,
    Wire* compact,
    std::size_t count,
    int* compact_count, double maximum_distance) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && isfinite(candidates[index]) && candidates[index] <= maximum_distance) {
        const int position = atomicAdd(compact_count, 1);
        compact[position] = encode_sssp_wire<Wire>(owner_local_ids[index],candidates[index]);
    }
}

template <bool UseNativeMin, typename Wire, bool DirectQueue>
__global__ void apply_owner_kernel(
    const Wire* candidates,
    std::size_t count,
    double* distances,
    const int* settled,
    int* next_flags,
    std::size_t owned_count,
    std::uint64_t current_bucket,
    double delta,
    bool enqueue_current_bucket, SsspNextFrontier next) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int target = candidates[index].owner_local_id;
    if (target < 0 || static_cast<std::size_t>(target) >= owned_count ||
        (!next.future && settled[target] != 0)) {
        return;
    }
    const double candidate = static_cast<double>(candidates[index].distance);
    if (atomic_min_nonnegative<UseNativeMin>(distances + target, candidate) &&
        enqueue_current_bucket) {
        enqueue_sssp_improvement<DirectQueue>(
            target, bucket_of(candidate, delta) == current_bucket, next_flags, next);
    }
}

__global__ void compact_flags_kernel(
    const int* flags,
    int* frontier,
    std::size_t count,
    int* frontier_count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && flags[index] != 0) {
        const int position = atomicAdd(frontier_count, 1);
        frontier[position] = static_cast<int>(index);
    }
}

__global__ void settle_kernel(
    const int* r_flags, int* settled, std::size_t count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && r_flags[index] != 0) settled[index] = 1;
}

__global__ void minimum_bucket_kernel(
    const double* distances,
    const int* settled,
    std::uint64_t* minimum,
    std::size_t count,
    double delta) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && settled[index] == 0) {
        const std::uint64_t bucket = bucket_of(distances[index], delta);
        if (bucket != kSsspNoBucket) {
            atomicMin(
                reinterpret_cast<unsigned long long*>(minimum),
                static_cast<unsigned long long>(bucket));
        }
    }
}

// A two-rank all-light round can only have one remote destination.
// Record the first successful write to each route slot. Subsequent
// candidates still reduce the minimum, but never append another entry.
// The pack kernel below runs after ALL producers on the same stream.
__device__ __forceinline__ void touch_sssp_route(
    double* address, int slot, double candidate, SsspNextFrontier next) {
    if (candidate > next.route_limit) return;
    const double value = candidate == 0.0 ? 0.0 : candidate;
    const auto previous = atomicMin(
        reinterpret_cast<unsigned long long*>(address),
        static_cast<unsigned long long>(__double_as_longlong(value)));
    if (isfinite(__longlong_as_double(previous))) return;
    const int position = atomicAdd(next.route_count, 1);
    if (next.compact_wire)
        static_cast<runtime::SsspRelaxationU32*>(next.routes)[position].owner_local_id = slot;
    else
        static_cast<runtime::SsspRelaxation*>(next.routes)[position].owner_local_id = slot;
}

template<class Wire>
__global__ void pack_touched_kernel(
    double* candidates, const int* owners, Wire* entries, const int* count) {
    // entries doubles as a queue of indices. Each thread replaces only
    // its own record. Draining restores the clean slate for the next round.
    const std::size_t size = *count;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < size; i += gridDim.x * blockDim.x) {
        const int slot = entries[i].owner_local_id;
        entries[i] = encode_sssp_wire<Wire>(owners[slot], candidates[slot]);
        candidates[slot] = INFINITY;
    }
}

#include "sssp_warp_kernels.inc"

unsigned int grid_size(std::size_t count) {
    return static_cast<unsigned int>((count + 255U) / 256U);
}

void check_launch(const char* operation) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

// Fixed delta=16 on a single partition. Every edge has a certified exact
// integer weight in [0,16], so only buckets b and b+1 are reachable from b.
// The first finite label in b+1 appends once. A later improvement into b
// leaves a stale entry, counted once as it crosses the boundary. Stale
// entries are ignored on promotion. A bucket with only stale entries ends
// the search without adding a spurious closure.
struct GridDeltaState {
    SsspLocalStats stats;
    std::uint64_t in_bucket = 0;
    int current = 0, next = 1, future = 2, size = 1;
    int epoch = 0;
    int status = 0;
};

constexpr int kLocalDeltaSteps = 2048;

__device__ void append_warp(int* ids, int* size, int value, bool push) {
    const unsigned int mask = __ballot_sync(0xffffffffU, push);
    if (mask == 0) return;
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == 0) base = atomicAdd(size, __popc(mask));
    base = __shfl_sync(0xffffffffU, base, 0);
    if (push) ids[base + __popc(mask & ((1U << lane) - 1U))] = value;
}

// At capacity we traverse that row with its normal group. The split
// schedule requires no new memory: counters precede a work list in the
// old n-element settled array, inactive for two-bucket closure.
constexpr int tile_list_offset = 128;
__device__ __forceinline__ unsigned long long read_monotone(
    unsigned long long* p) {
#if __CUDA_ARCH__ >= 700
    unsigned long long x;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(x) : "l"(p) : "memory");
    return x;
#else
    return atomicCAS(p,0ULL,0ULL);
#endif
}

template<class Weight>
__device__ __forceinline__ void relax_group(
    const int* cols,const Weight* weight,unsigned pos,unsigned end,double d,
    unsigned long long* labels,int* epochs,int epoch,double upper,
    int* near_ids,int* far_ids,int* near_size,int* far_size,int* stale) {
    bool near_push=false,far_push=false;
    int v=0;
    if(pos<end) {
        v=cols[pos];
        const double cand=d+static_cast<double>(weight[pos]);
        const auto raw=static_cast<unsigned long long>(
            __double_as_longlong(cand == 0.0 ? 0.0 : cand));
        // Nonnegative distances decrease monotonically. CAS-free reads
        // can only overestimate a slot. atomicMin decides the winner.
        if(raw < read_monotone(labels+v)) {
            const auto old=atomicMin(labels+v,raw);
            if(raw < old) {
                if(cand<upper) {
                    near_push=atomicExch(epochs+v,epoch)!=epoch;
                    if(old < 0x7ff0000000000000ULL && __longlong_as_double(old)>=upper)
                        atomicAdd(stale,1);
                } else far_push=old == 0x7ff0000000000000ULL;
            }
        }
    }
    append_warp(near_ids,near_size,v,near_push);
    append_warp(far_ids,far_size,v,far_push);
}

template<class Weight, bool Split>
__global__ void local_delta_kernel(
    const int* offsets, const int* indices, const Weight* weight,
    unsigned long long* labels, int* a, int* b, int* c, int* epochs,
    int* counters, GridDeltaState start, int n, std::uint64_t bucket_limit) {
    auto grid = cooperative_groups::this_grid();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int Width = Split ? kSsspLocalGroup : 4;
    constexpr int Tile = kSsspLocalTile;
    static_assert(Width >= 4 && Width <= 32 && (Width & (Width-1)) == 0,
                  "SSSP row width must divide a warp");
    const int stride = gridDim.x * blockDim.x / Width;
    int* current = start.current == 0 ? a : (start.current == 1 ? b : c);
    int* next = start.next == 0 ? a : (start.next == 1 ? b : c);
    int* future = start.future == 0 ? a : (start.future == 1 ? b : c);
    int size = start.size;
    int epoch = start.epoch;
    std::uint64_t bucket = start.stats.buckets;
    std::uint64_t phase = start.in_bucket;
    // Rotate counters. During the following round a slow reader may
    // still access the preceding slot. Clear only two slots ahead of it.
    for (int step = 0; step < kLocalDeltaSteps; ++step) {
        const int slot = epoch & 3;
        const int far = static_cast<int>(bucket & 3);
        if (tid == 0) {
            counters[(slot+1)&3] = 0;
            counters[4+((far+1)&3)] = 0;
            counters[8+((far+1)&3)] = 0;
        }
        ++epoch;
        const double lower = static_cast<double>(bucket) * 16.0;
        const double upper = lower + 16.0;
        if (Split) {
            constexpr int Rows=32/Width;
            const int tile_capacity=(n-tile_list_offset)/2;
            int* tiles=counters+tile_list_offset;
            if(!tid)counters[12+((slot+1)&3)]=0;
            for (long long base=static_cast<long long>(warp)*Rows; base<size; base+=stride) {
                const long long index=base+lane/Width;
                int u=0,begin=0,end=0,ticket=-1;
                double distance=0.;
                if(index<size && !(lane&(Width-1))) {
                    u=current[index];
                    distance=__longlong_as_double(read_monotone(labels+u));
                    if(distance>=lower && distance<upper) {
                        begin=offsets[u];
                        end=offsets[u+1];
                        if(end-begin>=Tile) {
                            const int jobs=1+(end-begin-1)/Tile;
                            const int first=atomicAdd(counters+12+slot,jobs);
                            // Even a partial reservation supplies valid work.
                            // The row group consumes its unsplit suffix.
                            if(first<tile_capacity)ticket=first;
                        }
                    }
                }
                const int local=lane&(Width-1);
                u=__shfl_sync(0xffffffffU,u,0,Width);
                begin=__shfl_sync(0xffffffffU,begin,0,Width);
                end=__shfl_sync(0xffffffffU,end,0,Width);
                ticket=__shfl_sync(0xffffffffU,ticket,0,Width);
                distance=__shfl_sync(0xffffffffU,distance,0,Width);
                if(ticket>=0) {
                    const int parts=min(1+(end-begin-1)/Tile,tile_capacity-ticket);
                    for (int i=local;i<parts;i+=Width) {
                        tiles[2*(ticket+i)]=u;
                        tiles[2*(ticket+i)+1]=begin+i*Tile;
                    }
                    begin+=min(static_cast<unsigned>(end-begin),static_cast<unsigned>(parts)*Tile);
                }
                unsigned j=static_cast<unsigned>(begin)+local;
                while(__any_sync(0xffffffffU,j<static_cast<unsigned>(end))) {
                    relax_group(indices,weight,j,end,distance,labels,epochs,epoch,upper,
                                next,future,counters+slot,counters+4+far,counters+8+far);
                    j+=Width;
                }
            }
            grid.sync();
            const int task_count=min(counters[12+slot],tile_capacity);
            for (int id=warp;id<task_count;id+=gridDim.x*blockDim.x/32) {
                const int u=tiles[2*id];
                const unsigned from=tiles[2*id+1];
                const unsigned to=min(from+Tile,static_cast<unsigned>(offsets[u+1]));
                // Its first read placed this source in the current bucket.
                // A concurrent shorter path stays in that bucket, also
                // re-enqueuing the source for a subsequent full traversal.
                const double distance=__longlong_as_double(read_monotone(labels+u));
                for (unsigned batch=from;batch<to;batch+=32U)
                    relax_group(indices,weight,batch+lane,to,distance,labels,epochs,epoch,upper,
                                next,future,counters+slot,counters+4+far,counters+8+far);
            }
        } else {
            // Eight four-lane groups within a warp. All lanes participate
            // in the ballots, including the last partial group of rows.
            for (long long base = warp * 8; base < size; base += stride) {
                const long long index = base + (lane >> 2);
                int pos = 0, end = 0;
                double distance = 0.0;
                if (index < size && (lane & 3) == 0) {
                    const int u = current[index];
                    distance = __longlong_as_double(atomicCAS(labels+u, 0ULL, 0ULL));
                    if (distance >= lower && distance < upper) {
                        pos = offsets[u];
                        end = offsets[u+1];
                    }
                }
                long long j = static_cast<long long>(__shfl_sync(0xffffffffU, pos, 0, 4)) + (lane & 3);
                end = __shfl_sync(0xffffffffU, end, 0, 4);
                distance = __shfl_sync(0xffffffffU, distance, 0, 4);
                while (__any_sync(0xffffffffU, j < end)) {
                    bool near_push = false, far_push = false;
                    int v = 0;
                    if (j < end) {
                        v = indices[j];
                        const double candidate = distance + static_cast<double>(weight[j]);
                        const unsigned long long raw = static_cast<unsigned long long>(
                            __double_as_longlong(candidate == 0.0 ? 0.0 : candidate));
                        const double old = __longlong_as_double(atomicMin(labels + v, raw));
                        if (candidate < old) {
                            if (candidate < upper) {
                                near_push = atomicExch(epochs + v, epoch) != epoch;
                                if (isfinite(old) && old >= upper)
                                    atomicAdd(counters + 8 + far, 1);
                            } else {
                                far_push = !isfinite(old);
                            }
                        }
                    }
                    append_warp(next, counters+slot, v, near_push);
                    append_warp(future, counters+4+far, v, far_push);
                    j += 4;
                }
            }
        }
        grid.sync();
        const volatile int* published = counters;
        const int count = published[slot];
        ++phase;
        if (tid == 0) {
            ++start.stats.rounds;
            start.stats.enqueued += count;
            if (count > start.stats.peak) start.stats.peak = count;
        }
        if (count) {
            if (phase >= static_cast<std::uint64_t>(n)+1U) {
                start.status = -1;
                break;
            }
            int* old = current;
            current = next;
            next = old;
            size = count;
        } else {
            const int pending = published[4+far];
            const int live = pending - published[8+far];
            ++bucket;
            phase = 0;
            if (live < 0 || pending > n) {
                start.status = -2;
                break;
            }
            if (!live) {
                start.status = 1;
                break;
            }
            if (bucket >= bucket_limit) {
                start.status = -3;
                break;
            }
            if (tid == 0) start.stats.promoted += live;
            int* old = current;
            current = future;
            future = old;
            size = pending;
        }
    }
    if (tid == 0) {
        start.stats.buckets = bucket;
        ++start.stats.batches;
        start.in_bucket = phase;
        start.epoch = epoch;
        start.size = size;
        start.current = current == a ? 0 : (current == b ? 1 : 2);
        start.next = next == a ? 0 : (next == b ? 1 : 2);
        start.future = future == a ? 0 : (future == b ? 1 : 2);
        *reinterpret_cast<GridDeltaState*>(counters+16) = start;
    }
}

void check_local_delta(cudaError_t status, const char* action) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}

template<class Weight>
bool run_grid_delta(
    int device, int n, bool split, int* grid_blocks, const int* offsets, const int* indices,
    const Weight* weights, double* distances, int* current, int* next, int* future,
    int* epochs, int* scratch, std::uint64_t bucket_limit, cudaStream_t stream,
    SsspLocalStats* stats) {
    int supported = 0, sms = 0, per_sm = 0;
    check_local_delta(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch,
                                              device), "query SSSP cooperative support");
    if (!supported) return false;
    check_local_delta(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
                      "query SSSP multiprocessors");
    constexpr int threads = 128;
    const auto kernel = split ? local_delta_kernel<Weight, true> :
                                local_delta_kernel<Weight, false>;
    check_local_delta(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                          &per_sm, kernel, threads, 0),
                      "query SSSP cooperative occupancy");
    const int blocks = split ? sms * (per_sm < kSsspBlocksPerSm ? per_sm : kSsspBlocksPerSm)
                             : (sms * per_sm < 48 ? sms * per_sm : 48);
    if (blocks <= 0) return false;
    *grid_blocks = blocks;
    static_assert(sizeof(GridDeltaState)+16*sizeof(int) <= tile_list_offset*sizeof(int),
                  "SSSP checkpoint must fit settled storage");
    GridDeltaState state{};
    // initialize_sssp_delta cleared the settled array and seeded queue 0.
    while (!state.status) {
        if (state.epoch == 0 || state.epoch > INT_MAX - kLocalDeltaSteps) {
            check_local_delta(cudaMemsetAsync(epochs, 0, static_cast<std::size_t>(n)*sizeof(int), stream),
                              "clear local SSSP membership");
            state.epoch = 0;
            ++state.stats.clears;
        }
        void* args[] = {&offsets, &indices, &weights, &distances, &current, &next,
                        &future, &epochs, &scratch, &state, &n, &bucket_limit};
        check_local_delta(cudaLaunchCooperativeKernel(
                              reinterpret_cast<const void*>(kernel),
                              dim3(blocks), dim3(threads), args, 0, stream),
                          "launch local SSSP rounds");
        check_local_delta(cudaMemcpyAsync(&state, scratch+16, sizeof(state),
                                          cudaMemcpyDeviceToHost, stream),
                          "read SSSP checkpoint");
        check_local_delta(cudaStreamSynchronize(stream), "finish local SSSP rounds");
    }
    if (state.status < 0)
        throw std::runtime_error("local SSSP exceeded a bucket or light-round guard");
    *stats = state.stats;
    stats->control_bytes = sizeof(state) * state.stats.batches;
    return true;
}

// The caller has certified integral nonnegative labels. Preserve infinity
// and reserve a second code so out-of-domain labels cannot silently wrap.
template <typename Code>
__global__ void encode_sssp_kernel(
    const double* distances, Code* packed, std::size_t n, double limit) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double value = distances[i];
    constexpr Code absent = static_cast<Code>(~0U);
    constexpr Code invalid = absent - 1U;
    if (value == INFINITY) packed[i] = absent;
    else if (value >= 0. && value < limit && value < invalid &&
             value == floor(value)) packed[i] = static_cast<Code>(value);
    else packed[i] = invalid;
}

}  // namespace

void encode_sssp_distances(
    const double* distances, void* target, std::size_t n, std::size_t width,
    std::uint64_t limit, cudaStream_t stream) {
    if (!n) return;
    const unsigned blocks = static_cast<unsigned>((n + 255U) / 256U);
    if (width == 1U)
        encode_sssp_kernel<<<blocks,256,0,stream>>>(distances,
            static_cast<std::uint8_t*>(target), n, static_cast<double>(limit));
    else if (width == 2U)
        encode_sssp_kernel<<<blocks,256,0,stream>>>(distances,
            static_cast<std::uint16_t*>(target), n, static_cast<double>(limit));
    else if (width == 4U)
        encode_sssp_kernel<<<blocks,256,0,stream>>>(distances,
            static_cast<std::uint32_t*>(target), n, static_cast<double>(limit));
    else throw std::invalid_argument("Invalid SSSP transfer width");
    check_launch("encode exact SSSP distances");
}

bool run_local_delta16(
    int device, int n, bool split, int* grid_blocks,
    const int* offsets, const int* indices,
    const void* weights, runtime::SsspWeightEncoding encoding,
    double* distances, int* current, int* next, int* future,
    int* epochs, int* scratch, std::uint64_t bucket_limit, cudaStream_t stream,
    SsspLocalStats* stats) {
    if (n < 4096 || !indices || !weights) return false;
    if (encoding == runtime::SsspWeightEncoding::U8Exact)
        return run_grid_delta(device, n, split, grid_blocks, offsets, indices,
            static_cast<const unsigned char*>(weights), distances, current, next, future,
            epochs, scratch, bucket_limit, stream, stats);
    return run_grid_delta(device, n, split, grid_blocks, offsets, indices,
        static_cast<const double*>(weights), distances, current, next, future,
        epochs, scratch, bucket_limit, stream, stats);
}

void initialize_sssp_delta(
    double* distances,
    int* settled,
    int* r_flags,
    std::size_t owned_count,
    int source_local,
    cudaStream_t stream, int* initial_frontier) {
    if (owned_count == 0) {
        if (source_local >= 0) {
            throw std::invalid_argument(
                "empty SSSP partition cannot own the source");
        }
        return;
    }
    if (!distances || !settled || !r_flags || source_local < -1 ||
        (source_local >= 0 &&
         static_cast<std::size_t>(source_local) >= owned_count)) {
        throw std::invalid_argument("invalid SSSP initialization state");
    }
    initialize_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
        distances, settled, r_flags, owned_count, source_local, initial_frontier);
    check_launch("partitioned SSSP initialization");
}

void advance_sssp_future(
    const double* distances, const int* future, int* future_count,
    int* frontier, int* frontier_count, std::size_t owned_count,
    std::uint64_t bucket, double delta, cudaStream_t stream) {
    if (!owned_count) return;
    if (!distances || !future || !future_count || !frontier || !frontier_count ||
        bucket == kSsspNoBucket || delta != 16.0)
        throw std::invalid_argument("invalid SSSP future queue");
    const unsigned int grid = grid_size(owned_count);
    // A grid-stride pass avoids copying the queue length to the host and
    // launching a full graph's worth of blocks on a narrow wavefront.
    advance_future_kernel<<<grid < 128U ? grid : 128U, 256, 0, stream>>>(
        distances, future, future_count, frontier, frontier_count, bucket, delta);
    check_launch("partitioned SSSP future queue");
}

void select_sssp_bucket_frontier(
    const double* distances,
    const int* settled,
    int* frontier,
    int* frontier_count,
    std::size_t owned_count,
    std::uint64_t bucket,
    double delta,
    cudaStream_t stream,
    SsspControlPolicy policy) {
    if (owned_count == 0) return;
    if (!distances || !settled || !frontier || !frontier_count ||
        bucket == kSsspNoBucket || !std::isfinite(delta) || delta <= 0.0) {
        throw std::invalid_argument("invalid SSSP bucket selection state");
    }
    if (policy == SsspControlPolicy::Warp) {
        select_bucket_warp_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
            distances, settled, frontier, frontier_count, owned_count, bucket, delta);
    } else {
        select_bucket_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
            distances, settled, frontier, frontier_count, owned_count, bucket, delta);
    }
    check_launch("partitioned SSSP bucket selection");
}

void reset_sssp_remote_candidates(
    double* candidates,
    std::size_t count,
    cudaStream_t stream) {
    if (count == 0) return;
    if (!candidates) {
        throw std::invalid_argument("invalid SSSP remote candidate state");
    }
    reset_candidates_kernel<<<grid_size(count), 256, 0, stream>>>(
        candidates, count);
    check_launch("partitioned SSSP remote candidate reset");
}

template <typename Weight, bool DirectQueue>
void relax_sssp_delta_edges_typed(
    const int* offsets,
    const int* indices,
    const Weight* weights,
    const int* owners,
    const int* halo_route_slots,
    double* distances,
    const int* settled,
    const int* frontier,
    std::size_t frontier_count,
    int* next_flags,
    int* r_flags,
    double* remote_candidates,
    std::size_t owned_count,
    int partition_id,
    std::uint64_t current_bucket,
    double delta,
    bool light,
    cudaStream_t stream,
    SsspRelaxPolicy policy,
    SsspAtomicMinPolicy atomic_min_policy, SsspNextFrontier next) {
    if (frontier_count == 0) return;
    if (!offsets || !owners || !halo_route_slots || !distances || !settled ||
        !frontier || !next_flags || !r_flags || owned_count == 0 ||
        frontier_count > owned_count || partition_id < 0 ||
        current_bucket == kSsspNoBucket || !std::isfinite(delta) ||
        delta <= 0.0) {
        throw std::invalid_argument("invalid SSSP relaxation state");
    }
    if (atomic_min_policy == SsspAtomicMinPolicy::NativeU64) {
    if (policy == SsspRelaxPolicy::Warp) {
        const unsigned int blocks = static_cast<unsigned int>((frontier_count + 7U) / 8U);
        relax_edges_warp_kernel<true, Weight, DirectQueue><<<blocks, 256, 0, stream>>>(
            offsets, indices, weights, owners, halo_route_slots, distances,
            settled, frontier, frontier_count, next_flags, r_flags,
            remote_candidates, owned_count, partition_id, current_bucket, delta, light, next);
    } else {
        relax_edges_kernel<true, Weight, DirectQueue><<<grid_size(frontier_count), 256, 0, stream>>>(
            offsets, indices, weights, owners, halo_route_slots, distances,
            settled, frontier, frontier_count, next_flags, r_flags,
            remote_candidates, owned_count, partition_id, current_bucket, delta, light, next);
    }
    } else {
    if (policy == SsspRelaxPolicy::Warp) {
        const unsigned int blocks = static_cast<unsigned int>((frontier_count + 7U) / 8U);
        relax_edges_warp_kernel<false, Weight, DirectQueue><<<blocks, 256, 0, stream>>>(
            offsets, indices, weights, owners, halo_route_slots, distances,
            settled, frontier, frontier_count, next_flags, r_flags,
            remote_candidates, owned_count, partition_id, current_bucket, delta, light, next);
    } else {
        relax_edges_kernel<false, Weight, DirectQueue><<<grid_size(frontier_count), 256, 0, stream>>>(
            offsets, indices, weights, owners, halo_route_slots, distances,
            settled, frontier, frontier_count, next_flags, r_flags,
            remote_candidates, owned_count, partition_id, current_bucket, delta, light, next);
    }
    }
    check_launch(light ? "partitioned SSSP light relaxation"
                       : "partitioned SSSP heavy relaxation");
}

void relax_sssp_delta_edges(
    const int* offsets,
    const int* indices,
    const void* weights,
    const int* owners,
    const int* halo_route_slots,
    double* distances,
    const int* settled,
    const int* frontier,
    std::size_t frontier_count,
    int* next_flags,
    int* r_flags,
    double* remote_candidates,
    std::size_t owned_count,
    int partition_id,
    std::uint64_t current_bucket,
    double delta,
    bool light,
    cudaStream_t stream,
    SsspRelaxPolicy policy,
    SsspAtomicMinPolicy atomic_min_policy,
    gpu_easygraph::runtime::SsspWeightEncoding weight_encoding, SsspNextFrontier next) {
    using gpu_easygraph::runtime::SsspWeightEncoding;
    if (!next.valid_future() || next.epoch < 0 || (next.epoch > 0 && (!light || !next.vertices || !next.count)))
        throw std::invalid_argument("invalid SSSP direct frontier descriptor");
    if (weight_encoding == SsspWeightEncoding::U8Exact) {
        if (next.epoch > 0)
            relax_sssp_delta_edges_typed<std::uint8_t, true>(offsets, indices, static_cast<const std::uint8_t*>(weights), owners, halo_route_slots,
                distances, settled, frontier, frontier_count, next_flags, r_flags, remote_candidates,
                owned_count, partition_id, current_bucket, delta, light, stream, policy, atomic_min_policy, next);
        else
            relax_sssp_delta_edges_typed<std::uint8_t, false>(offsets, indices, static_cast<const std::uint8_t*>(weights), owners, halo_route_slots,
                distances, settled, frontier, frontier_count, next_flags, r_flags, remote_candidates,
                owned_count, partition_id, current_bucket, delta, light, stream, policy, atomic_min_policy, next);
    }
    else if (weight_encoding == SsspWeightEncoding::F64) {
        if (next.epoch > 0)
            relax_sssp_delta_edges_typed<double, true>(offsets, indices, static_cast<const double*>(weights), owners, halo_route_slots,
                distances, settled, frontier, frontier_count, next_flags, r_flags, remote_candidates,
                owned_count, partition_id, current_bucket, delta, light, stream, policy, atomic_min_policy, next);
        else
            relax_sssp_delta_edges_typed<double, false>(offsets, indices, static_cast<const double*>(weights), owners, halo_route_slots,
                distances, settled, frontier, frontier_count, next_flags, r_flags, remote_candidates,
                owned_count, partition_id, current_bucket, delta, light, stream, policy, atomic_min_policy, next);
    }
    else throw std::invalid_argument("unknown SSSP kernel weight encoding");
}

void pack_touched_sssp_routes(
    double* candidates, const int* owners, void* entries, const int* count,
    std::size_t capacity, cudaStream_t stream, runtime::SsspWireEncoding encoding) {
    if (!capacity) return;
    if (!candidates || !owners || !entries || !count)
        throw std::invalid_argument("invalid SSSP touched route storage");
    const unsigned int available = grid_size(capacity);
    const unsigned int blocks = available < 64U ? available : 64U;
    if (encoding == runtime::SsspWireEncoding::U32Exact)
        pack_touched_kernel<<<blocks, 256, 0, stream>>>(
            candidates, owners, static_cast<runtime::SsspRelaxationU32*>(entries), count);
    else
        pack_touched_kernel<<<blocks, 256, 0, stream>>>(
            candidates, owners, static_cast<runtime::SsspRelaxation*>(entries), count);
    check_launch("pack SSSP touched routes");
}

template <typename Wire>
void compact_route_typed(const double* candidates,const int* owner_local_ids,void* compact,
    std::size_t capacity,int* compact_count,cudaStream_t stream,SsspControlPolicy policy,double bound) {
    Wire* output=static_cast<Wire*>(compact);
    if (policy==SsspControlPolicy::Warp)
        compact_route_warp_kernel<Wire><<<grid_size(capacity),256,0,stream>>>(candidates,owner_local_ids,output,capacity,compact_count,bound);
    else
        compact_route_kernel<Wire><<<grid_size(capacity),256,0,stream>>>(candidates,owner_local_ids,output,capacity,compact_count,bound);
}

void compact_sssp_relaxation_route(const double* candidates,const int* owner_local_ids,void* compact,
    std::size_t capacity,int* compact_count,cudaStream_t stream,SsspControlPolicy policy,
    gpu_easygraph::runtime::SsspWireEncoding wire_encoding,double maximum_distance) {
    if (capacity==0) return;
    if (!candidates || !owner_local_ids || !compact || !compact_count)
        throw std::invalid_argument("invalid SSSP route compaction state");
    using namespace gpu_easygraph::runtime;
    if (wire_encoding==SsspWireEncoding::U32Exact)
        compact_route_typed<SsspRelaxationU32>(candidates,owner_local_ids,compact,capacity,compact_count,stream,policy,maximum_distance);
    else
        compact_route_typed<SsspRelaxation>(candidates,owner_local_ids,compact,capacity,compact_count,stream,policy,maximum_distance);
    check_launch("partitioned SSSP route compaction");
}

template <typename Wire, bool DirectQueue>
void apply_owner_typed(const void* candidates,std::size_t count,double* distances,const int* settled,
    int* next_flags,std::size_t owned_count,std::uint64_t current_bucket,double delta,
    bool enqueue_current_bucket,cudaStream_t stream,SsspAtomicMinPolicy atomic_min_policy, SsspNextFrontier next) {
    const Wire* input=static_cast<const Wire*>(candidates);
    if (atomic_min_policy==SsspAtomicMinPolicy::NativeU64)
        apply_owner_kernel<true,Wire,DirectQueue><<<grid_size(count),256,0,stream>>>(input,count,distances,settled,next_flags,owned_count,current_bucket,delta,enqueue_current_bucket,next);
    else
        apply_owner_kernel<false,Wire,DirectQueue><<<grid_size(count),256,0,stream>>>(input,count,distances,settled,next_flags,owned_count,current_bucket,delta,enqueue_current_bucket,next);
}

void apply_sssp_owner_relaxations(const void* candidates,std::size_t count,double* distances,
    const int* settled,int* next_flags,std::size_t owned_count,std::uint64_t current_bucket,
    double delta,bool enqueue_current_bucket,cudaStream_t stream,SsspAtomicMinPolicy atomic_min_policy,
    gpu_easygraph::runtime::SsspWireEncoding wire_encoding, SsspNextFrontier next) {
    if (count==0) return;
    if (!candidates || !distances || !settled || !next_flags || owned_count==0 ||
        current_bucket==kSsspNoBucket || !std::isfinite(delta) || delta<=0.)
        throw std::invalid_argument("invalid SSSP owner combine state");
    if (!next.valid_future() || next.epoch < 0 || (next.epoch > 0 && (!enqueue_current_bucket || !next.vertices || !next.count)))
        throw std::invalid_argument("invalid SSSP direct owner frontier descriptor");
    using namespace gpu_easygraph::runtime;
    if (wire_encoding==SsspWireEncoding::U32Exact) {
        if (next.epoch > 0)
            apply_owner_typed<SsspRelaxationU32,true>(candidates,count,distances,settled,next_flags,owned_count,current_bucket,delta,enqueue_current_bucket,stream,atomic_min_policy,next);
        else
            apply_owner_typed<SsspRelaxationU32,false>(candidates,count,distances,settled,next_flags,owned_count,current_bucket,delta,enqueue_current_bucket,stream,atomic_min_policy,next);
    }
    else {
        if (next.epoch > 0)
            apply_owner_typed<SsspRelaxation,true>(candidates,count,distances,settled,next_flags,owned_count,current_bucket,delta,enqueue_current_bucket,stream,atomic_min_policy,next);
        else
            apply_owner_typed<SsspRelaxation,false>(candidates,count,distances,settled,next_flags,owned_count,current_bucket,delta,enqueue_current_bucket,stream,atomic_min_policy,next);
    }
    check_launch("partitioned SSSP owner min-combine");
}

void compact_sssp_vertex_flags(
    const int* flags,
    int* frontier,
    std::size_t owned_count,
    int* frontier_count,
    cudaStream_t stream,
    SsspControlPolicy policy) {
    if (owned_count == 0) return;
    if (!flags || !frontier || !frontier_count) {
        throw std::invalid_argument("invalid SSSP vertex compaction state");
    }
    if (policy == SsspControlPolicy::Warp) {
        compact_flags_warp_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
            flags, frontier, owned_count, frontier_count);
    } else {
        compact_flags_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
            flags, frontier, owned_count, frontier_count);
    }
    check_launch("partitioned SSSP vertex compaction");
}

void settle_sssp_r_vertices(
    const int* r_flags,
    int* settled,
    std::size_t owned_count,
    cudaStream_t stream) {
    if (owned_count == 0) return;
    if (!r_flags || !settled) {
        throw std::invalid_argument("invalid SSSP settle state");
    }
    settle_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
        r_flags, settled, owned_count);
    check_launch("partitioned SSSP settle bucket");
}

void find_sssp_minimum_bucket(
    const double* distances,
    const int* settled,
    std::uint64_t* minimum_bucket,
    std::size_t owned_count,
    double delta,
    cudaStream_t stream,
    SsspControlPolicy policy) {
    if (owned_count == 0) return;
    if (!distances || !settled || !minimum_bucket ||
        !std::isfinite(delta) || delta <= 0.0) {
        throw std::invalid_argument("invalid SSSP minimum bucket state");
    }
    if (policy == SsspControlPolicy::Warp) {
        minimum_bucket_warp_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
            distances, settled, minimum_bucket, owned_count, delta);
    } else {
        minimum_bucket_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
            distances, settled, minimum_bucket, owned_count, delta);
    }
    check_launch("partitioned SSSP minimum bucket");
}

}  // namespace partitioned
}  // namespace gpu_easygraph
