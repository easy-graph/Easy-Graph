#include "partitioned/wcc_partitioned.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace gpu_easygraph {
namespace partitioned {
namespace sampled_wcc {
#include "../../../easygraph/gpu/_union.cuh"
}
namespace {

using sampled_wcc::root_of;

// Hooking and compression can observe another block lowering the same label.
__device__ __forceinline__ unsigned long long load_label(std::uint64_t* label) {
#if __CUDA_ARCH__ >= 700
    unsigned long long value;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(value) : "l"(label) : "memory");
    return value;
#else
    return atomicAdd(reinterpret_cast<unsigned long long*>(label), 0ULL);
#endif
}

__device__ __forceinline__ void lower_label(
    std::uint64_t* label, unsigned long long candidate, int* changed) {
    if (atomicMin(reinterpret_cast<unsigned long long*>(label), candidate) > candidate)
        atomicExch(changed, 1);
}

__global__ void initialize_labels_kernel(
    const std::uint64_t* local_to_global,
    std::uint64_t* labels,
    std::size_t count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) labels[index] = local_to_global[index];
}

__device__ int find_owned_local(
    const std::uint64_t* local_to_global,
    std::size_t owned_count,
    std::uint64_t global_id) {
    std::size_t low = 0;
    std::size_t high = owned_count;
    while (low < high) {
        const std::size_t middle = low + (high - low) / 2U;
        const std::uint64_t observed = local_to_global[middle];
        if (observed < global_id) {
            low = middle + 1U;
        } else {
            high = middle;
        }
    }
    return low < owned_count && local_to_global[low] == global_id
        ? static_cast<int>(low)
        : -1;
}

__global__ void hook_kernel(
    const int* offsets,
    const int* indices,
    const int* owners,
    std::uint64_t* labels,
    std::size_t owned_count,
    int partition_id,
    bool boundary,
    int* changed) {
    const std::size_t row =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= owned_count) return;
    for (int edge = offsets[row]; edge < offsets[row + 1U]; ++edge) {
        const int neighbor = indices[edge];
        const bool is_boundary = owners[neighbor] != partition_id;
        if (is_boundary != boundary) continue;
        const auto source_label = load_label(labels + row);
        const auto neighbor_label = load_label(labels + neighbor);
        if (neighbor_label < source_label)
            lower_label(labels + row, neighbor_label, changed);
        else if (!is_boundary && static_cast<std::size_t>(neighbor) < owned_count &&
                 source_label < neighbor_label)
            lower_label(labels + neighbor, source_label, changed);
    }
}

__global__ void compress_kernel(
    const std::uint64_t* local_to_global,
    std::uint64_t* labels,
    std::size_t owned_count,
    int* changed) {
    const std::size_t row =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= owned_count) return;
    const auto initial = load_label(labels + row);
    auto value = initial;
    // Each hop strictly decreases a global label.  The bound prevents a
    // malformed device state from spinning; later global iterations continue
    // compression when a chain is longer.
    for (int hop = 0; hop < 64; ++hop) {
        const int parent_local = find_owned_local(
            local_to_global, owned_count, value);
        if (parent_local < 0) break;
        const auto parent = load_label(labels + parent_local);
        if (parent >= value) break;
        value = parent;
    }
    if (value < initial) lower_label(labels + row, value, changed);
}

template <typename Wire>
__global__ void pack_kernel(
    const std::uint64_t* labels,
    const int* local_ids,
    Wire* packed,
    std::size_t count, const int* parents) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const int owner = local_ids[index];
        packed[index] = static_cast<Wire>(labels[parents ? parents[owner] : owner]);
    }
}

__global__ void initialize_local_parents_kernel(int* parents, std::size_t count) {
    const std::size_t row = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (row < count) parents[row] = static_cast<int>(row);
}

// Every link strictly decreases an owner-local ID. CAS only hooks a root;
// concurrent path halving preserves connectivity and cannot introduce cycles.
__device__ __forceinline__ void union_pair(int* parents, int row, int neighbor) {
    int left = root_of(parents, row);
    int right = root_of(parents, neighbor);
    while (left != right) {
        const int high = left > right ? left : right;
        const int low = left < right ? left : right;
        const int prior = atomicCAS(parents + high, high, low);
        if (prior == high || prior == low) break;
        left = root_of(parents, prior);
        right = root_of(parents, low);
    }
}

// Finish short CSR rows in one lane. Lanes in the same warp then
// cooperate on the remaining row tails, including the last partial warp.
// Every local arc is still visited even for an outgoing-only weak graph.
__global__ void union_row_groups(
    const int* offsets, const int* indices, int* parents, std::size_t count,
    std::size_t parent_count) {
    constexpr int head = 8;
    const unsigned lane = threadIdx.x & 31U;
    const std::size_t row = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const int begin = row < count ? offsets[row] : 0;
    const int end = row < count ? offsets[row + 1U] : 0;
    const int size = end - begin;
    for (int j = 0; j < head && j < size; ++j) {
        const int other = indices[begin + j];
        if (static_cast<std::size_t>(other) < parent_count && other != row)
            union_pair(parents, static_cast<int>(row), other);
    }
    unsigned tails = __ballot_sync(0xffffffffU, size > head);
    while (tails) {
        const int src = __ffs(tails) - 1;
        const int u = __shfl_sync(0xffffffffU, static_cast<int>(row), src);
        const int start = __shfl_sync(0xffffffffU, begin, src);
        const int stop = __shfl_sync(0xffffffffU, end, src);
        for (std::size_t j = static_cast<std::size_t>(start) + head + lane;
             j < static_cast<std::size_t>(stop); j += 32U) {
            const int other = indices[j];
            if (static_cast<std::size_t>(other) < parent_count && other != u)
                union_pair(parents, u, other);
        }
        tails &= tails - 1U;
    }
}

template <bool UniqueEdges>
__global__ void union_local_edges_kernel(const int* offsets, const int* indices,
                                        int* parents, std::size_t owned_count, std::size_t parent_count) {
    const std::size_t thread = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t row = thread / 32U;
    if (row >= owned_count) return;
    const int lane = threadIdx.x & 31;
    for (std::int64_t edge = static_cast<std::int64_t>(offsets[row]) + lane;
         edge < offsets[row + 1U]; edge += 32) {
        const int neighbor = indices[edge];
        if (static_cast<std::size_t>(neighbor) >= parent_count || neighbor == row) continue;
        // The undirected contract stores both orientations. One owner-local
        // orientation suffices for union; duplicate parallel edges remain safe.
        if (UniqueEdges && static_cast<std::size_t>(neighbor) < row) continue;
        union_pair(parents, static_cast<int>(row), neighbor);
    }
}

__global__ void compress_local_parents_kernel(int* parents, std::size_t count) {
    const std::size_t row = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (row < count) atomicMin(parents + row, root_of(parents, static_cast<int>(row)));
}

__global__ void project_component_labels_kernel(const int* parents,
                                               std::uint64_t* labels,
                                               std::size_t count) {
    const std::size_t row = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (row < count && parents[row] != row) labels[row] = labels[parents[row]];
}

__device__ __forceinline__ void combine_boundary_label(
    std::uint64_t* root, unsigned long long candidate, int* changed) {
#if __CUDA_ARCH__ >= 700
    // Roots only decrease. On older devices load_label itself costs an RMW.
    if (candidate >= load_label(root)) return;
#endif
    lower_label(root, candidate, changed);
}

__global__ void combine_boundary_components_kernel(
    const int* sources, const int* neighbors, std::size_t count,
    const int* parents, std::uint64_t* labels, int* changed) {
    const std::size_t edge = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (edge >= count) return;
    const int root = parents[sources[edge]];
    combine_boundary_label(labels + root, labels[neighbors[edge]], changed);
}

__global__ void combine_boundary_components_csr_kernel(
    const int* offsets, const int* indices, std::size_t owned_count,
    const int* parents, std::uint64_t* labels, int* changed) {
    const std::size_t thread = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t row = thread / 32U;
    if (row >= owned_count) return;
    const int lane = threadIdx.x & 31;
    // Parent compression has completed before this phase. Each complete warp
    // reuses its row's fixed root and CSR interval; halo labels are the same
    // completed receive snapshot used by the COO implementation.
    const int root = __shfl_sync(0xffffffffU, lane == 0 ? parents[row] : 0, 0);
    const int begin = __shfl_sync(0xffffffffU, lane == 0 ? offsets[row] : 0, 0);
    const int end = __shfl_sync(0xffffffffU, lane == 0 ? offsets[row + 1U] : 0, 0);
    for (std::int64_t edge = static_cast<std::int64_t>(begin) + lane; edge < end; edge += 32) {
        const int neighbor = indices[edge];
        if (static_cast<std::size_t>(neighbor) < owned_count) continue;
        combine_boundary_label(labels + root, labels[neighbor], changed);
    }
}

// A vertex may have a different local parent at each endpoint. Propagate
// only minima of component labels, never partition-local parent indices.
// A whole warp that targets the same parent can reduce before contending.
template <typename Wire>
__global__ void merge_replica_kernel(
    const Wire* packed, const int* ids, const int* parents,
    std::uint64_t* labels, int* changed, std::size_t count) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    const int root = parents[ids[i]];
    unsigned long long candidate = packed[i];
    if ((i | std::size_t{31}) < count) {
        const int first = __shfl_sync(0xffffffffU, root, 0);
        if (__all_sync(0xffffffffU, first == root)) {
            for (int offset = 16; offset; offset >>= 1) {
                const auto other = __shfl_down_sync(0xffffffffU, candidate, offset);
                candidate = other < candidate ? other : candidate;
            }
            if (threadIdx.x & 31U) return;
        }
    }
    lower_label(labels + root, candidate, changed);
}

template <typename Wire>
__global__ void scatter_kernel(
    const Wire* packed,
    const int* local_ids,
    std::uint64_t* labels,
    std::size_t count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) labels[local_ids[index]] = packed[index];
}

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

void hook_compress(
    const int* offsets,
    const int* indices,
    const int* owners,
    const std::uint64_t* local_to_global,
    std::uint64_t* labels,
    std::size_t owned_count,
    int partition_id,
    bool boundary,
    int* changed,
    cudaStream_t stream) {
    if (owned_count == 0) return;
    if (!offsets || !owners || !local_to_global || !labels || !changed) {
        throw std::invalid_argument("invalid partitioned WCC hook state");
    }
    hook_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
        offsets, indices, owners, labels, owned_count, partition_id,
        boundary, changed);
    check_launch(boundary ? "partitioned WCC boundary hook"
                          : "partitioned WCC local hook");
    compress_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
        local_to_global, labels, owned_count, changed);
    check_launch("partitioned WCC label compression");
}

}  // namespace

void initialize_wcc_labels(
    const std::uint64_t* local_to_global,
    std::uint64_t* labels,
    std::size_t local_count,
    cudaStream_t stream) {
    if (local_count == 0) return;
    if (!local_to_global || !labels) {
        throw std::invalid_argument("invalid partitioned WCC label state");
    }
    initialize_labels_kernel<<<grid_size(local_count), 256, 0, stream>>>(
        local_to_global, labels, local_count);
    check_launch("partitioned WCC label initialization");
}

void clear_wcc_changed(int* changed, cudaStream_t stream) {
    if (!changed) return;
    const cudaError_t status = cudaMemsetAsync(changed, 0, sizeof(int), stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string("clear partitioned WCC changed flag failed: ") +
            cudaGetErrorString(status));
    }
}

namespace sampled_wcc {

__global__ void seed(int n, int k, const int* ptr, const int* col, int* p) {
    const int u = blockIdx.x*blockDim.x + threadIdx.x;
    if (u >= k) return;
    int v = u;
    if (u < n && ptr[u] < ptr[u+1]) {
        const int t = col[ptr[u]];
        if (seed_edge(u,t)) v = t;
    }
    p[u] = v;
}
template<int Picks>
__global__ void sample(int n, int k, const int* ptr, const int* col, int* p) {
    const int u = blockIdx.x*blockDim.x + threadIdx.x;
    if (u >= n) return;
    const int a=ptr[u], b=ptr[u+1];
    if (a==b) return;
    const int v=col[a];
    if (static_cast<unsigned>(v)<k && !seed_edge(u,v)) join(p,u,v);
    if (Picks>=2 && b-a>=2) {
        const int t=col[a+1];
        if (static_cast<unsigned>(t)<k) join(p,u,t);
    }
    if (Picks>=3 && b-a>=3) {
        const int t=col[b-1];
        if (static_cast<unsigned>(t)<k) join(p,u,t);
    }
}
__global__ void compress(int k, int* p, int* outside) {
    const int u = blockIdx.x*blockDim.x + threadIdx.x;
    int root=0;
    if (u<k) {
        const int first=parent_of(p,u);
        root=root_of(p,first);
        if (root!=first) atomicMin(p+u,root);
    }
    if (__syncthreads_or(root!=0) && !threadIdx.x && outside)
        atomicExch(outside,1);
}
// Join every remaining local arc regardless of ordering. A pair of
// equal observed ancestors already certifies a connection even if a
// later thread hooks that ancestor to an even smaller root.
__device__ __forceinline__ void merge(int* p,int root,int v,int k) {
    if (static_cast<unsigned>(v)<k) {
        const int r=parent_of(p,v);
        if(r!=root) join(p,root,r);
    }
}
template<int Picks,int Head,int Tile,int Threshold>
__global__ void finish(int n, int k, const int* ptr, const int* col, int* p,
                       const int* outside, std::uint64_t* scratch) {
    if(!*outside) return;
    const int lane = threadIdx.x&31;
    const int u = blockIdx.x*blockDim.x + threadIdx.x;
    const int a=u<n?ptr[u]:0;
    const int size=u<n?ptr[u+1]-a:0;
    const int len=size-(Picks==3?1:0);
    constexpr int start=Picks>1?2:1;
    int root=0;
    if (len>start) root=parent_of(p,u);
    for (int j=start; j<start+Head && j<len; ++j) merge(p,root,col[a+j],k);
    unsigned pending=__ballot_sync(0xffffffffU, len>start+Head);
    while(pending) {
        const int src=__ffs(pending)-1;
        const int from=__shfl_sync(0xffffffffU,a,src);
        const int count=__shfl_sync(0xffffffffU,len,src);
        const int r=__shfl_sync(0xffffffffU,root,src);
        int stop=count;
        // Only the suffix is deferred. Anything that cannot fit in the
        // shared workspace is joined by this warp before it leaves.
        if (count>=Threshold && count-start-Head>=Tile) {
            const int tiles=(count-start-Head)/Tile;
            int base=0;
            if (!lane) {
                base=static_cast<int>(atomicAdd(
                    reinterpret_cast<unsigned long long*>(scratch),
                    static_cast<unsigned long long>(tiles)));
            }
            base=__shfl_sync(0xffffffffU,base,0);
            const int placed=max(0,min(tiles,k-1-base));
            stop-=placed*Tile;
            const int owner=__shfl_sync(0xffffffffU,u,src);
            for(int i=lane;i<placed;i+=32) {
                scratch[1+base+i]=(static_cast<std::uint64_t>(owner)<<32)
                    | static_cast<unsigned>(from+stop+i*Tile);
            }
        }
        for (unsigned j=start+Head+lane; j<static_cast<unsigned>(stop); j+=32U)
            merge(p,r,col[from+j],k);
        pending&=pending-1;
    }
}
// Use label storage as a bounded task array before initializing the
// public labels. All tasks are published by one kernel and consumed by
// a subsequent kernel on the same stream.
template<int Tile>
__global__ void tails(int k,const int* col,int* p,const std::uint64_t* scratch) {
    const int lane=threadIdx.x&31;
    const int tasks=min(k-1,static_cast<int>(scratch[0]));
    const int warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    for (int t=warp;t<tasks;t+=gridDim.x*(blockDim.x>>5)) {
        const std::uint64_t row=scratch[t+1];
        const unsigned from=static_cast<unsigned>(row);
        const int root=parent_of(p,static_cast<int>(row>>32));
        for(int i=lane;i<Tile;i+=32) merge(p,root,col[from+i],k);
    }
}
__global__ void pack(const std::uint64_t* labels,int n,int* packed,int capacity,int* count) {
    const int u = blockIdx.x*blockDim.x + threadIdx.x;
    const auto label=u<n?labels[u]:0;
    const unsigned mask=__ballot_sync(0xffffffffU,label!=0);
    if(!mask)return;
    const unsigned lane=threadIdx.x&31;
    const int first=__shfl_sync(0xffffffffU,!lane?atomicAdd(count,__popc(mask)):0,0);
    if(label!=0) {
        const int id=first+__popc(mask & ((1U<<lane)-1U));
        if(id<capacity) {
            packed[2*id]=u;
            packed[2*id+1]=label<=0x7fffffffULL?static_cast<int>(label):-1;
        }
    }
}
}

// One complete partition. The first edges give a lower-ID forest.
// Equal roots are sufficient to omit a join, even if that root will
// subsequently be linked to an even lower one.
template<int Picks, int Head>
static void finish_sampled_wcc(int n, const int* ptr, const int* col, int* parents,
                               int* outside, std::uint64_t* scratch, cudaStream_t stream) {
    const auto grid = grid_size(n);
    sampled_wcc::seed<<<grid, 256, 0, stream>>>(n, n, ptr, col, parents);
    check_launch("seed WCC forest");
    sampled_wcc::sample<Picks><<<grid, 256, 0, stream>>>(n, n, ptr, col, parents);
    check_launch("sample WCC rows");
    clear_wcc_changed(outside, stream);
    sampled_wcc::compress<<<grid, 256, 0, stream>>>(n, parents, outside);
    check_launch("compress WCC sample");
    // A single tree already spans the entire vertex set. Otherwise
    // process every remaining arc, including asymmetric and loop arcs.
    // Before label initialization the n-word result workspace holds
    // one count and at most n-1 bounded edge ranges. Every queued tile
    // contains at least 256 edges, so INT_MAX arcs fit a signed counter.
    const auto status = cudaMemsetAsync(scratch, 0, sizeof(std::uint64_t), stream);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    sampled_wcc::finish<Picks, Head, 512, 1024><<<grid, 256, 0, stream>>>(
        n, n, ptr, col, parents, outside, scratch);
    check_launch("join remaining WCC arcs");
    sampled_wcc::tails<512><<<std::min(grid,4096U), 256, 0, stream>>>(
        n, col, parents, scratch);
    check_launch("join WCC row tails");
}

void sample_wcc_edges(const int* ptr, const int* col, int* parents, int* outside,
                      std::uint64_t* scratch, int count, cudaStream_t stream) {
    finish_sampled_wcc<3, 4>(count, ptr, col, parents, outside, scratch, stream);
}

void pack_wcc_exceptions(const std::uint64_t* labels, int vertices, int* storage,
                         int capacity, int* count, cudaStream_t stream) {
    if (vertices <= 0 || capacity < 0 || capacity > vertices / 2)
        throw std::invalid_argument("WCC exception storage out of range");
    clear_wcc_changed(count, stream);
    sampled_wcc::pack<<<grid_size(vertices), 256, 0, stream>>>(
        labels, vertices, storage, capacity, count);
    check_launch("pack nonzero WCC labels");
}

void initialize_wcc_local_parents(int* parents, std::size_t count, cudaStream_t stream) {
    if (!count) return;
    initialize_local_parents_kernel<<<grid_size(count), 256, 0, stream>>>(parents, count);
    check_launch("initialize WCC local parents");
}
void union_wcc_local_edges(const int* offsets, const int* indices, int* parents,
                          std::size_t count, cudaStream_t stream, bool unique_edges, bool adaptive,
                          std::size_t parent_count) {
    if (!count) return;
    if (!parent_count) parent_count = count;
    if (parent_count < count || (parent_count > count && unique_edges)) {
        throw std::invalid_argument("inconsistent WCC replica union bounds");
    }
    if (adaptive && !unique_edges) {
        union_row_groups<<<grid_size(count), 256, 0, stream>>>(offsets, indices, parents, count, parent_count);
    } else if (unique_edges) {
        union_local_edges_kernel<true><<<grid_size(count * 32U), 256, 0, stream>>>(
            offsets, indices, parents, count, parent_count);
    } else {
        union_local_edges_kernel<false><<<grid_size(count * 32U), 256, 0, stream>>>(
            offsets, indices, parents, count, parent_count);
    }
    check_launch("union WCC local edges");
}
void compress_wcc_local_parents(int* parents, std::size_t count, cudaStream_t stream) {
    if (!count) return;
    compress_local_parents_kernel<<<grid_size(count), 256, 0, stream>>>(parents, count);
    check_launch("compress WCC local parents");
}
void project_wcc_component_labels(const int* parents, std::uint64_t* labels,
                                 std::size_t count, cudaStream_t stream) {
    if (!count) return;
    project_component_labels_kernel<<<grid_size(count), 256, 0, stream>>>(parents, labels, count);
    check_launch("project WCC component labels");
}
void combine_wcc_boundary_components(const int* sources, const int* neighbors,
    std::size_t count, const int* parents, std::uint64_t* labels,
    int* changed, cudaStream_t stream) {
    if (!count) return;
    combine_boundary_components_kernel<<<grid_size(count), 256, 0, stream>>>(
        sources, neighbors, count, parents, labels, changed);
    check_launch("combine WCC boundary components");
}

void combine_wcc_boundary_components_csr(const int* offsets, const int* indices,
    std::size_t owned_count, const int* parents, std::uint64_t* labels,
    int* changed, cudaStream_t stream) {
    if (!owned_count) return;
    combine_boundary_components_csr_kernel<<<grid_size(owned_count * 32U), 256, 0, stream>>>(
        offsets, indices, owned_count, parents, labels, changed);
    check_launch("combine WCC boundary components from CSR");
}

void local_wcc_hook_compress(
    const int* offsets,
    const int* indices,
    const int* owners,
    const std::uint64_t* local_to_global,
    std::uint64_t* labels,
    std::size_t owned_count,
    int partition_id,
    int* changed,
    cudaStream_t stream) {
    hook_compress(
        offsets, indices, owners, local_to_global, labels, owned_count,
        partition_id, false, changed, stream);
}

void boundary_wcc_hook_compress(
    const int* offsets,
    const int* indices,
    const int* owners,
    const std::uint64_t* local_to_global,
    std::uint64_t* labels,
    std::size_t owned_count,
    int partition_id,
    int* changed,
    cudaStream_t stream) {
    hook_compress(
        offsets, indices, owners, local_to_global, labels, owned_count,
        partition_id, true, changed, stream);
}

void pack_wcc_owner_labels(
    const std::uint64_t* labels,
    const int* owner_local_ids,
    void* packed,
    std::size_t count,
    cudaStream_t stream, const int* parents, bool narrow) {
    if (count == 0) return;
    if (!labels || !owner_local_ids || !packed) {
        throw std::invalid_argument("invalid partitioned WCC pack state");
    }
    if (narrow) {
        pack_kernel<<<grid_size(count), 256, 0, stream>>>(
            labels, owner_local_ids, static_cast<std::uint32_t*>(packed), count, parents);
    } else {
        pack_kernel<<<grid_size(count), 256, 0, stream>>>(
            labels, owner_local_ids, static_cast<std::uint64_t*>(packed), count, parents);
    }
    check_launch("partitioned WCC owner-label pack");
}

void merge_wcc_replica_labels(
    const void* packed, const int* local_ids, const int* parents,
    std::uint64_t* labels, int* changed, std::size_t count, cudaStream_t stream, bool narrow) {
    if (!count) return;
    if (!packed || !local_ids || !parents || !labels || !changed)
        throw std::invalid_argument("invalid WCC replica exchange");
    if (narrow) {
        merge_replica_kernel<<<grid_size(count), 256, 0, stream>>>(
            static_cast<const std::uint32_t*>(packed), local_ids, parents, labels, changed, count);
    } else {
        merge_replica_kernel<<<grid_size(count), 256, 0, stream>>>(
            static_cast<const std::uint64_t*>(packed), local_ids, parents, labels, changed, count);
    }
    check_launch("WCC replica label reduction");
}

void scatter_wcc_halo_labels(
    const void* packed,
    const int* halo_local_ids,
    std::uint64_t* labels,
    std::size_t count,
    cudaStream_t stream, bool narrow) {
    if (count == 0) return;
    if (!packed || !halo_local_ids || !labels) {
        throw std::invalid_argument("invalid partitioned WCC halo scatter state");
    }
    if (narrow) {
        scatter_kernel<<<grid_size(count), 256, 0, stream>>>(
            static_cast<const std::uint32_t*>(packed), halo_local_ids, labels, count);
    } else {
        scatter_kernel<<<grid_size(count), 256, 0, stream>>>(
            static_cast<const std::uint64_t*>(packed), halo_local_ids, labels, count);
    }
    check_launch("partitioned WCC halo scatter");
}

}  // namespace partitioned
}  // namespace gpu_easygraph
