#include "pagerank_cusparse_transpose.h"
#include "pagerank_transpose_policy.h"
#include "pagerank_transpose_state.h"
#include "../../cpp_easygraph/runtime/egmgpu_host_partitions.h"

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>

namespace gpu_easygraph {
namespace runtime {
namespace {

// SHA-256 of complete 4 KiB leaves used by derived PageRank columns.
// One lane owns a complete leaf. Partial leaves and tree roots stay on
// the host so there is only one encoding of lengths and domain tags.
__device__ __constant__ unsigned kRoundConstants[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

__device__ __forceinline__ unsigned rotate_right(unsigned x, int n) {
    return __funnelshift_r(x, x, n);
}

template<int Threads>
__global__ void page_rank_digest(const uint4* data, uint4* digests,
                                 unsigned count) {
    const auto leaf = blockIdx.x * Threads + threadIdx.x;
    if (leaf >= count) return;
    const auto* input = data + leaf * 256U;
    unsigned h0=0x6a09e667U, h1=0xbb67ae85U, h2=0x3c6ef372U, h3=0xa54ff53aU;
    unsigned h4=0x510e527fU, h5=0x9b05688cU, h6=0x1f83d9abU, h7=0x5be0cd19U;
    #pragma unroll 1
    for (int chunk = 0; chunk <= 64; ++chunk) {
        unsigned w[16];
        if (chunk == 64) {
            w[0] = 0x80000000U;
            #pragma unroll
            for (int i = 1; i < 15; ++i) w[i] = 0;
            w[15] = 4096U * 8U;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto v = input[4 * chunk + i];
                w[i*4]   = __byte_perm(v.x, 0, 0x0123);
                w[i*4+1] = __byte_perm(v.y, 0, 0x0123);
                w[i*4+2] = __byte_perm(v.z, 0, 0x0123);
                w[i*4+3] = __byte_perm(v.w, 0, 0x0123);
            }
        }
        unsigned a=h0, b=h1, c=h2, d=h3, e=h4, f=h5, g=h6, h=h7;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            if (i >= 16) {
                const auto x = w[(i + 1) & 15], y = w[(i + 14) & 15];
                const auto s0 = rotate_right(x, 7) ^ rotate_right(x, 18) ^ (x >> 3);
                const auto s1 = rotate_right(y, 17) ^ rotate_right(y, 19) ^ (y >> 10);
                w[i & 15] += s0 + w[(i + 9) & 15] + s1;
            }
            const auto big1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const auto big0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const auto choose = (e & f) ^ (~e & g);
            const auto majority = (a & b) ^ (a & c) ^ (b & c);
            const auto t = h + big1 + choose + kRoundConstants[i] + w[i & 15];
            h = g; g = f; f = e; e = d + t;
            d = c; c = b; b = a; a = t + big0 + majority;
        }
        h0+=a; h1+=b; h2+=c; h3+=d;
        h4+=e; h5+=f; h6+=g; h7+=h;
    }
    digests[leaf*2] = make_uint4(
        __byte_perm(h0,0,0x0123), __byte_perm(h1,0,0x0123),
        __byte_perm(h2,0,0x0123), __byte_perm(h3,0,0x0123));
    digests[leaf*2+1] = make_uint4(
        __byte_perm(h4,0,0x0123), __byte_perm(h5,0,0x0123),
        __byte_perm(h6,0,0x0123), __byte_perm(h7,0,0x0123));
}

// Map each destination into the global column domain. Every temporary
// edge array is bounded by this source rank's own number of arcs.
__global__ void globalize(int m, int* edges, int local, const std::uint64_t* ids,
                          int n, int* failed, int* row, int owned, int displacement) {
    if (displacement) {
        for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i <= static_cast<unsigned>(owned); i += blockDim.x * gridDim.x)
            row[i] -= displacement;
    }
    for (std::uint64_t j = blockIdx.x * blockDim.x + threadIdx.x;
         j < static_cast<unsigned>(m); j += blockDim.x * gridDim.x) {
        const int v = edges[j];
        if (v < 0 || v >= local || (ids && ids[v] >= static_cast<unsigned>(n))) {
            atomicExch(failed, 1);
        } else if (ids) {
            edges[j] = static_cast<int>(ids[v]);
        }
    }
}

__global__ void mark_remote(int size, const int* source, int* marks) {
    for (std::uint64_t j = blockIdx.x * blockDim.x + threadIdx.x;
         j < static_cast<unsigned>(size); j += blockDim.x * gridDim.x)
        atomicExch(marks + source[j], 1);
}

// One prefix gives a stable local index to each distinct remote source.
// Export the inverse in increasing source order for the halo exchange.
__global__ void compact_remote(int size, int* source, int owned, const int* prefix,
                              int* halo, int base) {
    const auto thread = blockIdx.x * blockDim.x + threadIdx.x;
    for (std::uint64_t j = thread; j < static_cast<unsigned>(owned);
         j += blockDim.x * gridDim.x) {
        if (prefix[j + 1] != prefix[j]) halo[prefix[j]] = static_cast<int>(j);
    }
    for (std::uint64_t j = thread; j < static_cast<unsigned>(size);
         j += blockDim.x * gridDim.x) source[j] = base + prefix[source[j]];
}

int blocks(int n) {
    return static_cast<int>(std::min(65535U, (static_cast<unsigned>(n) + 255U) / 256U));
}

struct RangePiece {
    int owner = -1, first = 0;
    std::vector<int> row;
    std::unique_ptr<int[]> sources;
    std::unique_ptr<double[]> weights;
    std::vector<std::vector<int>> halos;
    const char* declined = nullptr;
    std::uint64_t h2d = 0, d2h = 0, peak = 0, workspace = 0, allowance = 0;
};

bool consecutive(const std::vector<PageRankOutgoingView>& all, int n,
                 std::vector<int>& cuts) {
    cuts.push_back(0);
    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto& p = all[i];
        const auto count = p.owned_vertex_count;
        if (p.partition_id != static_cast<int>(i) ||
            p.outgoing_weights.empty() != all.front().outgoing_weights.empty() ||
            (!p.outgoing_weights.empty() &&
                p.outgoing_weights.size() != p.outgoing_destinations.size()) ||
            !count || count > static_cast<std::size_t>(n - cuts.back()) ||
            count >= INT_MAX || p.outgoing_offsets.size() != count + 1 ||
            p.outgoing_offsets.front() != 0 || p.outgoing_destinations.empty() ||
            p.outgoing_destinations.size() > INT_MAX ||
            p.outgoing_offsets.back() != static_cast<int>(p.outgoing_destinations.size()) ||
            p.local_to_global.size() < count || p.local_to_global.size() > INT_MAX ||
            p.local_to_global.size() != p.owners.size()) return false;
        cuts.push_back(cuts.back() + static_cast<int>(count));
    }
    if (cuts.back() != n) return false;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const auto& p = all[i];
        for (std::size_t u = 0; u < p.owned_vertex_count; ++u) {
            if (p.local_to_global[u] != static_cast<std::size_t>(cuts[i]) + u ||
                p.owners[u] != static_cast<int>(i) ||
                p.outgoing_offsets[u] > p.outgoing_offsets[u + 1]) return false;
        }
        for (auto u = p.owned_vertex_count; u < p.local_to_global.size(); ++u) {
            const int d = p.owners[u];
            const auto id = p.local_to_global[u];
            if (d < 0 || static_cast<std::size_t>(d) >= all.size() ||
                d == static_cast<int>(i) || id < static_cast<unsigned>(cuts[d]) ||
                id >= static_cast<unsigned>(cuts[d + 1])) return false;
        }
    }
    return true;
}

// This routine returns only host data. All temporary device buffers are
// released on success and on a declined optional conversion.
void convert_range(const PageRankOutgoingView& p, const std::vector<int>& cuts,
                   int device, std::uint64_t limit, RangePiece& result,
                   int lo = 0, int hi = -1) {
    const int n = cuts.back();
    if (hi < 0) hi = static_cast<int>(p.owned_vertex_count);
    result.owner = p.partition_id;
    result.first = lo;
    const int owned = hi - lo;
    const int base = p.outgoing_offsets[lo];
    const int m = p.outgoing_offsets[hi] - base;
    if (m <= 0 || owned <= 0) throw std::logic_error("Invalid transpose window");
    const int local = static_cast<int>(p.local_to_global.size());
    const auto rows = sizeof(int) * (std::size_t(owned) + 1);
    const auto columns = sizeof(int) * (std::size_t(n) + 1);
    const auto arcs = sizeof(int) * std::size_t(m);
    // A single consecutive partition already uses global vertex IDs.
    const auto labels = cuts.size() == 2 ? 0 : sizeof(std::uint64_t) * std::size_t(local);
    const bool weighted = !p.outgoing_weights.empty();
    const auto values = weighted ? sizeof(double) * std::size_t(m) : 0;
    const auto arrays = rows + columns + (arcs + values) * 2 + labels + sizeof(int);
    TemporaryState t;
    cuda_check(cudaGetDevice(&t.previous_device));
    cuda_check(cudaSetDevice(device));
    cuda_check(cudaPeekAtLastError());
    std::size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total));
    result.allowance = auto_transpose_allowance(free, limit);
    if (arrays > result.allowance) {
        result.declined = "array_limit";
        t.release();
        return;
    }
    try {
        cuda_check(cudaStreamCreateWithFlags(&t.stream, cudaStreamNonBlocking));
        sparse_check(cusparseCreate(&t.handle));
        const auto stream = t.stream;
        sparse_check(cusparseSetStream(t.handle, stream));
        auto* row = static_cast<int*>(t.allocate(rows));
        auto* dest = static_cast<int*>(t.allocate(arcs));
        auto* ids = static_cast<std::uint64_t*>(t.allocate(labels));
        auto* failed = static_cast<int*>(t.allocate(sizeof(int)));
        auto* offsets = static_cast<int*>(t.allocate(columns));
        auto* sources = static_cast<int*>(t.allocate(arcs));
        auto* input = static_cast<double*>(t.allocate(values));
        auto* output = static_cast<double*>(t.allocate(values));
        const auto type = weighted ? CUDA_R_64F : CUDA_R_32F;
        const auto action = weighted ? CUSPARSE_ACTION_NUMERIC : CUSPARSE_ACTION_SYMBOLIC;
        result.peak = arrays;
        cuda_check(cudaMemsetAsync(failed, 0, sizeof(int), stream));
        cuda_check(cudaMemcpyAsync(row, p.outgoing_offsets.data() + lo, rows, cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(dest, p.outgoing_destinations.data() + base, arcs, cudaMemcpyHostToDevice, stream));
        if (labels) cuda_check(cudaMemcpyAsync(ids, p.local_to_global.data(), labels, cudaMemcpyHostToDevice, stream));
        if (weighted) cuda_check(cudaMemcpyAsync(input, p.outgoing_weights.data() + base,
                                                 values, cudaMemcpyHostToDevice, stream));
        result.h2d = rows + arcs + labels + values;
        globalize<<<blocks(m), 256, 0, stream>>>(m, dest, local, ids, n, failed, row, owned, base);
        cuda_check(cudaGetLastError());
        int bad = 0;
        cuda_check(cudaMemcpyAsync(&bad, failed, sizeof(bad), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        if (bad) throw std::invalid_argument("PageRank source partition has an invalid destination");
        result.d2h = sizeof(bad);
        std::size_t transpose = 0, scan = 0;
        sparse_check(cusparseCsr2cscEx2_bufferSize(t.handle, owned, n, m, input,
            row, dest, output, offsets, sources, type, action,
            CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &transpose));
        cuda_check(cub::DeviceScan::ExclusiveSum(nullptr, scan, row, row, owned + 1, stream));
        result.workspace = std::max(scan, transpose);
        if (result.workspace > result.allowance - arrays) {
            result.declined = "workspace_limit";
            t.release();
            return;
        }
        auto* work = t.allocate(result.workspace);
        result.peak += result.workspace;
        sparse_check(cusparseCsr2cscEx2(t.handle, owned, n, m, input, row, dest,
            output, offsets, sources, type, action,
            CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, work));
        result.row.resize(std::size_t(n) + 1);
        cuda_check(cudaMemcpyAsync(result.row.data(), offsets, columns, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        result.d2h += columns;
        if (result.row.front() != 0 || result.row.back() != m ||
            !std::is_sorted(result.row.begin(), result.row.end()))
            throw std::runtime_error("Invalid transposed PageRank row offsets");
        result.halos.resize(cuts.size() - 1);
        // The original offsets and destination array are dead. Use them
        // for the prefix scan and the inverse halo index, respectively.
        for (std::size_t d = 0; d < result.halos.size(); ++d) {
            if (d == static_cast<std::size_t>(p.partition_id)) continue;
            const int first = result.row[cuts[d]];
            const int edges = result.row[cuts[d + 1]] - first;
            if (!edges) continue;
            cuda_check(cudaMemsetAsync(row, 0, rows, stream));
            mark_remote<<<blocks(edges), 256, 0, stream>>>(edges, sources + first, row);
            cuda_check(cudaGetLastError());
            auto bytes = scan;
            cuda_check(cub::DeviceScan::ExclusiveSum(work, bytes, row, row, owned + 1, stream));
            auto& halo = result.halos[d];
            int count = 0;
            cuda_check(cudaMemcpyAsync(&count, row + owned, sizeof(int), cudaMemcpyDeviceToHost, stream));
            cuda_check(cudaStreamSynchronize(stream));
            if (count <= 0 || count > std::min(owned, edges))
                throw std::runtime_error("Invalid PageRank halo size");
            halo.resize(count);
            compact_remote<<<blocks(std::max(owned, edges)), 256, 0, stream>>>(
                edges, sources + first, owned, row, dest, cuts[d + 1] - cuts[d]);
            cuda_check(cudaGetLastError());
            cuda_check(cudaMemcpyAsync(halo.data(), dest, sizeof(int) * halo.size(),
                                      cudaMemcpyDeviceToHost, stream));
            result.d2h += sizeof(int) * (halo.size() + 1);
        }
        if (weighted) {
            result.weights.reset(new double[m]);
            cuda_check(cudaMemcpyAsync(result.weights.get(), output, values,
                                       cudaMemcpyDeviceToHost, stream));
            result.d2h += values;
        }
        result.sources.reset(new int[m]);
        cuda_check(cudaMemcpyAsync(result.sources.get(), sources, arcs, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        result.d2h += arcs;
    } catch (const ScratchExhausted&) {
        const auto status = cudaPeekAtLastError();
        if (status == cudaErrorMemoryAllocation) (void)cudaGetLastError();
        else cuda_check(status);
        result.declined = "allocation_failed";
    }
    t.release();
}

// A large source rank may not fit as one cuSPARSE conversion. Split only
// between rows, so every source has just one position in any remote halo.
// Work through the two halves in order. Scratch is released before the
// next part starts, and the caller accounts the maximum, not the sum.
struct SourceRun {
    std::vector<RangePiece> pieces;
    std::uint64_t h2d = 0, d2h = 0, peak = 0, workspace = 0, allowance = 0;
    const char* declined = nullptr;
    void record(const RangePiece& x) {
        h2d += x.h2d;
        d2h += x.d2h;
        peak = std::max(peak, x.peak);
        workspace = std::max(workspace, x.workspace);
        allowance = std::min(allowance, x.allowance);
    }
};

void convert_bounded(const PageRankOutgoingView& p, const std::vector<int>& cuts,
                     int device, std::uint64_t limit, SourceRun& run,
                     int lo, int hi, int slots) {
    const auto* ptr = p.outgoing_offsets.data();
    const int m = ptr[hi] - ptr[lo];
    if (run.declined || m <= 0) return;
    // The estimate may trigger earlier tiling. Actual admission always
    // checks the library's workspace size against current free memory.
    const auto fixed = sizeof(int)*(std::uint64_t(cuts.back())+hi-lo+3) +
                       (cuts.size() == 2 ? 0 : sizeof(std::uint64_t)*p.local_to_global.size());
    const bool can_divide = slots > 1 && hi-lo > 1 && m >= (1 << 22) && fixed < limit;
    int mid = lo;
    if (can_divide) {
        mid = int(std::upper_bound(ptr+lo+1, ptr+hi+1, ptr[lo]+m/2) - ptr - 1);
        if (ptr[mid] == ptr[lo] && mid+1 < hi) ++mid;
        if (ptr[mid] <= ptr[lo] || ptr[mid] >= ptr[hi]) mid = lo;
    }
    const bool split = mid != lo;
    const auto per_edge = p.outgoing_weights.empty() ? 25ULL : 49ULL;
    const bool prefer_split = split && (fixed + per_edge * m > limit);
    if (!prefer_split) {
        RangePiece block;
        convert_range(p, cuts, device, limit, block, lo, hi);
        run.record(block);
        if (!block.declined) {
            run.pieces.push_back(std::move(block));
            return;
        }
        if (!split || !block.allowance || fixed >= block.allowance ||
            std::string(block.declined) == "allocation_failed") {
            run.declined = block.declined;
            return;
        }
    }
    convert_bounded(p, cuts, device, limit, run, lo, mid, slots/2);
    convert_bounded(p, cuts, device, limit, run, mid, hi, slots-slots/2);
}

// Merge already grouped rows in source rank order. A source rank can
// appear in several incoming partitions, with a distinct local ID in each.
bool assemble_range(const std::vector<PageRankOutgoingView>& all,
                    const std::vector<RangePiece>& pieces,
                    const std::vector<int>& cuts, std::size_t d,
                    bool materialize, PageRankHostPartition& target) {
    const auto& owner = all[d];
    const int begin = cuts[d], end = cuts[d + 1];
    target.partition_id = owner.partition_id;
    target.device_id = owner.device_id;
    target.owned_vertex_count = owner.owned_vertex_count;
    std::size_t edges = 0, size = owner.owned_vertex_count;
    for (const auto& p : pieces) {
        edges += static_cast<unsigned>(p.row[end] - p.row[begin]);
        size += p.halos[d].size();
    }
    if (edges > INT_MAX || size > static_cast<std::size_t>(cuts.back()))
        throw std::overflow_error("Incoming PageRank partition exceeds index range");
    target.local_to_global.reserve(size);
    target.owners.reserve(size);
    target.local_to_global.insert(target.local_to_global.end(),
        owner.local_to_global.begin(), owner.local_to_global.begin() + owner.owned_vertex_count);
    target.owners.resize(owner.owned_vertex_count, owner.partition_id);
    std::vector<int> shift(pieces.size(), 0);
    for (std::size_t s = 0; s < pieces.size(); ++s) {
        const auto rank = static_cast<std::size_t>(pieces[s].owner);
        if (rank == d) {
            shift[s] = pieces[s].first;
            continue;
        }
        auto& v = target.local_to_global;
        shift[s] = static_cast<int>(v.size() - owner.owned_vertex_count);
        const auto& halo = pieces[s].halos[d];
        for (int id : halo) v.push_back(static_cast<std::uint64_t>(cuts[rank] + pieces[s].first + id));
        target.owners.resize(v.size(), static_cast<int>(rank));
    }
    target.incoming_offsets.reserve(owner.owned_vertex_count + 1);
    target.owned_out_weight.reserve(owner.owned_vertex_count);
    auto& src = target.incoming_sources;
    src.reserve(edges);
    const bool weighted = !owner.outgoing_weights.empty();
    bool scale_rows = false;
    if (weighted) target.incoming_weights.reserve(edges);
    target.incoming_offsets.push_back(0);
    for (int u = begin; u < end; ++u) {
        const auto i = u - begin;
        const auto lo = owner.outgoing_offsets[i], hi = owner.outgoing_offsets[i + 1];
        if (weighted) {
            // Retain the exact sequential FP64 sum used by the CPU builder
            // and all later sparse weight patches, including dangling rows.
            double total = 0.0;
            for (int j = lo; j < hi; ++j) {
                const auto w = owner.outgoing_weights[j];
                if (!(w >= 0.0)) throw std::invalid_argument("Invalid PageRank weight");
                total += w;
            }
            if (!std::isfinite(total)) {
                total = page_rank_overflow_total(owner.outgoing_weights, lo, hi);
                scale_rows = true;
            }
            target.owned_out_weight.push_back(total);
        } else {
            target.owned_out_weight.push_back(hi - lo);
        }
        for (std::size_t s = 0; s < pieces.size(); ++s) {
            const auto& p = pieces[s];
            const int lo = p.row[u], hi = p.row[u + 1];
            if (lo == hi) continue;
            if (weighted) {
                auto& weights = target.incoming_weights;
                weights.insert(weights.end(), p.weights.get() + lo, p.weights.get() + hi);
            }
            if (shift[s] == 0) src.insert(src.end(), p.sources.get() + lo, p.sources.get() + hi);
            else for (int j = lo; j < hi; ++j) src.push_back(p.sources[j] + shift[s]);
        }
        target.incoming_offsets.push_back(static_cast<int>(src.size()));
    }
    if (src.size() != edges) throw std::logic_error("Lost PageRank arcs in transpose");
    if (materialize && !weighted) target.incoming_weights.assign(edges, 1.);
    return scale_rows;
}

}  // namespace

void digest_converted_pages(const void* device_data, const void* host,
                            std::size_t bytes, void* scratch, std::size_t capacity,
                            cudaStream_t stream, ConvertedPageDigests::Column& column,
                            PageRankDigestMetrics& metrics) {
    constexpr unsigned page = 4096, digest = 32, threads = 64;
    const auto pages = bytes / page;
    if (!pages) return;
    if (!host || !device_data || !scratch || scratch == device_data ||
            capacity < pages * digest)
        throw std::logic_error("Invalid converted PageRank digest storage");
    column.hashes.resize(pages * digest);
    auto* out = static_cast<uint4*>(scratch);
    const auto* data = static_cast<const uint4*>(device_data);
    for (std::size_t pos = 0; pos < pages;) {
        const auto n = static_cast<unsigned>(std::min<std::size_t>(32768, pages - pos));
        page_rank_digest<threads><<<(n + threads - 1) / threads, threads, 0, stream>>>(
            data + pos * (page / sizeof(uint4)), out + pos * (digest / sizeof(uint4)), n);
        cuda_check(cudaGetLastError());
        ++metrics.chunks;
        pos += n;
    }
    cuda_check(cudaMemcpyAsync(column.hashes.data(), scratch, column.hashes.size(),
                               cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    column.host = host;
    column.size = bytes;
    metrics.reused_bytes += pages * page;
    metrics.d2h_bytes += pages * digest;
}

bool digest_page_rank_blocks(int device, const void* host, std::size_t pages,
                             void* hashes, std::uint64_t limit,
                             PageRankDigestMetrics& metrics) {
    constexpr std::size_t bytes = 4096, hash_bytes = 32;
    if (!pages || !limit) return false;
    if (!host || !hashes || pages > std::numeric_limits<std::size_t>::max() / bytes)
        throw std::invalid_argument("Invalid PageRank digest span");
    TemporaryState state;
    cuda_check(cudaGetDevice(&state.previous_device));
    cuda_check(cudaSetDevice(device));
    cuda_check(cudaPeekAtLastError());
    std::size_t free = 0, total = 0;
    cuda_check(cudaMemGetInfo(&free, &total));
    const std::uint64_t allowance = auto_transpose_allowance(free, limit);
    const auto chunk = std::min<std::size_t>(
        std::min<std::size_t>(pages, 32768), allowance / (bytes + hash_bytes));
    if (chunk < 1024) return false;
    const auto* input = static_cast<const unsigned char*>(host);
    auto* output = static_cast<unsigned char*>(hashes);
    try {
        auto* data = static_cast<uint4*>(state.allocate(bytes * chunk));
        auto* result = static_cast<uint4*>(state.allocate(hash_bytes * chunk));
        cuda_check(cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking));
        for (std::size_t base = 0; base < pages;) {
            const unsigned length = static_cast<unsigned>(std::min(pages - base, chunk));
            cuda_check(cudaMemcpyAsync(data, input + base * bytes, length * bytes,
                                       cudaMemcpyHostToDevice, state.stream));
            constexpr unsigned threads = 64;
            page_rank_digest<threads><<<(length + threads - 1) / threads, threads, 0,
                state.stream>>>(data, result, length);
            cuda_check(cudaGetLastError());
            cuda_check(cudaMemcpyAsync(output + base * hash_bytes, result, length * hash_bytes,
                                       cudaMemcpyDeviceToHost, state.stream));
            cuda_check(cudaStreamSynchronize(state.stream));
            metrics.h2d_bytes += length * bytes;
            metrics.d2h_bytes += length * hash_bytes;
            ++metrics.chunks;
            base += length;
        }
    } catch (const ScratchExhausted&) {
        // Only an allocation failure before any launch permits a host retry.
        const auto error = cudaGetLastError();
        if (error != cudaErrorMemoryAllocation) cuda_check(error);
        state.release();
        return false;
    }
    metrics.peak_bytes = std::max<std::uint64_t>(
        metrics.peak_bytes, chunk * (bytes + hash_bytes));
    state.release();
    return true;
}

std::vector<PageRankHostPartition> build_range_page_rank_borrowed(
    const std::vector<PageRankOutgoingView>& all,
    std::uint64_t n, bool materialize, const std::vector<int>& devices,
    RangeTransposeMetrics& report, std::uint64_t limit) {
    const auto start = Clock::now();
    report = RangeTransposeMetrics{};
    auto decline = [&](const char* reason) {
        report.declined = reason;
        report.total_seconds = seconds(start, Clock::now());
        return std::vector<PageRankHostPartition>{};
    };
    if (!limit) return decline("disabled_by_limit");
    if (devices.size() != all.size() || all.empty() || all.size() > 8 ||
        !n || n > INT_MAX || sizeof(std::size_t) < 8) return decline("layout");
    std::vector<int> unique = devices;
    std::sort(unique.begin(), unique.end());
    if (unique.front() < 0 || std::adjacent_find(unique.begin(), unique.end()) != unique.end())
        return decline("layout");
    std::vector<int> cuts;
    if (!consecutive(all, static_cast<int>(n), cuts)) return decline("layout");

    // No inter-device allocation, peer access or global stream changes.
    // Divide an explicit process-wide ceiling across all participants.
    const auto per_rank = limit / all.size();
    // Additional per-window offsets are bounded across all ranks. An
    // unsplittable hub or a tighter cap keeps the CPU fallback available.
    const auto extra = (2ULL << 30) / (sizeof(int) * (n + 1) * all.size());
    const int slots = static_cast<int>(std::min<std::uint64_t>(8, extra + 1));
    std::vector<SourceRun> runs(all.size());
    report.workers = easygraph::egmgpu::host_partition_tasks(
        runs.size(), std::size_t(4) << 20, [&](std::size_t s) {
            auto& run = runs[s];
            // Preselect windows from the actual allowance so a free-memory
            // constraint need not trigger a full redundant input upload.
            TemporaryState current;
            cuda_check(cudaGetDevice(&current.previous_device));
            cuda_check(cudaSetDevice(devices[s]));
            cuda_check(cudaPeekAtLastError());
            std::size_t free = 0, total = 0;
            cuda_check(cudaMemGetInfo(&free, &total));
            run.allowance = auto_transpose_allowance(free, per_rank);
            current.release();
            convert_bounded(all[s], cuts, devices[s], run.allowance, run, 0,
                            static_cast<int>(all[s].owned_vertex_count), slots);
        });
    report.smallest_allowance = per_rank;
    const char* failure = nullptr;
    for (const auto& p : runs) {
        report.h2d_bytes += p.h2d;
        report.d2h_bytes += p.d2h;
        report.total_peak_bound += p.peak;
        report.smallest_allowance = std::min(report.smallest_allowance, p.allowance);
        report.largest_peak = std::max(report.largest_peak, p.peak);
        report.largest_workspace = std::max(report.largest_workspace, p.workspace);
        if (!failure) failure = p.declined;
    }
    const auto next = Clock::now();
    report.convert_seconds = seconds(start, next);
    if (failure) return decline(failure);
    std::vector<RangePiece> pieces;
    for (auto& run : runs) for (auto& part : run.pieces)
        pieces.push_back(std::move(part));
    report.windows = pieces.size();
    std::vector<PageRankHostPartition> result(all.size());
    std::vector<unsigned char> scale_rows(all.size());
    easygraph::egmgpu::host_partition_tasks(
        result.size(), std::size_t(4) << 20, [&](std::size_t d) {
            scale_rows[d] = assemble_range(all, pieces, cuts, d, materialize, result[d]);
        });
    if (std::find(scale_rows.begin(), scale_rows.end(), 1) != scale_rows.end())
        finish_page_rank_scaling(result);
    const auto end = Clock::now();
    report.assemble_seconds = seconds(next, end);
    report.total_seconds = seconds(start, end);
    return result;
}
}  // namespace runtime
}  // namespace gpu_easygraph
