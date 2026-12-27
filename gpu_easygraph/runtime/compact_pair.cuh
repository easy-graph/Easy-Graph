// Only compact_workflow.cu includes this file. A request owns both streams.
// Direct transfers require reciprocal access to private layout pools.
namespace {
// A receiving stream writes only the other owner's interval. It can
// therefore upload bank k while the main stream downloads bank 1-k.
// Finish both uploads before either bank is recycled or a score is read.
struct Receivers {
    struct Lane {
        int device = -1;
        cudaStream_t stream = nullptr;
        ~Lane() noexcept {
            if (!stream) return;
            int old = -1;
            if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            if (old != device) cudaSetDevice(old);
        }
    } lanes[2];
    bool enabled = false;

    void start(int device0, int device1) {
        for (int i = 0; i < 2; ++i) {
            auto& lane = lanes[i];
            lane.device = i ? device1 : device0;
            Device guard(lane.device);
            cudaStream_t value = nullptr;
            const auto status = cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking);
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                return;
            }
            check(status);
            lane.stream = value;
        }
        enabled = true;
    }

    void drain() const {
        if (!enabled) return;
        for (const auto& lane : lanes) {
            Device guard(lane.device);
            check(cudaStreamSynchronize(lane.stream));
        }
    }
};

struct Pending {
    int device;
    cudaStream_t stream;
    ~Pending() noexcept {
        int old = -1;
        if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        cudaStreamSynchronize(stream);
        if (old != device) cudaSetDevice(old);
    }
};

// Only this rank writes [begin,end). Ranks read normalized scores from
// the same iteration. Sinks and the L1 stopping test are global.
template <int width>
__global__ void row_step(View g, const int* ptr, const int* src, double* x, double* current,
                         double* next, double* summary, int begin, int end, int step, double alpha,
                         double base, bool tiled, double beta) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    double sinks = 0., error = 0.;
    constexpr int tile = 512;
    constexpr int threshold = 2048;
    // The boundary buffers occupy at most 3*n+66 words, including alignment.
    // Store offsets and tile owners above them and partials in the other
    // half of x. Only [begin,end) is read back or used as a previous rank.
    int* work = tiled ? g.data + 3LL * g.n + 128 : nullptr;
    int* offsets = work ? work + 1 : nullptr;
    int* owners = work ? offsets + g.hub_count : nullptr;
    double* partial = x + (begin ? 0 : end);
    const int wlane = t & 31;
    if (tiled && !step) {
        if (!t) *work = 0;
        cg::this_grid().sync();
        for (int k = t; k < g.hub_count; k += stride) {
            const int i = g.hubs[k];
            if (i < begin || i >= end) continue;
            const int degree = ptr[i + 1] - ptr[i];
            if (degree <= threshold) continue;
            const int count = 1 + (degree - 1) / tile;
            const int first = atomicAdd(work, count);
            offsets[k] = first;
            for (int j = 0; j < count; ++j) owners[first + j] = k;
        }
    }
    if (tiled && step && *work) {
        for (int j = t / 32; j < *work; j += stride / 32) {
            const int k = owners[j], i = g.hubs[k];
            const int lo = ptr[i] + (j - offsets[k]) * tile;
            const int hi = lo + min(tile, ptr[i + 1] - lo);
            double sum = 0.;
#pragma unroll 4
            for (int l = lo + wlane; l < hi; l += 32) sum += current[src[l]];
            sum = warp_total(sum);
            if (!wlane) partial[j] = sum;
        }
        cg::this_grid().sync();
    }
    if (!step) {
        for (int i = t; i < g.n; i += stride) {
            const int degree = g.row[i + 1] - g.row[i];
            x[i] = 1. / g.n;
            current[i] = degree ? x[i] / degree : 0.;
            if (!degree && i >= begin && i < end) sinks += x[i];
        }
    } else {
        const int lane = t % width;
        const unsigned mask = ((1u << width) - 1u) << ((t & 31) - lane);
        for (int k = t / 32; k < g.hub_count; k += stride / 32) {
            const int i = g.hubs[k];
            if (i < begin || i >= end) continue;
            double sum = 0.;
            const int degree = ptr[i + 1] - ptr[i];
            if (tiled && degree > threshold) {
                const int count = 1 + (degree - 1) / tile;
                for (int j = wlane; j < count; j += 32) sum += partial[offsets[k] + j];
            } else {
#pragma unroll 4
                for (int j = ptr[i] + wlane; j < ptr[i + 1]; j += 32) sum += current[src[j]];
            }
            sum = warp_total(sum);
            if (!(t & 31)) {
                const double y = base + alpha * sum;
                const int degree = g.row[i + 1] - g.row[i];
                error += fabs(x[i] - y);
                const double z = beta ? y + beta * (y - next[i] * degree) : y;
                x[i] = z;
                next[i] = degree ? z / degree : 0.;
                if (!degree) sinks += z;
            }
        }
        for (int i = begin + t / width; i < end; i += stride / width) {
            if (ptr[i + 1] - ptr[i] > long_row) continue;
            double sum = 0.;
            for (int j = ptr[i] + lane; j < ptr[i + 1]; j += width) sum += current[src[j]];
#pragma unroll
            for (int d = width / 2; d; d >>= 1) sum += __shfl_down_sync(mask, sum, d, width);
            if (!lane) {
                const double y = base + alpha * sum;
                const int degree = g.row[i + 1] - g.row[i];
                error += fabs(x[i] - y);
                const double z = beta ? y + beta * (y - next[i] * degree) : y;
                x[i] = z;
                next[i] = degree ? z / degree : 0.;
                if (!degree) sinks += z;
            }
        }
    }
    reduce_rank(sinks, error, summary);
}

// Checked outgoing rows are sorted. Only the last or first target is
// needed to tell whether a source's normalized score is used remotely.
struct CrossesCut {
    const int* row;
    const int* col;
    int cut;
    __device__ bool operator()(int i) const {
        const int begin = row[i], end = row[i + 1];
        if (begin == end) return false;
        return i < cut ? col[end - 1] >= cut : col[begin] < cut;
    }
};

struct Boundary {
    int* ids = nullptr;
    double* values = nullptr;
    // The work arena holds at least 4*n + 2 int words. The selectors are
    // stable on both cards, so a packed message needs no node identifiers.
    const int* prepare(View g, cudaStream_t stream) {
        const int mid = g.n / 2;
        const int cuts[] = {0, mid, g.n};
        ids = g.data;
        int* total = ids + g.n;
        const auto start = (reinterpret_cast<std::uintptr_t>(total + 2) + 255) &
                           ~std::uintptr_t(255);
        const auto end = reinterpret_cast<std::uintptr_t>(ids + 4LL * g.n + 2);
        if (end - start < sizeof(double) * g.n)
            throw std::logic_error("Missing PageRank transfer space");
        values = reinterpret_cast<double*>(start);
        CrossesCut remote{g.row, g.col, mid};
        for (int j = 0; j < 2; ++j) {
            const auto first = thrust::make_counting_iterator(cuts[j]);
            const int length = cuts[j + 1] - cuts[j];
            std::size_t bytes = 0;
            check(cub::DeviceSelect::If(nullptr, bytes, first, ids + cuts[j], total + j,
                                        length, remote, stream));
            if (bytes > end - start) {
                // This toolkit needs more temporary storage. Use both
                // complete slices without growing the declared footprint.
                return nullptr;
            }
            check(cub::DeviceSelect::If(values, bytes, first, ids + cuts[j], total + j,
                                        length, remote, stream));
        }
        return total;
    }
};

template <bool Pack>
__global__ void boundary_scores(int count, const int* ids, double* packed, double* scores) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = t; j < count; j += blockDim.x * gridDim.x) {
        if constexpr (Pack)
            packed[j] = scores[ids[j]];
        else
            scores[ids[j]] = packed[j];
    }
}

template <bool Pack>
void copy_boundary(const Boundary& part, int begin, int count, double* scores, cudaStream_t stream) {
    if (count <= 0) return;
    const int blocks = std::min(4096, (count + threads - 1) / threads);
    boundary_scores<Pack><<<blocks, threads, 0, stream>>>(
        count, part.ids + begin, part.values + begin, scores);
    check(cudaGetLastError());
}

// The sender retains the value reconstructed at the far end. Its next
// difference includes the previous rounding error. Local ranks, sinks and
// residuals stay in FP64. The two directions share one precision switch.
struct ScorePacket {
    double* predicted;
    std::uint16_t* codes;
    const int* ids;
    int begin;
};

inline ScorePacket packet_for(const Boundary& side, int n, int start, bool sparse) {
    // Each replica sends at most ceil(n/2) doubles and receives at most
    // ceil(n/2) short codes. Both directions' codes fit in n shorts.
    // Temporary use ends before full precision reuses the same buffer.
    auto* base = reinterpret_cast<std::uint16_t*>(side.values + (n + 1) / 2);
    return {side.values, base + start, sparse ? side.ids + start : nullptr, start};
}

__device__ double restore_score(std::uint16_t code) {
    return double(__uint_as_float(unsigned(code) << 16));
}

template<bool Encode>
__global__ void delta_scores(ScorePacket packet, int count, const double* previous,
                             double* scores, bool first) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = t; j < count; j += blockDim.x * gridDim.x) {
        const int vertex = packet.ids ? packet.ids[j] : packet.begin + j;
        if constexpr (Encode) {
            const double old = first ? 0. : packet.predicted[j];
            const unsigned x = __float_as_uint(float(scores[vertex] - old));
            const std::uint16_t diff = (x + 0x7fffU + ((x >> 16) & 1U)) >> 16;
            packet.predicted[j] = old + restore_score(diff);
            packet.codes[j] = diff;
        } else {
            const double old = first ? 0. : previous[vertex];
            scores[vertex] = old + restore_score(packet.codes[j]);
        }
    }
}

template<bool Encode>
void transfer_scores(ScorePacket packet, int count, const double* previous,
                     double* scores, bool first, cudaStream_t stream) {
    if (!count) return;
    const int blocks = std::min(4096, (count + threads - 1) / threads);
    delta_scores<Encode><<<blocks, threads, 0, stream>>>(
        packet, count, previous, scores, first);
    check(cudaGetLastError());
}

// A compressed pass never authorizes a return. Before restoring full
// messages, turn the last candidate into a nonnegative probability vector.
// A final ordinary sweep on that vector is mandatory.
__global__ void candidate_mass(View g, double* x, int begin, int end, double* summary) {
    double sinks = 0., mass = 0.;
    for (int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
         i < end; i += gridDim.x * blockDim.x) {
        const double value = isfinite(x[i]) && x[i] > 0. ? x[i] : 0.;
        x[i] = value;
        mass += value;
        if (g.row[i] == g.row[i + 1]) sinks += value;
    }
    reduce_rank(sinks, mass, summary);
}

__global__ void normalize_candidate(View g, double* x, int begin, int end,
                                    double* next, double scale) {
    for (int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
         i < end; i += gridDim.x * blockDim.x) {
        const int degree = g.row[i + 1] - g.row[i];
        x[i] *= scale;
        next[i] = degree ? x[i] / degree : 0.;
    }
}

// Peer mappings belong only to these two layout allocations. Both
// traversals must have finished before either device reads its peer.
template<class Value>
__global__ void peer_minimum(Value* local, const Value* other, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && other[i] < local[i]) local[i] = other[i];
}

template<class Rank, class Wait>
void merge_linked(Rank** ranks, bool paths, int n, void* out, Wait wait) {
    wait();
    const int starts[] = {0, n / 2};
    const int lengths[] = {n / 2, n - n / 2};
    // Launch both disjoint reductions before any pageable download can block.
    for (int i = 0; i < 2; ++i) {
        auto& g = *ranks[i];
        auto& peer = *ranks[1 - i];
        Device guard(g.device);
        const int start = starts[i], count = lengths[i];
        if (!count) continue;
        auto reduce = [&](auto* local, auto* other) {
            peer_minimum<<<(count + 255) / 256, 256, 0, g.stream>>>(
                local + start, other + start, count);
            check(cudaGetLastError());
        };
        if (paths)
            reduce(g.values, peer.values);
        else
            reduce(reinterpret_cast<unsigned*>(g.graph.data),
                   reinterpret_cast<unsigned*>(peer.graph.data));
    }
    for (int i = 0; i < 2; ++i) {
        const int start = starts[i], count = lengths[i];
        if (!count) continue;
        auto& g = *ranks[i];
        Device guard(g.device);
        if (paths)
            g.read(static_cast<double*>(out) + start, g.values + start, count);
        else
            g.read(static_cast<unsigned*>(out) + start,
                   reinterpret_cast<unsigned*>(g.graph.data) + start, count);
    }
    wait();
}

// Each card owns one destination interval. Exchange only the other
// interval after splitting on the first edge. Encode finite integer
// distances exactly with the same sparse exceptions as the CuPy backend.
#define EASYGRAPH_NATIVE_CSR 1
#define INTEGER 1
namespace hops {
using Value = unsigned;
#include "../../easygraph/gpu/_path_merge.cuh"
}
#undef INTEGER
#define INTEGER 0
namespace costs {
using Value = double;
#include "../../easygraph/gpu/_path_merge.cuh"
}
#undef INTEGER
#undef EASYGRAPH_NATIVE_CSR

template<class Word, class Rank, class Wait>
bool merge_intervals(Rank** ranks, bool paths, int n, void* out,
                     std::uint64_t* staged, Wait wait) {
    const int starts[] = {0, n / 2};
    const int lengths[] = {n / 2, n - n / 2};
    // Host and device spans are disjoint from the live distances. At
    // most 1 + ceil(count/2) + 2*floor(count/1024) words per interval.
    auto buffer = [&](int i) {
        return reinterpret_cast<unsigned*>(ranks[i]->graph.data) + (paths ? 0 : n);
    };
    // Each packet fits in its own output interval, including padding and
    // exceptions. Wait for both to arrive before reading either header.
    // On each receiver one stream consumes the packet before the final
    // full-width download overwrites exactly the same host interval.
    auto host = [&](int i) {
        return static_cast<unsigned char*>(out) +
               starts[i] * (paths ? sizeof(double) : sizeof(int));
    };
    auto words = [&](int i) { return (lengths[i] * int(sizeof(Word)) + 3) / 4; };
    for (int i = 0; i < 2; ++i) {
        auto& g = *ranks[1 - i];
        Device guard(g.device);
        unsigned* packet = buffer(1 - i);
        const unsigned limit = lengths[i] / 1024;
        check(cudaMemsetAsync(packet, 0, sizeof(unsigned), g.stream));
        check(cudaMemsetAsync(packet + words(i), 0, (1 + 2 * limit) * sizeof(unsigned), g.stream));
        const int blocks = (lengths[i] + 255) / 256;
        if (paths)
            costs::encode<<<blocks, 256, 0, g.stream>>>(
                g.values + starts[i], reinterpret_cast<Word*>(packet + 1),
                lengths[i], packet, limit);
        else
            hops::encode<<<blocks, 256, 0, g.stream>>>(
                reinterpret_cast<unsigned*>(g.graph.data + starts[i]),
                reinterpret_cast<Word*>(packet + 1), lengths[i], packet, limit);
        check(cudaGetLastError());
    }
    // Either download can block on a pageable output. Issue both encoders first.
    for (int i = 0; i < 2; ++i) {
        auto& g = *ranks[1 - i];
        Device guard(g.device);
        const auto bytes = (1 + words(i) + 2 * (lengths[i] / 1024)) * sizeof(unsigned);
        g.read(host(i), reinterpret_cast<const unsigned char*>(buffer(1 - i)), bytes);
        *staged += bytes;
    }
    wait();
    // The distance vectors are intact until both packet checks succeed.
    unsigned exceptions[2];
    for (int i = 0; i < 2; ++i) {
        std::memcpy(&exceptions[i], host(i), sizeof(unsigned));
        if (exceptions[i] > unsigned(lengths[i] / 1024)) return false;
    }
    for (int i = 0; i < 2; ++i) {
        auto& g = *ranks[i];
        Device guard(g.device);
        const unsigned extra = exceptions[i];
        const auto bytes = (words(i) + 2 * extra) * sizeof(unsigned);
        check(cudaMemcpyAsync(buffer(i), host(i) + sizeof(unsigned), bytes,
                              cudaMemcpyHostToDevice, g.stream));
        *staged += bytes;
        const int blocks = (lengths[i] + extra + 255) / 256;
        if (paths) {
            auto* local = g.values + starts[i];
            costs::merge<<<blocks, 256, 0, g.stream>>>(
                local, reinterpret_cast<Word*>(buffer(i)), lengths[i], extra);
        } else {
            auto* local = g.graph.data + starts[i];
            hops::merge<<<blocks, 256, 0, g.stream>>>(
                reinterpret_cast<unsigned*>(local), reinterpret_cast<Word*>(buffer(i)),
                lengths[i], extra);
        }
        check(cudaGetLastError());
    }
    // Each stream consumes its packet before overwriting that host interval.
    for (int i = 0; i < 2; ++i) {
        auto& g = *ranks[i];
        Device guard(g.device);
        if (paths)
            g.read(static_cast<double*>(out) + starts[i], g.values + starts[i], lengths[i]);
        else
            g.read(static_cast<int*>(out) + starts[i], g.graph.data + starts[i], lengths[i]);
    }
    wait();
    return true;
}

inline int find_label(int* parent, int x) {
    while (x != parent[x]) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

void join_labels(int n, int* a, const int* b) {
    // A canonical local forest represents exactly the connectivity found
    // in that shard. Union both forests and restore minimum vertex labels.
    for (int i = 0; i < n; ++i) {
        if (b[i] == i || a[i] == b[i]) continue;
        const int x = find_label(a, i), y = find_label(a, b[i]);
        if (x != y) a[std::max(x, y)] = std::min(x, y);
    }
    for (int i = 0; i < n; ++i) a[i] = a[a[i]];
}
}  // namespace

bool Layout::linked(const Layout& peer) const {
    return impl_->mapped_for == peer.impl_->device && peer.impl_->mapped_for == impl_->device;
}

int Layout::paired(Layout& peer, Op op, int source, bool weighted, double alpha, double epsilon,
                   int limit, void* out, void* alternate, std::uint64_t* staged, bool cleared, RankTraffic* traffic,
                   std::uint64_t* peer_bytes) {
    *staged = 0;
    if (peer_bytes) *peer_bytes = 0;
    if (traffic) *traffic = {};
    const bool direct = peer_bytes && linked(peer);
    Impl* p[] = {impl_.get(), peer.impl_.get()};
    if (!p[0]->snapshot || !p[1]->snapshot || p[0]->device == p[1]->device ||
        size() != peer.size() || entries() != peer.entries())
        throw std::invalid_argument("Incompatible paired CUDA snapshots");
    const int n = size();
    const int m = entries();
    // Declare all asynchronous transfer targets before the two drain guards.
    std::unique_ptr<double, decltype(&cudaFreeHost)> staging(nullptr, &cudaFreeHost);
    std::unique_ptr<int[]> ints;
    std::unique_ptr<double[]> values;
    std::vector<int2> patch;
    int sizes[2][2] = {};
    PathScratch work[2];
    Pending first{p[0]->device, p[0]->stream}, second{p[1]->device, p[1]->stream};
    auto wait = [&] {
        for (auto* rank : p) {
            Device guard(rank->device);
            check(cudaStreamSynchronize(rank->stream));
        }
    };
    if (op == Op::Components && p[0]->sampled_forest() && p[1]->sampled_forest()) {
        auto* labels = static_cast<int*>(out);
        auto clear = [&] {
            if (!cleared) std::fill_n(labels, n, 0);
        };
        // A connected partial forest already proves connectivity. Enqueue
        // both before either host-side read of the counts can block.
        for (int i = 0; i < 2; ++i) {
            Device guard(p[i]->device);
            p[i]->launch_forest<true>(i ? n / 2 : 0, i ? n : n / 2);
        }
        for (int i = 0; i < 2; ++i) {
            Device guard(p[i]->device);
            p[i]->read(sizes[i], p[i]->graph.data + n + 2, 2);
        }
        wait();
        for (const auto& pair : sizes)
            for (const int size : pair)
                if (size < 0 || size > n)
                    throw std::runtime_error("Invalid paired forest size");
        if (!sizes[0][1] || !sizes[1][1]) {
            clear();
            return 0;
        }
        // Keep the larger change list at its owner. The other side can
        // send its dense labels if a patch would be more expensive.
        const int side = sizes[0][0] < sizes[1][0] ? 0 : 1;
        auto& from = *p[side];
        auto& to = *p[1 - side];
        const int changed = sizes[side][0];
        const bool dense = changed >= (n + 1) / 2;
        const int length = dense ? n : changed * 2;
        if (length && !direct) {
            Device guard(from.device);
            ints.reset(new int[length]);
            from.read(ints.get(), dense ? from.graph.data : reinterpret_cast<int*>(from.values),
                      length);
            check(cudaStreamSynchronize(from.stream));
        }
        Device guard(to.device);
        if (length && direct) {
            const int* source = dense ? from.graph.data : reinterpret_cast<int*>(from.values);
            check(cudaMemcpyPeerAsync(to.values, to.device, source, from.device,
                                      sizeof(int) * length, to.stream));
            *peer_bytes = sizeof(int) * length;
        } else if (length) {
            check(cudaMemcpyAsync(to.values, ints.get(), sizeof(int) * length,
                                  cudaMemcpyHostToDevice, to.stream));
            *staged = 2 * sizeof(int) * length;
        }
        to.launch(connect::merge_forests, 6 * to.sm, n, to.graph.data,
                  reinterpret_cast<int2*>(to.values), dense ? n : changed, dense);
        int& kept = sizes[0][0];
        to.read_forest_size(&kept);
        check(cudaStreamSynchronize(to.stream));
        if (kept < 0 || kept > n) throw std::runtime_error("Invalid merged forest size");
        if (kept <= n / 48) {
            to.download_patch(patch, kept);
            clear();
            if (kept) check(cudaStreamSynchronize(to.stream));
            for (const auto item : patch) labels[item.x] = item.y;
        } else {
            to.read(labels, to.graph.data, n);
            check(cudaStreamSynchronize(to.stream));
        }
        return 0;
    }
    if (op != Op::PageRank) {
        // A device allocation can synchronize. Finish both reservations
        // before submitting either side of a split traversal.
        if (op != Op::Components)
            for (int i = 0; i < 2; ++i)
                p[i]->prepare_paths(source, op == Op::Paths && weighted, work[i]);
        for (int i = 0; i < 2; ++i) {
            auto& g = *p[i];
            Device guard(g.device);
            if (op == Op::Components) {
                g.launch(components_kernel, std::min(2 * g.sm, (n + 7) / 8), g.graph, i ? m / 2 : 0,
                         i ? m : m / 2);
            } else if (op == Op::Bfs) {
                g.paths(source, false, nullptr, work[i], i);
            } else {
                // A non-null output asks for the FP64 device distance row.
                g.paths(source, weighted, static_cast<double*>(out), work[i], i);
            }
        }
        if (op != Op::Components) {
            const auto bytes = std::size_t(n) * (op == Op::Bfs ? sizeof(int) : sizeof(double));
            PathStorage::prepare(out, bytes);
            if (direct) {
                merge_linked(p, op == Op::Paths, n, out, wait);
                *peer_bytes = bytes;
                return 0;
            }
            if (n >= packed_path_min_rows) {
                // Match the cooperative frontier. The codec verifies every
                // value before either distance vector can be modified.
                const bool paths = op == Op::Paths;
                const bool wide = m < 4LL * n || (paths && weighted && p[0]->max_weight > 16);
                const bool merged = wide
                    ? merge_intervals<unsigned short>(p, paths, n, out, staged, wait)
                    : merge_intervals<unsigned char>(p, paths, n, out, staged, wait);
                if (merged) return 0;
            }
        }
        // Only a short path, a packet overflow or dense WCC needs two
        // full downloads. Keep the fallback buffers alive until both drain.
        if (!alternate) {
            if (op == Op::Paths) {
                values.reset(new double[n]);
                alternate = values.get();
            } else {
                ints.reset(new int[n]);
                alternate = ints.get();
            }
        } else {
            PathStorage::prepare(alternate, n * (op == Op::Paths ? sizeof(double) : sizeof(int)));
        }
        auto* rhs = static_cast<int*>(alternate);
        auto* costs = static_cast<double*>(alternate);
        // Pageable D2H transfers may block the issuing CPU thread. Submit
        // both kernels before either transfer, including for small inputs.
        for (int i = 0; i < 2; ++i) {
            auto& g = *p[i];
            Device guard(g.device);
            if (op == Op::Paths)
                g.read(i ? costs : static_cast<double*>(out), g.values, n);
            else
                g.read(i ? rhs : static_cast<int*>(out),
                       g.graph.data + (op == Op::Components ? n : 0), n);
        }
        wait();
        // With nonnegative weights there is always a shortest simple
        // path. Its first edge belongs to one of the two source slices.
        if (op == Op::Components)
            join_labels(n, static_cast<int*>(out), rhs);
        else if (op == Op::Bfs) {
            auto* x = static_cast<unsigned*>(out);
            for (int j = 0; j < n; ++j) x[j] = std::min(x[j], unsigned(rhs[j]));
        } else {
            auto* x = static_cast<double*>(out);
            for (int j = 0; j < n; ++j) x[j] = std::min(x[j], costs[j]);
        }
        return 0;
    }

    if (!p[0]->ptr || !p[1]->ptr || !(alpha >= 0 && alpha < 1) || !std::isfinite(epsilon) ||
        epsilon < 0 || limit < 1 || limit > 20000 || n < 2)
        throw std::invalid_argument("Unsupported paired PageRank parameters");
    const int cuts[] = {0, n / 2, n};
    auto finish = [&](int step) {
        for (int i = 0; i < 2; ++i) {
            Device guard(p[i]->device);
            p[i]->read(static_cast<double*>(out) + cuts[i], p[i]->values + cuts[i],
                       cuts[i + 1] - cuts[i]);
        }
        wait();
        return step;
    };
    Boundary sides[2];
    int lengths[2] = {cuts[1], n - cuts[1]};
    bool packed[2] = {};
    if (n >= (1 << 18) && limit > 1) {
        const int* counts[2];
        for (int i = 0; i < 2; ++i) {
            Device guard(p[i]->device);
            counts[i] = sides[i].prepare(p[i]->graph, p[i]->stream);
        }
        for (int i = 0; i < 2; ++i) {
            if (counts[i]) {
                Device guard(p[i]->device);
                p[i]->read(sizes[i], counts[i], 2);
            } else {
                sizes[i][0] = lengths[0];
                sizes[i][1] = lengths[1];
            }
        }
        wait();
        for (int i = 0; i < 2; ++i) {
            // A dense exchange is cheaper than gathering nearly all rows.
            const auto sparse = sizes[0][i];
            if (sparse == sizes[1][i] && sparse >= 0 && 4LL * sparse < 3LL * lengths[i]) {
                lengths[i] = sparse;
                packed[i] = true;
            }
        }
    }
    // Keep at most two 2 MiB FP64 slots per direction. A slot can be reused
    // after both streams have finished the following tile's downloads.
    constexpr int tile = 1 << 18;
    const int capacity[] = {std::min(tile, lengths[0]), std::min(tile, lengths[1])};
    const int slot = direct || limit == 1 ? 0 : capacity[0] + capacity[1];
    const int longest = std::max(lengths[0], lengths[1]);
    // Reserve enough ordinary iterations for the L1 contraction bound
    // from any normalized, nonnegative restart, plus the hand-off sweep.
    int stop_after = 0;
    if (traffic && longest >= (1 << 18) && alpha >= .6 && alpha <= .9 &&
        epsilon >= 5.e-14 && epsilon <= 1.e-5 && limit >= 64) {
        const int tail = static_cast<int>(std::ceil(std::log(epsilon * .25) / std::log(alpha)));
        if (limit > tail + 10) stop_after = limit - tail - 2;
    }
    double* host = nullptr;
    {
        Device guard(p[0]->device);
        const std::size_t words = 2 * slot + 4;
        auto& local = *p[0];
        // The paired reader owns its streams and serializes calls. Reuse
        // its two pinned staging banks only for the life of this layout.
        if (local.rank_staging && local.rank_words >= words) {
            host = local.rank_staging;
        } else {
            const auto status = cudaHostAlloc(&host, sizeof(double) * words, cudaHostAllocPortable);
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                values.reset(new double[words]);
                host = values.get();
            } else {
                check(status);
                if (!local.rank_staging && slot) {
                    local.rank_staging = host;
                    local.rank_words = words;
                } else {
                    staging.reset(host);
                }
            }
        }
    }
    Receivers receivers;
    if (!direct && longest > tile && limit > 1 && !values)
        receivers.start(p[0]->device, p[1]->device);
    // A sink-free, checked undirected graph admits the Chebyshev
    // recurrence. Only the tentative, compressed phase may use it.
    // Normalize the candidate and require fresh FP64 residuals after it.
    const bool accelerate = p[0]->reversible && p[1]->reversible &&
                            epsilon >= 1.e-10 && stop_after;
    double beta = 0., ratio = alpha;
    double base = 0.;
    int bank = 0;
    bool was_delta = false;
    for (int step = 0; step <= limit; ++step) {
        const bool delta = step && step <= stop_after;
        const bool first_delta = delta && step == 1;
        const bool refresh = was_delta && !delta;
        const bool precise = !delta && !refresh;
        double* next[2] = {};
        double* previous[2] = {};
        auto encode = [&](int i) {
            transfer_scores<true>(packet_for(sides[i], n, cuts[i], packed[i]), lengths[i],
                                  previous[i], next[i], first_delta, p[i]->stream);
        };
        for (int i = 0; i < 2; ++i) {
            auto& g = *p[i];
            Device guard(g.device);
            const int lo = cuts[i], hi = cuts[i + 1];
            double* x = g.values;
            double* curr = x + (step && !(step & 1) ? 2 * n : n);
            next[i] = x + (step && !(step & 1) ? n : 2 * n);
            double* summary = x + 3 * n;
            // Both devices own a disjoint interval and a private 6-block
            // per-SM reduction buffer. Cooperative launch also checks the
            // actual register and shared-memory limits on this device.
            const int blocks = std::min(6 * g.sm, std::max(1, (hi - lo + 31) / 32));
            const int room = m / 512 + m / 2049;
            const bool tiled = n >= 32768 && g.graph.hub_count && room <= n / 2 &&
                               1LL + g.graph.hub_count + room <= n - 128;
            auto submit = [&](auto kernel) {
                g.launch(kernel, blocks, g.graph, g.ptr, g.src, x, curr, next[i], summary,
                         lo, hi, step, alpha, base, tiled, delta ? beta : 0.);
            };
            if (m <= 4LL * n)
                submit(row_step<1>);
            else
                submit(row_step<2>);
            previous[i] = curr;
            if (refresh)
                g.launch(candidate_mass, g.rank_blocks(hi - lo), g.graph, x, lo, hi, summary);
            if (!values) g.read(host + 2 * i, summary, 2);
            if (delta) {
                if (!first_delta) encode(i);
            } else if (step && !refresh && step < limit && packed[i])
                copy_boundary<true>(sides[i], lo, lengths[i], next[i], g.stream);
        }
        // A pageable summary read can block. Submit both sweeps first.
        if (values) {
            for (int i = 0; i < 2; ++i) {
                Device guard(p[i]->device);
                p[i]->read(host + 2 * i, p[i]->values + 3 * n, 2);
            }
        }
        if (!step) PathStorage::prepare(out, sizeof(double) * n);
        if (first_delta) {
            // Both replicas started from the full FP64 vector. Test this
            // exact sweep before encoding or counting any delta messages.
            wait();
            if (host[1] + host[3] < epsilon) return finish(step);
            for (int i = 0; i < 2; ++i) {
                Device guard(p[i]->device);
                encode(i);
            }
        }
        if (refresh) {
            wait();
            const double mass = host[1] + host[3];
            if (!std::isfinite(mass) || !(mass > 0.))
                throw std::runtime_error("Invalid restart mass for paired PageRank");
            for (int i = 0; i < 2; ++i) {
                auto& g = *p[i];
                Device guard(g.device);
                const int lo = cuts[i], hi = cuts[i + 1];
                const int blocks = std::min(4096, (hi - lo + threads - 1) / threads);
                normalize_candidate<<<blocks, threads, 0, g.stream>>>(
                    g.graph, g.values, lo, hi, next[i], 1. / mass);
                check(cudaGetLastError());
                host[2 * i] /= mass;
                if (packed[i])
                    copy_boundary<true>(sides[i], lo, lengths[i], next[i], g.stream);
            }
        }
        if (delta) ++traffic->delta_steps;
        const std::size_t width = delta ? sizeof(std::uint16_t) : sizeof(double);
        if (!step || step == limit || !longest) {
            wait();
        } else if (direct) {
            // Wait for both producers, including each score pack. Packed
            // and dense packets occupy separate intervals for each cut.
            // Each receive stream owns its destination. No sender can
            // reuse the source until the two copies have drained.
            wait();
            if (!precise || host[1] + host[3] >= epsilon) {
                for (int i = 0; i < 2; ++i) {
                    if (!lengths[i]) continue;
                    const int j = 1 - i;
                    Device guard(p[j]->device);
                    auto address = [&](int rank) -> void* {
                        if (delta) return packet_for(sides[rank], n, cuts[i], packed[i]).codes;
                        return (packed[i] ? sides[rank].values : next[rank]) + cuts[i];
                    };
                    const auto bytes = width * lengths[i];
                    check(cudaMemcpyPeerAsync(address(j), p[j]->device, address(i), p[i]->device,
                                              bytes, p[j]->stream));
                    *peer_bytes += bytes;
                    if (traffic) traffic->saved += (sizeof(double) - width) * lengths[i];
                }
                wait();
            }
        } else {
            // At initialization both ranks know every entry. Thereafter
            // each rank produces only its own interval. Sinks and the L1
            // test still cover the entire graph, even for disjoint parts.
            for (int lo = 0; lo < longest; lo += tile) {
                double* packet = host + 4 + bank * slot;
                for (int i = 0; i < 2; ++i) {
                    if (lengths[i] <= lo) continue;
                    Device guard(p[i]->device);
                    const int count = std::min(tile, lengths[i] - lo);
                    void* dest = packet + (i ? capacity[0] : 0);
                    const void* source;
                    if (delta) {
                        source = packet_for(sides[i], n, cuts[i], packed[i]).codes + lo;
                    } else {
                        double* input = packed[i] ? sides[i].values : next[i];
                        source = input + cuts[i] + lo;
                    }
                    check(cudaMemcpyAsync(dest, source, width * count,
                                          cudaMemcpyDeviceToHost, p[i]->stream));
                    *staged += width * count;
                    if (traffic) {
                        traffic->sent += width * count;
                        traffic->saved += (sizeof(double) - width) * count;
                    }
                }
                wait();
                if (lo) receivers.drain();
                if (!lo && precise && host[1] + host[3] < epsilon) break;
                for (int i = 0; i < 2; ++i) {
                    if (lengths[i] <= lo) continue;
                    const int peer_index = 1 - i;
                    auto& receiver = *p[peer_index];
                    Device guard(receiver.device);
                    const int count = std::min(tile, lengths[i] - lo);
                    void* dest;
                    if (delta) {
                        dest = packet_for(sides[peer_index], n, cuts[i], packed[i]).codes + lo;
                    } else {
                        double* target = packed[i] ? sides[peer_index].values : next[peer_index];
                        dest = target + cuts[i] + lo;
                    }
                    const auto upload = receivers.enabled
                        ? receivers.lanes[peer_index].stream : receiver.stream;
                    check(cudaMemcpyAsync(dest, packet + (i ? capacity[0] : 0),
                                          width * count, cudaMemcpyHostToDevice, upload));
                    *staged += width * count;
                }
                bank ^= 1;
            }
            receivers.drain();
        }
        if (step && precise && (host[1] + host[3] < epsilon || step == limit))
            return finish(step);
        if (step) {
            for (int i = 0; i < 2; ++i) {
                if (!delta && !packed[1 - i]) continue;
                Device guard(p[i]->device);
                if (delta) {
                    transfer_scores<false>(packet_for(sides[i], n, cuts[1 - i], packed[1 - i]),
                        lengths[1 - i], previous[i], next[i], step == 1, p[i]->stream);
                    continue;
                }
                copy_boundary<false>(sides[i], cuts[1 - i], lengths[1 - i], next[i], p[i]->stream);
            }
        }
        if (delta && host[1] + host[3] < 4. * epsilon) stop_after = step;
        if (delta && accelerate) {
            const double following = alpha / (2. - alpha * ratio);
            beta = following * ratio;
            ratio = following;
        }
        was_delta = delta;
        base = (1. - alpha + alpha * (host[0] + host[2])) / n;
    }
    throw std::logic_error("Paired PageRank exhausted its iteration bound");
}
