// Private to compact_workflow.cu. Scores use the existing result buffer.
// Traversal queues belong to one invocation, never to the retained graph.
namespace {
class MetricScratch {
    void* data_ = nullptr;

public:
    MetricScratch() = default;
    MetricScratch(const MetricScratch&) = delete;
    MetricScratch& operator=(const MetricScratch&) = delete;
    ~MetricScratch() { if (data_) cudaFree(data_); }
    double* allocate(std::size_t bytes) {
        const auto result = cudaMalloc(&data_, bytes);
        if (result == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;
        }
        check(result);
        return static_cast<double*>(data_);
    }
};
}  // namespace

void Layout::clustering(double* out) {
    auto& g = *impl_;
    const int n = g.graph.n;
    if (g.snapshot || n > 32768 || g.nnz > (1 << 21))
        throw std::invalid_argument("Unsupported local clustering layout");
    Device guard(g.device);
    metrics::pairs<<<(n + 3) / 4, 128, 0, g.stream>>>(g.graph.row, g.graph.col, 0, n, g.values, 0);
    check(cudaGetLastError());
    g.read(out, g.values, n);
    check(cudaStreamSynchronize(g.stream));
}

// Return a measured lower bound for the graph diameter or -1 for a normal
// dispatcher retry. The mask kernel signals incomplete levels explicitly.
int Layout::centrality(bool bc, bool endpoints, bool directed, int depth_limit, int width,
                       double* out, double* companion, const int* selected, int count) {
    auto& g = *impl_;
    const int n = g.graph.n;
    if (g.snapshot || (!selected && n > 32768) || g.nnz > (1 << 21) ||
        count < 1 || count > n || (selected ? bc : count != n) ||
        depth_limit < 0 || depth_limit > n || (companion && !bc) ||
        (width != 256 && width != 512 && width != 1024))
        throw std::invalid_argument("Unsupported centrality request");
    if (selected) {
        for (int i = 0; i < count; ++i)
            if (selected[i] < 0 || selected[i] >= n)
                throw std::invalid_argument("Closeness source outside this graph");
    }
    Device guard(g.device);
    // Both traversal kernels use their own queues. The idle BFS buffer
    // can hold all the selected IDs, including duplicates, in query order.
    const int* sources = nullptr;
    auto upload = [&]() {
        if (selected && !sources) {
            check(cudaMemcpyAsync(g.graph.data, selected, count * sizeof(int),
                                  cudaMemcpyHostToDevice, g.stream));
            sources = g.graph.data;
        }
    };
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total));
    const auto budget = std::min<std::size_t>(free / 32, 128U << 20);
    int hops = 0;
    if (!bc && depth_limit && (!directed || g.ptr)) {
        using metrics::Count;
        using metrics::Word;
        const int all = (count + 31) / 32;
        const std::size_t base = (count + 1) * sizeof(double) + 3 * sizeof(Word);
        const std::size_t per = 64 * sizeof(Count) + 2 * n * sizeof(Word);
        const int batch = std::min({g.sm, 64, all, int(budget > base ? (budget - base) / per : 0)});
        if (batch) {
            MetricScratch scratch;
            auto* scores = scratch.allocate(base + batch * per);
            if (!scores) return -1;
            auto* reach = reinterpret_cast<Count*>(scores + count + 1);
            auto* distances = reach + batch * 32;
            auto* current = reinterpret_cast<Word*>(distances + batch * 32);
            auto* next = current + batch * n;
            auto* changed = next + batch * n;
            const int* row = directed ? g.ptr : g.graph.row;
            const int* col = directed ? g.src : g.graph.col;
            upload();
            for (int offset = 0; offset < count; offset += batch * 32) {
                const int size = std::min(count - offset, batch * 32);
                const int groups = (size + 31) / 32;
                const int blocks = std::min(2 * g.sm, groups * ((n + 127) / 128));
                g.launch<128>(metrics::walks, blocks, row, col, sources, 0, n, offset, size,
                              groups, current, next, changed, reach, distances, scores, count,
                              depth_limit);
            }
            double observed = 0;
            g.read(out, scores, count);
            g.read(&observed, scores + count, 1);
            check(cudaStreamSynchronize(g.stream));
            hops = static_cast<int>(observed);
            if (out[count - 1] >= 0.) return hops;
            // Never return truncated distances. Drop the masks before
            // allocating the ordinary exact, per-source traversal queues.
        }
    }
    const int words = bc ? n : (n + 31) / 32;
    const std::size_t per = (n + words) * sizeof(int) + (bc ? n * sizeof(double) : 0);
    const std::size_t extra = companion ? n * sizeof(double) : 0;
    if (budget <= extra) return -1;
    const int batch = std::min({512, count, static_cast<int>((budget - extra) / per)});
    if (batch < 1) return -1;
    MetricScratch scratch;
    double* data = scratch.allocate(extra + batch * per);
    if (!data) return -1;
    double* tail = bc ? (companion ? data : nullptr) : g.values;
    double* sigma = bc ? data + (companion ? n : 0) : nullptr;
    int* dist = reinterpret_cast<int*>(bc ? sigma + n * batch : data);
    int* order = dist + words * batch;
    if (bc) check(cudaMemsetAsync(g.values, 0, n * sizeof(double), g.stream));
    upload();
    metrics::centrality_frontier<<<batch, width, 0, g.stream>>>(
        g.graph.row, g.graph.col, sources, 0, dist, order, sigma, g.values, tail,
        n, count, companion ? 2 : int(bc), int(endpoints));
    check(cudaGetLastError());
    g.read(out, g.values, count);
    if (companion) g.read(companion, tail, n);
    check(cudaStreamSynchronize(g.stream));
    return hops;
}

bool Layout::strong(int* out) {
    auto& g = *impl_;
    const int n = g.graph.n;
    if (g.snapshot || !g.ptr || n > 32768)
        throw std::invalid_argument("Strong components require a bounded reverse layout");
    if (g.reciprocal) {
        components(out);
        return true;
    }
    Device guard(g.device);
    MetricScratch scratch;
    auto* group = reinterpret_cast<int2*>(scratch.allocate(5 * n * sizeof(int2) + 8 * sizeof(unsigned)));
    if (!group) return false;
    auto* flags = reinterpret_cast<unsigned*>(group + 5 * n);
    check(cudaMemsetAsync(group, 0, n * sizeof(int2), g.stream));
    const int* remote = nullptr;
    const int2* tasks = nullptr;
    const metrics::scc::Key* pivot = nullptr;
    int* todo = nullptr;
    g.launch<128>(metrics::scc::refine, (n + 127) / 128, g.graph.row, g.graph.col, g.ptr,
                  g.src, group, group + n, group + 2 * n, group + 3 * n, group + 4 * n,
                  g.graph.data, flags, n, remote, tasks, tasks, pivot, todo);
    g.read(out, g.graph.data, n);
    check(cudaStreamSynchronize(g.stream));
    return true;
}

// Each nibble routes one requested metric to a distinct, one-based row.
bool Layout::ego(int slots, int rows, double* out) {
    auto& g = *impl_;
    const int n = g.graph.n;
    if (g.snapshot || n > (1 << 18) || g.nnz > (1 << 21) ||
        rows < 1 || rows > 4 || slots < 1 || slots > 0xffff)
        throw std::invalid_argument("Invalid ego request");
    int used = 0;
    for (int k = slots; k; k >>= 4) {
        const int index = k & 15;
        if (!index) continue;
        if (index > rows || (used & (1 << index)))
            throw std::invalid_argument("Invalid ego row order");
        used |= 1 << index;
    }
    if (used != (2 << rows) - 2) throw std::invalid_argument("Incomplete ego row order");
    Device guard(g.device);
    MetricScratch scratch, index;
    double* scores = g.values;
    if (g.peak > 128 && (slots >> 8)) {
        const int groups = n + g.nnz / 32;
        const int planes = (slots >> 12) ? 3 : 2;
        const int capacity = rows == 1 ? 0 : rows * n;
        double* memory = scratch.allocate(
            (capacity + groups * planes) * sizeof(double) + (n + 1 + groups) * sizeof(int));
        if (!memory) return false;
        if (capacity) scores = memory;
        auto* partial = memory + capacity;
        auto* starts = reinterpret_cast<int*>(partial + groups * planes);
        auto* centers = starts + n + 1;
        using namespace metrics::ties;
        tiles::schedule<<<(n + 128) / 128, 128, 0, g.stream>>>(g.graph.row, n, starts, centers);
        check(cudaGetLastError());
        // Traversal scratch has n + 1 spare words and the final scores
        // are not needed until collect. Both may be reused for this step.
        const auto words = std::size_t(g.indexed) * ((n + 31) / 32);
        unsigned* bits = nullptr;
        int* place = g.graph.data;
        if (words && words <= (8u << 20) / sizeof(unsigned)) {
            bits = reinterpret_cast<unsigned*>(index.allocate(words * sizeof(unsigned)));
            if (bits) {
                check(cudaMemsetAsync(bits, 0, words * sizeof(unsigned), g.stream));
                check(cudaMemsetAsync(place+n, 0, sizeof(int), g.stream));
            }
        }
        tiles::ego_index<<<(n + 3) / 4, 128, 0, g.stream>>>(
            g.graph.row, g.graph.col, n, indexed_degree, place, bits, g.indexed, g.values);
        check(cudaGetLastError());
        tiles::ego<<<(groups + 3) / 4, 128, 0, g.stream>>>(
            g.graph.row, g.graph.col, nullptr, nullptr, nullptr, nullptr,
            0, partial, groups, slots, starts, centers, 0, place, bits, g.values);
        check(cudaGetLastError());
        tiles::collect<<<(n + 127) / 128, 128, 0, g.stream>>>(
            g.graph.row, nullptr, nullptr, starts, 0, groups, 0, partial, scores, n, slots);
    } else {
        if (rows > 1) scores = scratch.allocate(n * rows * sizeof(double));
        if (!scores) return false;
        if (!(slots >> 8) && g.peak <= 512) {
            metrics::pairs<<<(n + 3) / 4, 128, 0, g.stream>>>(
                g.graph.row, g.graph.col, 0, n, scores, slots);
        } else {
            metrics::ties::ego<<<(n + 3) / 4, 128, 0, g.stream>>>(
                g.graph.row, g.graph.col, nullptr, nullptr, nullptr, nullptr, 0, scores, n, slots);
        }
    }
    check(cudaGetLastError());
    g.read(out, scores, n * rows);
    check(cudaStreamSynchronize(g.stream));
    return true;
}

bool Layout::forest(const int* ranked, int count, bool ordered, int* out) {
    auto& g = *impl_;
    const int n = g.graph.n;
    if (g.snapshot || n > 32768 || count < 0 || count > (1 << 21))
        throw std::invalid_argument("Invalid forest layout");
    for (int i = 0; i < 2 * count; ++i)
        if (ranked[i] < 0 || ranked[i] >= n)
            throw std::invalid_argument("Forest vertex outside the layout");
    Device guard(g.device);
    MetricScratch scratch;
    auto* edges = reinterpret_cast<int2*>(
        scratch.allocate(count * sizeof(int2) + (ordered ? 5 * n + 2 : 4 * n + 2) * sizeof(int)));
    if (!edges) return false;
    if (count) check(cudaMemcpyAsync(edges, ranked, count * sizeof(int2),
                                     cudaMemcpyHostToDevice, g.stream));
    auto* parent = reinterpret_cast<int*>(edges + count);
    auto* taken = parent + 3 * n + 2;
    const int* candidates = nullptr;
    const int blocks = std::min(4 * g.sm, (std::max(count, n) + 255) / 256);
    g.launch<128>(metrics::trees::forest, blocks, edges, n, count, 0, candidates, parent,
                  parent + n, parent + 2 * n, parent + 3 * n, taken,
                  ordered ? taken + n : nullptr);
    g.read(out, taken, ordered ? 2 * n : n);
    check(cudaStreamSynchronize(g.stream));
    return true;
}
