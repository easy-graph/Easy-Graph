// Included in private namespaces by compact_workflow and the CuPy bridge.
// Stage large columns in a bounded pool. The caller owns its CUDA stream;
// worker threads copy disjoint pieces and never see an input index.
struct Segment {
    void* dst;
    const void* src;
    std::size_t bytes;
};

constexpr std::size_t transfer_block = 512u << 10;
constexpr int transfer_slots = 2;
constexpr unsigned transfer_workers = 6;
constexpr std::size_t transfer_capacity = transfer_block * transfer_slots * transfer_workers;

// An optional caller-owned buffer must cover transfer_capacity bytes.
// It stays alive until the final stream drain, including worker failures.
void transfer(int device, cudaStream_t stream, const Segment* segments,
              int columns, void* borrowed = nullptr) {
    std::size_t total = 0;
    for (int i = 0; i < columns; ++i) total += segments[i].bytes;
    constexpr std::size_t block = transfer_block;
    constexpr int slots = transfer_slots;
    const unsigned available = std::thread::hardware_concurrency();
    const int workers = static_cast<int>(std::min(transfer_workers, std::max(1u, available)));
    void* buf = borrowed;
    if (!buf && total >= (32u << 20)) {
        const auto status = cudaMallocHost(&buf, block * workers * slots);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            buf = nullptr;
        } else {
            check(status);
        }
    }
    if (!buf) {
        for (int i = 0; i < columns; ++i)
            check(cudaMemcpyAsync(segments[i].dst, segments[i].src, segments[i].bytes,
                                  cudaMemcpyHostToDevice, stream));
        return;
    }
    std::unique_ptr<void, decltype(&cudaFreeHost)> pinned(borrowed ? nullptr : buf, &cudaFreeHost);
    std::atomic<std::size_t> next{0};
    std::vector<Segment> jobs;
    for (int c = 0; c < columns; ++c)
        for (std::size_t j = 0; j < segments[c].bytes; j += block)
            jobs.push_back({static_cast<char*>(segments[c].dst) + j,
                            static_cast<const char*>(segments[c].src) + j,
                            std::min(block, segments[c].bytes - j)});
    std::vector<std::thread> pool;
    pool.reserve(workers);
    std::vector<std::exception_ptr> failures(workers);
    auto copy = [&](int index) {
        cudaEvent_t events[slots]{};
        try {
            // CUDA contexts are per host thread. Only the owner falls
            // through here with an existing stream context.
            if (index) check(cudaSetDevice(device));
            for (int i = 0; i < slots; ++i)
                check(cudaEventCreateWithFlags(events + i, cudaEventDisableTiming));
            int slot = 0;
            for (;;) {
                const auto j = next.fetch_add(1, std::memory_order_relaxed);
                if (j >= jobs.size()) break;
                auto& job = jobs[j];
                auto* data = static_cast<char*>(buf) + (index * slots + slot) * block;
                // A fresh event is complete. Later uses wait for the last DMA.
                check(cudaEventSynchronize(events[slot]));
                std::memcpy(data, job.src, job.bytes);
                check(cudaMemcpyAsync(job.dst, data, job.bytes, cudaMemcpyHostToDevice, stream));
                check(cudaEventRecord(events[slot], stream));
                slot = (slot + 1) % slots;
            }
        } catch (...) {
            failures[index] = std::current_exception();
        }
        for (auto e : events)
            if (e) cudaEventDestroy(e);
    };
    for (int i = 1; i < workers; ++i) {
        try {
            pool.emplace_back(copy, i);
        } catch (const std::system_error&) {
            break;
        }
    }
    copy(0);
    for (auto& t : pool) t.join();
    check(cudaStreamSynchronize(stream));
    for (auto e : failures)
        if (e) std::rethrow_exception(e);
}
