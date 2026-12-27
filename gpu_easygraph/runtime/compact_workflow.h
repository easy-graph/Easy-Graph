#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace gpu_easygraph {
namespace compact {

struct RankTraffic {
    std::uint64_t sent = 0, saved = 0;
    int delta_steps = 0;
};

// Check the actual compiled kernels on the selected CUDA ordinal. A visible
// device alone does not guarantee either cooperative launch or code coverage.
bool available(int device);

// Host-only immutable topology, independent of the selected CUDA device and
// the current weight generation. Store at most one instance per small graph.
class Topology {
    friend class Layout;
    std::vector<int> rows_, columns_, offsets_, indices_, hubs_;
    int peak_ = 0, indexed_ = 0;

public:
    Topology(std::vector<int> row, std::vector<int> col, bool incoming);
    std::size_t entries() const { return columns_.size(); }
    bool incoming() const { return !offsets_.empty(); }
    std::size_t bytes() const {
        return sizeof(int) *
               (rows_.size() + columns_.size() + offsets_.size() + indices_.size() + hubs_.size());
    }
};

// A private, single-device layout for short CSR workflows. There are no
// process-global worker queues, persistent buffers or allocator settings.
class Layout {
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    Layout(int device, const Topology& topology, const std::uint8_t* cost);
    Layout(int device, int n, int m, const int* row, const int* col, const std::uint8_t* cost,
           bool incoming, bool directed, int remote = -1);
    ~Layout();
    Layout(const Layout&) = delete;
    Layout& operator=(const Layout&) = delete;
    std::size_t bytes() const;
    std::uintptr_t address() const;
    int size() const;
    int entries() const;
    void update(int count, const int* positions, const std::uint8_t* costs);
    void bfs(int source, int* out);
    void paths(int source, bool weighted, double* out);
    // Only callers supplying private zero-filled storage may set cleared.
    void components(int* out, bool cleared = false);
    static bool connected_sample(int device, int n, const int* pairs);
    enum class Op { Bfs, Paths, Components, PageRank };
    bool linked(const Layout& peer) const;
    int paired(Layout& peer, Op op, int source, bool weighted, double alpha, double threshold,
               int limit, void* out, void* alternate, std::uint64_t* staged, bool cleared = false,
               RankTraffic* traffic = nullptr, std::uint64_t* peer_bytes = nullptr);
    void core_numbers(bool directed, int* out);
    int centrality(bool bc, bool endpoints, bool directed, int depth_limit, int width,
                   double* out, double* companion, const int* selected, int count);
    void clustering(double* out);
    bool strong(int* out);
    bool ego(int slots, int rows, double* out);
    bool forest(const int* ranked, int count, bool ordered, int* out);
    int pagerank(double alpha, double epsilon, int limit, double* out, int* float_steps = nullptr);
};

}  // namespace compact
}  // namespace gpu_easygraph
