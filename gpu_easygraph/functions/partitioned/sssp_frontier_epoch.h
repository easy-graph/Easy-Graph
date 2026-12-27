#pragma once

#include <climits>

namespace gpu_easygraph {
namespace partitioned {

// Query-local host state. The caller clears the existing membership array when
// advance() returns true, before any producer of that epoch can run. No epoch
// may overlap its successor; publication waits for every local/remote producer.
struct SsspFrontierEpoch {
    int value = 0;
    bool advance() {
        const bool clear = value == 0 || value == INT_MAX;
        value = clear ? 1 : value + 1;
        return clear;
    }
};

struct SsspNextFrontier {
    int* vertices;
    int* count;
    int epoch;

    // Valid only for the certified all-light, two-bucket schedule. Reuse
    // existing R and settlement storage, not the current epoch membership.
    int* future = nullptr;
    int* future_count = nullptr;
    int* claimed = nullptr;

    // Optional two-rank touched list. Only remote relaxers see the
    // existing send buffer, temporarily holding the winning slot IDs.
    void* routes = nullptr;
    int* route_count = nullptr;
    double route_limit = 0;
    bool compact_wire = false;

    bool valid_future() const {
        return (!future && !future_count && !claimed) ||
               (epoch > 0 && future && future_count && claimed);
    }
    SsspNextFrontier(int* vertices_ = nullptr, int* count_ = nullptr, int epoch_ = 0)
        : vertices(vertices_), count(count_), epoch(epoch_) {}
};

// The CPU invariant harness supplies atomicExch/atomicAdd with real host
// atomics. Production host translation units do not instantiate this helper.
#if defined(__CUDACC__) || defined(EGGPU_SSSP_EPOCH_HOST_TEST)
#if defined(__CUDACC__)
#define EGGPU_SSSP_QUEUE_INLINE __device__ __forceinline__
#else
#define EGGPU_SSSP_QUEUE_INLINE inline
#endif
template <bool DirectQueue>
EGGPU_SSSP_QUEUE_INLINE void mark_sssp_next_vertex(
    int vertex, int* flags, SsspNextFrontier next) {
    if (DirectQueue) {
        // Only the first successful relaxer per vertex/epoch owns a slot.
        // Capacity is owned_count: producers validate the owner-local ID and
        // the existing plan limits owned_count to INT_MAX. Later improvements
        // still update distances; the next round reads the completed values.
        if (atomicExch(flags + vertex, next.epoch) != next.epoch) {
            const int position = atomicAdd(next.count, 1);
            next.vertices[position] = vertex;
        }
    } else {
        atomicExch(flags + vertex, 1);
    }
}

// For integer costs in [0,16] and delta=16 a successful relaxation
// from bucket b can only enter b or b+1. Each label only decreases, so
// after first entering b+1 it can never require a *later* queue slot.
// A better path into b is still enqueued by the ordinary epoch logic.
// The stale b+1 slot in that case is discarded after light closure.
template <bool DirectQueue>
EGGPU_SSSP_QUEUE_INLINE void enqueue_sssp_improvement(
    int vertex, bool same_bucket, int* flags, SsspNextFrontier next) {
    if (same_bucket) {
        mark_sssp_next_vertex<DirectQueue>(vertex, flags, next);
    } else if (DirectQueue && next.future &&
               !atomicExch(next.claimed + vertex, 1)) {
        next.future[atomicAdd(next.future_count, 1)] = vertex;
    }
}
#undef EGGPU_SSSP_QUEUE_INLINE
#endif

}  // namespace partitioned
}  // namespace gpu_easygraph
