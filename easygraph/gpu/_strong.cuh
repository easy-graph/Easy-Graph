// Shared by the CUDA extension and the CuPy runtime compiler.
#include <cooperative_groups.h>

__device__ bool same(int2 a, int2 b) { return a.x == b.x && a.y == b.y; }
__device__ int first_neighbor(int v, const int* ptr, const int* col, const int2* group) {
    int end = ptr[v + 1];
    const bool sampled = end - ptr[v] > 128;
    if (sampled) end = ptr[v] + 128;
    for (int j = ptr[v]; j < end; ++j) {
        int u = col[j];
        if (u != v && same(group[u], group[v])) return u;
    }
    // A sample can establish a neighbor, never certify a singleton.
    return sampled ? -1 : v;
}

template <bool forward>
__device__ int pick(int2 a) {
    return forward ? a.x : a.y;
}

template <bool forward>
__device__ int root(int v, int value, int& jump, const int* ptr, const int* col,
                    const int2* group, const int2* state, const int2* path) {
    int begin = 0, end = 0;
    if (value >= 0) {
        // Following two known paths stays within this region. Jump lengths
        // double along chains, regardless of the numbering of the vertices.
        int target = pick<forward>(state[jump]);
        if (target < 0)
            jump = v;
        else {
            value = min(value, target);
            jump = pick<forward>(path[jump]);
        }
        if (value) value = min(value, pick<forward>(state[value - 1]));
        if (value) {
            begin = ptr[v];
            end = ptr[v + 1];
            if (CHUNK && end - begin > CHUNK) end = begin + CHUNK;
        }
    }
    unsigned hubs = __ballot_sync(0xffffffffu, end - begin > 96);
    if (end - begin <= 96) {
        for (int j = begin; j < end; ++j) {
            int u = col[j];
            int other = pick<forward>(state[u]);
            if (other >= 0 && other < value && same(group[u], group[v])) value = other;
        }
    }
    int lane = threadIdx.x & 31;
    while (hubs) {
        int owner = __ffs(hubs) - 1;
        int row = __shfl_sync(0xffffffffu, v, owner);
        int lo = __shfl_sync(0xffffffffu, begin, owner);
        int hi = __shfl_sync(0xffffffffu, end, owner);
        int best = __shfl_sync(0xffffffffu, value, owner);
        for (long long j = (long long)lo + lane; j < hi; j += 32) {
            int u = col[j];
            int other = pick<forward>(state[u]);
            if (other >= 0 && other < best && same(group[u], group[row])) best = other;
        }
#if __CUDA_ARCH__ >= 800
        best = __reduce_min_sync(0xffffffffu, best);
#else
        for (int d = 16; d; d >>= 1) best = min(best, __shfl_down_sync(0xffffffffu, best, d));
        best = __shfl_sync(0xffffffffu, best, 0);
#endif
        if (lane == owner) value = best;
        hubs &= hubs - 1;
    }
    return value;
}

// Split only long rows across warps. The main pass writes the row prefix
// before the tail work starts. Each tail can then atomically lower its label.
template <bool forward>
__device__ bool tails(int tid, int stride, const int* ptr, const int* col, const int2* tasks,
                      const int2* group, const int2* state, int2* out) {
    int lane = tid & 31;
    bool changed = false;
    for (int i = (tid >> 5) + 1; i <= tasks[0].x; i += stride >> 5) {
        int2 task = tasks[i];
        int v = task.x;
        int best = pick<forward>(state[v]);
        if (best <= 0 || group[v].x < 0) continue;
        int hi = ptr[v + 1] - task.y > CHUNK ? task.y + CHUNK : ptr[v + 1];
        for (long long j = (long long)task.y + lane; j < hi; j += 32) {
            int u = col[j];
            int x = pick<forward>(state[u]);
            if (x >= 0 && x < best && same(group[u], group[v])) best = x;
        }
#if __CUDA_ARCH__ >= 800
        best = __reduce_min_sync(0xffffffffu, best);
#else
        for (int d = 16; d; d >>= 1) best = min(best, __shfl_down_sync(0xffffffffu, best, d));
#endif
        if (!lane && best < pick<forward>(state[v])) {
            int* target = forward ? &out[v].x : &out[v].y;
            changed |= atomicMin(target, best) > best;
        }
    }
    return changed;
}

__device__ void append(int* queue, unsigned* count, int value, int limit = 0x7fffffff) {
    unsigned mask = __activemask();
    int first = __ffs(mask) - 1, lane = threadIdx.x & 31;
    int index = 0;
    if (first == lane) index = atomicAdd(count, __popc(mask));
    index = __shfl_sync(mask, index, first) + __popc(mask & ((1u << lane) - 1u));
    if (index < limit) queue[index] = value;
}

using Key = unsigned long long;

// Vertex zero or the selected hub owns rank zero. All others use position+1.
// Its component still has to return the minimum original position. Only the
// zero-ranked region needs a reduction, and all other answers are final.
template <bool merge, class Grid>
__device__ int classify(Grid grid, int tid, int stride, int n, int work, int center,
                        const int2* state, int2* group, int* output, const int* incoming,
                        const int* current, int* next, unsigned* flags) {
    int minimum = 0x7fffffff;
    bool pending = false;
    for (long long i = tid; i < work; i += stride) {
        int v = (!PACK || work == n) ? int(i) : current[i];
        if (!merge && group[v].x < 0) continue;
        int2 label = merge ? make_int2(output[v], incoming[v]) : state[v];
        if (label.x == label.y) {
            if (label.x == 0 && center) {
                minimum = min(minimum, v);
                output[v] = -1;
            } else {
                output[v] = label.x < 0 ? v : max(0, label.x - 1);
            }
            group[v] = make_int2(-1, -1);
        } else {
            group[v] = label;
            if (PACK)
                append(next, flags + 3, v, n / 3);
            else
                pending = true;
        }
    }
    if (!PACK && __syncthreads_or(pending) && !threadIdx.x) atomicExch(flags + 3, 1u);
    if (center) {
#if __CUDA_ARCH__ >= 800
        minimum = __reduce_min_sync(~0u, minimum);
#else
        for (int i = 16; i; i >>= 1) minimum = min(minimum, __shfl_down_sync(~0u, minimum, i));
#endif
        if (!(tid & 31) && minimum < n) atomicMin(flags + 7, unsigned(minimum));
    }
    grid.sync();
    int left = flags[3];
    if (!left) {
        if (center) {
            for (long long v = tid; v < n; v += stride)
                if (output[v] < 0) output[v] = int(flags[7]);
        }
        return 0;
    }
    // Finish all reads before the next phase clears the same grid flag.
    grid.sync();
    return PACK && left <= n / 3 ? left : n;
}

// Each queued vertex belongs to one warp. Record the label that this
// warp actually read before pushing. A concurrently improved label goes
// into the next queue. Skip the other direction if it did not change.
template <bool forward>
__device__ void propagate(int v, int lane, const int* ptr, const int* col, const int2* group,
                          int2* state, int2* previous, int* queue, int* seen, unsigned* count,
                          int epoch) {
    int value = -1;
    if (lane == 0) {
        int* prev = forward ? &previous[v].x : &previous[v].y;
        int x = atomicAdd(forward ? &state[v].x : &state[v].y, 0);
        if (x < *prev) {
            *prev = x;
            value = x;
        }
    }
    value = __shfl_sync(0xffffffffu, value, 0);
    if (value < 0) return;
    for (long long j = (long long)ptr[v] + lane; j < ptr[v + 1]; j += 32) {
        int u = col[j];
        if (!same(group[u], group[v])) continue;
        int prior = atomicMin(forward ? &state[u].x : &state[u].y, value);
        if (prior > value && atomicExch(seen + u, epoch) != epoch) append(queue, count, u);
    }
}

template <class Grid>
__device__ void finish_sparse(Grid grid, int tid, int stride, int n, const int* ptr,
                              const int* col, const int* back, const int* src,
                              const int2* group, int2* previous, int2* state, int* queue,
                              int* next, unsigned* counts, const int* todo, int work) {
    int* seen = queue + n;
    for (long long i = tid; i < work; i += stride) {
        int v = (!PACK || work == n) ? int(i) : todo[i];
        seen[v] = 0;
        if (!same(state[v], previous[v])) append(queue, counts, v);
    }
    grid.sync();
    for (unsigned round = 0;; ++round) {
        unsigned size = counts[round % 3];
        if (!size) return;
        if (!tid) counts[(round + 2) % 3] = 0;
        unsigned* output = counts + (round + 1) % 3;
        constexpr int tile = 32;
        for (long long i = tid / tile; i < size; i += stride / tile) {
            int v = queue[i];
            propagate<true>(v, tid % tile, back, src, group, state, previous, next, seen,
                            output, round + 1);
            if (!ONE_DIRECTION)
                propagate<false>(v, tid % tile, ptr, col, group, state, previous, next, seen,
                                 output, round + 1);
        }
        grid.sync();
        int* swap = next;
        next = queue;
        queue = swap;
    }
}

#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void refine(const int* ptr, const int* col, const int* back,
                                  const int* src, int2* group, int2* state, int2* scratch,
                                  int2* path, int2* jumps, int* output, unsigned* flags, int n,
                                  const int* incoming, const int2* outgoing_tasks,
                                  const int2* incoming_tasks, const Key* best, int* todo) {
    int* spare = PACK ? todo + n / 3 : nullptr;
    auto grid = cooperative_groups::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    int center = best && *best ? int(~unsigned(*best)) : 0;
    if (!tid) flags[7] = n;
    int work = n;
    if (incoming) {
        if (!tid) flags[3] = 0;
        grid.sync();
        work = classify<true>(grid, tid, stride, n, n, center, state, group, output, incoming,
                              spare, todo, flags);
        if (!work) return;
    }
    for (;;) {
        for (long long i = tid; i < work; i += stride) {
            int v = (!PACK || work == n) ? int(i) : todo[i];
            bool active = group[v].x >= 0;
            int x = active ? first_neighbor(v, ptr, col, group) : v;
            int y = active ? first_neighbor(v, back, src, group) : v;
            // Missing a non-self predecessor or successor proves a singleton.
            path[v] = make_int2(x < 0 ? int(v) : x, y < 0 ? int(v) : y);
            int key = v == center ? 0 : int(v + 1);
            state[v] = (x == v || y == v) ? make_int2(-1, -1) : make_int2(key, key);
        }
        if (!tid)
            flags[0] = flags[1] = flags[2] = flags[3] = flags[4] = flags[5] = flags[6] = 0;
        grid.sync();
        for (unsigned turn = 0;; turn = (turn + 1) % 3) {
            if (!tid) flags[(turn + 2) % 3] = 0;
            bool changed = false;
            for (long long i = tid; i - (tid & 31) < work; i += stride) {
                int v = i < work ? ((!PACK || work == n) ? int(i) : todo[i]) : n;
                int2 before = v < n ? state[v] : make_int2(-1, -1), value = before;
                int2 hop = v < n ? path[v] : make_int2(0, 0);
                value.x = root<true>(v, value.x, hop.x, ptr, col, group, state, path);
                if (!ONE_DIRECTION)
                    value.y = root<false>(v, value.y, hop.y, back, src, group, state, path);
                if (v < n) {
                    changed |= !same(before, value);
                    jumps[v] = hop;
                    scratch[v] = value;
                }
            }
            if (CHUNK) {
                grid.sync();
                changed |=
                    tails<true>(tid, stride, ptr, col, outgoing_tasks, group, state, scratch);
                if (!ONE_DIRECTION)
                    changed |= tails<false>(tid, stride, back, src, incoming_tasks, group,
                                            state, scratch);
            }
            int changed_threads = __syncthreads_count(changed);
            if (changed_threads && !threadIdx.x)
                atomicAdd(flags + (turn + 1) % 3, changed_threads);
            grid.sync();
            unsigned count = flags[(turn + 1) % 3];
            if (!count) break;
            if (count * 4u < min(n, stride) && ptr[n] > 3LL * n) {
                finish_sparse(grid, tid, stride, n, ptr, col, back, src, group, state, scratch,
                              reinterpret_cast<int*>(path), reinterpret_cast<int*>(jumps),
                              flags + 4, todo, work);
                int2* tmp = state;
                state = scratch;
                scratch = tmp;
                break;
            }
            int2* tmp = state;
            state = scratch;
            scratch = tmp;
            tmp = path;
            path = jumps;
            jumps = tmp;
        }

        if (ONE_DIRECTION) {
            for (long long v = tid; v < n; v += stride) output[v] = state[v].x;
            return;
        }
        work = classify<false>(grid, tid, stride, n, work, center, state, group, output,
                               incoming, todo, spare, flags);
        if (!work) return;
        int* hold = todo;
        todo = spare;
        spare = hold;
    }
}
