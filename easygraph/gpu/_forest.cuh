// Shared by the CUDA extension and the CuPy runtime compiler.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
using Index = long long;

// Use alternating flags so a fast block cannot overwrite the result while
// another block is still returning from the preceding grid barrier.
__device__ bool any_change(cg::grid_group grid, int* state, int step, int flag) {
    const int changed = __syncthreads_or(flag);
    if (threadIdx.x == 0 && changed) atomicExch(state + (step & 1), step);
    grid.sync();
    return state[step & 1] == step;
}

#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void forest(const int2* edges, int n, int count, int base,
                                  const int* candidates, int* parent, int* next, int* best,
                                  int* state, int* taken, int* rounds) {
    const Index id = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(gridDim.x) * blockDim.x;
    auto grid = cg::this_grid();
    if (id < 2) state[id] = 0;
    for (Index i = id; i < n; i += stride) {
        best[i] = 0x7fffffff;
        parent[i] = i;
        taken[i] = -1;
        if (rounds) rounds[i] = 0;
    }
    grid.sync();
    int step = 0;
    for (int pass = 0;; pass++) {
        for (Index j = id; j < count; j += stride) {
            int rank = candidates ? candidates[j] : (int)j;
            if (rank < 0) continue;
            int2 pair = edges[rank];
            int a = parent[pair.x], b = parent[pair.y];
            if (a != b) {
                atomicMin(best + a, rank);
                atomicMin(best + b, rank);
            }
        }
        grid.sync();
        int retired = 0;
        for (Index i = id; i < n; i += stride) {
            int to = parent[i];
            if (to == i && best[i] != 0x7fffffff) {
                int rank = best[i];
                int2 arc = edges[rank];
                int a = parent[arc.x], b = parent[arc.y];
                int other = (a == i ? b : a);
                // Only a mutual choice can form a cycle. Keep the lower
                // root, and emit its edge exactly once at the retiring root.
                if (other < i || best[other] != rank) {
                    taken[i] = base + rank;
                    if (rounds) rounds[i] = pass;
                    to = other;
                    retired = 1;
                }
            }
            next[i] = to;
        }
        if (!any_change(grid, state, ++step, retired)) return;
        // Pointer jumping with disjoint read and write arrays. Even a
        // chain of decreasing weights contracts in logarithmic rounds.
        while (true) {
            int changed = 0;
            for (Index i = id; i < n; i += stride) {
                int a = next[i], b = next[a];
                changed |= (a != b);
                parent[i] = next[next[b]];
                best[i] = 0x7fffffff;
            }
            if (!any_change(grid, state, ++step, changed)) break;
            int* tmp = parent;
            parent = next;
            next = tmp;
        }
    }
}
