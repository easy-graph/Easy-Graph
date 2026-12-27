
#include <cooperative_groups.h>
extern "C" __global__ void local_wcc(
        const int* ptr, const int* col, int* parent, int n,
        const int2* pieces, int chunk) {
    auto grid = cooperative_groups::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int u = tid; u < n; u += stride) {
        int begin = ptr[u];
        int v = begin < ptr[u+1] ? col[begin] : u;
        // Seed only a real edge to a smaller ID. No parent cycles.
        parent[u] = seed_edge(u, v) ? v : u;
    }
    grid.sync();
    for (int u = tid; u < n; u += stride) {
        int begin = ptr[u], end = ptr[u+1];
        if (begin < end && !seed_edge(u, col[begin]))
            join(parent, u, col[begin]);
        if (begin + 1 < end) join(parent, u, col[begin+1]);
    }
    grid.sync();
    // Each group of eight lanes owns a row. Parents can only move
    // within an already joined component. Equal parents prove that
    // the edge is redundant, even if either path is shortened later.
    for (int u = tid >> 3; u < n; u += stride >> 3) {
        int end = min(ptr[u+1], ptr[u]+chunk);
        int j = ptr[u] + 2 + (tid & 7);
        if (j >= end) continue;
        int a = parent_of(parent, u);
        for (; j < end; j += 8) {
            int b = parent_of(parent, col[j]);
            if (a != b) join(parent, a, b);
        }
    }
    // Sparse and highly skewed rows share the same topology-only worklist
    // as other operators. Each later chunk goes to an entire block.
    for (int i = blockIdx.x + 1; i <= pieces[0].x; i += gridDim.x) {
        int2 p = pieces[i];
        int j = p.y + threadIdx.x;
        if (j < ptr[p.x+1]) {
            int a = parent_of(parent, p.x);
            int b = parent_of(parent, col[j]);
            if (a != b) join(parent, a, b);
        }
    }
    grid.sync();
    // Shorten paths only after all arcs have contributed. Overlapping
    // root walks use atomic accesses just like the partitioned solver.
    for (int u = tid; u < n; u += stride) flatten_root(parent, u);
}
