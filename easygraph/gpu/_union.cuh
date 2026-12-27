// Decreasing-index union-find shared by WCC and sparse core peeling.
__device__ int parent_of(int* parent, int v) {
    // Parent indices only decrease. Vertex zero cannot acquire a parent.
    if (!v) return 0;
#if __CUDA_ARCH__ >= 700
    int value;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                 : "=r"(value)
                 : "l"(parent + v)
                 : "memory");
    return value;
#else
    return atomicAdd(parent + v, 0);
#endif
}
__device__ int root_of(int* parent, int v) {
    int p = parent_of(parent, v);
    while (p != v) {
        int g = parent_of(parent, p);
        if (g == p) return p;
        atomicMin(parent + v, g);
        v = p;
        p = g;
    }
    return v;
}

// Only after the last union. Other threads may still shorten paths, but
// a root or a direct child already holds its final label.
__device__ __forceinline__ int flatten_root(int* parent, int v) {
    int p = parent_of(parent, v);
    if (!p || p == v) return p;
    int label = root_of(parent, p);
    if (p != label) atomicExch(parent + v, label);
    return label;
}

__device__ void join(int* parent, int u, int v) {
    while (u != v) {
        u = root_of(parent, u);
        v = root_of(parent, v);
        if (u == v) return;
        int high = max(u, v), low = min(u, v);
        if (atomicCAS(parent + high, high, low) == high) return;
    }
}

// Choose a real, lower-ID neighbor. Bound chains to a small tile
// between jumps that at least halve the ID, including on long paths.
__device__ __forceinline__ bool seed_edge(int v, int u) {
    return u>=0 && u<v && ((v>>6)==(u>>6) || u<=v/2);
}
