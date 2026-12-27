// After strict sortedness and bounds are known, a binary search proves
// each upper arc has a reverse. Equal triangle sizes rule out extra lower
// arcs. Self-loops need no partner and contribute to neither count.
template <int Width, class Weight>
__device__ __forceinline__ void check_reverse(
        int n, const int* ptr, const int* target, const Weight* weight,
        int* info, unsigned long long* loop_delta) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid % Width;
    int balance = 0, bad = 0;
    int loops = 0, largest = 0;
    unsigned long long added = 0;
    for (int u = tid / Width; u < n; u += (blockDim.x * gridDim.x) / Width) {
        for (int k = ptr[u] + lane; k < ptr[u + 1]; k += Width) {
            const int v = target[k];
            balance += (u < v) - (u > v);
            // The host copy already counted each row's length d once.
            // A loop adds one more incidence and (d+1)^2-d^2 to the sum.
            if (loop_delta && v == u) {
                const int d = ptr[u + 1] - ptr[u];
                ++loops;
                largest = max(largest, d + 1);
                added += 2ull * d + 1;
            }
            if (v <= u) continue;
            int a = ptr[v], b = ptr[v + 1], end = b;
            while (a < b) {
                const int mid = a + (b - a) / 2;
                if (target[mid] < u)
                    a = mid + 1;
                else
                    b = mid;
            }
            if (a == end || target[a] != u)
                bad |= 4;
            else if (weight && weight[k] != weight[a])
                bad |= 8;
        }
    }
    for (int step = 16; step; step >>= 1) {
        if (loop_delta) {
            loops += __shfl_down_sync(0xffffffffu, loops, step);
            largest = max(largest, __shfl_down_sync(0xffffffffu, largest, step));
            added += __shfl_down_sync(0xffffffffu, added, step);
        }
        balance += __shfl_down_sync(0xffffffffu, balance, step);
        bad |= __shfl_down_sync(0xffffffffu, bad, step);
    }
    if ((tid & 31) == 0) {
        if (loop_delta && loops) {
            atomicAdd(info + 1, loops);
            atomicMax(info + 3, largest);
            atomicAdd(loop_delta, added);
        }
        if (bad) atomicOr(info, bad);
        if (balance) atomicAdd(info + 2, balance);
    }
}
