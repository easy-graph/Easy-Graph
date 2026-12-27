
extern "C" __global__ void histogram(const int* col, int* sizes,
                                     int m, int lo, int hi) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) {
        int v = col[j];
        if (v >= lo && v < hi) atomicAdd(sizes+1+v-lo, 1);
    }
}
__device__ __forceinline__ int source_id(const int* row, int n) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    // All lanes in a warp own consecutive arcs. Search once for the
    // interval of possible source IDs, then refine the interval per lane.
    int first = 0, last = n;
    if (lane <= 1) {
        long long target = j-lane+(lane ? 31 : 0);
        while (first < last) {
            int mid = first+((last-first)>>1);
            if (row[mid+1] <= target) first = mid+1;
            else last = mid;
        }
    }
    first = __shfl_sync(0xffffffff, first, 0);
    last = __shfl_sync(0xffffffff, last, 1);
    while (first < last) {
        int mid = first+((last-first)>>1);
        if (row[mid+1] <= j) first = mid+1;
        else last = mid;
    }
    return first;
}

extern "C" __global__ void transpose(const int* row, const int* col, int* starts,
                                    int* ids, int n, int m, int lo, int hi,
                                    const int* slots) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int u = source_id(row, n);
    if (j >= m) return;
    int v = col[j];
    if (v >= lo && v < hi) ids[atomicAdd(starts+v-lo, 1)] = slots ? slots[u] : u;
}

// Simple CSR rows contain no duplicates. Each loop covers one arc. Each
// matched unordered pair covers two distinct arcs, counted only when u>v.
// Their sum equals m iff every edge has a reverse. Matching degrees alone
// cannot prove this. Only one side performs the binary search.
__device__ __forceinline__ int covered(const int* row, const int* col, int u, int v) {
    if (u==v) return 1;
    if (u<v) return 0;
    int low=row[v], high=row[v+1];
    while (low<high) {
        int mid=low+((high-low)>>1);
        int item=col[mid];
        if (item==u) return 2;
        if (item<u) low=mid+1;
        else high=mid;
    }
    return 0;
}

extern "C" __global__ void reciprocal(const int* row, const int* col, int* found,
                                      int n, int m, int by_row) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int total=0;
    if (by_row) {
        if (j<n) {
            for (int i=row[j]; i<row[j+1]; ++i)
                total+=covered(row,col,(int)j,col[i]);
        }
    } else {
        int u=source_id(row,n);
        if (j<m) total=covered(row,col,u,col[j]);
    }
    for (int offset=16; offset; offset>>=1)
        total+=__shfl_down_sync(0xffffffff,total,offset);
    if (!(threadIdx.x&31) && total) atomicAdd(found,total);
}
