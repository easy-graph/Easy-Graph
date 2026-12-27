
// In a sorted outgoing row [first, last), at least one destination
// belongs to [lo,hi) iff lower_bound(lo) exists and is smaller than hi.
// The two outer partitions need only the first or last destination.
extern "C" __global__ void crosses(const int* ptr, const int* col,
                                   int n, int lo, int hi, unsigned* mask) {
    long long u=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    bool hit=false;
    if (u<n && (u<lo || u>=hi)) {
        int start=ptr[u], end=ptr[u+1];
        if (start<end) {
            if (lo==0) hit=col[start]<hi;
            else if (hi==n) hit=col[end-1]>=lo;
            else {
                int l=start, r=end;
                while(l<r) {
                    int mid=l+((r-l)>>1);
                    if (col[mid]<lo) l=mid+1;
                    else r=mid;
                }
                hit=l<end && col[l]<hi;
            }
        }
    }
    unsigned word=__ballot_sync(0xffffffff,hit);
    if (!(threadIdx.x&31) && u<n) mask[u>>5]=word;
}
extern "C" __global__ void mark(const int* col, unsigned* seen, int m, int lo, int hi,
                               const int* inverse) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) {
        int v = inverse ? inverse[col[j]] : col[j];
        if (v < lo || v >= hi) atomicOr(seen+(v>>5),1u<<(v&31));
    }
}
extern "C" __global__ void count_bits(const unsigned* mask, int* prefix, int words) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<words) prefix[j]=__popc(mask[j]);
}
extern "C" __global__ void enumerate_bits(const unsigned* mask, const int* prefix,
                                         int* ids, int n) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned word=mask[i>>5], lane=threadIdx.x&31;
    // Inclusive word prefix minus the number of hits at and after i.
    if (word & (1u<<lane)) ids[prefix[i>>5]-__popc(word & (~0u<<lane))]=int(i);
}
extern "C" __global__ void pack(const double* x, const int* ids, double* out, int n) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = x[ids[j]];
}
extern "C" __global__ void unpack(const double* in, const int* ids, double* x, int n) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) x[ids[j]] = in[j];
}
extern "C" __global__ void read_remote(const double* in, const int* ids,
                                       double* x, int n, int start) {
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        int v = ids ? ids[j] : start+j;
        x[v] = in[v];
    }
}
