// Shared by the CUDA extension and the CuPy runtime compiler.
#if EGO_INT32
using Index = int;
#else
using Index = long long;
#endif
#if EGO_BINARY
using Neighbor = int;
using Tie = unsigned char;
#elif EGO_SHORT
using Neighbor = int;
using Tie = unsigned short;
#else
using Neighbor = Index;
using Tie = double;
#endif
#if EGO_TILED && EGO_UNIT
// Read long rows as membership bitmaps, and keep the reciprocals used by
// constraint and hierarchy. Pass a null bitmap to keep the merge path.
#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void ego_index(const Index* row, const Neighbor* col, int n, int threshold,
                           int* place, unsigned* bits, int capacity, double* inverse) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (v >= n) return;
    const int lane = threadIdx.x & 31;
    const Index first = row[v], last = row[v+1], degree = last-first;
    int at = -1;
    if (!lane) {
        inverse[v] = degree ? 1. / degree : 0.;
        if (bits) {
            if (degree >= threshold) {
                const int slot = atomicAdd(place+n, 1);
                if (slot < capacity) at = slot * ((n+31)/32);
            }
            place[v] = at;
        }
    }
    if (!bits || degree < threshold) return;
    at = __shfl_sync(0xffffffff, at, 0);
    if (at < 0) return;
    for (Index k=first+lane; k<last; k+=32) {
        const unsigned a = col[k];
        atomicOr(bits + at + (a >> 5), 1u << (a & 31));
    }
}
#endif

// A nonzero nibble is the one-based row number of a requested result.
// Emit only those rows, in the caller's order, without a host-side shuffle.
#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void ego(const Index* __restrict__ offset,
    const Neighbor* __restrict__ alters, const Tie* __restrict__ mutual,
    const double* __restrict__ strength, const double* __restrict__ maximum,
    const long long* selected, long long base, double* out, long long rows, int slots
#if EGO_TILED
    , const int* starts, const int* centers, long long first
#if EGO_UNIT
    , const int* place, const unsigned* bits, const double* inverse
#endif
#endif
    ) {
    const long long i = ((long long)blockDim.x*blockIdx.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= rows) return;
    const int es=slots&15, ef=(slots>>4)&15, cs=(slots>>8)&15, hs=(slots>>12)&15;
#if EGO_TILED
    const Index ordinal = centers[first+i];
    const Index v = selected ? selected[ordinal] : ordinal;
#else
    const Index v = selected ? selected[i] : base+i;
#endif
    const Index begin = offset[v], end = offset[v+1], count = end-begin;
    const double total=EGO_UNIT ? double(count) : strength[v];
    double effective=0., constraint=0., weighted_log=0.;
#if EGO_TILED
    // One warp per group, so one large row can use multiple SMs. Keep
    // deterministic per-center order when combining the partial sums.
    const long long part = (long long)begin + (first+i-starts[ordinal])*32;
    for (long long j=part+lane; j<end && j<part+32; j+=32) {
#else
    for (long long j=(long long)begin+lane; j<end; j+=32) {
#endif
        const Index u = alters[j], stop = offset[u+1];
        Index a = begin, b = offset[u];
        double redundancy = 0., indirect = 0.;
#if EGO_UNIT && EGO_TILED
        // Visit common alters in the same order as the sorted merge.
        const Index large = count >= stop-b ? v : u;
        const int at = bits ? place[large] : -1;
        if (at >= 0) {
            const Index low = large == v ? b : a, high = large == v ? stop : end;
            for (Index k=low; k<high; ++k) {
                const Index x = alters[k];
                if (bits[at + (x >> 5)] & (1u << (x & 31))) {
                    if (es || ef) redundancy += 1.;
                    if (cs || hs) indirect += inverse[x];
                }
            }
            a = end;
        }
#endif
        while (a < end && b < stop) {
            const Index l = alters[a], r = alters[b];
            if (l != r) {
                const bool left = l < r;
                Index low = left ? a+1 : b+1;
                Index high = left ? end : stop;
                const Index target = left ? r : l;
                // Skip two entries only when both are strictly below the
                // next match. Binary search pays off on highly skewed rows.
                if (high-low > 2 && alters[low+1] < target) {
                    low += 2;
                    if (high-low > 8LL*(left ? stop-b : end-a)) {
                        while (low < high) {
                            const Index mid = low+(high-low)/2;
                            if (alters[mid] < target) low=mid+1;
                            else high=mid;
                        }
                    }
                }
                if (left) a=low;
                else b=low;
                continue;
            }
#if EGO_UNIT
            if (es || ef) redundancy += 1.;
#if EGO_TILED
            if (cs || hs) indirect += inverse ? inverse[l] : 1. / (offset[l+1] - offset[l]);
#else
            if (cs || hs) indirect += 1. / (offset[l+1] - offset[l]);
#endif
#elif EGO_BINARY
            // Products are exactly 1, 2 or 4. Divide by the row total
            // just once per result or alter, not once per triangle.
            const double product = mutual[a]*mutual[b];
            if (es || ef) redundancy += product;
            if (cs || hs) indirect += product/strength[l];
#else
            const double first = mutual[a]/total;
            if (es || ef) redundancy += first*(mutual[b]/maximum[u]);
            if (cs || hs) indirect += first*(mutual[b]/strength[l]);
#endif
            ++a; ++b;
        }
        // Unweighted ties have integer redundancy numerators, including
        // reciprocal ties after scaling by the alter's maximum of 1 or 2.
#if EGO_BINARY
        if (es || ef) effective += total-redundancy/maximum[u];
#else
        if (es || ef) effective += EGO_UNIT ? total-redundancy : 1.-redundancy;
#endif
        if (cs || hs) {
#if EGO_BINARY
            const double fraction = (mutual[j]+indirect)/total;
#else
            const double fraction = EGO_UNIT ? (1.+indirect)/total : mutual[j]/total+indirect;
#endif
            const double c = fraction*fraction;
            constraint += c;
            if (hs && c > 0.) weighted_log += c*log(c);
        }
    }
    for (int delta=16; delta>0; delta>>=1) {
        if (es || ef) effective += __shfl_down_sync(0xffffffff,effective,delta);
        if (cs || hs) constraint += __shfl_down_sync(0xffffffff,constraint,delta);
        if (hs) weighted_log += __shfl_down_sync(0xffffffff,weighted_log,delta);
    }
    if (lane) return;
#if EGO_TILED
    if (es || ef) out[i] = effective;
    if (cs || hs) out[i+rows] = constraint;
    if (hs) out[i+2*rows] = weighted_log;
}
#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void collect(const Index* offset, const double* strength,
    const long long* selected, const int* starts, long long first, long long groups, long long base,
    const double* partial, double* out, long long rows, int slots) {
    const long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const int es=slots&15, ef=(slots>>4)&15, cs=(slots>>8)&15, hs=(slots>>12)&15;
    const Index v=selected ? selected[base+i] : base+i, count=offset[v+1]-offset[v];
    const double total=EGO_UNIT ? double(count) : strength[v];
    double effective=0., constraint=0., weighted_log=0.;
    for (long long j=starts[base+i]-first; j<starts[base+i+1]-first; ++j) {
        if (es || ef) effective+=partial[j];
        if (cs || hs) constraint+=partial[j+groups];
        if (hs) weighted_log+=partial[j+2*groups];
    }
#endif
    double h = 0.;
    if (hs && count > 1 && constraint > 0.)
        h = (weighted_log/constraint - log(constraint) + log((double)count)) / log((double)count);
    if (!count) effective=constraint=nan("");
    else if ((EGO_UNIT || EGO_BINARY) && (es || ef)) effective /= total;
    if (es) out[(es-1)*rows+i] = effective;
    if (ef) out[(ef-1)*rows+i] = count ? effective/total : nan("");
    if (cs) out[(cs-1)*rows+i] = constraint;
    if (hs) out[(hs-1)*rows+i] = h;
}
