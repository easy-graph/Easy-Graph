
#if RESIDENT
#include <cooperative_groups.h>
#endif
// The read-only CSR and probabilities never alias rank buffers. Keep the
// qualifier local to resident gathers: the partition kernel has different
// occupancy, and its input and output ranks alternate on every sweep.
#if RESIDENT && (SEPARATE || defined(EGGPU_FUSED_PROJECTION) || (!UNWEIGHTED && !NORMALIZED_INPUT))
#define ROW_INPUT __restrict__
#else
#define ROW_INPUT
#endif
// Only a preliminary unweighted gather can use float. Damping,
// history, mass and residuals use double, including in the first window.
#if COMPACT_GATHER
using Rank = float;
#else
using Rank = double;
#endif
#if COMPACT_GATHER && !RESIDENT
// A staged gather reads a temporary float copy. Accumulate and write
// to the ordinary double buffer for the damping and communication steps.
using Gather = double;
#else
using Gather = Rank;
#endif
// Only the coarse resident power iteration uses a fixed-point sum.
// Concurrent CSR transposition can permute arcs within each row. Quantize
// once per arc, then integer additions (including long-row partials) are
// order independent. At most INT_MAX arcs cost < 2^-28 of L1 per step.
// Signed range +/-32 allows the bounded affine restart (L1 <= 12).
// Negative extrapolates trigger promotion before another coarse restart.
// Shifted, fully double and staged inputs retain their native arithmetic.
#if COMPACT_GATHER && RESIDENT && !SHIFTED
using Accumulator = unsigned long long;
using Partial = Accumulator;
__device__ __forceinline__ Gather finish_sum(Accumulator sum) {
    return __ll2float_rn((long long)sum) * 0x1p-58f;
}
#else
using Accumulator = Gather;
using Partial = double;
__device__ __forceinline__ Gather finish_sum(Accumulator sum) { return sum; }
#endif
// Both statistics are reduced in the same order on every block.
__device__ __forceinline__ double2 block_sum(double err, double mass) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ double2 parts[4];
    for (int delta=16; delta>0; delta>>=1) {
        err += __shfl_down_sync(0xffffffff, err, delta);
        mass += __shfl_down_sync(0xffffffff, mass, delta);
    }
    if (!lane) parts[warp] = make_double2(err, mass);
    __syncthreads();
    double2 total = make_double2(parts[0].x + parts[1].x + parts[2].x + parts[3].x,
                                 parts[0].y + parts[1].y + parts[2].y + parts[3].y);
    __syncthreads();
    return total;
}

#if BYTE_WEIGHTS
#define COST_ARGUMENT , const unsigned char* edge_costs
#define PASS_COSTS , edge_costs
#else
#define COST_ARGUMENT
#define PASS_COSTS
#endif

__device__ __forceinline__ Accumulator contribution(
        const Rank* x, const int* ROW_INPUT src, const double* prob, long long j COST_ARGUMENT) {
#if GROUPED && __CUDA_ARCH__ >= 800 && __CUDACC_VER_MAJOR__ >= 12
    // An arc is read once per sweep. Make it cheaper for L2 to evict
    // its ID than a rank that many destinations will reuse.
    int v;
    asm("{ .reg .b64 p; createpolicy.fractional.L2::evict_first.L2::evict_unchanged.b64 p, 1.0; "
        "ld.global.L2::cache_hint.u32 %0,[%1],p; }":"=r"(v):"l"(src+j));
#else
    int v = src[j];
#endif
#if COMPACT_GATHER && RESIDENT && !SHIFTED
    return (Accumulator)__float2ll_rn(x[v] * 0x1p58f);
#elif BYTE_WEIGHTS
    // Normalized input already holds rank[v] / outgoing_strength[v].
    return x[v] * edge_costs[j];
#elif NORMALIZED_INPUT
    return x[v];
#else
    return x[v] * prob[UNWEIGHTED ? v : j];
#endif
}

// Rows longer than 2048 are split into 512-arc tiles. Each warp writes a
// private sum, then the row owner reduces these partials in a fixed order.
__device__ void reduce_tiles(const int* ROW_INPUT ptr, const int* ROW_INPUT src, const double* prob,
        const int* hubs, const int* starts, const int* owner, int tiles,
        const Rank* x, Partial* partial COST_ARGUMENT) {
    int id = threadIdx.x+blockIdx.x*blockDim.x;
    int stride = blockDim.x*gridDim.x;
    int lane = id&31;
    for (int t=id>>5; t<tiles; t+=stride>>5) {
        int k=owner[t], v=hubs[k];
        long long first=(long long)ptr[v]+512LL*(t-starts[k]);
        long long last=ptr[v+1];
        Accumulator value=0.;
        #pragma unroll 4
        for (int off=lane; off<512; off+=32)
            if (first+off<last) value+=contribution(x,src,prob,first+off PASS_COSTS);
        for (int delta=16; delta>0; delta>>=1)
            value+=__shfl_down_sync(0xffffffff,value,delta);
        if (!lane) partial[t]=value;
    }
}

extern "C" __global__ void rank_tiles(const int* ROW_INPUT ptr, const int* ROW_INPUT src,
        const double* prob, const int* hubs, const int* starts,
        const int* owner, int tiles, const Rank* x, Partial* partial COST_ARGUMENT) {
    reduce_tiles(ptr,src,prob,hubs,starts,owner,tiles,x,partial PASS_COSTS);
}

__device__ __forceinline__ void update(
        int i, int begin, double value, const double* ROW_INPUT probability,
        const unsigned char* dangling, const Rank* input, Rank* output,
        double* raw, double* older, double beta, double& err, double& leak) {
    double current = NORMALIZED_INPUT ? raw[i] : input[begin+i];
    // Measure the *true* fixed point residual of the unmodified iterate.
    err += fabs(value-current);
#if CHEBYSHEV
    if (current<0.) err += 1.;
    value += beta*(value-older[i]);
    older[i] = current;
#endif
#if NORMALIZED_INPUT
#if PROJECTED
    // The old and new unnormalized ranks are adjacent rows of one
    // history. Require a fresh power step with nonnegative input and
    // output. A signed extrapolation is never returned directly.
    if (!(current>=0. && value>=0.)) err+=1.;
    older[i]=value;
#else
    raw[i] = value;
#endif
    output[begin+i] = value*probability[begin+i];
#else
    output[begin+i] = value;
#endif
    if (dangling[i]) leak += value;
}

// For irregular gathers, defer the recurrence to a dense pass over rows.
// This keeps divergent memory reads out of the residual and damping loop.
// Before the dense pass, "output" holds independent per-destination sums.
__device__ __forceinline__ void finish_rows(
        const double* ROW_INPUT probability, const unsigned char* dangling, double* raw,
        const Rank* input, Rank* output, int begin, int end, double alpha,
        double base, double* older, double beta, double& err, double& leak) {
    int id = threadIdx.x + blockIdx.x*blockDim.x;
    int stride = blockDim.x * gridDim.x;
    for (long long i=id; i<end-begin; i+=stride) {
        double value = alpha*output[begin+i]+base;
        update(i,begin,value,probability,dangling,input,output,
               raw,older,beta,err,leak);
    }
}

#if SHIFTED
// Within a projection window let p be the first full-precision input and
// reference=F(p). Only gather normalized corrections. This makes rounding
// proportional to the change in rank, even late in a strict solve.
__device__ __forceinline__ void shifted_rows(
        const double* probability, const unsigned char* dangling, double* raw,
        const Rank* input, Rank* output, int begin, int end, double alpha,
        double bias, double* older, const double* reference,
        double& err, double& leak) {
    int id = threadIdx.x + blockIdx.x*blockDim.x;
    int stride = blockDim.x * gridDim.x;
    for (long long i=id; i<end-begin; i+=stride) {
        double value = reference[i] + alpha*(output[begin+i]+bias);
        update(i,begin,value,probability,dangling,input,output,
               raw,older,0.,err,leak);
#if RESIDENT
        // The resident grid reuses this buffer directly. A distributed
        // sweep exchanges absolute normalized values before subtracting p.
        output[i]=(value-reference[i-(end-begin)])*probability[i];
#endif
    }
}
#endif

// With graph replay the kernel arguments are fixed. The dangling mass is
// supplied in a one-element device buffer updated by the captured H2D copy.
#if REPLAY
using Mass = const double*;
__device__ __forceinline__ double scalar(Mass mass) { return *mass; }
#else
using Mass = double;
__device__ __forceinline__ double scalar(Mass mass) { return mass; }
#endif

extern "C" __global__ void rank_total(double2* stats, int count, double2* result) {
    double err=0., leak=0.;
    for (int i=threadIdx.x; i<count; i+=blockDim.x) {
        err+=stats[i].x;
        leak+=stats[i].y;
    }
    double2 sum=block_sum(err,leak);
    if (!threadIdx.x) result[0]=sum;
}

extern "C" __global__ void rank_finish(
        const double* ROW_INPUT probability, const unsigned char* dangling, double* raw,
        const Rank* input, Rank* output, int n, double alpha, Mass initial_mass,
        double2* stats, int begin, int end, double* older, double beta
#if SHIFTED
        , const double* reference, double pivot_mass
#endif
        ) {
    double mass = scalar(initial_mass);
    double err = 0., leak = 0.;
#if SHIFTED
    shifted_rows(probability,dangling,raw,input,output,begin,end,alpha,
                 (mass-pivot_mass)/n,older,reference,err,leak);
#else
    finish_rows(probability,dangling,raw,input,output,begin,end,alpha,
                (1.0-alpha+alpha*mass)/n,older,beta,err,leak);
#endif
    double2 sum=block_sum(err,leak);
    if (!threadIdx.x) stats[blockIdx.x]=sum;
}

// Bound the register footprint of the two resident projection kernels.
// All sweeps are launched with 128 threads. Grid selection still queries
// the actual occupancy of the selected image and card.
extern "C" __global__ void
#if defined(EGGPU_FUSED_PROJECTION)
__launch_bounds__(128, 7)
#endif
rank_sweep(
    const int* ROW_INPUT ptr, const int* ROW_INPUT src, const double* ROW_INPUT probability,
    const unsigned char* dangling, const int* hubs, int hub_count,
    const int* starts, const int* owner, int tiles, Partial* partial, double* raw,
    Rank* first, Gather* second, int n, double alpha, Mass initial_mass,
    int limit, double tol, double2* stats, int begin, int end,
    double* older, double beta COST_ARGUMENT
#if GROUPED && RESIDENT
    , const int* inverse, Rank* scratch
#endif
    ) {
    int id = threadIdx.x + blockIdx.x*blockDim.x;
    int stride = blockDim.x * gridDim.x;
    int lane = threadIdx.x & 31;
#if RESIDENT && SHIFTED
    // Entry zero is the result of the first exact sweep in this window.
    double2 anchor=stats[2*gridDim.x];
    if (anchor.x<tol) return;
    double mass=anchor.y;
#elif RESIDENT || !SEPARATE
    double mass = scalar(initial_mass);
#endif
    Rank* input = first;
    Gather* output = second;
#if RESIDENT
    auto grid = cooperative_groups::this_grid();
#if CHEBYSHEV
    double ratio = alpha;
#endif
#endif
    for (int step=0; step<limit; ++step) {
#if GROUPED && RESIDENT
        for (long long i=id; i<n; i+=stride) scratch[i] = input[inverse[i]];
        grid.sync();
        const Rank* source = scratch;
#else
        const Rank* source = input;
#endif
#if RESIDENT
        if (tiles) {
            reduce_tiles(ptr,src,probability,hubs,starts,owner,tiles,source,partial PASS_COSTS);
            grid.sync();
        }
#endif
#if !SEPARATE || (RESIDENT && !SHIFTED)
        const double base = (1.0-alpha+alpha*mass)/n;
#endif
        double err = 0., leak = 0.;
        for (long long i=id; i<end-begin; i+=stride) {
            int lo = ptr[i], hi = ptr[i+1];
            if (hi-lo > 32) continue;
            Accumulator value = 0.;
#if RESIDENT && !UNWEIGHTED && !NORMALIZED_INPUT
            // Sparse weighted layouts have one FP64 factor per arc.
            // Issue four independent source loads early, in row order.
            // Bound by hi-lo so the offsets stay in the signed CSR range.
            #pragma unroll
            for (int k=0; k<4; ++k)
                if (k<hi-lo) value += contribution(source,src,probability,lo+k PASS_COSTS);
            if (hi-lo>4) lo+=4;
            else lo=hi;
#endif
            for (int j=lo; j<hi; ++j) value += contribution(source,src,probability,j PASS_COSTS);
#if SEPARATE
            output[begin+i]=finish_sum(value);
#else
            update(i,begin,alpha*finish_sum(value)+base,probability,dangling,input,output,
                   raw,older,beta,err,leak);
#endif
        }
        // A single very long adjacency list must not serialize an entire warp.
        for (long long k=id>>5; k<hub_count; k+=stride>>5) {
            int i=hubs[k];
            Accumulator value=0.;
            if (tiles && ptr[i+1]-ptr[i]>2048) {
                for (int j=starts[k]+lane; j<starts[k+1]; j+=32) value += partial[j];
            } else {
                for (long long j=(long long)ptr[i]+lane; j<ptr[i+1]; j+=32)
                    value += contribution(source,src,probability,j PASS_COSTS);
            }
            for (int delta=16; delta>0; delta>>=1)
                value += __shfl_down_sync(0xffffffff,value,delta);
            if (!lane) {
#if SEPARATE
                output[begin+i]=finish_sum(value);
#else
                update(i,begin,alpha*finish_sum(value)+base,probability,dangling,input,output,
                       raw,older,beta,err,leak);
#endif
            }
        }
#if SEPARATE
#if RESIDENT
        grid.sync();
#if SHIFTED
        // The initial_mass argument holds the mass of p. Adjacent rows
        // of the history store p, F(p), then the successive iterates.
        shifted_rows(probability,dangling,raw,input,output,begin,end,alpha,
                    (mass-scalar(initial_mass))/n,older,raw-(long long)step*n,err,leak);
#else
        finish_rows(probability,dangling,raw,input,output,begin,end,alpha,
                    base,older,beta,err,leak);
#endif
#else
        // The caller launches rank_finish in the same stream.
        return;
#endif
#endif
        double2 sum=block_sum(err,leak);
        // Double buffering avoids overwriting a statistic still being read by
        // a slower block. One grid barrier is sufficient per iteration.
        double2* buffer=stats+(step&1)*gridDim.x;
        if (!threadIdx.x) buffer[blockIdx.x]=sum;
#if RESIDENT
        grid.sync();
        err=leak=0.;
        for (int b=threadIdx.x; b<gridDim.x; b+=blockDim.x) {
            double2 pair=buffer[b];
            err+=pair.x;
            leak+=pair.y;
        }
        sum=block_sum(err,leak);
        mass=sum.y;
#if PROJECTED
        if (!id) stats[2*gridDim.x+step+SHIFTED]=sum;
        raw=older;
        older+=n;
#endif
        if (sum.x<tol || step+1==limit) {
#if !PROJECTED
            if (!id) stats[2*gridDim.x]=make_double2(sum.x,step+1.);
#endif
#if !CHEBYSHEV && !PROJECTED
            // All blocks reached the barrier above after writing their
            // final scores. The *other* statistics bank is now free. Sum
            // the actual result (not ranks divided by their strengths).
            const double* values = NORMALIZED_INPUT ? raw : output;
            double* destination = NORMALIZED_INPUT ? raw : first;
            double local = 0.;
            for (long long i=id; i<n; i+=stride) local+=values[i];
            double partial_norm=block_sum(local,0.).x;
            double2* norm_bank=stats+((step+1)&1)*gridDim.x;
            if (!threadIdx.x) norm_bank[blockIdx.x].x=partial_norm;
            grid.sync();
            local=0.;
            for (int b=threadIdx.x; b<gridDim.x; b+=blockDim.x)
                local+=norm_bank[b].x;
            double norm=block_sum(local,0.).x;
            double inverse_norm=norm>0. ? 1./norm : 0.;
            for (long long i=id; i<n; i+=stride)
                destination[i]=norm>0. ? values[i]*inverse_norm : 1./n;
#endif
            return;
        }
#if CHEBYSHEV
        double following = alpha/(2.-alpha*ratio);
        beta = following*ratio;
        ratio = following;
#endif
        Rank* tmp=input;
        input=output;
        output=tmp;
#endif
    }
}
