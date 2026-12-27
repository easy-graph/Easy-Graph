// Shared by the CUDA extension and the CuPy runtime compiler.
#include <cooperative_groups.h>
using Word = unsigned;
using Count = unsigned long long;

__device__ __forceinline__ Word transpose(Word x, int lane) {
    // Swap row and column address bits one pair at a time.
    #pragma unroll
    for (int bit=1; bit<32; bit*=2) {
        Word mask = ~0u / ((1u << bit)+1u);
        Word other = __shfl_xor_sync(~0u,x,bit);
        x = lane & bit ? (x & ~mask) | ((other >> bit)&mask)
                       : (x & mask) | ((other & mask)<<bit);
    }
    return x;
}

#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void walks(const int* ptr, const int* col,
        const int* sources, int first, int n, int offset, int count, int groups,
        Word* seen, Word* next, Word* changed, Count* reach, Count* distances,
        double* score, int length, int depth_limit) {
    auto grid = cooperative_groups::this_grid();
    // A cooperative launch can be resized to satisfy occupancy limits.
    // Signal a full retry if that leaves a source group without a block.
    // Batches on this shard use one stream. Once a depth overflow makes
    // a retry necessary, subsequent batches only fill the retry sentinel.
    if (gridDim.x < groups || (offset && score[offset-1]<0.)) {
        if (!offset && !blockIdx.x && !threadIdx.x) score[length]=0.;
        for (int j=blockIdx.x*blockDim.x+threadIdx.x; j<count;
                j+=blockDim.x*gridDim.x) score[offset+j]=-2.;
        return;
    }
    int g = blockIdx.x % groups;
    int id = (blockIdx.x/groups)*blockDim.x + threadIdx.x;
    int stride = ((gridDim.x - g - 1) / groups + 1)*blockDim.x;
    int lane=threadIdx.x & 31;
    int start = 32*g;
    int bits = min(32,count-start);
    Word full = bits==32 ? ~0u : (1u << bits)-1u;
    Word* a=seen+(long long)g*n;
    Word* b=next+(long long)g*n;
    for (int v=id; v<n; v+=stride) a[v]=0;
    if (id<3 && !g) changed[id]=0;
    if (id<bits) reach[start+id]=distances[start+id]=0;
    grid.sync();
    if (id<bits) {
        int x = offset+start+id;
        int v = sources ? sources[x] : first+x;
        atomicOr(a+v,1u<<id);
    }
    grid.sync();
    Count reached=0, sum=0;
    int depth=1;
    for (; depth<=depth_limit; ++depth) {
        if (!g && !id) changed[(depth+1)%3]=0;
        Word any = 0;
        for (int i=id; i-lane<n; i+=stride) {
            Word old = i<n ? a[i] : 0;
            Word mask = old;
            int lo=0, hi=0;
            if (i<n && old!=full) {
                lo=ptr[i];
                hi=ptr[i+1];
            }
            // Keep short rows independent. For each long incoming row
            // the owning lane borrows the entire warp to OR its masks.
            unsigned hubs=__ballot_sync(~0u,hi-lo>128);
            if (hi-lo<=128)
                for (int j=lo; j<hi; ++j) mask |= a[col[j]];
            while (hubs) {
                int owner=__ffs(hubs)-1;
                int begin=__shfl_sync(~0u,lo,owner);
                int end=__shfl_sync(~0u,hi,owner);
                Word flags=0;
                for (long long j=(long long)begin+lane; j<end; j+=32)
                    flags |= a[col[j]];
#if __CUDA_ARCH__ >= 800
                flags = __reduce_or_sync(~0u,flags);
#else
                #pragma unroll
                for (int step=16; step; step/=2)
                    flags |= __shfl_xor_sync(~0u,flags,step);
#endif
                if (lane==owner) mask |= flags;
                hubs &= hubs-1;
            }
            if (i<n) b[i]=mask;
            Word added=mask^old;
            any |= added;
            int size=__any_sync(~0u,added!=0) ? __popc(transpose(added,lane)) : 0;
            reached+=size;
            sum+=(Count)depth*size;
        }
        if (__syncthreads_or(any!=0) && !threadIdx.x) atomicExch(changed+depth%3,1u);
        grid.sync();
        if (!changed[depth%3]) break;
        Word* tmp=a; a=b; b=tmp;
    }
    if (lane<bits && reached) {
        atomicAdd(reach+start+lane,reached);
        atomicAdd(distances+start+lane,sum);
    }
    grid.sync();
    // Because every participating block shares the same termination
    // test, depth-1 is an attained shortest-path distance in this batch.
    if (!g && !id) {
        double observed=depth-1;
        score[length]=offset ? fmax(score[length],observed) : observed;
    }
    if (id<bits) {
        double k=reach[start+id], total=distances[start+id];
        score[offset+start+id] = depth>depth_limit ? -1. : total>0 ? k*k/((n-1.)*total) : 0.;
    }
}
