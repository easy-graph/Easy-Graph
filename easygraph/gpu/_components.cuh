
extern "C" __global__ void packed_init(int* parent, const int2* local,
        const int2* remote, int lo, int hi, int n, unsigned* masks) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (!i) masks[0]=0;
    int j=-1;
    if (i>=lo && i<hi) j=local[i-lo].x;
    else if (remote) j=remote[i<lo ? i : i-hi+lo].x;
    parent[i]=seed_edge(i,j) ? j : (int)i;
}
extern "C" __global__ void packed_union(int* parent, const int2* local,
        const int2* remote, int lo, int hi, int n) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=(remote ? n : hi-lo)) return;
    int v=(int)i+(remote ? 0 : lo);
    int2 pair=(v>=lo && v<hi) ? local[v-lo] : remote[v<lo ? v : v-hi+lo];
    // packed_init installs the first link even if other threads later
    // shorten it. Do not perform the same two root walks again.
    if (pair.x>=0 && !seed_edge(v,pair.x)) join(parent,v,pair.x);
    if (pair.y>=0) join(parent,v,pair.y);
}
// Each GPU verifies a disjoint interval against the same spanning candidate.
extern "C" __global__ void check_roots(int* parent, int lo, int hi, unsigned* failed) {
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x + lo;
    if (i < hi && root_of(parent, (int)i)) atomicExch(failed, 1u);
}
extern "C" __global__ void wcc_init(int* parent, const int* ptr, const int* col,
                                     int lo, int hi, int n, unsigned* masks) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) return;
    if (!i) masks[0]=0;
    int result = (int)i;
    if (i>=lo && i<hi && ptr[i-lo]!=ptr[i-lo+1]) {
        int other = col[ptr[i-lo]];
        if (seed_edge(result, other)) result=other;
    }
    parent[i]=result;
}
// Both the pair extractor and local sampler choose the same real arcs.
__device__ __forceinline__ int2 sample_pair(const int* col, int start,
                                             int end, int ends) {
    int first = start < end ? col[start] : -1;
    int second = end - start > 1 ? col[ends ? end-1 : start+1] : -1;
    return make_int2(first, second);
}
extern "C" __global__ void wcc_pairs(const int* ptr, const int* col, int2* out,
                                      int rows, int ends) {
    long long i=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    if (i<rows) out[i]=sample_pair(col,ptr[i],ptr[i+1],ends);
}
extern "C" __global__ void wcc_sample(int* parent, const int* ptr,
                                       const int* col, int lo, int hi, int ends) {
    long long i=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    if (i >= hi-lo) return;
    int2 pair=sample_pair(col,ptr[i],ptr[i+1],ends);
    if (pair.x>=0 && !seed_edge(lo+i,pair.x)) join(parent,lo+i,pair.x);
    if (pair.y>=0) join(parent,lo+i,pair.y);
}
// One bit per sampled membership in vertex zero's component. Only an
// exact all-zero certificate can bypass the rest of the adjacency scan.
extern "C" __global__ void wcc_roots(int* parent, int* flat,
                                      unsigned* masks, int n) {
    long long i=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    int label=i<n ? root_of(parent,(int)i) : 0;
    unsigned same=__ballot_sync(~0u,label==0);
    if ((i&31)==0 && i<n) {
        masks[1+(i>>5)]=same;
        if (same!=~0u) atomicExch(masks,1u);
    }
    if (i<n) flat[i]=label;
}
__device__ __forceinline__ void connect(int* parent, const int* seed,
                                          const unsigned* masks, int a, int v) {
    if (!a && (masks[1+(v>>5)] & (1u << (v&31)))) return;
    int b=seed[v];
    if (a!=b) join(parent,a,b);
}
extern "C" __global__ void wcc_join(int* parent, const int* seed, const unsigned* masks,
    const int* ptr,const int* col,int lo,int hi,int skip,int split,int bits) {
    if (!masks[0]) return;
    long long id=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    int i=id>>bits;
    int lanes=1<<bits;
    if (i>=hi-lo) return;
    int a=seed[lo+i];
    long long begin=ptr[i], end=ptr[i+1];
    if (split && end>begin+1024) end=begin+1024;
    for (long long j=begin+skip+(id&(lanes-1)); j<end; j+=lanes) {
        connect(parent,seed,masks,a,col[j]);
    }
}
extern "C" __global__ void wcc_tail(int* parent, const int* seed, const unsigned* masks,
    const int* ptr, const int* col, int lo, const int2* tiles) {
    if (!masks[0]) return;
    int2 tile=tiles[blockIdx.x];
    int a=seed[lo+tile.x];
    long long begin=tile.y, end=ptr[tile.x+1];
    if (end>begin+1024) end=begin+1024;
    for (long long j=begin+threadIdx.x; j<end; j+=blockDim.x) {
        connect(parent,seed,masks,a,col[j]);
    }
}
extern "C" __global__ void wcc_merge(int* parent, const int* right, int n) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i<n && right[i]!=i) join(parent,i,right[i]);
}

// Encode a flattened partial forest by warp. Most labels in a dense
// partition are either the vertex itself or one common component.
// Store that component and a mask; encode every exception as (id,root).
// A count above the packing limit sends the original vector instead.
extern "C" __global__ void wcc_pack(const int* right, int* buf, int n) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int group = i>>5, groups = (n+31LL)>>5;
    if (group>=groups) return;
    int value = i<n ? right[i] : 0;
    unsigned live = __ballot_sync(~0u, i<n && value!=i);
    int leader = live ? __ffs(live)-1 : 0;
    int representative = __shfl_sync(~0u, value, leader);
    unsigned same = live & __ballot_sync(~0u, value==representative);
    unsigned others = live & ~same;
    int first = 0;
    if (!lane) {
        buf[1+2*group] = representative;
        buf[2+2*group] = (int)same;
        if (others) first=atomicAdd(buf,__popc(others));
    }
    first = __shfl_sync(~0u, first, 0);
    if (others & (1u << lane)) {
        int index = first + __popc(others & ((1u<<lane)-1u));
        long long offset = 1LL + 2*groups + 2LL*index;
        if (offset + 1 < n/2) {
            buf[offset] = (int)i;
            buf[offset+1] = value;
        }
    }
}
extern "C" __global__ void wcc_unpack(int* parent, const int* buf, int n) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i>=n) return;
    int group = i>>5, groups = (n+31LL)>>5;
    if ((unsigned)buf[2+2*group] & (1u<<(i&31))) join(parent,(int)i,buf[1+2*group]);
    if (i<buf[0]) {
        long long offset=1LL+2*groups+2*i;
        join(parent,buf[offset],buf[offset+1]);
    }
}

extern "C" __global__ void flatten(int* parent, long long n) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) flatten_root(parent, (int)i);
}



extern "C" __global__ void sample_others(int* parent, const int2* pairs,int lo, int hi,int n){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || (i>=lo && i<hi)) return;
    int2 pair=pairs[i<lo?i:i-hi+lo];
    if(pair.x>=0) join(parent,i,pair.x);
    if(pair.y>=0) join(parent,i,pair.y);
}
// The common sample defines identical canonical components on every GPU.
// An old root that still points to itself needs no change. Any dense
// overflow falls back to replaying all arcs of the partial forest.
extern "C" __global__ void cc_touched(int* parent,const int* seed,int* packet,int n){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    bool changed = i<n && seed[i]==i && parent_of(parent,i)!=i;
    int lane=threadIdx.x&31;
    unsigned mask=__ballot_sync(~0u,changed);
    if(!mask)return;
    int base = !lane ? atomicAdd(packet,__popc(mask)):0;
    base=__shfl_sync(~0u,base,0);
    if(!changed)return;
    int j=base+__popc(mask&((1u<<lane)-1u));
    if(j<n/4){
        packet[2*j+1]=i;
        packet[2*j+2]=root_of(parent,i);
    }
}
extern "C" __global__ void cc_absorb(int* parent, const int* packet, int count){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)join(parent,packet[2*i+1],packet[2*i+2]);
}

// Emit sparse corrections to the all-zero representative vector when
// useful. Always finish the full array so a dense result needs no rerun.
extern "C" __global__ void wcc_finish(int* parent, int* patch, int n) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int label = i<n ? flatten_root(parent, (int)i) : 0;
    unsigned mask = __ballot_sync(~0u, label!=0);
    if (!mask) return;
    int first = !lane ? atomicAdd(patch,__popc(mask)) : 0;
    first = __shfl_sync(~0u, first, 0);
    if (label) {
        int j = first + __popc(mask & ((1u << lane)-1u));
        if (j < n/48) {
            patch[1 + 2*j] = (int)i;
            patch[2 + 2*j] = label;
        }
    }
}
