
// The low 32 bits count rows longer than a warp. The high 32 bits count
// their 512-arc tiles. Both totals are bounded by the int32 CSR size, so
// adding these pairs cannot carry into the next field.
using Count = unsigned long long;
extern "C" __global__ void classify(const int* ptr, int n, Count* counts,
                                     int* hubs, int* starts, int* owners) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int row = blockIdx.x * blockDim.x + tid;
    int degree = row < n ? ptr[row+1] - ptr[row] : 0;
    int tiles = degree > 2048 ? 1 + ((degree-1)>>9) : 0;
    Count item = ((Count)tiles<<32) | (degree>32);
    Count sum = item;
    #pragma unroll
    for (int stride=1; stride<32; stride<<=1) {
        Count x = __shfl_up_sync(~0u,sum,stride);
        if (lane>=stride) sum += x;
    }
    __shared__ Count totals[4];
    if (lane==31) totals[warp]=sum;
    __syncthreads();
    #pragma unroll
    for (int w=0; w<3; ++w)
        if (w<warp) sum += totals[w];
    if (!hubs) {
        if (tid==127) counts[blockIdx.x+1]=sum;
        return;
    }
    if (starts && row == 0) {
        const Count total = counts[gridDim.x];
        starts[static_cast<unsigned>(total)] = static_cast<int>(total >> 32);
    }
    if (degree<=32) return;
    Count prefix=counts[blockIdx.x]+sum-item;
    int k=(int)(unsigned)prefix;
    hubs[k]=row;
    if (starts) {
        int first=(int)(prefix>>32);
        starts[k]=first;
        for (int i=0; i<tiles; ++i) owners[first+i]=k;
    }
}
