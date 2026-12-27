// Shared by the CUDA extension and the CuPy runtime compiler.
#ifdef EASYGRAPH_COMPILED_CSR
using FrontierSource = int;
#else
using FrontierSource = long long;
extern "C"
#endif
__global__ void __launch_bounds__(1024) centrality_frontier(const int* offsets,
    const int* cols, const FrontierSource* sources, long long source_begin,
    int* all_dist, int* all_order, double* all_sigma,
    double* scores, double* closeness, int n, long long num_sources, int bc, int endpoints) {
    long long slot=blockIdx.x;
    long long width=bc ? n : (n+31LL)/32;
    for (long long i=slot; i<num_sources; i+=gridDim.x) {
        int source=(int)(sources ? sources[i] : source_begin+i);
        frontier_source(offsets, cols, source, all_dist+slot*width, width,
            all_order+slot*n, bc ? all_sigma+slot*n : all_sigma,
            scores, bc==1 ? closeness : closeness+i,
            n, bc, endpoints, bc==2);
        __syncthreads();
    }
}
