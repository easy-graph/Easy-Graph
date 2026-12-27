// Shared by the CUDA extension and the CuPy runtime compiler.
#ifndef EASYGRAPH_COMPILED_CSR
extern "C"
#endif
__global__ void pairs(const int *ptr, const int *col, int first,
                                   int count, double *answer
#ifdef EASYGRAPH_COMPILED_CSR
                                   , int slots
#endif
                                   ) {
    int lane=threadIdx.x&31;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if (i>=count) return;
    int v=first+i;
    int begin=ptr[v], end=ptr[v+1], degree=end-begin;
#ifdef EASYGRAPH_COMPILED_CSR
    if (degree>512) {
        if (!lane) answer[i]=-1.;
        return;
    }
#endif
    int closed=0;
    // For neighbor u, intersect its row with neighbors of v preceding u.
    // Each closed pair is found exactly once, even across device ranges.
    for(int e=begin+1+lane; e<end; e+=32){
        int u=col[e], b=ptr[u], stop=ptr[u+1];
        int a=begin;
        while(a<e && b<stop){
            int x=col[a], y=col[b];
            closed += x==y;
            a += x<=y;
            b += y<=x;
        }
    }
    for(int step=16;step;step>>=1)
        closed += __shfl_down_sync(~0u,closed,step);
    if (lane) return;
#ifdef EASYGRAPH_COMPILED_CSR
    if (slots) {
        // A closed pair contributes two redundancies for a simple,
        // undirected, unweighted ego network. Normalize once per center.
        double result = degree ? (degree*degree-2.*closed)/degree : nan("");
        int size = slots & 15, efficiency = (slots >> 4) & 15;
        if (size) answer[(size-1)*count+i] = result;
        if (efficiency) answer[(efficiency-1)*count+i] = degree ? result/degree : nan("");
        return;
    }
#endif
    answer[i]=degree<2 ? 0. : (2.*closed)/(degree*(degree-1));
}
