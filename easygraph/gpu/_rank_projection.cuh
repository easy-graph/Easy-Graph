
extern "C" __global__ void observe(
    const double* history, double* sample, int n, int count) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=count) return;
    long long pos=(long long)id*n/count;
    double current=history[pos];
    for (int j=0; j<DEPTH; ++j) {
        pos+=n;
        double next=history[pos];
        sample[j*count+id]=next-current;
        current=next;
    }
}

// Very small residuals can be confined to a few vertices and disappear
// entirely from a uniform sample. Select the largest last update in each
// disjoint interval, breaking ties by vertex ID. Only the coefficient
// estimate is affected. Acceptance always uses the full graph.
extern "C" __global__ void observe_peak(
    const double* history, double* sample, int n, int count) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int id=tid/32, lane=tid&31;
    if (id>=count) return;
    int start=(long long)id*n/count, end=(long long)(id+1)*n/count;
    int best=start;
    double peak=-1.;
    for (long long i=(long long)start+lane; i<end; i+=32) {
        double v=fabs(history[i+(DEPTH-1LL)*n]-history[i+DEPTH*(long long)n]);
        if (v>peak) { peak=v; best=(int)i; }
    }
    for (int j=16; j; j>>=1) {
        double v=__shfl_down_sync(0xffffffff,peak,j);
        int pos=__shfl_down_sync(0xffffffff,best,j);
        if (v>peak || (v==peak && pos<best)) { peak=v; best=pos; }
    }
    if (lane) return;
    long long pos=best;
    double current=history[pos];
    for (int j=0; j<DEPTH; ++j) {
        pos+=n;
        double next=history[pos];
        sample[j*count+id]=next-current;
        current=next;
    }
}

extern "C" __global__ void combine(
    double* history, Target* next, const double* inverse, int n,
    double a, double b, double c, double d, double e,
    double f, double g, double h, double i,
    double j0, double k, double l, double m) {
    long long pos=blockIdx.x*blockDim.x+threadIdx.x;
    if (pos>=n) return;
    double weights[]={a,b,c,d,e,f,g,h,i,j0,k,l,m};
    // Express the last coefficient implicitly. A constant vector of
    // successive values then survives the projection exactly.
    double x=history[DEPTH*(long long)n+pos], change=0.;
    #pragma unroll
    for (int j=0; j<DEPTH-1; ++j)
        change+=weights[j]*(history[(j+1LL)*n+pos]-x);
    history[pos]=x+change;
    next[pos]=(x+change)*inverse[pos];
}
