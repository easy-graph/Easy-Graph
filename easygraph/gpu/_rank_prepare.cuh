// Ordinary non-cooperative launches. The host checks sizes, dtypes, device
// and contiguity before passing the buffers to these kernels.
extern "C" __global__ void eg_rank_degrees(
        const int* ptr, double* inverse, unsigned char* sink, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int degree = ptr[i + 1] - ptr[i];
    inverse[i] = degree ? 1.0 / degree : 1.0;
    sink[i] = !degree;
}

extern "C" __global__ void eg_rank_seed(
        double* initial, double* prior, const double* factors, void* input,
        const double* restart, double unit, int compact, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double value = restart ? restart[i] : unit;
    initial[i] = value;
    if (prior) prior[i] = value;
    if (factors) {
        const double x = value * factors[i];
        if (compact) static_cast<float*>(input)[i] = static_cast<float>(x);
        else static_cast<double*>(input)[i] = x;
    }
}

extern "C" __global__ void eg_rank_normalize(double* values, double norm, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] /= norm;
}

extern "C" __global__ void eg_rank_shard(
        double* initial, double* prior, const double* factors, double* input,
        double unit, int owned, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < owned) {
        if (initial) initial[i] = unit;
        if (prior) prior[i] = unit;
    }
    if (i < n) input[i] = factors ? unit * factors[i] : unit;
}
