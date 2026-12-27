
// Round the float change to nearest-even bfloat16. Only bit operations are
// needed. No architecture-specific bfloat support or half-range truncation.
__device__ double expand(unsigned short v) {
    return double(__uint_as_float(unsigned(v) << 16));
}
extern "C" __global__ void encode(
    const double* x, const int* ids, int start, int n, double* shadow,
    unsigned short* out, int first) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int v = ids ? ids[i] : start + i;
    double prev = first ? 0. : shadow[i];
    unsigned word = __float_as_uint(float(x[v] - prev));
    unsigned short delta = (word + 0x7fffu + ((word >> 16) & 1u)) >> 16;
    shadow[i] = prev + expand(delta);
    out[i] = delta;
}
extern "C" __global__ void decode(
    const unsigned short* in, const int* ids, int start, int n,
    const double* previous, double* x, int first) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int v = ids ? ids[i] : start + i;
    x[v] = (first ? 0. : previous[v]) + expand(in[i]);
}
