// Included in the CSR executor after the rank reduction primitives.
// A short restarted affine combination of ordinary power iterates. The
// sketch can only propose a new starting vector. The ordinary full graph
// residual below is the sole stopping rule.
constexpr int history_limit = 14;
constexpr int samples = 2048;
__device__ __noinline__ void fit_step(const double* gram, double* output, int k) {
    __shared__ double a[history_limit][history_limit + 1];
    const int t = threadIdx.x;
    const int i = t / k, j = t % k;
    if (!t) output[k] = 0.;
    double scale = 0.;
    for (int r = 0; r < k; ++r) scale += gram[r * k + r];
    if (!(scale > 1.e-68) || !isfinite(scale)) return;
    for (int attempt = 0; attempt < 8; ++attempt) {
        double ridge = 1.e-9 / k;
        for (int r = 0; r < attempt; ++r) ridge *= 10.;
        if (i < k) {
            a[i][j] = gram[t] / scale + (i == j ? ridge : 0.);
            if (!j) a[i][k] = 1.;
        }
        __syncthreads();
        // Only the small regularized system uses elimination. Its
        // positive diagonal and finite coefficient norm are guarded.
        for (int pivot = 0; pivot < k; ++pivot) {
            if (t > pivot && t <= k) a[pivot][t] /= a[pivot][pivot];
            __syncthreads();
            if (i < k && i != pivot && j >= pivot) a[i][j + 1] -= a[i][pivot] * a[pivot][j + 1];
            __syncthreads();
        }
        if (!t) {
            double total = 0., norm = 0.;
            for (int r = 0; r < k; ++r) {
                total += a[r][k];
                norm += fabs(a[r][k]);
            }
            if (isfinite(total) && total > 0. && norm <= 12. * total) {
                double predicted = 0.;
                for (int r = 0; r < k; ++r) {
                    output[r] = a[r][k] / total;
                    for (int c = 0; c < k; ++c)
                        predicted += output[r] * gram[r * k + c] * (a[c][k] / total);
                }
                output[k] = predicted < .64 * gram[k * k - 1] ? 1. : -1.;
            }
        }
        __syncthreads();
        if (output[k] != 0.) return;
    }
}

template <class Scalar>
__device__ __noinline__ bool project(const View& g, Scalar* history, int k, double* summary) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    auto grid = cg::this_grid();
    const long long n = g.n;
    double* diff = reinterpret_cast<double*>(
        (reinterpret_cast<std::uintptr_t>(history + (k + 1) * n) + 7) & ~std::uintptr_t(7));
    auto* gram = diff + k * samples;
    auto* weights = gram + k * k;
    for (int sample = t; sample < samples; sample += stride) {
        const int v = int(n * sample / samples);
        double last = history[v];
        int degree = max(1, g.row[v + 1] - g.row[v]);
        for (int i = 0; i < k; ++i) {
            double value = history[(i + 1) * n + v];
            diff[i * samples + sample] = (value - last) * degree;
            last = value;
        }
    }
    grid.sync();
    __shared__ double dots[threads / 32];
    for (int z = blockIdx.x; z < k * k; z += gridDim.x) {
        const int a = z / k, b = z % k;
        if (a > b) continue;
        double sum = 0.;
        for (int i = threadIdx.x; i < samples; i += blockDim.x)
            sum += diff[a * samples + i] * diff[b * samples + i];
        sum = warp_total(sum);
        if (!(threadIdx.x & 31)) dots[threadIdx.x >> 5] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            sum = warp_total(threadIdx.x < threads / 32 ? dots[threadIdx.x] : 0.);
            if (!threadIdx.x) gram[a * k + b] = gram[b * k + a] = sum;
        }
        __syncthreads();
    }
    grid.sync();
    if (!blockIdx.x) fit_step(gram, weights, k);
    grid.sync();
    if (!(weights[k] > 0.)) return false;
    double sinks = 0., mass = 0.;
    for (int v = t; v < n; v += stride) {
        double x = 0.;
        for (int i = 0; i < k; ++i) x += weights[i] * history[(i + 1) * n + v];
        int degree = g.row[v + 1] - g.row[v];
        x = fmax(0., x);
        history[v] = x;
        if (!degree) sinks += x;
        mass += x * max(1, degree);
    }
    reduce_rank(sinks, mass, summary);
    const double norm = summary[1];
    if (!(norm > .25 && norm < 12.)) return false;
    for (int v = t; v < n; v += stride) history[v] /= norm;
    if (!t) summary[0] /= norm;
    grid.sync();
    return true;
}
