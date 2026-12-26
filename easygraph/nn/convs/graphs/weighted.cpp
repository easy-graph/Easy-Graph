// CPU V1: same whole-row static ranges, one FP32 coefficient per CSR entry.
// The only new operation is the row reduction via LIBXSMM indexed vectors.
#include <libxsmm.h>
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <map>
#include <cstring>
// Private static LIBXSMM linkage only. Never change the process environment.
extern "C" char *__real_getenv(const char *);
extern "C" char *__wrap_getenv(const char *key) {
  static char zero[] = "0";
  if (!std::strcmp(key, "LOAD_ACCS_OPREDUCE_VECS_IDX"))
    return zero;
  return __real_getenv(key);
}
using Fn = libxsmm_meltwfunction_opreduce_vecs_idx;
static Fn get_kernel(int64_t width) {
  if (width < 1 || width > INT_MAX)
    return nullptr;
  static thread_local std::map<int64_t, Fn> cache;
  const auto p = cache.find(width);
  if (p != cache.end())
    return p->second;
  libxsmm_blasint n = static_cast<libxsmm_blasint>(width);
  auto flags = static_cast<libxsmm_meltw_opreduce_vecs_flags>(
      LIBXSMM_MELTW_FLAG_OPREDUCE_VECS_OP_COPY |
      LIBXSMM_MELTW_FLAG_OPREDUCE_VECS_OPORDER_VECIDX_VECIN |
      LIBXSMM_MELTW_FLAG_OPREDUCE_VECS_SCALE_OP_RESULT |
      LIBXSMM_MELTW_FLAG_OPREDUCE_VECS_REDOP_SUM);
  Fn fn = libxsmm_dispatch_meltw_opreduce_vecs_idx(
      n, &n, &n, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_I64, flags, 0);
  if (fn)
    cache.emplace(width, fn);
  return fn;
}

extern "C" const char *xs_arch() {
  libxsmm_init();
  return libxsmm_get_target_arch();
}
extern "C" int xs_size(int64_t n) {
  auto kernel = get_kernel(n);
  libxsmm_kernel_info info{};
  if (!kernel || libxsmm_get_kernel_info(reinterpret_cast<const void *>(kernel), &info) != 0)
    return -1;
  return static_cast<int>(info.code_size);
}

extern "C" int eg_csr_ranges(const int64_t *rp, const int64_t *col, const float *weight,
                             const float *input, float *output, const int64_t *cuts, int jobs,
                             int64_t rows, int64_t width) {
  if (!rp || !col || !weight || !input || !output || !cuts || jobs < 1 || rows < 1 || width < 1 ||
      cuts[0] != 0 || cuts[jobs] != rows)
    return -1;
  for (int i = 0; i < jobs; ++i)
    if (cuts[i] > cuts[i + 1])
      return -2;
  const Fn fn = get_kernel(width);
  if (!fn)
    return -3; // never silently use a different kernel
  int actual = 1;
#pragma omp parallel num_threads(jobs)
  {
    if (omp_get_thread_num() == 0)
      actual = omp_get_num_threads();
    libxsmm_meltw_opreduce_vecs_idx_param p{};
    p.in_matrix = input;
#pragma omp for schedule(static, 1)
    for (int t = 0; t < jobs; ++t) {
      for (int64_t row = cuts[t]; row < cuts[t + 1]; ++row) {
        const auto start = rp[row];
        p.n = rp[row + 1] - start;
        p.indices = col + start;
        p.scale_vals = weight + start;
        p.out_vec = output + row * width;
        if (p.n)
          fn(&p);
        else
          std::fill_n(output + row * width, width, 0.f);
      }
    }
  }
  return actual;
}
