// Shared by the CuPy compiler and the precompiled CSR executor.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

using Pair = unsigned long long;
__device__ unsigned read_cost(Pair* p) {
#if __CUDA_ARCH__ >= 700
    Pair v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v >> 32;
#else
    return atomicCAS(p, 0ull, 0ull) >> 32;
#endif
}

__device__ __forceinline__ void relax(Pair* labels, int v, unsigned candidate, unsigned step,
                                      unsigned long long upper, unsigned bucket,
                                      unsigned* sizes, unsigned* pending, unsigned* future) {
    // The high word is a tentative cost, the low word is the round
    // that scheduled it. One atomic update publishes both together.
    if (candidate >= read_cost(labels + v)) return;
    Pair previous = atomicMin(labels + v, (Pair(candidate) << 32) | step);
    unsigned old = previous >> 32;
    if (candidate >= old) return;
    if (candidate < upper) {
        if ((unsigned)previous != step || old >= upper)
            pending[atomicAdd(sizes + step % 3, 1u)] = v;
    } else if (old == ~0u) {
        // Deferred vertices can first be discovered only in the current
        // window. No edge is longer than the width of that window.
        future[atomicAdd(sizes + 3 + bucket % 3, 1u)] = v;
    }
}

#ifndef EASYGRAPH_NATIVE_CSR
extern "C"
#endif
__global__ void buckets(const int* ptr, const int* col, const uint4* head,
                                   const unsigned char* weights, Pair* labels, unsigned* queue,
                                   int n, SourceArg seed, int part, int parts, unsigned delta,
                                   unsigned bias) {
    auto grid = cg::this_grid();
#if BATCH
    int slot = blockIdx.x % seed.count;
    int source = seed.ids[slot];
    int id = blockIdx.x / seed.count * blockDim.x + threadIdx.x;
    int stride = ((gridDim.x + seed.count - 1 - slot) / seed.count) * blockDim.x;
    long long pitch = 3LL * n + 8;
    queue += slot * pitch;
    labels += (long long)n * slot;
#else
    int source = seed;
    int id = threadIdx.x + blockDim.x * blockIdx.x;
    int stride = gridDim.x * blockDim.x;
#endif
    unsigned* sizes = queue + 3LL * n;
    for (long long i = id; i < n; i += stride) {
        labels[i] = i == source ? 0ull : ~0ull;
    }
    if (!id) {
        for (int k = 0; k < 6; ++k) sizes[k] = 0;
        queue[0] = source;
    }
    grid.sync();
    int current = 0, next = 1, far = 2;
    unsigned bucket = 0, step = 1, count = 1;
    unsigned long long upper = delta;
    bool activating = false;
    for (;;) {
        // One ring counts near work by round. The second counts deferred
        // work by window. Clear each ring's next slot ahead of time.
        if (!id) {
            sizes[(step + 1) % 3] = 0;
            sizes[3 + (bucket + 1) % 3] = 0;
#if BATCH
            sizes[6 + (step & 1)] = count;
#endif
        }
        unsigned* active = queue + (long long)n * current;
        unsigned* pending = queue + (long long)n * next;
        unsigned* future = queue + (long long)n * far;
        for (long long i = id; i < count; i += stride) {
            unsigned u = active[i];
            unsigned base = read_cost(labels + u);
            // The vertex may have been pulled forward by another path.
            if (activating && base < upper - delta) continue;
#if SHORT_ROWS
            // One aligned read for up to four arcs. A longer row holds
            // three arcs plus an offset into a small, bounded spill area.
            if (head) {
                uint4 pack = head[u];
                if (pack.w != ~1u) {
                    unsigned row[4] = {pack.x, pack.y, pack.z, pack.w};
                    bool more = pack.w != ~0u && (pack.w >> 31);
#ifdef EASYGRAPH_NATIVE_CSR
                    const unsigned* spill = queue + window_queue_words(n);
#else
                    const unsigned* spill = reinterpret_cast<const unsigned*>(head + n);
#endif
                    const unsigned* tail = more ? spill + (pack.w & 0x7fffffffu) : nullptr;
                    int degree = more ? 3 + tail[0]
                                      : int(pack.x != ~0u) + int(pack.y != ~0u) +
                                            int(pack.z != ~0u) + int(pack.w != ~0u);
                    int lo = 0, hi = degree;
                    if (step == 1 && parts > 1) {
                        lo = degree * part / parts;
                        hi = degree * (part + 1) / parts;
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k >= lo && k < hi && (k < 3 || !more)) {
                            unsigned e = row[k];
                            relax(labels, e >> 4, base + (e & 15u) + bias, step, upper, bucket,
                                  sizes, pending, future);
                        }
                    }
                    if (more)
                        for (int k = max(3, lo); k < hi; ++k) {
                            unsigned e = tail[k - 2];
                            relax(labels, e >> 4, base + (e & 15u) + bias, step, upper, bucket,
                                  sizes, pending, future);
                        }
                    continue;
                }
            }
#endif
            long long lo = ptr[u], hi = ptr[u + 1];
            if (step == 1 && parts > 1) {
                long long degree = hi - lo;
                hi = lo + degree * (part + 1) / parts;
                lo += degree * part / parts;
            }
            for (long long j = lo; j < hi; ++j) {
                int v = col[j];
                unsigned candidate = base + weights[j];
                relax(labels, v, candidate, step, upper, bucket, sizes, pending, future);
            }
        }
        grid.sync();
#if BATCH
        // An exhausted stripe participates in every grid barrier until the
        // last stripe is empty. Read flags of the same round on all stripes.
        if (!count) {
            bool done = true;
            for (int k = 0; k < seed.count; ++k) {
                if (sizes[(k - slot) * pitch + 6 + (step & 1)]) {
                    done = false;
                    break;
                }
            }
            if (done) break;
            ++step;
            continue;
        }
#endif
        int old = current;
        count = sizes[step % 3];
        activating = count == 0;
        if (activating) {
            count = sizes[3 + bucket % 3];
            current = far;
            far = old;
            ++bucket;
            upper += delta;
        } else {
            current = next;
            next = old;
        }
        ++step;
#if !BATCH
        if (!count) break;
#endif
    }
    for (long long i = id; i < n; i += stride) {
        unsigned v = labels[i] >> 32;
        labels[i] =
            __double_as_longlong((v == ~0u) ? (double)__int_as_float(0x7f800000) : (double)v);
    }
}
