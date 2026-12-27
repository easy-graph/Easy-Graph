
#ifndef EASYGRAPH_NATIVE_CSR
extern "C"
#endif
__global__ void pack_rows(const int* ptr, const int* col, const unsigned char* costs,
                          unsigned n, unsigned bias,
#ifdef EASYGRAPH_NATIVE_CSR
                          unsigned* tail,
#endif
                          uint4* head) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int lo = ptr[i], degree = ptr[i + 1] - lo;
    // Low four bits hold a cost offset. A valid endpoint leaves the high
    // bit free. ~0u marks an absent arc. ~1u selects a plain CSR row.
    unsigned rec[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        rec[k] = k < degree ? (unsigned(col[lo + k]) << 4) + (costs[lo + k] - bias) : ~0u;
    // Reserve at most n/16 extra words in total. The counter is
    // bounded by m <= 4n. After exhaustion, use the original CSR.
    if (degree > 4) {
#ifndef EASYGRAPH_NATIVE_CSR
        unsigned* tail = reinterpret_cast<unsigned*>(head + n);
#endif
        unsigned offset = atomicAdd(tail, degree - 2) + 1;
        if (offset + degree - 2 <= 1u + (n >> 4)) {
            rec[3] = 0x80000000u | offset;
            tail[offset] = degree - 3;
            for (int k = 3; k < degree; ++k)
                tail[offset + k - 2] = (unsigned(col[lo + k]) << 4) + (costs[lo + k] - bias);
        } else {
            rec[3] = ~1u;
        }
    }
    head[i] = make_uint4(rec[0], rec[1], rec[2], rec[3]);
}
