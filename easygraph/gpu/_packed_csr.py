"""Lossless delta encoding of compact outgoing CSR columns.

Each warp restarts after 32 endpoints. Store the unsigned gap relative to the
prediction (previous endpoint plus one), modulo 2**32. Consecutive vertices
cost no payload bytes. Decreasing cross-row jumps use the wide form.
"""

from functools import lru_cache

import numpy as np


_CUDA = r"""
// Prefix byte count. Two masks encode lengths {0,1,2,4} as {00,01,10,11}.
__device__ unsigned bytes_before(unsigned a, unsigned b) {
    return __popc(a) + 2 * __popc(b) + __popc(a & b);
}
__device__ unsigned difference(const int* col, unsigned m, unsigned j) {
    unsigned x = j < m ? (unsigned)col[j] : 0;
    unsigned previous = __shfl_up_sync(0xffffffffu, x, 1);
    unsigned diff = (j & 31) ? (x - previous - 1u) : x;
    return j < m ? diff : 0u;
}
extern "C" __global__ void count_bytes(const int* col, unsigned m, unsigned* offset,
                                       uint2* flags) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if ((j & ~31u) >= m) return;
    unsigned gap = difference(col, m, j);
    unsigned a = __ballot_sync(0xffffffffu, (gap != 0 && gap <= 255) || gap > 65535);
    unsigned b = __ballot_sync(0xffffffffu, gap > 255);
    if (!(j & 31)) {
        flags[j >> 5] = make_uint2(a, b);
        offset[(j >> 5) + 1] = (bytes_before(a, b) + 3) >> 2;
        if (!j) offset[0] = 0;
    }
}
extern "C" __global__ void encode(const int* col, unsigned m, const unsigned* offset,
                                  const uint2* flags, unsigned* data) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if ((j & ~31u) >= m) return;
    unsigned gap = difference(col, m, j);
    if (!gap) return;
    uint2 masks = flags[j >> 5];
    unsigned before = (1u << (j & 31)) - 1;
    unsigned pos = bytes_before(masks.x & before, masks.y & before);
    unsigned char* dst = (unsigned char*)(data + offset[j >> 5]) + pos;
    dst[0] = gap;
    if (gap > 255) dst[1] = gap >> 8;
    if (gap > 65535) {
        dst[2] = gap >> 16;
        dst[3] = gap >> 24;
    }
}
extern "C" __global__ void decode(int* col, unsigned m, const unsigned* offset,
                                  const uint2* flags, const unsigned* data) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, lane = j & 31;
    if ((j & ~31u) >= m) return;
    uint2 masks = flags[j >> 5];
    unsigned base = offset[j >> 5];
    unsigned bit = 1u << lane, before = bit - 1u;
    unsigned pos = bytes_before(masks.x & before, masks.y & before);
    const unsigned* words = data + base + (pos >> 2);
    unsigned value = __funnelshift_r(words[0], words[1], (pos & 3) * 8);
    unsigned mask =
        (masks.y & bit) ? ((masks.x & bit) ? ~0u : 65535u) : ((masks.x & bit) ? 255u : 0u);
    unsigned x = value & mask;
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
        unsigned prev = __shfl_up_sync(0xffffffffu, x, k);
        if (lane >= k) x += prev;
    }
    if (j < m) col[j] = int(x + lane);
}
"""


@lru_cache(maxsize=3)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(_CUDA, name)


def encode(col, *, only_smaller=False):
    import cupy as cp

    m = len(col)
    n = (m + 31) // 32
    offsets = cp.empty(n + 1, dtype=cp.uint32)
    flags = cp.empty((n, 2), dtype=cp.uint32)
    grid = ((m + 255) // 256,)
    args = (col, np.uint32(m), offsets, flags)
    _kernel("count_bytes")(grid, (256,), args)
    cp.cumsum(offsets, dtype=cp.uint32, out=offsets)
    words = int(offsets[-1])
    if only_smaller and 4 * (words + 2) + flags.nbytes + offsets.nbytes >= col.nbytes:
        return None
    # Two extra words bound a wide load at the end of the final warp.
    payload = cp.zeros(words + 2, dtype=cp.uint32)
    _kernel("encode")(grid, (256,), (*args, payload))
    return offsets, flags, payload


def decode(m, state):
    import cupy as cp

    target = cp.empty(m, dtype=cp.int32)
    _kernel("decode")(((m + 255) // 256,), (256,), (target, np.uint32(m), *state))
    return target


def saved_bytes(columns):
    """Sample up to 128 blocks of 32 endpoints. Estimates only affect admission."""
    blocks = len(columns) // 32
    if not blocks:
        return 0
    starts = 32 * np.linspace(0, blocks - 1, min(128, blocks), dtype=np.int64)
    values = columns[starts[:, None] + np.arange(32)].astype(np.int64)
    values[:, 1:] = (np.diff(values, axis=1) - 1) & 0xFFFFFFFF
    sizes = (values > 0).astype(np.int32) + (values > 255) + 2 * (values > 65535)
    per_block = 12 + 4 * ((sizes.sum(1) + 3) // 4)
    return max(
        0, len(columns) * 4 - int(per_block.mean() * ((len(columns) + 31) // 32)) - 12
    )


def retained(graph, device, upload, length):
    """Decode only on hits. A miss can serve the current request directly."""
    import cupy as cp

    first = []

    def build():
        row, col = upload()
        # The encoded layout and the current dense input briefly coexist.
        # Do not trade execution headroom for future cache hits.
        free, _ = cp.cuda.runtime.memGetInfo()
        if free > 6 * length + 48 * graph.n + (256 << 20):
            try:
                packed = encode(col, only_smaller=True)
            except (MemoryError, cp.cuda.memory.OutOfMemoryError):
                packed = None
            except cp.cuda.runtime.CUDARuntimeError as error:
                if error.status != 2:
                    raise
                packed = None
            if packed is not None:
                first.append(col)
                return (row, *packed)
        return row, col

    view = graph.device_cache(device, "forward.delta", build, dependency=None)
    if len(view) == 2:
        return view
    return view[0], first[0] if first else decode(length, view[1:])
