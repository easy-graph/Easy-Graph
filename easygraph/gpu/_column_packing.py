"""Exact gap encoding for large sorted rows and consecutive node IDs.

The host encoder is optional. Each group of 32 int32 values is independent.
For long runs send only nonzero gaps. For less regular data send all low
halfwords and just the nonzero upper halves. Either layout fits in 136 bytes
per group, including the nonzero mask and offset into the payload.
"""

from functools import lru_cache
from typing import Callable
from typing import NamedTuple

import numpy as np


SLOT_BYTES = 4 << 20
ITEMS = (SLOT_BYTES // 136) * 32
_SPLIT_MIN = 1 << 27


class Encoding(NamedTuple):
    pack: Callable
    split: bool


def _candidate(values):
    return (
        isinstance(values, np.ndarray)
        and values.dtype == np.int32
        and values.ndim == 1
        and values.size >= 1 << 24
        and values.flags.c_contiguous
        and values.flags.aligned
    )


def _choose(values, pack, split):
    if not _candidate(values):
        return None
    # Read 64 short runs. A wrong prediction can cost time but cannot
    # affect correctness. Recheck the actual byte count before each DMA.
    starts = np.arange(64, dtype=np.intp) * (len(values) // 64)
    sample = values[starts[:, None] + np.arange(256)]
    gaps = (np.diff(sample, axis=1) - 1).view(np.uint32)
    if np.count_nonzero(gaps == 0) > sample.size // 2:
        return Encoding(pack, False)
    if (
        split is not None
        and values.size >= _SPLIT_MIN
        and np.count_nonzero(gaps < 65536) * 3 >= 2 * gaps.size
    ):
        return Encoding(split, True)
    return None


def encoders(columns):
    from ._prepared_graph import _native

    if not any(_candidate(values) for values, _ in columns):
        return ()
    pack = getattr(_native(), "_graph_pack_offsets", None)
    if pack is None:
        return ()
    split = getattr(_native(), "_graph_pack_split_offsets", None)
    choices = tuple(_choose(values, pack, split) for values, _ in columns)
    return choices if any(choices) else ()


def fill(codec, src, buf):
    """Run on a CPU worker. Return the encoded byte count or zero for raw."""
    if codec is not None and len(src) % 32 == 0:
        size = codec.pack(src, buf.view(np.uint8))
        if size < src.nbytes:
            return size
    np.copyto(buf[: len(src)], src, casting="unsafe")
    return 0


@lru_cache(maxsize=2)
def decoder(split=False):
    import cupy as cp

    return cp.RawKernel(
        f"#define SPLIT {int(split)}\n"
        + r"""
extern "C" __global__ void restore_offsets(
        const uint2* headers, unsigned* dst, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int group = i >> 5, lane = i & 31;
    if (group >= blocks) return;
    uint2 h = headers[group];
    unsigned bit = 1u << lane;
    unsigned offset = h.y + __popc(h.x & (bit-1));
#if SPLIT
    const unsigned short* low = (const unsigned short*)(headers + blocks);
    const unsigned short* high = low + blocks*32;
    unsigned gap = low[i];
    if (h.x & bit) gap |= unsigned(high[offset]) << 16;
#else
    const unsigned* payload = (const unsigned*)(headers + blocks);
    unsigned gap = (h.x & bit) ? payload[offset] : 0u;
#endif
    // All 32 lanes are active. Unsigned wrap restores the exact bit
    // pattern on decreasing values, zero gaps and row boundaries.
    #pragma unroll
    for (int k = 1; k < 32; k *= 2) {
        unsigned lower = __shfl_up_sync(0xffffffff, gap, k);
        if (lane >= k) gap += lower;
    }
    dst[i] = gap + lane;
}
""",
        "restore_offsets",
    )
