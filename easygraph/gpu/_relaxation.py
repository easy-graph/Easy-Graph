"""Finish monotone row updates locally before exchanging boundary values.

Core numbers and the two minima of reachable vertex IDs only decrease.
Both therefore have the same fixed point when each device takes several steps with
a frozen copy of the other rows. The outer loop exchanges the changed labels.
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import pinned_array


_SOURCE = r"""
#if RESIDENT
#include <cooperative_groups.h>
#endif
using Index = long long;
using State = Index;

struct Rows {
    const State* outside;
    const State* local;
    Index start, count;
    __device__ State at(Index v) const {
        return v < start || v >= start+count ? outside[v] : local[v-start];
    }
};

extern "C" __global__ void relax(
    const Index* ptr, const Index* col,
#if !CORE
    const Index* back, const Index* src, const Index* group,
#endif
    State* state, State* scratch, Index first, Index count, unsigned* changed) {
#if RESIDENT
    auto grid = cooperative_groups::this_grid();
#endif
    Index tid = blockIdx.x*blockDim.x+threadIdx.x, stride = gridDim.x*blockDim.x;
    State* current = state+first;
    State* next = scratch;
    // Keep the previous flag readable until every block has advanced.
    for (unsigned turn=0;;turn=(turn+1)%3) {
        if (!tid) changed[(turn+2)%3]=0;
        Rows rows{state, current, first, count};
        bool modified = false;
        for (Index i=tid; i<count; i+=stride) {
            State old=current[i], value=old;
#if CORE
            Index low=0;
            while (low<value) {
                Index mid=low+((value-low+1)>>1);
                Index qualifying=0;
                for (Index j=ptr[i]; j<ptr[i+1] && qualifying<mid; ++j)
                    qualifying += rows.at(col[j]) >= mid;
                if (qualifying>=mid) low=mid;
                else value=mid-1;
            }
#else
            Index region = group[first+i];
            if (region >= 0) {
                // Each 32-bit half holds an actual vertex ID, never a hash.
                // Shortcuts to earlier minima are paths in the same region.
                int outgoing = (int)value;
                int incoming = int(value >> 32);
                outgoing = min(outgoing, (int)rows.at(outgoing));
                incoming = min(incoming, int(rows.at(incoming) >> 32));
                for (Index j=ptr[i]; outgoing && j<ptr[i+1]; ++j) {
                    Index v=col[j];
                    if (group[v] == region) outgoing=min(outgoing, (int)rows.at(v));
                }
                for (Index j=back[i]; incoming && j<back[i+1]; ++j) {
                    Index u=src[j];
                    if (group[u] == region) incoming=min(incoming, int(rows.at(u) >> 32));
                }
                value=(Index(incoming) << 32) | outgoing;
            }
#endif
            next[i]=value;
            modified |= old!=value;
        }
#if RESIDENT
        if (__syncthreads_or(modified) && !threadIdx.x)
            atomicExch(changed+(turn+1)%3, 1u);
        grid.sync();
        // At a fixed point both buffers hold the same values. The output
        // always resides in the slice of the original state array.
        if (!changed[(turn+1)%3]) break;
        State* swap=current; current=next; next=swap;
#else
        return;
#endif
    }
}
"""


@lru_cache(maxsize=4)
def _kernel(core, resident):
    import cupy as cp

    return cp.RawKernel(
        f"#define CORE {int(core)}\n#define RESIDENT {int(resident)}\n" + _SOURCE,
        "relax",
        options=("-std=c++17",),
        enable_cooperative_groups=resident,
    )


def fixed_point(shards, state, regions=None):
    """Exchange at a local fixed point, or after one pass on older devices."""
    import cupy as cp

    limits = [cooperative_blocks(os.getpid(), d) for d, *_ in shards]
    resident = all(limits)
    kernel = _kernel(regions is None, resident)
    if resident and len(shards) == 1:
        d, lo, hi, view = shards[0]
        with cp.cuda.Device(d):
            data = cp.asarray(state)
            scratch = cp.empty_like(data)
            flags = cp.zeros(3, dtype=cp.uint32)
            args = view if regions is None else (*view, regions[d])
            kernel(
                (min(limits[0], (hi - lo + 127) // 128),),
                (128,),
                (*args, data, scratch, np.int64(lo), np.int64(hi - lo), flags),
            )
            return data.get()

    # A shard never reads another GPU's in-flight labels. Alternate two host
    # snapshots so a fast GPU cannot overwrite another one's pending upload.
    current = pinned_array(state.shape, state.dtype)
    following = pinned_array(state.shape, state.dtype)
    current[:] = state
    work = []
    for (d, lo, hi, view), cap in zip(shards, limits):
        with cp.cuda.Device(d):
            data = cp.empty(state.shape, state.dtype)
            flags = cp.empty(3, dtype=cp.uint32)
            scratch = cp.empty(hi - lo, dtype=state.dtype)
            args = view if regions is None else (*view, regions[d])
            job = (*args, data, scratch, np.int64(lo), np.int64(hi - lo), flags)
            blocks = (hi - lo + 127) // 128
            if resident:
                blocks = min(cap, blocks)
            result = data[lo:hi] if resident else scratch
            work.append(
                (
                    d,
                    lo,
                    hi,
                    cp.cuda.get_current_stream(),
                    blocks,
                    data,
                    flags,
                    job,
                    result,
                )
            )
    while True:
        for d, lo, hi, stream, blocks, data, flags, job, result in work:
            with cp.cuda.Device(d):
                flags.fill(0)
                data.set(current, stream=stream)
                kernel((blocks,), (128,), job, stream=stream)
                result.get(out=following[lo:hi], stream=stream, blocking=False)
        for d, _, _, stream, *_ in work:
            with cp.cuda.Device(d):
                stream.synchronize()
        if np.array_equal(current, following):
            return following
        current, following = following, current
