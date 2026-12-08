"""Device placement and completion for independently submitted row shards."""

from functools import lru_cache
from math import prod

import numpy as np


class UnsupportedInput(Exception):
    """The public CPU implementation must handle this input's semantics."""


def split_rows(count, devices):
    used = min(count, len(devices))
    for i, device in enumerate(devices[:used]):
        yield device, i * count // used, (i + 1) * count // used


def host_parts(pending):
    """Wait for previously submitted device shards in public output order."""
    import cupy as cp

    result = []
    for device, array in pending:
        with cp.cuda.Device(device):
            result.append(array.get())
    return result


def gather_rows(pending):
    """Copy contiguous one-dimensional shards directly into their public order."""
    import cupy as cp

    device, first = pending[0]
    if len(pending) == 1:
        with cp.cuda.Device(device):
            return first.get()
    result = np.empty(sum(part.size for _, part in pending), dtype=first.dtype)
    lo = 0
    for device, part in pending:
        hi = lo + part.size
        with cp.cuda.Device(device):
            part.get(out=result[lo:hi])
        lo = hi
    return result


@lru_cache(maxsize=32)
def can_read_peers(pid, devices):
    """Enable direct reads only when every participating CUDA device supports them."""
    import cupy as cp

    for d in devices:
        for other in devices:
            if d != other and not cp.cuda.runtime.deviceCanAccessPeer(d, other):
                return False
    for d in devices:
        with cp.cuda.Device(d):
            for other in devices:
                if d == other:
                    continue
                try:
                    cp.cuda.runtime.deviceEnablePeerAccess(other)
                except cp.cuda.runtime.CUDARuntimeError as exc:
                    if exc.status == 704:  # A previous CUDA client enabled this pair.
                        continue
                    if exc.status in (217, 711, 801):  # Unsupported or peer limit.
                        return False
                    raise
    return True


def pinned_array(shape, dtype):
    """Allocate a shaped host buffer for asynchronous GPU transfers."""
    import cupy as cp

    count = prod(shape)
    mem = cp.cuda.alloc_pinned_memory(count * np.dtype(dtype).itemsize)
    return np.frombuffer(mem, dtype=dtype, count=count).reshape(shape)
