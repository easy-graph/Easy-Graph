"""Collect one shortest-path vector from disjoint first-edge traversals.

Each reducer reads only the range it owns. Peer reads use the original
precision. On a host-staged route an integer packet can replace one full
distance array in each direction. A sparse side table carries distances
that would collide with the unreachable marker. Check its count before
merging and fall back to a wider transfer if needed. The caller retains
ownership of every device array.
"""

import os

from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import host_result
from ._cooperative_cuda import pinned_array


_CUDA = Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=12)
def _kernel(name, dtype, unit):
    import cupy as cp

    value = {"u4": "unsigned", "f4": "float", "f8": "double"}[dtype]
    word = {0: value, 1: "unsigned char", 2: "unsigned short"}[unit]
    prefix = f"#define BYTES {unit}\n#define INTEGER {int(dtype=='u4')}\n"
    return cp.RawKernel(
        prefix + f"using Value={value}; using Word={word};\n" + _CUDA, name
    )


def _launch(name, n, dtype, unit, *args):
    kernel = _kernel(name, dtype, unit)
    kernel(((n + 255) // 256,), (256,), args)


def _post(vector, scratch, dtype, unit, pending):
    """Queue one host transfer. Keep the pinned array live through stream errors."""
    n = len(vector)
    if unit:
        limit = n // 1024
        words = (n * unit + 3) // 4
        packet = scratch[: 1 + words + 2 * limit]
        packet[:1].fill(0)
        # Clear padding and unused exception slots before the host copy.
        packet[words:].fill(0)
        _launch(
            "encode",
            n,
            dtype,
            unit,
            vector,
            packet[1:],
            np.uint32(n),
            packet,
            np.uint32(limit),
        )
    else:
        packet = vector
    host = pinned_array(packet.shape, packet.dtype)
    pending.append(host)
    packet.get(out=host, blocking=False)
    return host


def _finish(vector, scratch, dtype, unit, host):
    """Decode the completed packet header and retry wider if the table filled."""
    if not unit:
        return host, 0, 0
    n = len(vector)
    count = int(host[0])
    if 0 <= count <= n // 1024:
        words = (n * unit + 3) // 4
        return host[1 : 1 + words + 2 * count], unit, count
    wider = 2 if unit == 1 and count > 0 else 0
    return _staged(vector, scratch, dtype, wider)


def _staged(vector, scratch, dtype, unit):
    """Reuse idle queues. Send a narrow column and only the live exceptions."""
    import cupy as cp

    host = _post(vector, scratch, dtype, unit, [])
    cp.cuda.get_current_stream().synchronize()
    return _finish(vector, scratch, dtype, unit, host)


def _wait(device, stream):
    import cupy as cp

    with cp.cuda.Device(device):
        stream.synchronize()


def _pair(parts, dtype, unit):
    """Merge disjoint ranges while both cards can use their own copy engines."""
    from contextlib import ExitStack

    import cupy as cp

    n = len(parts[0][1])
    ranges = (slice(0, n // 2), slice(n // 2, n))
    output, blocking = host_result((n,), dtype)
    streams, pending, payloads = [], [], []
    # Send only the rows owned by the opposite reducer. The same stream
    # first consumes a traversal queue, then reuses it for the return trip.
    # Retain all source buffers until both final transfers have completed.
    with ExitStack() as stack:
        for i, (d, vector, temp) in enumerate(parts):
            with cp.cuda.Device(d):
                stream = cp.cuda.get_current_stream()
                streams.append(stream)
                stack.callback(_wait, d, stream)
                _post(vector[ranges[1 - i]], temp, dtype, unit, pending)
        for i, (d, vector, temp) in enumerate(parts):
            with cp.cuda.Device(d):
                streams[i].synchronize()
                outgoing = vector[ranges[1 - i]]
                payloads.append(_finish(outgoing, temp, dtype, unit, pending[i]))
        for i, (d, vector, temp) in enumerate(parts):
            with cp.cuda.Device(d):
                result = vector[ranges[i]]
                host, actual, extra = payloads[1 - i]
                source = temp[: 2 * len(result)].view(host.dtype)[: len(host)]
                source.set(host, stream=streams[i])
                _launch(
                    "merge",
                    len(result) + extra,
                    dtype,
                    actual,
                    result,
                    np.uint64(source.data.ptr),
                    np.uint32(len(result)),
                    np.uint32(extra),
                )
                result.get(out=output[ranges[i]], stream=streams[i], blocking=blocking)
    return output


def collect(parts, dtype, unit, *, on_device=False):
    """Merge completed replicas and transfer one full-precision result."""
    import cupy as cp

    owner, vector, temporary = parts[0]
    n = len(vector)
    if (
        len(parts) == 2
        and not on_device
        and unit
        and vector.nbytes >= (8 << 20)
        and not can_read_peers(os.getpid(), tuple(sorted((owner, parts[1][0]))))
    ):
        return _pair(parts, dtype, unit)
    pending = []
    try:
        for d, other, scratch in parts[1:]:
            peer = can_read_peers(os.getpid(), (min(owner, d), max(owner, d)))
            actual = extra = 0
            with cp.cuda.Device(d):
                if peer:
                    cp.cuda.get_current_stream().synchronize()
                else:
                    host, actual, extra = _staged(other, scratch, dtype, unit)
                    pending.append(host)
            with cp.cuda.Device(owner):
                if peer:
                    source = other
                else:
                    # All queues contain at least 2*n int32 entries. This
                    # space is large enough for an uncompressed FP64 result.
                    source = temporary[: 2 * n].view(host.dtype)[: len(host)]
                    source.set(host, stream=cp.cuda.get_current_stream())
                _launch(
                    "merge",
                    n + extra,
                    dtype,
                    actual,
                    vector,
                    np.uint64(source.data.ptr),
                    np.uint32(n),
                    np.uint32(extra),
                )
        with cp.cuda.Device(owner):
            stream = cp.cuda.get_current_stream()
            if on_device:
                stream.synchronize()
                return vector
            output, blocking = host_result(vector.shape, vector.dtype)
            vector.get(out=output, stream=stream, blocking=blocking)
            if not blocking:
                # The caller has no pending transfer to drain for a merged row.
                stream.synchronize()
            return output
    except BaseException:
        # Keep host staging buffers and peer owners alive on failures too.
        with cp.cuda.Device(owner):
            cp.cuda.get_current_stream().synchronize()
        raise
