"""Return large Brandes results with bounded, asynchronous host transfers.

Each device has a *partial* vector over all vertices. In a dense reduction
each owner adds only its own contiguous interval, then copies the interval
straight to the final array. With no peer access, a sparse contribution
can instead be represented by a list of (position, value) pairs.
"""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import UnsupportedInput
from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import drain
from ._cooperative_cuda import output_array
from ._cooperative_cuda import pinned_array


@lru_cache(maxsize=1)
def _finalize():
    import cupy as cp

    return cp.RawKernel(
        r"""
    extern "C" __global__ void finalize(double* scores, int n, double factor,
                                        int capacity, double* report) {
        int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= n) return;
        unsigned* header = reinterpret_cast<unsigned*>(report);
        double value = scores[v];
        if (!isfinite(value)) atomicExch(header+1, 1u);
        value *= factor;
        if (!capacity) {
            scores[v] = value;
            return;
        }
        if (!value) return;
        unsigned mask = __activemask();
        int first = __ffs(mask) - 1, lane = threadIdx.x & 31;
        unsigned slot = 0;
        if (lane == first) slot = atomicAdd(header, __popc(mask));
        slot = __shfl_sync(mask, slot, first) + __popc(mask & ((1u << lane)-1u));
        if (slot < capacity) {
            report[1 + slot] = value;
            reinterpret_cast<int*>(report+1+capacity)[slot] = v;
        }
    }
    """,
        "finalize",
    )


class _Part:
    def __init__(self, device, data, n, i, width, direct, split):
        import cupy as cp

        self.device = device
        self.stream = cp.cuda.get_current_stream()
        self.vector = data[:n]
        self.tail = data[n:] if data.size > n else None
        self.extra = (
            pinned_array(self.tail.shape, np.float64) if self.tail is not None else None
        )
        self.lo = n * i // width
        self.hi = n * (i + 1) // width
        self.host = None
        if not split:
            allocate = output_array if not i else pinned_array
            self.host = allocate((n,), np.float64)
        # Two uint32 header words, followed by doubles and int32 positions.
        self.capacity = min(8192, n // 128) if i and split and not direct else 0
        if n >= 65536:
            self.device_info = cp.zeros(
                1 + (3 * self.capacity + 1) // 2, dtype=cp.float64
            )
            self.info = pinned_array(self.device_info.shape, np.float64)
        else:
            self.info = None

    def reserve_dense(self, direct):
        import cupy as cp

        size = self.hi - self.lo
        self.temp = cp.empty(size)
        if not direct:
            self.host = pinned_array((self.vector.size - size,), np.float64)

    def prepare(self, factor):
        if self.info is not None:
            n = self.vector.size
            _finalize()(
                ((n + 255) // 256,),
                (256,),
                (
                    self.vector,
                    np.int32(n),
                    np.float64(factor),
                    np.int32(self.capacity),
                    self.device_info,
                ),
            )
            self.device_info.get(out=self.info, blocking=False)
        if self.extra is not None:
            self.tail.get(out=self.extra, blocking=False)

    def count(self):
        return int(self.info.view(np.uint32)[0])

    def scatter(self, answer):
        count = self.count()
        # Each position occurs at most once in this device's partial vector.
        indices = self.info[1 + self.capacity :].view(np.int32)[:count]
        answer[indices] += self.info[1 : 1 + count]

    def stage(self):
        # Omit the local interval from the staging buffer.
        if self.lo:
            self.vector[: self.lo].get(out=self.host[: self.lo], blocking=False)
        if self.hi < self.vector.size:
            self.vector[self.hi :].get(out=self.host[self.lo :], blocking=False)

    def merge(self, parts, answer):
        import cupy as cp

        own = slice(self.lo, self.hi)
        values = self.vector[own]
        for part in parts:
            if part is self:
                continue
            if part.host is None:
                cp.cuda.runtime.memcpyPeerAsync(
                    self.temp.data.ptr,
                    self.device,
                    part.vector.data.ptr + self.lo * 8,
                    part.device,
                    values.nbytes,
                    self.stream.ptr,
                )
            else:
                offset = part.hi - part.lo if self.lo >= part.hi else 0
                slab = part.host[self.lo - offset : self.hi - offset]
                self.temp.set(slab, stream=self.stream)
            values += self.temp
        values.get(out=answer[own], blocking=False)


def _wait(parts):
    drain((part.device, part.stream) for part in parts)


def collect(pending, n, factor):
    """Return None on staging allocation failure before mutating any scores."""
    import cupy as cp

    width = len(pending)
    split = width > 1 and n >= 1 << 18
    devices = tuple(d for d, _ in pending)
    direct = (
        split
        and hasattr(cp.cuda.runtime, "memcpyPeerAsync")
        and can_read_peers(os.getpid(), devices)
    )
    parts = []
    packed = False
    try:
        for i, (d, data) in enumerate(pending):
            with cp.cuda.Device(d):
                parts.append(_Part(d, data, n, i, width, direct, split))
        answer = output_array((n,), np.float64) if split else parts[0].host
        if split and not direct:
            # Only the reports contain scaled values. Keep every input intact
            # until we know whether dense staging is needed and can allocate it.
            others = parts[1:]
            try:
                try:
                    for part in others:
                        with cp.cuda.Device(part.device):
                            part.prepare(factor)
                finally:
                    _wait(others)
                packed = all(p.count() <= p.capacity for p in others)
            except BaseException:
                # The first device may still be reading retained graph views.
                _wait(parts[:1])
                raise
        if split and not packed:
            for part in parts:
                with cp.cuda.Device(part.device):
                    part.reserve_dense(direct)
    except MemoryError:
        return None
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status == 2:  # cudaErrorMemoryAllocation
            return None
        raise

    try:
        for part in parts:
            with cp.cuda.Device(part.device):
                if not part.capacity:
                    part.prepare(factor)
                elif not packed and factor != 1.0:
                    part.vector *= factor
                if not split:
                    part.vector.get(out=part.host, blocking=False)
                elif not direct and not packed:
                    part.stage()
        if packed:
            with cp.cuda.Device(parts[0].device):
                parts[0].vector.get(out=answer, blocking=False)
        elif split:
            _wait(parts)
            for part in parts:
                with cp.cuda.Device(part.device):
                    part.merge(parts, answer)
    finally:
        # Keep every pinned array and peer source alive through its last DMA.
        _wait(parts)
    if packed:
        for part in parts[1:]:
            part.scatter(answer)
    elif not split:
        for part in parts[1:]:
            answer += part.host
    if parts[0].info is None:
        valid = np.isfinite(answer).all()
        if factor != 1.0:
            answer *= factor
    else:
        valid = not any(p.info.view(np.uint32)[1] for p in parts)
    if not valid:
        raise UnsupportedInput("Path counts require extended exponents on the CPU")
    return answer, [p.extra for p in parts if p.extra is not None]
