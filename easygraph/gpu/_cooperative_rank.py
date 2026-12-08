"""Owned PageRank state and peer or host exchange for synchronous row shards."""

import os
from functools import lru_cache

import numpy as np

from ._cooperative_cuda import can_read_peers, pinned_array, split_rows


@lru_cache(maxsize=None)
def _kernel():
    import cupy as cp

    return cp.RawKernel(_CUDA, "rank_rows")


class _Shard:
    def __init__(self, graph, part, starts, transition, weight, peer):
        import cupy as cp

        self.device, self.lo, self.hi = part
        count = self.hi - self.lo
        rows, cols, probability, dangling = transition
        self.blocks = (count + 127) // 128

        def upload():
            start, stop = rows[self.lo], rows[self.hi]
            offsets = rows[self.lo : self.hi + 1] - start
            if peer:
                # Mark dangling output rows in their existing signed CSR offsets.
                flags = dangling[self.lo : self.hi]
                offsets[:-1][flags] = ~offsets[:-1][flags]
            sources = cols[start:stop]
            if peer and len(starts) > 1:
                owner = np.searchsorted(starts, sources, side="right") - 1
                sources = (owner << 56) | (sources - starts[owner])
            return (
                cp.asarray(offsets),
                cp.asarray(sources),
                cp.asarray(probability[start:stop]),
            )

        with cp.cuda.Device(self.device):
            self.view = graph.device_cache(
                self.device,
                ("pr-rows", self.lo, self.hi, len(starts), peer, weight),
                upload,
            )
            self.previous = cp.full(count if peer else graph.n, 1.0 / graph.n)
            self.next = cp.empty(count, dtype=cp.float64)
            self.local = self.previous if peer else self.previous[self.lo : self.hi]
            self.stats = cp.empty((self.blocks, 2), dtype=cp.float64) if peer else None
            self.host_stats = (
                pinned_array((self.blocks, 2), np.float64) if peer else None
            )
            self.stream = cp.cuda.get_current_stream()
            self.ptrs = None

    def link(self, shards, peer):
        import cupy as cp

        with cp.cuda.Device(self.device):
            states = shards if peer else (self,)
            self.ptrs = [
                cp.asarray([s.previous.data.ptr for s in states], dtype=np.uint64)
            ]
            if peer:
                self.ptrs.append(
                    cp.asarray([s.next.data.ptr for s in states], dtype=np.uint64)
                )
            self.stream.synchronize()

    def step(self, parity, alpha, base, incoming, outgoing):
        import cupy as cp

        with cp.cuda.Device(self.device):
            if incoming is not None:
                self.previous.set(incoming, stream=self.stream)
            peer = self.stats is not None
            previous = self.next if peer and parity else self.local
            output = self.previous if peer and parity else self.next
            _kernel()(
                (self.blocks,),
                (128,),
                (
                    *self.view,
                    self.ptrs[parity if peer else 0],
                    previous,
                    output,
                    self.stats if peer else np.uint64(0),
                    np.int64(self.hi - self.lo),
                    np.float64(base),
                    np.float64(alpha),
                ),
                stream=self.stream,
            )
            if peer:
                self.stats.get(out=self.host_stats, stream=self.stream, blocking=False)
            else:
                output.get(
                    out=outgoing[self.lo : self.hi], stream=self.stream, blocking=False
                )

    def wait(self):
        import cupy as cp

        with cp.cuda.Device(self.device):
            self.stream.synchronize()


def distributed_ranks(graph, devices, transition, weight, alpha, tol, limit):
    import cupy as cp

    n = graph.n
    parts = list(split_rows(n, devices))
    active = tuple(d for d, _, _ in parts)
    peer = len(parts) == 1 or (
        len(parts) <= 128 and can_read_peers(os.getpid(), active)
    )
    starts = np.asarray([lo for _, lo, _ in parts])
    shards = [_Shard(graph, p, starts, transition, weight, peer) for p in parts]
    for shard in shards:
        shard.link(shards, peer)
    # Each peer reads the previous owner slice. Host staging broadcasts a complete
    # snapshot only on machines without an all-to-all peer-access path.
    host = following = None
    if not peer:
        host, following = pinned_array((n,), np.float64), pinned_array((n,), np.float64)
        host.fill(1.0 / n)
    dangling = transition[3]
    mass = float(np.count_nonzero(dangling)) / n
    parity = 0
    for step in range(limit):
        base = (1.0 - alpha + alpha * mass) / n
        for shard in shards:
            shard.step(parity, alpha, base, host if step else None, following)
        for shard in shards:
            shard.wait()
        if peer:
            sums = np.zeros(2, dtype=np.float64)
            for shard in shards:
                sums += shard.host_stats.sum(axis=0)
            error, mass = sums
        else:
            error = np.abs(following - host).sum()
            host, following = following, host
            mass = host[dangling].sum()
        parity ^= 1
        if error < tol * n:
            break
    if not peer:
        return host
    result = np.empty(n)
    for shard in shards:
        with cp.cuda.Device(shard.device):
            (shard.next if parity else shard.previous).get(
                out=result[shard.lo : shard.hi]
            )
    return result


_CUDA = r"""
extern "C" __global__ void rank_rows(
        const long long* row, const unsigned long long* sources, const double* probability,
        const unsigned long long* views, const double* own, double* output,
        double* stats, long long count, double base, double alpha) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double error = 0., mass = 0.;
    if (i < count) {
        long long lo = row[i], hi = row[i + 1];
        bool dangling = lo < 0;
        if (dangling) lo = ~lo;
        if (hi < 0) hi = ~hi;
        double value = 0.;
        for (long long j = lo; j < hi; ++j) {
            unsigned long long src = sources[j];
            const double* owner = (const double*)views[src >> 56];
            value += owner[src & 0x00ffffffffffffffULL] * probability[j];
        }
        value = alpha * value + base;
        output[i] = value;
        error = fabs(value - own[i]);
        mass = dangling ? value : 0.;
    }
    if (!stats) return;
    for (int stride = 16; stride; stride >>= 1) {
        error += __shfl_down_sync(0xffffffff, error, stride);
        mass += __shfl_down_sync(0xffffffff, mass, stride);
    }
    __shared__ double e[4], m[4];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!lane) { e[warp] = error; m[warp] = mass; }
    __syncthreads();
    if (!threadIdx.x) {
        stats[2 * blockIdx.x] = e[0] + e[1] + e[2] + e[3];
        stats[2 * blockIdx.x + 1] = m[0] + m[1] + m[2] + m[3];
    }
}
"""
