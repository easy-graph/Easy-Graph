"""Owned PageRank state and peer or host exchange for synchronous row shards."""

import os

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import drain
from ._cooperative_cuda import pinned_array
from ._cooperative_cuda import split_rows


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
            value = probability[sources] if weight is None else probability[start:stop]
            if peer and len(starts) > 1:
                owner = np.searchsorted(starts, sources, side="right") - 1
                sources = (owner << 56) | (sources - starts[owner])
            return (
                cp.asarray(offsets, dtype=cp.int64),
                cp.asarray(sources, dtype=cp.uint64),
                cp.asarray(value),
            )

        with cp.cuda.Device(self.device):
            self.view = graph.device_cache(
                self.device,
                ("pr-rows", self.lo, self.hi, len(starts), peer, weight),
                upload,
            )
            self.previous = cp.full(count if peer else graph.n, 1.0 / graph.n)
            self.next = cp.empty(count, dtype=cp.float64)
            self.local = self.previous
            self.stats = cp.empty((self.blocks, 2), dtype=cp.float64) if peer else None
            self.host_stats = (
                pinned_array((self.blocks, 2), np.float64) if peer else None
            )
            self.stream = cp.cuda.get_current_stream()
            self.ptrs = None

    def link(self, shards, peer):
        import cupy as cp

        with cp.cuda.Device(self.device):
            if not peer:
                self.ptrs = (np.uint64(0),)
                return
            self.ptrs = (
                cp.asarray([s.previous.data.ptr for s in shards], dtype=np.uint64),
                cp.asarray([s.next.data.ptr for s in shards], dtype=np.uint64),
            )
            self.stream.synchronize()

    def step(self, parity, alpha, base, incoming, outgoing, lazy):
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
                    np.int64((0 if peer else self.lo) if lazy else -1),
                    np.uint64(0),
                ),
                stream=self.stream,
            )
            if peer:
                self.stats.get(out=self.host_stats, stream=self.stream, blocking=False)
            else:
                output.get(
                    out=outgoing[self.lo : self.hi], stream=self.stream, blocking=False
                )


def _projection_steps(graph, active, transition, alpha, tol, limit):
    """Choose the same projection window when preparing or executing a walk."""
    n = graph.n
    if transition[0] is not None or n < 1 << 18:
        return 0
    from ._rank_projection import depth
    from ._rank_projection import eligible as use_projection

    byte_costs = transition[3] is None
    arcs = len(transition[1])
    # A short distributed window can pay for itself on a slow
    # bridge. Never choose it for the folded single-device layout.
    staged_costs = (
        byte_costs
        and n < (1 << 20)
        and (1 << 22) <= arcs < 6 * n
        and len(active) > 1
        and graph.rank_precision == "auto"
        and not can_read_peers(os.getpid(), active)
    )
    steps = depth(
        n,
        arcs,
        alpha,
        tol * n,
        limit,
        byte_costs,
        staged_costs,
    )
    if steps and use_projection(graph, len(active), alpha, tol * n, limit, steps):
        return steps
    return 0


def distributed_ranks(
    graph, devices, transition, weight, alpha, tol, limit, *, lazy=False
):
    import cupy as cp

    n = graph.n
    graph.solver = "lazy power" if lazy else "power"
    graph.rank_stats = {}
    parts = list(split_rows(n, devices))
    active = tuple(d for d, _, _ in parts)
    if not lazy and max(n, len(transition[1])) < (1 << 31):
        from ._resident_rank import _accelerate
        from ._resident_rank import local
        from ._resident_rank import staged

        if transition[0] is None and len(active) > 1:
            from ._transpose import prepare_forward

            prepare_forward(graph, active)
        solver, part = (local, active[0]) if len(active) == 1 else (staged, active)
        if _accelerate(graph, active[0], transition, alpha, tol, limit):
            result = solver(
                graph, part, transition, alpha, tol, limit, accelerated=True
            )
            if result is not None:
                graph.solver = "Chebyshev"
                return result
        elif transition[0] is None and n >= 1 << 18:
            steps = _projection_steps(graph, active, transition, alpha, tol, limit)
            if steps:
                try:
                    result = solver(
                        graph, part, transition, alpha, tol, limit, projection=steps
                    )
                except (MemoryError, cp.cuda.memory.OutOfMemoryError):
                    # Projection is optional. Ordinary power iteration does
                    # not need the extra rank vectors and remains available.
                    result = None
                if result is not None:
                    return result
        # A rejected certificate restarts from uniform ranks. Charge both
        # attempts to this request while keeping the final solver's name.
        attempted = graph.rank_stats
        result = None
        if len(active) == 1:
            result = local(graph, active[0], transition, alpha, tol, limit)
        if result is None:
            from ._rank_replay import eligible

            if (
                transition[0] is None
                or getattr(graph, "device_output", False)
                or n >= 65536
                or len(transition[1]) > 1 << 20
                or eligible(n, len(active), alpha, tol, limit)
            ):
                result = staged(graph, active, transition, alpha, tol, limit)
        if result is not None:
            for key, value in attempted.items():
                graph.rank_stats[key] = graph.rank_stats.get(key, 0) + value
            return result
    peer = len(parts) == 1 or (
        len(parts) <= 128 and can_read_peers(os.getpid(), active)
    )
    starts = np.asarray([lo for _, lo, _ in parts])
    shards = [_Shard(graph, p, starts, transition, weight, peer) for p in parts]
    for shard in shards:
        shard.link(shards, peer)
    streams = [(shard.device, shard.stream) for shard in shards]
    # Each peer reads the previous owner slice. Host staging broadcasts a complete
    # snapshot only on machines without an all-to-all peer-access path.
    host = following = None
    if not peer:
        host, following = pinned_array((n,), np.float64), pinned_array((n,), np.float64)
        host.fill(1.0 / n)
    dangling = transition[3]
    mass = float(np.count_nonzero(dangling)) / n
    leaks = np.flatnonzero(dangling) if not peer else None
    parity = 0
    for step in range(limit):
        # A regular graph may already have converged on its first sweep.
        # Keep this first step eager even with a large iteration budget.
        if (
            step == 1
            and not peer
            and not lazy
            and 512 <= n < 16384
            and alpha >= 0.65
            and tol * n <= 1.0e-5
            and limit >= 24
            and hasattr(cp.cuda.Stream, "begin_capture")
        ):
            from ._rank_replay import small

            result = small(
                shards,
                _kernel(),
                alpha,
                host,
                following,
                leaks,
                mass,
                tol,
                limit - step,
            )
            if result is not None:
                return result
        base = (1.0 - alpha + alpha * mass) / n
        try:
            for shard in shards:
                shard.step(parity, alpha, base, host if step else None, following, lazy)
        finally:
            # A failed launch can leave earlier copies using the pinned slots.
            drain(streams)
        if peer:
            sums = np.zeros(2, dtype=np.float64)
            for shard in shards:
                sums += shard.host_stats.sum(axis=0)
            error, mass = sums
        else:
            error = np.abs(following - host).sum()
            host, following = following, host
            mass = host[leaks].sum() if leaks.size else 0.0
        parity ^= 1
        if error < tol * n * (0.5 if lazy else 1.0):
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
        double* stats, long long count, double base, double alpha, long long lazy_offset,
        const double* dynamic_base) {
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
            const double* owner = views ? (const double*)views[src >> 56] : own;
            value += owner[src & 0x00ffffffffffffffULL] * probability[j];
        }
        value = alpha * value + (dynamic_base ? *dynamic_base : base);
        // With no explicit iteration cap, a near-unit damping factor
        // can oscillate. Average after the complete stochastic step.
        if (lazy_offset >= 0) value = 0.5 * (value + own[lazy_offset + i]);
        output[i] = value;
        if (stats) error = fabs(value - own[i]);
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
