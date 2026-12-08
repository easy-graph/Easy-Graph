"""Source-distance operators over destination-owned adjacency on one or more GPUs."""

from functools import lru_cache
from heapq import heappop, heappush
from itertools import compress, count

import numpy as np

from easygraph.utils.exception import EasyGraphError


_RELAX = r"""
extern "C" __global__ void relax(
    const long long* rows, const long long* columns, const double* weights,
    const double* previous, double* next, int* changed,
    long long offset, long long size, int weighted)
{
    // Read a frozen distance vector. Each warp owns one output vertex; no
    // floating point atomics and no races between two incoming edges.
    const int lane = threadIdx.x % 32;
    const long long vertex = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    bool improved = false;
    if (vertex < size) {
        const double old = previous[offset + vertex];
        double best = old;
        for (long long i = rows[vertex] + lane; i < rows[vertex+1]; i += 32) {
            const double candidate = previous[columns[i]] + (weighted ? weights[i] : 1.);
            if (candidate < best) best = candidate;
        }
        for (int delta = 16; delta; delta >>= 1) {
            const double other = __shfl_down_sync(0xffffffff, best, delta);
            if (other < best) best = other;
        }
        if (lane == 0) {
            next[vertex] = best;
            improved = best < old;
        }
    }
    if (__syncthreads_or(improved) && threadIdx.x == 0) atomicExch(changed, 1);
}
"""


@lru_cache(maxsize=1)
def _relax_kernel():
    import cupy as cp

    return cp.RawKernel(_RELAX, "relax")


def _ranges(rows, devices):
    """Give each active device at least one row and balance work by edges+rows."""
    size = len(rows) - 1
    active = devices[:size]
    if not active:
        return []
    total_work = int(rows[-1]) + size
    boundaries = [0]
    for i in range(1, len(active)):
        target = total_work * i // len(active)
        low, high = 0, size
        while low < high:
            mid = (low + high) // 2
            if int(rows[mid]) + mid < target:
                low = mid + 1
            else:
                high = mid
        pos = low
        boundaries.append(min(max(pos, boundaries[-1] + 1), size - len(active) + i))
    return list(zip(active, boundaries, boundaries[1:] + [size]))


def _pinned(cp, shape, dtype):
    dtype = np.dtype(dtype)
    memory = cp.cuda.alloc_pinned_memory(shape * dtype.itemsize)
    return np.frombuffer(memory, count=shape, dtype=dtype)


class _Shard:
    """Buffers specific to a query, plus shared read-only inbound adjacency."""

    def __init__(self, graph, weight, rows, cols, weights, host_dist, dev, lo, hi):
        import cupy as cp

        self.dev, self.lo, self.hi = dev, lo, hi
        start, end = int(rows[lo]), int(rows[hi])
        layout = ("csr.topology", True, False, lo, hi)
        with cp.cuda.Device(dev):

            def topology():
                return cp.asarray(
                    rows[lo : hi + 1] - start, dtype=cp.int64
                ), cp.asarray(cols[start:end], dtype=cp.int64)

            self.rows, self.cols = graph.device_cache(
                dev, layout, topology, dependency=None
            )
            self.weights = self.cols
            if weight is not None:
                self.weights = graph.device_cache(
                    dev,
                    ("csr.weight", True, False, lo, hi, weight),
                    lambda: cp.asarray(weights[start:end], dtype=cp.float64),
                    dependency=weight,
                )
            self.stream = cp.cuda.Stream(non_blocking=True)
            # The graph cache may allocate on the caller's stream.
            self.initialized = cp.cuda.Event(disable_timing=True)
            self.initialized.record()
            self.stream.wait_event(self.initialized)
            self.done = cp.cuda.Event(disable_timing=True)
            with self.stream:
                self.state = cp.asarray(host_dist, dtype=cp.float64)
                self.next = cp.empty(hi - lo, dtype=cp.float64)
                self.changed = cp.empty(1, dtype=cp.int32)

    def step(self, cp, weighted, host_flag):
        with cp.cuda.Device(self.dev), self.stream:
            self.changed.fill(0)
            count = self.hi - self.lo
            _relax_kernel()(
                ((count + 3) // 4,),
                (128,),
                (
                    self.rows,
                    self.cols,
                    self.weights,
                    self.state,
                    self.next,
                    self.changed,
                    np.int64(self.lo),
                    np.int64(count),
                    np.int32(weighted),
                ),
            )
            self.changed.get(out=host_flag, stream=self.stream, blocking=False)
            self.done.record(self.stream)


def _can_peer(cp, shards):
    return all(
        cp.cuda.runtime.deviceCanAccessPeer(a.dev, b.dev)
        for a in shards
        for b in shards
        if a is not b
    )


def _exchange(cp, shards, staging):
    """Broadcast new owner slices once all readers finish with the old epoch."""
    if len(shards) == 1:
        shard = shards[0]
        shard.state, shard.next = shard.next, shard.state
    elif staging is None:
        for dst in shards:
            with cp.cuda.Device(dst.dev), dst.stream:
                for src in shards:
                    dst.stream.wait_event(src.done)
                    target = dst.state.data.ptr + 8 * src.lo
                    if src is dst:
                        cp.cuda.runtime.memcpyAsync(
                            target,
                            src.next.data.ptr,
                            src.next.nbytes,
                            cp.cuda.runtime.memcpyDeviceToDevice,
                            dst.stream.ptr,
                        )
                    else:
                        cp.cuda.runtime.memcpyPeerAsync(
                            target,
                            dst.dev,
                            src.next.data.ptr,
                            src.dev,
                            src.next.nbytes,
                            dst.stream.ptr,
                        )
    else:
        for shard in shards:
            with cp.cuda.Device(shard.dev):
                shard.next.get(
                    out=staging[shard.lo : shard.hi],
                    stream=shard.stream,
                    blocking=False,
                )
        for shard in shards:
            shard.stream.synchronize()
        for shard in shards:
            with cp.cuda.Device(shard.dev):
                shard.state.set(staging, stream=shard.stream)

    # A source may reuse its output slice only after every consumer is done.
    for shard in shards:
        shard.stream.synchronize()


def _distances(graph, devices, weight, source, detect_cycle):
    import cupy as cp

    host_dist = np.full(graph.n, np.inf, dtype=np.float64)
    host_dist[source] = 0.0
    rows, cols, weights = graph.csr(weight=weight, reverse=True)
    if not len(cols):
        return host_dist
    shards = [
        _Shard(graph, weight, rows, cols, weights, host_dist, dev, lo, hi)
        for dev, lo, hi in _ranges(rows, devices)
    ]
    flags = _pinned(cp, len(shards), np.int32)
    staging = None if _can_peer(cp, shards) else _pinned(cp, graph.n, np.float64)

    # k Jacobi steps consider paths of at most k edges. An improvement at
    # step n proves a source-reachable negative cycle, including a self-loop.
    limit = graph.n if detect_cycle else graph.n - 1
    for step in range(limit):
        for i, shard in enumerate(shards):
            shard.step(cp, weight is not None, flags[i : i + 1])
        _exchange(cp, shards, staging)
        if not np.any(flags):
            break
        if detect_cycle and step + 1 == graph.n:
            raise EasyGraphError("Negative weight cycle detected")

    for shard in shards:
        with cp.cuda.Device(shard.dev):
            host_dist[shard.lo : shard.hi] = shard.state[shard.lo : shard.hi].get(
                stream=shard.stream
            )
    return host_dist


def _ordered_dijkstra(graph, devices, source, target, weight):
    """Honor the public contradiction and target rules on signed/nonfinite input.

    Such input requires the documented heap-pop order. GPU owner rows compute
    candidate distances; the host preserves the public stable queue ordering.
    """
    import cupy as cp

    labels, adj = graph.labels, graph.original.adj
    ranges = _ranges(graph.csr()[0], devices)
    stops = [hi for _, _, hi in ranges]
    tickets = count()
    pending = [(0, next(tickets), source)]
    seen = {source: 0}
    settled = {}
    while pending:
        d, _, u = heappop(pending)
        if u in settled:
            continue
        settled[u] = d
        if labels[u] == target:
            break
        row = adj[labels[u]]
        if not row:
            continue
        dev, lo, hi = ranges[int(np.searchsorted(stops, u, side="right"))]
        with cp.cuda.Device(dev):

            def ordered_weights():
                offsets, values = [0], []
                for v in range(lo, hi):
                    values.extend(a.get(weight, 1) for a in adj[labels[v]].values())
                    offsets.append(len(values))
                return offsets, cp.asarray(values, dtype=cp.float64)

            offsets, values = graph.device_cache(
                dev,
                ("paths.ordered-weights", weight, lo, hi),
                ordered_weights,
                dependency=weight,
            )
            i = u - lo
            candidates = (values[offsets[i] : offsets[i + 1]] + d).get()
        for label, nd in zip(row, candidates):
            v = graph.index[label]
            if v in settled:
                if nd < settled[v]:
                    raise ValueError("Contradictory paths found:", "negative weights?")
            elif v not in seen or nd < seen[v]:
                seen[v] = nd
                heappush(pending, (nd, next(tickets), v))
    return {labels[v]: float(d) for v, d in settled.items()}


def run(op, graph, devices, **kw):
    """Return the EasyGraph mapping for one or multiple independent sources."""
    devices = tuple(devices)
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Expected distinct CUDA devices")
    if op not in {"bfs", "dijkstra", "sssp", "bellman_ford"}:
        raise ValueError(f"Unknown path operation {op!r}")
    multiple = op in {"sssp", "bellman_ford"}
    sources = kw["sources"] if multiple else (kw["source"],)
    target = kw.get("target")
    weight = None if op == "bfs" else kw.get("weight", "weight")
    ordered = False
    if op in {"sssp", "dijkstra"} and weight is not None:

        def requires_heap():
            weights = graph.edges(weight=weight)[2]
            return not np.all(np.isfinite(weights)) or bool(np.any(weights < 0))

        ordered = graph.host_cache(
            ("paths.requires-heap", weight), requires_heap, dependency=weight
        )

    result = {}
    for label in dict.fromkeys(sources):
        if label not in graph.index:
            if op == "bellman_ford":
                raise EasyGraphError("source node should exist in the graph")
            if op in {"dijkstra", "sssp"} and target == label:
                result[label] = {label: 0}
                continue
            raise KeyError(label)
        source = graph.index[label]
        if ordered:
            row = _ordered_dijkstra(graph, devices, source, target, weight)
        else:
            dist = _distances(graph, devices, weight, source, op == "bellman_ford")
            if (
                op == "bellman_ford"
                and target in graph.index
                and target is not None
                and np.isfinite(dist[graph.index[target]])
            ):
                row = {target: float(dist[graph.index[target]])}
            elif op in {"sssp", "dijkstra", "bfs"} and target is not None:
                from ._path_output import ordered_neighbors, settled_prefix

                def distance(v):
                    d = float(dist[graph.index[v]])
                    return int(d) if op == "bfs" and np.isfinite(d) else d

                row = settled_prefix(
                    label, target, distance, ordered_neighbors(graph.original, weight)
                )
            else:
                valid = ~np.isposinf(dist)
                values = dist[valid]
                if op == "bfs":
                    values = values.astype(np.int64)
                row = dict(zip(compress(graph.labels, valid.tolist()), values.tolist()))
        result[label] = row
    return result if multiple else result[kw["source"]]
