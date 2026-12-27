"""Shortest paths on bounded, versioned CUDA graph views."""

import os

from functools import lru_cache
from math import isfinite

import numpy as np

from ._cooperative_cuda import can_read_peers
from ._cooperative_cuda import pinned_array
from ._prepared_graph import result_mapping


_RELAX = r"""
#if COMPENSATED
// Signed paths can cancel the leading word, including in the nth round
// that detects negative cycles. Keep the residual through the reduction.
__device__ double2 two_sum(double a, double b) {
    // FastTwoSum subtracts the larger operand first. Subtracting the
    // smaller one can overflow even when the rounded sum is finite.
    double s = a + b;
    if (fabs(a) < fabs(b)) return make_double2(s, a - (s - b));
    return make_double2(s, b - (s - a));
}
__device__ Dist extend_path(Dist a, double cost, int* flag) {
    if (!isfinite(a.x)) return a;
    auto sum = two_sum(a.x, cost);
    auto low = two_sum(a.y, sum.y);
    auto high = two_sum(sum.x, low.x);
    auto tail = two_sum(high.y, low.y);
    if (tail.y != 0.) {
        // At a midpoint, the other neighbor can give an exact residual.
        // Move by twice the rounding error only if that move is exact.
        // The final guard still checks the recomputed residual.
        auto adjacent = two_sum(high.x, 2. * high.y);
        if (adjacent.y == 0.) {
            high.x = adjacent.x;
            tail = two_sum(-high.y, low.y);
        }
    }
    auto result = two_sum(high.x, tail.x);
    // Refuse an ambiguous comparison before reporting a distance or cycle.
    if (tail.y != 0. || !isfinite(result.x)) atomicOr(flag, 2);
    return result;
}
__device__ bool less_than(Dist a, Dist b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}
__device__ Dist shuffle(Dist a, int d) {
    return make_double2(__shfl_down_sync(0xffffffff, a.x, d),
                        __shfl_down_sync(0xffffffff, a.y, d));
}
#else
__device__ Dist extend_path(Dist a, Dist cost, int*) { return a + cost; }
__device__ bool less_than(Dist a, Dist b) { return a < b; }
__device__ Dist shuffle(Dist a, int d) { return __shfl_down_sync(0xffffffff, a, d); }
#endif
extern "C" __global__ void relax(
    const Index* rows, const Index* cols, const Weight* weights,
    const Dist* previous, Dist* next, int* flags, long long offset,
    long long size, int width, int weighted, int check,
    const unsigned long long* partitions, int count)
{
    const int lane = threadIdx.x % 32;
    const int source = blockIdx.y;
    const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    bool changed = false;
    if (row < size) {
        const Dist old = previous[(offset + row) * width + source];
        Dist best = old;
        // The row offsets can be a slice of a larger cached view.
        long long local = row;
        if (partitions) {
            int k = 0;
            while (k+1 < count && row >= (long long)partitions[(k+1)*4]) ++k;
            const unsigned long long* part = partitions + 4*k;
            local = row - (long long)part[0];
            rows = (const Index*)part[1];
            cols = (const Index*)part[2];
            weights = (const Weight*)part[3];
        }
        const long long first = (long long)rows[local] - rows[0];
        const long long stop = (long long)rows[local+1] - rows[0];
        for (long long i = first + lane; i < stop; i += 32) {
            Dist parent = previous[(long long)cols[i] * width + source];
            Dist distance = extend_path(parent, weighted ? weights[i] : 1, flags + source);
            if (less_than(distance, best)) best = distance;
        }
        for (int delta = 16; delta; delta >>= 1) {
            Dist other = shuffle(best, delta);
            if (less_than(other, best)) best = other;
        }
        if (lane == 0) {
            next[row * width + source] = best;
            changed = less_than(best, old);
        }
    }
    if (check && __syncthreads_or(changed) && threadIdx.x == 0) atomicOr(flags+source, 1);
}
"""


@lru_cache(maxsize=None)
def _relax_kernel(distance, index, weight):
    import cupy as cp

    ctype = {
        "f4": "float",
        "f8": "double",
        "c16": "double2",
        "i1": "signed char",
        "i2": "short",
        "i4": "int",
        "i8": "long long",
        "u2": "unsigned short",
    }
    types = (
        f"#define COMPENSATED {int(distance == 'c16')}\n"
        f"using Dist={ctype[distance]}; using Index={ctype[index]}; using"
        f" Weight={ctype[weight]};\n"
    )
    return cp.RawKernel(types + _RELAX, "relax")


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


def _formats(graph, weight, costs):
    if weight is None:
        return ("f4" if graph.n < 1 << 24 else "f8"), "i1"

    def choose():
        # At most n edges are examined, including Bellman-Ford's cycle check.
        # Every partial sum must be exactly representable before using FP32.
        limit = ((1 << 24) - 1) // graph.n
        low, high = float(costs.min()), float(costs.max())
        if low < 0:
            # A pair of binary64 words is needed only for signed weights
            # whose partial sums cannot be certified as exact integers.
            if (
                max(-low, high) > (1 << 53) // graph.n
                or not np.equal(costs, np.trunc(costs)).all()
            ):
                return "c16", "f8"
            if max(-low, high) > limit:
                return "f8", "f8"
        if (
            not (-limit <= low <= high <= limit)
            or not np.equal(costs, np.trunc(costs)).all()
        ):
            return "f8", "f8"
        if -128 <= low and high < 128:
            return "f4", "i1"
        if -32768 <= low and high < 32768:
            return "f4", "i2"
        return "f4", "f4"

    return graph.host_cache(("paths.formats", weight), choose, dependency=weight)


class _Shard:
    def __init__(self, dev, lo, hi):
        self.dev, self.lo, self.hi = dev, lo, hi


def _layouts(cp, graph, devices, weight, rows, cols, costs):
    ranges = _ranges(rows, devices)
    largest = max(graph.n - 1, len(cols))
    index = "u2" if largest <= 65535 else ("i4" if largest < 1 << 31 else "i8")
    distance, storage = _formats(graph, weight, costs)
    # A local replica is admitted only when all copies together fit the
    # previous partitioned int64 adjacency / FP64 weight footprint.
    replicate = len(ranges) * np.dtype(index).itemsize <= 8
    whole = replicate and (
        weight is None or len(ranges) * np.dtype(storage).itemsize <= 8
    )
    shards = []
    for dev, lo, hi in ranges:
        s = _Shard(dev, lo, hi)
        start, stop = int(rows[lo]), int(rows[hi])
        with cp.cuda.Device(dev):
            if replicate:
                s.full_rows, s.full_cols = graph.device_cache(
                    dev,
                    ("paths.topology", index),
                    lambda: (
                        cp.asarray(rows, dtype=index),
                        cp.asarray(cols, dtype=index),
                    ),
                    dependency=None,
                )
                s.rows, s.cols = s.full_rows[lo : hi + 1], s.full_cols[start:stop]
            else:
                s.rows, s.cols = graph.device_cache(
                    dev,
                    ("paths.topology", index, lo, hi),
                    lambda: (
                        cp.asarray(rows[lo : hi + 1] - start, dtype=index),
                        cp.asarray(cols[start:stop], dtype=index),
                    ),
                    dependency=None,
                )
            if weight is None:
                s.weights = s.cols
                if whole:
                    s.full_weights = s.full_cols
            elif whole:
                s.full_weights = graph.device_cache(
                    dev,
                    ("paths.costs", weight, storage),
                    lambda: cp.asarray(costs, dtype=storage),
                    dependency=weight,
                )
                s.weights = s.full_weights[start:stop]
            else:
                s.weights = graph.device_cache(
                    dev,
                    ("paths.costs", weight, storage, lo, hi),
                    lambda: cp.asarray(costs[start:stop], dtype=storage),
                    dependency=weight,
                )
            s.stream = cp.cuda.Stream(non_blocking=True)
            s.ready = cp.cuda.Event(disable_timing=True)
            s.copied = cp.cuda.Event(disable_timing=True)
            s.ready.record()
            s.stream.wait_event(s.ready)
        shards.append(s)
    return shards, whole, distance, _relax_kernel(distance, index, storage)


def _can_peer(cp, shards):
    return all(
        cp.cuda.runtime.deviceCanAccessPeer(a.dev, b.dev)
        for a in shards
        for b in shards
        if a is not b
    )


def _exchange(cp, shards, staging):
    """Readers wait for their producers, then release each output for reuse."""
    if staging is not None:
        for s in shards:
            with cp.cuda.Device(s.dev):
                s.next.get(out=staging[s.lo : s.hi], stream=s.stream, blocking=False)
        for s in shards:
            s.stream.synchronize()
        for s in shards:
            with cp.cuda.Device(s.dev):
                s.state.set(staging, stream=s.stream)
                s.copied.record(s.stream)
    else:
        for dst in shards:
            with cp.cuda.Device(dst.dev):
                for src in shards:
                    address = dst.state.data.ptr + src.lo * dst.state.strides[0]
                    if src is dst:
                        cp.cuda.runtime.memcpyAsync(
                            address,
                            src.next.data.ptr,
                            src.next.nbytes,
                            cp.cuda.runtime.memcpyDeviceToDevice,
                            dst.stream.ptr,
                        )
                    else:
                        dst.stream.wait_event(src.ready)
                        cp.cuda.runtime.memcpyPeerAsync(
                            address,
                            dst.dev,
                            src.next.data.ptr,
                            src.dev,
                            src.next.nbytes,
                            dst.stream.ptr,
                        )
                dst.copied.record(dst.stream)
    # This also keeps the shared pinned staging buffer alive until every
    # asynchronous host-to-device reader finishes.
    for dst in shards:
        with cp.cuda.Device(dst.dev):
            for src in shards:
                if src is not dst:
                    dst.stream.wait_event(src.copied)


def _distances(
    graph, devices, weight, sources, detect_cycle, integer_bfs=False, sink=None
):
    import cupy as cp

    if not sources:
        return
    n = graph.n
    from ._frontier import traversal

    fast = traversal(graph, devices, weight, sources, integer_bfs, sink)
    if fast is not None:
        yield from fast
        return
    rows, cols, costs = graph.csr(weight=weight, reverse=True)
    if not len(cols):
        for source in sources:
            row = np.full(n, np.inf)
            row[source] = 0
            yield row
        return

    shards, whole, dtype, kernel = _layouts(
        cp, graph, devices, weight, rows, cols, costs
    )
    # Two exact FP32 rows cost the same as one prior FP64 row. With a full
    # local graph, each GPU can instead solve an independent source.
    can_split = dtype == "f4" and len(shards) > 1 and len(sources) >= len(shards)
    peer = _can_peer(cp, shards)
    remote_reads = False
    if can_split and not whole and peer:
        peer = can_read_peers(os.getpid(), tuple(s.dev for s in shards))
        remote_reads = peer
    independent = can_split and (whole or remote_reads)
    if remote_reads:
        # Each independent worker reads the same immutable partitions. Its
        # distance vectors never leave the device between relaxation rounds.
        pointers = np.asarray(
            [
                (s.lo, s.rows.data.ptr, s.cols.data.ptr, s.weights.data.ptr)
                for s in shards
            ],
            dtype=np.uint64,
        )
    for s in shards:
        s.table = np.uint64(0)
        if remote_reads:
            with cp.cuda.Device(s.dev), s.stream:
                for other in shards:
                    if s is not other:
                        s.stream.wait_event(other.ready)
                s.table = cp.asarray(pointers)
    # complex128 supplies two adjacent FP64 words per vertex to CUDA double2.
    batch = len(shards) if independent else max(1, 8 // np.dtype(dtype).itemsize)
    limit = n if detect_cycle else n - 1
    for first in range(0, len(sources), batch):
        selected = sources[first : first + batch]
        active = shards[: len(selected)] if independent else shards
        width = 1 if independent else len(selected)
        flags = pinned_array((len(active), width), np.int32)
        staging = None if independent or peer else pinned_array((n, width), dtype)
        for i, s in enumerate(active):
            with cp.cuda.Device(s.dev), s.stream:
                s.state = cp.full((n, width), cp.inf, dtype=dtype)
                for j, source in enumerate(
                    selected[i : i + 1] if independent else selected
                ):
                    s.state[source, j] = 0
                out_size = n if independent else s.hi - s.lo
                s.next = cp.empty((out_size, width), dtype=dtype)
                s.flags = cp.empty(width, dtype=cp.int32)
        changed = np.zeros(len(selected), dtype=bool)
        for step in range(1, limit + 1):
            check = step % 4 == 0 or step == limit
            for i, s in enumerate(active):
                with cp.cuda.Device(s.dev), s.stream:
                    if (step - 1) % 4 == 0:
                        s.flags.fill(0)
                    if remote_reads:
                        row, col, cost, offset, size = s.rows, s.cols, s.weights, 0, n
                    elif independent:
                        row, col, cost, offset, size = (
                            s.full_rows,
                            s.full_cols,
                            s.full_weights,
                            0,
                            n,
                        )
                    else:
                        row, col, cost, offset, size = (
                            s.rows,
                            s.cols,
                            s.weights,
                            s.lo,
                            s.hi - s.lo,
                        )
                    kernel(
                        ((size + 3) // 4, width),
                        (128,),
                        (
                            row,
                            col,
                            cost,
                            s.state,
                            s.next,
                            s.flags,
                            np.int64(offset),
                            np.int64(size),
                            np.int32(width),
                            np.int32(weight is not None),
                            np.int32(check),
                            s.table,
                            np.int32(len(shards)),
                        ),
                    )
                    if check:
                        s.flags.get(out=flags[i], stream=s.stream, blocking=False)
                    if independent or len(active) == 1:
                        s.state, s.next = s.next, s.state
                    else:
                        s.ready.record(s.stream)
            if not independent and len(active) > 1:
                _exchange(cp, active, staging)
            if check:
                for s in active:
                    s.stream.synchronize()
                if dtype == "c16" and (flags & 2).any():
                    from ._cooperative_cuda import UnsupportedInput

                    raise UnsupportedInput(
                        "Signed distances need more than two FP64 words"
                    )
                changed = flags[:, 0].astype(bool) if independent else flags.any(axis=0)
                if not changed.any():
                    break
        if independent:
            # Release each completed device row directly to the caller. All
            # host distance buffers stay below the former one-FP64-row size.
            for i, s in enumerate(active):
                if detect_cycle and step == n and changed[i]:
                    from easygraph.utils.exception import EasyGraphError

                    raise EasyGraphError("Negative weight cycle detected")
                with cp.cuda.Device(s.dev):
                    row = s.state[:, 0].get(stream=s.stream)
                del s.state, s.next, s.flags
                yield row
        else:
            host = np.empty((n, width), dtype=dtype)
            for s in active:
                with cp.cuda.Device(s.dev):
                    s.state[s.lo : s.hi].get(out=host[s.lo : s.hi], stream=s.stream)
                del s.state, s.next, s.flags
            for i in range(width):
                if detect_cycle and step == n and changed[i]:
                    from easygraph.utils.exception import EasyGraphError

                    raise EasyGraphError("Negative weight cycle detected")
                yield host[:, i].real.copy() if dtype == "c16" else host[:, i]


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
    bulk = getattr(graph, "_bulk", None)
    if bulk is not None and weight != bulk.key:
        # A missing bulk column costs one on every arc, with no weight upload.
        weight = None
    unit = weight is None
    dense = getattr(graph, "array_output", False) and target is None
    native = getattr(graph, "native", False)
    positional = native and op == "sssp" and target is not None
    if multiple and not (dense or positional):
        sources = tuple(dict.fromkeys(sources))
    if weight is not None and not graph.compact:

        def valid_costs():
            weights = graph.edge_weights(weight)
            low, high = np.min(weights, initial=1), np.max(weights, initial=1)
            if not isfinite(low) or not isfinite(high):
                raise ValueError(
                    "Dijkstra requires finite nonnegative weights. BellmanFord requires"
                    " finite weights."
                )
            return low >= 0, low == high == 1

        nonnegative, unit = graph.host_cache(
            ("paths.valid", weight), valid_costs, dependency=weight
        )
        if not nonnegative and op != "bellman_ford":
            raise ValueError(
                "Dijkstra requires finite nonnegative weights. Use BellmanFord for"
                " signed weights."
            )
    try:
        indices = [graph.index[s] for s in sources]
    except KeyError as exc:
        raise ValueError(f"Source node {exc} is not in the graph") from None
    # The frontier decides after choosing its distance precision whether it
    # can DMA into a final matrix. Never pin a large FP64 output for a
    # partitioned fallback or a traversal that still needs conversion.
    if (
        dense
        and getattr(graph, "device_output", False)
        and multiple
        and len(sources) >= max(2, len(devices))
    ):
        from ._device_output import distances

        matrix = distances(graph, devices, weight, indices)
        if matrix is not None:
            return matrix
    sink = (
        [] if dense and multiple and weight is not None and len(sources) > 1 else None
    )
    rows = _distances(
        graph,
        devices,
        weight,
        indices,
        op == "bellman_ford",
        integer_bfs=op == "bfs" and dense,
        sink=sink,
    )
    if dense:
        if len(sources) == 1:
            dist = next(rows)
            if getattr(graph, "window", None) is not None:
                from ._path_window import PendingPath

                if isinstance(dist, PendingPath):
                    return dist
            if op == "bfs":
                if dist.dtype == np.uint32:
                    return dist.view(np.int32)
                return np.where(np.isfinite(dist), dist, -1).astype(np.int32)
            if op == "dijkstra":
                return dist.astype(np.float64, copy=False)
            return dist.astype(np.float64, copy=False)[None, :]
        first = next(rows) if sources else None
        if sink:
            # The first batch has already been submitted into this array.
            # Drain the iterator to submit and synchronize all further batches.
            for _ in rows:
                pass
            return sink[0]
        output = np.empty((len(sources), graph.n), dtype=np.float64)
        if first is not None:
            output[0] = first
            for i in range(1, len(sources)):
                output[i] = next(rows)
        return output
    result = np.full((len(sources), graph.n), np.inf) if positional else {}
    ordered = op in {"bfs", "dijkstra", "sssp"}
    if ordered and target is not None:
        from ._path_output import ordered_neighbors
        from ._path_output import settled_prefix

        neighbors = ordered_neighbors(graph.original, weight)
    elif ordered and not graph.compact:
        from ._path_output import _ordered_path_mapping

    for i, label in enumerate(sources):
        dist = next(rows)
        if (
            op == "bellman_ford"
            and target in graph.index
            and target is not None
            and np.isfinite(dist[graph.index[target]])
        ):
            row = {target: float(dist[graph.index[target]])}
        elif ordered and target is not None:

            def distance(v):
                d = float(dist[graph.index[v]])
                return int(d) if op == "bfs" and isfinite(d) else d

            row = settled_prefix(label, target, distance, neighbors)
            if positional:
                for node, value in row.items():
                    result[i, graph.index[node]] = value
                continue
        elif ordered and not graph.compact:
            row = _ordered_path_mapping(
                graph,
                label,
                dist,
                None if unit else weight,
                integral=op == "bfs",
                start=indices[i],
                source_count=len(sources),
            )
        else:
            row = result_mapping(
                graph.labels,
                dist,
                paths=True,
                integral=op == "bfs",
                index=graph.index,
            )
        result[label] = row
    return result if multiple else result[kw["source"]]
