"""Resident frontier traversal on finite, nonnegative CUDA graph views.

A single device processes a whole source. Multiple GPUs normally own disjoint
sources. For a single source whose outgoing arcs can be split, each device
owns a disjoint set of first edges. Every nonempty shortest path has exactly
one first edge, so a single elementwise minimum suffices, even without P2P.
The caller retains the partitioned solver for large or signed inputs.
"""

import os

from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cooperative_cuda import _SOURCE_ARG
from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid
from ._cooperative_cuda import drain
from ._cooperative_cuda import host_result
from ._cooperative_cuda import output_array
from ._cooperative_cuda import replicas
from ._cooperative_cuda import upload_vector
from ._operations import dense_path_matrix
from ._operations import frontier_workspace
from ._operations import path_depth
from ._operations import source_batch
from ._transpose import forward
from ._transpose import forward_copies


# Match the CUDA struct with 17 naturally aligned 32-bit signed integers.
_SOURCES = np.dtype([("count", "i4"), ("ids", "i4", (16,))])


def _stripe(sources):
    args = np.zeros(1, dtype=_SOURCES)
    args["count"][0] = len(sources)
    args["ids"][0, : len(sources)] = sources
    return args


@lru_cache(maxsize=32)
def _kernel(
    weighted,
    wide,
    narrow,
    integer,
    packed,
    bitmap,
    lanes,
    batch=False,
    edge_bits=8,
    direction=False,
):
    import cupy as cp

    source = f"#define WIDE {int(wide)}\n#define WEIGHTED {int(weighted)}\n"
    source += f"#define INTEGER_DISTANCE {int(integer)}\n#define PACKED {int(packed)}\n"
    source += f"#define VISITED_BITMAP {int(bitmap)}\n#define GROUP_SIZE {lanes}\n"
    source += f"#define BATCH {int(batch)}\n#define EDGE_BITS {edge_bits}\n"
    cost = "unsigned char" if narrow else ("double" if wide else "float")
    source += f"#define DIRECTION {int(direction)}\n"
    body = Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8")
    kernel = cp.RawKernel(
        source + f"using Cost={cost};\n" + _SOURCE_ARG + body,
        "frontier",
        options=("-std=c++17",),
        enable_cooperative_groups=True,
    )
    if (
        integer
        and weighted
        and narrow
        and not (wide or packed or batch)
        and not bitmap
        and not direction
        and lanes == edge_bits == 8
    ):
        from ._bundled_paths import named

        return named(kernel, "eg_byte_frontier")
    if integer and not (weighted or wide or narrow or packed or batch):
        from ._bundled_paths import selected

        return selected(kernel, "bfs", bitmap, lanes, edge_bits, direction)
    return kernel


_PRELOAD_BYTES = 32 << 20


def pending_weights(graph, device):
    costs = graph.original._weight
    if costs is None or costs.dtype != np.uint8 or costs.nbytes < _PRELOAD_BYTES:
        return None, None
    key = ("forward.weights", "u1", None)
    devices = (device,)
    if not graph.storage.missing(graph.key, "weight", devices, key):
        return None, None
    if not graph.storage.fits(devices, (costs.nbytes + 511) & ~511):
        return None, None
    return costs, key


def preload_weights(graph, device):
    """Overlap a later byte-weight upload with a running resident PageRank.

    The same retained view is consumed by traversal. Publish it only after
    the nonblocking transfer stream has finished reading its host buffers.
    The standalone workflow owns both the configuration and the graph state.
    """
    costs, key = pending_weights(graph, device)
    if costs is None:
        return
    import cupy as cp

    def upload():
        with cp.cuda.Stream(non_blocking=True) as stream:
            values = upload_vector(costs)
            stream.synchronize()
            return values

    try:
        graph.device_cache(device, key, upload, dependency="weight")
        graph.rank_prefetched_bytes = costs.nbytes
    except (MemoryError, cp.cuda.memory.OutOfMemoryError):
        # Retry on demand once the PageRank scratch buffers are gone.
        return


def _format(graph, weight):
    """Return the result dtype and an optional proven byte-weight range."""
    if weight is None:
        return ("f4" if graph.n < 1 << 24 else "f8"), None

    def choose():
        if graph.compact and graph.original._range is not None:
            return "f8", graph.original._range
        w = graph.edge_weights(weight)
        if not w.size:
            return "f8", None
        if not graph.compact and (np.any(w < 0) or not np.isfinite(w).all()):
            return None, None
        limit = ((1 << 24) - 1) // max(1, graph.n)
        high = float(w.max())
        if high <= max(255, limit) and (
            w.dtype.kind in "iu"
            or all(
                np.equal(part, np.trunc(part)).all()
                for part in (w[lo : lo + (1 << 20)] for lo in range(0, w.size, 1 << 20))
            )
        ):
            if high <= 255:
                return "f8", (int(w.min()), int(high))
            return "f4", None
        return "f8", None

    return graph.host_cache("frontier.types", choose, dependency=weight)


def traversal(
    graph,
    devices,
    weight,
    sources,
    integer_bfs=False,
    sink=None,
    *,
    device_rows=False,
    dependencies=False,
):
    """Return compatible traversal batches, or None for the general solver.

    With device_rows=True a reduction consumes complete rows on the same
    CUDA stream before advancing the iterator. Buffers are reused next wave.
    """
    if device_rows:
        devices = devices[: len(sources)]
    limits = [cooperative_blocks(os.getpid(), d) for d in devices]
    if not all(limits) or not sources or graph.n >= (1 << 31) - 1:
        return None
    dtype, bounds = ("u4", None) if integer_bfs else _format(graph, weight)
    if dtype is None:
        return None
    n = graph.n
    rows, cols, costs = graph.csr(weight)
    if not len(cols) or len(cols) >= 1 << 31 or n + (len(cols) >> 8) >= 1 << 31:
        return None
    width = len(devices)
    size = 1 if bounds is not None else np.dtype(dtype).itemsize
    resident = 4 * (n + 1 + len(cols)) + (size * len(cols) if weight is not None else 0)
    if width > 1 and resident * width > graph.storage.capacity:
        # A retention limit bounds persistent views only. A short-lived replica
        # is still useful if it fits comfortably in the actual free memory.
        import cupy as cp

        for device in devices:
            with cp.cuda.Device(device):
                free, _ = cp.cuda.runtime.memGetInfo()
                workspace = frontier_workspace(
                    n,
                    len(cols),
                    len(sources),
                    width,
                    weight is not None,
                    dependencies=dependencies,
                )
                if resident + workspace > free * 0.75:
                    return None
    # A source with fewer outgoing arcs than workers has empty slices.
    # These contribute the zero at the source and infinity elsewhere, the
    # identity for pointwise minimum on all other vertices. A sparse first
    # row does not require transposing the entire graph for relaxation.
    return _submit(
        graph,
        devices,
        weight,
        sources,
        rows,
        cols,
        costs,
        limits,
        dtype,
        sink,
        bounds,
        device_rows,
    )


def _minimum(left, right):
    """Reduce disjoint slices into the owning first result in host memory."""
    if left.nbytes < (8 << 20):
        np.minimum(left, right, out=left)
        return
    from concurrent.futures import ThreadPoolExecutor

    def reduce_span(i):
        start, stop = i * len(left) // 4, (i + 1) * len(left) // 4
        a = left[start:stop]
        np.minimum(a, right[start:stop], out=a)

    with ThreadPoolExecutor(max_workers=3) as pool:
        work = [pool.submit(reduce_span, i) for i in range(3)]
        reduce_span(3)
        for done in work:
            done.result()


def _launch_paths(
    kernel, view, dist, depth, grouped, subset, n, extra, part=0, parts=1
):
    _, blocks, topology, data, _, scratch = view
    jobs = (_stripe(subset),) if grouped else subset
    for j, src in enumerate(jobs):
        kernel(
            (blocks,),
            (128,),
            (
                *topology,
                data,
                dist[j] if depth > 1 and not grouped else dist,
                scratch,
                np.int32(n),
                src if grouped else np.int32(src),
                np.int32(part),
                np.int32(parts),
                *extra,
            ),
        )


def _pipelined(kernel, views, sources, depth, grouped, extra, output, rates):
    """Return consecutive source ranges directly to disjoint host spans.

    On each GPU one queue serves both buffers. The next launch can run
    while the previous result travels to the host. An event protects each
    buffer from reuse. No wave has to wait for another GPU.
    """
    from contextlib import ExitStack

    import cupy as cp

    from ._cooperative_cuda import split_rows

    devices = tuple(v[0] for v in views)
    parts = tuple(split_rows(len(sources), devices, rates))
    streams = {}
    buffers = {}

    def finish(device, stream):
        with cp.cuda.Device(device):
            stream.synchronize()

    with ExitStack() as pending:
        for offset in range(0, max(hi - lo for _, lo, hi in parts), depth):
            for (d, lo, hi), view in zip(parts, views):
                begin = lo + offset
                if begin >= hi:
                    continue
                end = min(begin + depth, hi)
                dist = view[4]
                with cp.cuda.Device(d):
                    compute = cp.cuda.get_current_stream()
                    if not offset:
                        if hi - lo > depth and dist.nbytes <= 16 << 20:
                            try:
                                buffers[d] = cp.empty_like(dist)
                            except cp.cuda.memory.OutOfMemoryError:
                                pass
                            else:
                                streams[d] = (
                                    cp.cuda.Stream(non_blocking=True),
                                    cp.cuda.Event(disable_timing=True),
                                    cp.cuda.Event(disable_timing=True),
                                )
                        pending.callback(
                            finish, d, streams[d][0] if d in streams else compute
                        )
                    if d in streams:
                        transfer, ready, copied = streams[d]
                        if offset // depth % 2:
                            dist = buffers[d]
                    else:
                        transfer = compute
                    _launch_paths(
                        kernel,
                        view,
                        dist,
                        depth,
                        grouped,
                        sources[begin:end],
                        output.shape[1],
                        extra,
                    )
                    if d in streams:
                        ready.record(compute)
                        transfer.wait_event(ready)
                        if offset:
                            # The wait follows this launch but precedes
                            # the next use of the other device buffer.
                            compute.wait_event(copied)
                    cp.cuda.runtime.memcpyAsync(
                        output.ctypes.data + begin * output.strides[0],
                        dist.data.ptr,
                        (end - begin) * output.strides[0],
                        cp.cuda.runtime.memcpyDeviceToHost,
                        transfer.ptr,
                    )
                    if d in streams:
                        copied.record(transfer)


def _stage_arrays(graph, devices, rows, cols, costs, weight, storage, packed, bias):
    """Use the same weight encoding and patch rules for preload and solve."""
    import cupy as cp

    width = len(devices)
    weight_key = ("forward.weights", storage, bias if packed else None)
    scale = getattr(graph, "distance_scale", 1.0)
    if scale != 1.0:
        # Both replica staging and lookup must use this key. A single
        # edit may change units, so scaled columns are invalidated whole.
        weight_key = ("centrality.scaled", scale, weight_key)
    copies = forward_copies(graph, devices, rows, cols)
    weight_copies = (
        replicas(graph, devices, weight_key, costs, storage, weight)
        if weight is not None and width > 1
        else {}
    )

    def upload():
        device = cp.cuda.runtime.getDevice()
        values = (
            weight_copies.pop(device)
            if device in weight_copies
            else upload_vector(costs, dtype=storage)
        )
        if scale != 1.0:
            values *= scale
        if not packed:
            return values
        # Adjacent edges share a byte. Range admission makes this lossless.
        pack = cp.ElementwiseKernel(
            "raw uint8 x, uint32 n, uint32 base",
            "uint8 pairs",
            """
            unsigned j = 2u*i;
            unsigned high = j+1<n ? x[j+1]-base : 0u;
            pairs = (x[j]-base) | (high << 4);
            """,
            "easygraph_pair_costs",
        )
        return pack(
            values, np.uint32(len(costs)), np.uint32(bias), size=(len(costs) + 1) // 2
        )

    def patch(target, positions):
        if not packed:
            target[cp.asarray(positions)] = cp.asarray(costs[positions], dtype=storage)
            return
        # Two edits can touch one byte. Reconstruct the full byte once.
        pairs = np.unique(positions >> 1)
        low = pairs * 2
        # A float or signed column can also have a proven integral byte
        # range. Convert after subtracting the base, before any bit ops.
        data = (costs[low] - bias).astype(np.uint8, copy=False)
        mask = low + 1 < len(costs)
        high = (costs[low[mask] + 1] - bias).astype(np.uint8, copy=False)
        data[mask] |= high << 4
        target[cp.asarray(pairs)] = cp.asarray(data)
        return pairs.nbytes + data.nbytes

    return copies, weight_key, upload, patch


def _thin_wave(rows, columns, n):
    """Look for sparse neighborhoods with slow expansion in both directions.

    Reject an irregular row before gathering a batch. Check scattered
    origins as a group so that a few long-range edges can veto a small
    grid. This estimate affects launch geometry only, never reachability.
    """
    from ._prepared_graph import _native

    probe = getattr(_native(), "_graph_thin_wave", None)
    if probe is not None:
        narrow = probe(rows, columns)
        if narrow is not None:
            return narrow
    degree = (len(columns) + n // 2) // n
    u = n // 8
    if int(rows[u + 1]) - int(rows[u]) != degree:
        return False
    # 32-bit multiplicative spacing avoids following a power-of-two
    # stride along a row or sampling only one component of a tiled graph.
    sample = np.arange(4096 // (degree * degree), dtype=np.int64)
    origins = (((sample * 2654435769 + 2246822519) & 0xFFFFFFFF) * n) >> 32
    starts = rows[origins]
    if not np.all(rows[origins + 1] - starts == degree):
        return False
    offsets = np.arange(degree, dtype=np.intp)
    first = columns[starts.astype(np.intp)[:, None] + offsets]
    starts = rows[first]
    if not np.all(rows[first + 1] - starts == degree):
        return False
    second = columns[starts.astype(np.intp)[..., None] + offsets]
    if not (second == origins[:, None, None]).any(axis=2).all():
        return False
    reached = np.concatenate((first, second.reshape(len(first), -1)), axis=1)
    reached.sort(axis=1)
    # Each origin itself is present in the second ring. Subtract this
    # one element by counting transitions instead of unique elements.
    width = np.count_nonzero(reached[:, 1:] != reached[:, :-1], axis=1)
    return bool(((degree < width) & (width <= 3 * degree)).all())


def _wave_blocks(graph, rows, columns, limit, default):
    """Keep at least one block per SM. The launch still checks occupancy."""
    n, m = graph.n, len(columns)
    if not (1 << 20 <= n < 1 << 25 and 4 * n <= m <= 12 * n):
        return default
    if not graph.host_cache(
        "bfs.thin_wave", lambda: _thin_wave(rows, columns, n), dependency=None
    ):
        return default
    # A roughly planar wave grows with sqrt(n). Approximate its edge
    # work, then round up to a half-SM-count multiple of 128-thread blocks.
    sm = max(1, limit // 2)
    unit = max(1, sm // 2)
    blocks = int((2 * n) ** 0.5 * (m / n) / 128 + 0.5)
    return min(default, max(sm, (blocks + unit - 1) // unit * unit))


def _submit(
    graph,
    devices,
    weight,
    sources,
    rows,
    cols,
    costs,
    limits,
    dtype,
    sink,
    bounds,
    device_rows=False,
):
    import cupy as cp

    n, width = graph.n, len(devices)
    from . import _bounded_paths
    from . import _buckets

    widen = (
        len(sources) == 1
        and dtype == "f4"
        and n >= 1 << 18
        and not device_rows
        and getattr(graph, "array_output", False)
        and not getattr(graph, "device_output", False)
    )
    if widen and weight is None:
        dtype = "f8"
    delta = _buckets.width(graph, weight, rows, costs)
    packed = (
        not delta
        and bounds is not None
        and bounds[1] - bounds[0] <= 15
        and graph.storage.per_device_limit is not None
    )
    bias = bounds[0] if packed else 0
    pull = None
    local_bfs = (
        weight is None
        and dtype == "u4"
        and not device_rows
        and len(sources) == width == 1
        and n >= 1 << 20
    )
    group_depth = source_batch(n, len(cols), len(sources), width, weight is not None)
    grouped = group_depth > 1 and min(limits) >= 16
    if delta:
        storage, dtype = "u1", "f8"
        short = (
            n < 1 << 27
            and len(cols) <= 4 * n
            and bounds is not None
            and bounds[1] - bounds[0] <= 15
        )
        base = bounds[0] if short else 0
        if short:
            delta = max(bounds[1], 1, (delta * 2) // 3)
        kernel = _buckets.kernel(grouped, short)
        scratch_size = 3 * n + 8
        extra = (np.uint32(delta), np.uint32(base))
    elif not grouped and _bounded_paths.admits(n, len(cols), bounds):
        storage, dtype = "u1", "f8"
        summary = graph.original._summary if graph.compact else None
        peak = (
            summary[0]
            if summary is not None
            else getattr(graph.profile, "max_degree", 0)
        )
        layout = _bounded_paths.layout(n, len(cols), devices, peak)
        kernel = _bounded_paths.kernel(packed, *layout)
        scratch_size = _bounded_paths.queue_size(n, len(cols), *layout)
        extra = (np.uint32(bias),)
    else:
        storage = "u1" if bounds is not None else dtype
        exact_int = bounds is not None and bounds[1] * n < (1 << 32) - 1
        bitmap = weight is None and n >= 1 << 19 and len(cols) >= 4 * n
        lanes, edge_bits = 8, 8
        if bitmap:
            if len(sources) == 1 and not device_rows:
                from ._bfs_direction import incoming_views

                pull = incoming_views(graph, devices, rows, cols)
                if pull:
                    graph.solver = "direction-optimizing BFS"
            # Large sparse frontiers benefit from more independent rows
            # per warp. Split hubs earlier to keep their tail bounded.
            # Widen the tiles on dense graphs to stay within queue_words.
            if n >= 1 << 25:
                lanes = 2
            elif n >= 1 << 20 and len(cols) < 48 * n:
                lanes = 4
            if len(cols) <= 192 * n:
                edge_bits = (
                    6 if len(cols) <= 96 * n and (lanes < 8 or len(cols) < 8 * n) else 7
                )
            # Shorter edge tiles limit the tail of a dense push.
            # Keep the two queues and bitmap below six words per
            # vertex. In a dense pull the bitmap handles the tail.
            if local_bfs and lanes == 4 and not pull and len(cols) >= 20 * n:
                edge_bits = 5
            elif local_bfs and lanes == 8 and pull:
                edge_bits = 8
        kernel = _kernel(
            weight is not None,
            dtype == "f8" and not exact_int,
            storage == "u1",
            dtype == "u4" or exact_int,
            packed,
            bitmap,
            lanes,
            grouped,
            edge_bits,
            bool(pull),
        )
        scratch_size = (
            n * (3 if weight is not None else 2) + 2 * (len(cols) >> edge_bits) + 3
        )
        if exact_int:
            scratch_size += n
        if bitmap:
            scratch_size += (2 if pull else 1) * ((n + 31) >> 5)
        extra = (np.uint32(bias),)

    copies, weight_key, upload, patch = _stage_arrays(
        graph, devices, rows, cols, costs, weight, storage, packed, bias
    )

    # A stripe owns a queue per source. For other launches, a single
    # queue can still serve several consecutive result rows before DMA.
    depth = (
        group_depth
        if grouped
        else max(
            1,
            min(
                16,
                (len(sources) + width - 1) // width,
                (16 << 20) // (n * np.dtype(dtype).itemsize),
            ),
        )
    )
    eligible = (
        sink is not None and dtype == "f8" and dense_path_matrix(n, len(sources), width)
    )
    if eligible:
        depth = path_depth(n, len(sources), width, depth)
    views = []
    # Retain staging inputs through all device reads even with a zero-byte
    # cache. Queue scratch and distances are deliberately not cached.
    for d, limit in zip(devices, limits):
        with cp.cuda.Device(d):
            topology = forward(graph, d, topology=(rows, cols), copies=copies)
            if pull:
                incoming = pull[d] or topology
                reverse, ids = incoming[:2]
                inverse = incoming[2] if len(incoming) == 3 else np.uint64(0)
                topology = (*topology, reverse, ids, inverse)
            data = (
                np.uint64(0)
                if weight is None
                else graph.device_cache(
                    d,
                    weight_key,
                    upload,
                    dependency=weight,
                    patch=patch,
                )
            )
            if delta:
                head = (
                    _buckets.short_view(graph, d, topology, data, weight, base)
                    if short
                    else np.uint64(0)
                )
                topology = (*topology, head)
            # Irregular gathers benefit from more resident warps.
            cap = limit * (4 if n * depth >= limit * 128 and len(cols) >= 4 * n else 1)
            if local_bfs and n >= limit * 4096:
                # Long, sparse traversals have many grid barriers.
                # Reserve one extra block per SM for the gathers.
                if len(cols) < 4 * n:
                    cap = 3 * limit // 2
                elif edge_bits == 5:
                    cap = 5 * limit
                elif lanes == 4:
                    cap = _wave_blocks(graph, rows, cols, limit, cap)
            blocks = min(cap, max(1, (len(cols) + 511) // 512))
            if grouped:
                blocks = min(cap, blocks * depth)
            if delta:
                blocks = min(blocks, 256 if grouped else 128)
            blocks = cooperative_grid(kernel, blocks, limit)
            views.append(
                (
                    d,
                    blocks,
                    topology,
                    data,
                    cp.empty((depth, n) if depth > 1 else n, dtype=dtype),
                    cp.empty(scratch_size * (depth if grouped else 1), dtype=cp.int32),
                )
            )

    if device_rows:
        from ._cooperative_cuda import split_rows

        parts = tuple(split_rows(len(sources), devices, getattr(graph, "rates", None)))
        for offset in range(0, max(hi - lo for _, lo, hi in parts), depth):
            for (device, lo, hi), view in zip(parts, views):
                start = lo + offset
                if start >= hi:
                    continue
                subset = sources[start : min(start + depth, hi)]
                with cp.cuda.Device(device):
                    _launch_paths(
                        kernel, view, view[4], depth, grouped, subset, n, extra
                    )
                yield view, subset, lo, hi, offset, depth, bias if packed else None
        return
    direct = False
    if eligible:
        try:
            output = output_array((len(sources), n), np.float64)
        except MemoryError:
            pass
        except cp.cuda.runtime.CUDARuntimeError as error:
            if error.status != 2:  # cudaErrorMemoryAllocation
                raise
        else:
            sink.append(output)
            rates = getattr(graph, "rates", None)
            if len(sources) > depth * width or rates:
                _pipelined(kernel, views, sources, depth, grouped, extra, output, rates)
                yield from output
                return
            direct = True
    keep_device = len(sources) == 1 and getattr(graph, "device_output", False)
    merge_one = len(sources) == 1 and width > 1 and (n >= 1 << 18 or keep_device)
    span = depth * width
    for offset in range(0, len(sources), span):
        batch = sources[offset : offset + span]
        active = views if len(sources) < width else views[: len(batch)]
        ticket = None
        results = []
        try:
            for i, view in enumerate(active):
                d, dist = view[0], view[4]
                source = i % len(batch)
                part = i // len(batch)
                parts = (len(active) - source + len(batch) - 1) // len(batch)
                subset = batch[source::width]
                with cp.cuda.Device(d):
                    _launch_paths(
                        kernel,
                        view,
                        dist,
                        depth,
                        grouped,
                        subset,
                        n,
                        extra,
                        part,
                        parts,
                    )
                    if merge_one:
                        continue
                    data = dist[: len(subset)] if depth > 1 else dist
                    if keep_device:
                        # This is an owning single-row distance buffer. No
                        # later wave can reuse it. Convert before recording
                        # the event so consumers can switch streams safely.
                        if data.dtype == cp.float32:
                            data = data.astype(cp.float64)
                        results.append((d, cp.cuda.get_current_stream(), data))
                    elif direct:
                        # Sources are striped across GPUs. Each producer
                        # writes distinct complete rows of the final matrix.
                        # Keep its stream alive until all rows are visible.
                        part = output[offset + i : offset + len(batch) : width]
                        out = part if depth > 1 else part[0]
                        stream = cp.cuda.get_current_stream()
                        results.append((d, stream, out))
                        if out.flags.c_contiguous:
                            data.get(out=out, stream=stream, blocking=False)
                        else:
                            row_bytes = out.strides[1] * n
                            cp.cuda.runtime.memcpy2DAsync(
                                out.ctypes.data,
                                out.strides[0],
                                data.data.ptr,
                                data.strides[0],
                                row_bytes,
                                len(out),
                                cp.cuda.runtime.memcpyDeviceToHost,
                                stream.ptr,
                            )
                    elif len(active) == 1 and depth == 1 and n < 4096:
                        results.append((d, None, data.get()))
                    else:
                        out, blocking = host_result(data.shape, dtype)
                        stream = cp.cuda.get_current_stream()
                        results.append((d, stream, out))
                        data.get(out=out, stream=stream, blocking=blocking)
            if merge_one:
                from ._path_merge import collect

                unit = 0
                if weight is None or bounds is not None:
                    # Queue density only predicts the likely range. The
                    # transfer validates every value before using a packet.
                    unit = 2 if len(cols) < 4 * n or (bounds and bounds[1] > 16) else 1
                merged = collect(
                    [(v[0], v[4], v[5]) for v in active],
                    dtype,
                    unit,
                    on_device=keep_device,
                )
                if keep_device and merged.dtype == cp.float32:
                    with cp.cuda.Device(active[0][0]):
                        merged = merged.astype(cp.float64)
                        cp.cuda.get_current_stream().synchronize()
            elif (
                width == 1
                and len(sources) == 1
                and results[0][1] is not None
                and getattr(graph, "window", None) is not None
            ):
                ticket = graph.window.submit(views, results[0])
                results.clear()
        finally:
            drain((d, stream) for d, stream, _ in results if stream is not None)
        if ticket is not None:
            yield ticket
            return
        if merge_one:
            yield merged
            return
        for i in range(len(batch)):
            row = results[i % width][2]
            if depth > 1:
                row = row[i // width]
            else:
                for _, _, other in results[i + len(batch) :: len(batch)]:
                    _minimum(row, other)
            yield row
