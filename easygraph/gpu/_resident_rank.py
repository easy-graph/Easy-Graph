"""Device-resident FP64 PageRank and bounded host-staged row partitions."""

import os

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _rank_costs
from . import _rank_locality
from . import _rank_prepare
from ._cooperative_cuda import cooperative_blocks
from ._cooperative_cuda import cooperative_grid
from ._cooperative_cuda import drain
from ._cooperative_cuda import host_result
from ._cooperative_cuda import l2_capacity
from ._cooperative_cuda import pinned_array
from ._cooperative_cuda import split_rows
from ._cooperative_cuda import upload_vector


_CUDA = Path(__file__).with_name("_resident_rank.cuh").read_text(encoding="utf-8")


@lru_cache(maxsize=36)
def _kernel(
    resident,
    unweighted,
    normalized,
    tile=False,
    accelerated=False,
    *,
    separate=False,
    finish=False,
    replay=False,
    total=False,
    projected=False,
    compact_gather=False,
    shifted=False,
    grouped=False,
    byte_weights=False,
):
    import cupy as cp

    kernel = cp.RawKernel(
        f"#define UNWEIGHTED {int(unweighted)}\n#define RESIDENT {int(resident)}\n"
        + f"#define GROUPED {int(grouped)}\n"
        + f"#define BYTE_WEIGHTS {int(byte_weights)}\n"
        + f"#define NORMALIZED_INPUT {int(normalized)}\n"
        + f"#define SHIFTED {int(shifted)}\n"
        + f"#define COMPACT_GATHER {int(compact_gather)}\n"
        + f"#define CHEBYSHEV {int(accelerated)}\n#define PROJECTED {int(projected)}\n"
        + f"#define SEPARATE {int(separate)}\n#define REPLAY {int(replay)}\n"
        + _CUDA,
        (
            "rank_total"
            if total
            else "rank_tiles"
            if tile
            else "rank_finish"
            if finish
            else "rank_sweep"
        ),
        options=("-std=c++17",),
        enable_cooperative_groups=resident,
    )
    if unweighted and not byte_weights:
        from ._bundled_paths import named

        family = (
            "total" if total else "tiles" if tile else "finish" if finish else "sweep"
        )
        flags = (
            resident,
            normalized,
            separate,
            accelerated,
            projected,
            compact_gather,
            shifted,
            grouped,
            replay,
        )
        layout = "".join(str(int(flag)) for flag in flags)
        return named(kernel, f"eg_{family}_{layout}")
    return kernel


def _source_cut(graph, device, transition, projection, tol):
    """A zero cut keeps normal IDs, including for weighted byte transitions."""
    if transition[3] is None:
        return 0
    return _rank_locality.select(graph, device, projection, tol * graph.n)


def _index(graph, d, transition, lo, hi, copies=None, cut=0):
    from ._transpose import inbound_index

    if transition[3] is None:
        return _rank_costs.index(graph, d, lo, hi, transition[2], copies)

    rows, src = transition[:2]

    inverse = None
    # A strict-precision call can materialize original source IDs. Prefer
    # the grouped layout on the next eligible pass when both are resident.
    if cut and (
        graph.storage.missing(graph.key, None, (d,), ("rank.index", lo, hi, True))
        or not graph.storage.missing(graph.key, None, (d,), ("rank.grouped", lo, hi))
    ):
        (ptr, ids, inverse), out_ptr = _rank_locality.index(
            graph, d, lo, hi, copies, cut
        )
    else:
        (ptr, ids), out_ptr = inbound_index(
            graph, d, lo, hi, rows=rows, src=src, copies=copies
        )

    return ptr, ids, out_ptr, inverse


def _view(graph, d, transition, lo, hi, index):
    import cupy as cp

    from ._rank_rows import schedule

    rows, _, prob, dangling = transition
    if isinstance(index, _rank_costs.ByteIndex):
        ptr, ids, inverse = index.offsets, index.sources, None
        weights, leak = index.factors, index.dangling[lo:hi]
        costs = (index.costs,) if index.costs is not None else ()
    else:
        ptr, ids, out_ptr, inverse = index
        costs = ()

    def coefficients():
        if rows is not None:
            part = prob if graph._weight is None else prob[rows[lo] : rows[hi]]
            return upload_vector(part), upload_vector(dangling[lo:hi])

        # A partition may read sources anywhere in the graph. A local
        # reverse shard alone cannot determine all their out-degrees.
        out = out_ptr
        if out is None:
            current = graph.storage.borrow_topology(graph.key, d, "forward.i32")
            out = (
                current[0]
                if current is not None
                else upload_vector(graph.csr()[0], np.int32)
            )
        ready = _rank_prepare.coefficients(out, graph.n)
        if ready is not None:
            inverse, sink = ready
            return inverse, sink[lo:hi]
        prepare = cp.ElementwiseKernel(
            "raw int32 row",
            "float64 inverse, uint8 sink",
            """
            int degree = row[i+1] - row[i];
            inverse = degree ? 1.0 / degree : 1.0;
            sink = !degree;
            """,
            "easygraph_rank_out_degree",
        )
        inverse, sink = prepare(out, size=graph.n)
        return inverse, sink[lo:hi]

    if not isinstance(index, _rank_costs.ByteIndex):
        weights, leak = graph.device_cache(d, ("rank.transition", lo, hi), coefficients)

    hubs, starts, owners = graph.device_cache(
        d, ("rank.tiles", lo, hi), lambda: schedule(ptr, len(ids)), dependency=None
    )
    if owners is None:
        starts, owners, tiles, partial = np.uint64(0), np.uint64(0), 0, np.uint64(0)
    else:
        tiles = len(owners)
        partial = cp.empty(tiles, dtype=cp.float64)
    return (
        (
            ptr,
            ids,
            weights,
            leak,
            hubs,
            np.int32(len(hubs)),
            starts,
            owners,
            np.int32(tiles),
            partial,
        ),
        inverse,
        costs,
    )


def _shape(n, num_hubs, cap):
    return min(cap, max(1, (n + num_hubs * 32 + 127) // 128))


def _accelerate(graph, device, transition, alpha, tol, limit):
    """Chebyshev semi-iteration for certified, reversible unweighted walks.

    For symmetric adjacency without dangling rows, the transition matrix
    is similar to D^(-1/2) A D^(-1/2) with spectrum in [-1, 1]. The error
    polynomial T_k(P)/T_k(1/alpha) damps slow modes. Only accept a positive
    iterate whose *ordinary* L1 residual is below (1-alpha) times the request
    tolerance. Contraction then bounds the error to the fixed point. Skip
    short iteration budgets and preserve the ordinary power sweep on failure.
    """
    if (
        transition[0] is not None
        or graph._weight is not None
        or not 0.4 <= alpha <= 0.95
        or limit < 64
        or 2.0 * alpha**limit > (1.0 - alpha) * tol * graph.n
        or not 5e-14 <= tol * graph.n <= 1e-5
    ):
        return False
    from ._transpose import reciprocal

    return graph.host_cache(
        "rank.no_dangling", lambda: not transition[3].any(), dependency=None
    ) and reciprocal(graph, device)


def _separate(n, normalized):
    return normalized and n >= 100000


def _local_geometry(n, arcs, normalized, tiled, cap, device):
    # cap corresponds to two 128-thread blocks per SM. When the gather
    # fits in L2, extra blocks have to reduce their partial sums on every
    # iteration even when there is little independent work left.
    if n < 100000:
        return cap, normalized and tiled
    sm = cap // 2
    if n <= sm * 8192 and 4 * arcs + 8 * n <= l2_capacity(device):
        if n <= sm * 2048:
            return cap, normalized
        if normalized or tiled:
            return 3 * sm, normalized
    return cap * (3 if normalized else 2), normalized


def local(
    graph, device, transition, alpha, tol, limit, accelerated=False, projection=0
):
    import cupy as cp

    n = graph.n
    cap = cooperative_blocks(os.getpid(), device)
    if not cap or limit > 10000:
        return None
    with cp.cuda.Device(device):
        cut = _source_cut(graph, device, transition, projection, tol)
        index = _index(graph, device, transition, 0, n, cut=cut)
        initial = _rank_costs.initial_mass(graph, transition, index)
        view, inverse, costs = _view(graph, device, transition, 0, n, index)
        del index
        normalized = bool(costs) or (
            graph._weight is None and len(transition[1]) >= n * 6
        )
        if projection and not normalized:
            return None
        ceiling, separate = _local_geometry(
            n, len(transition[1]), normalized, bool(view[8]), cap, device
        )
        if transition[3] is None and n >= 1 << 18:
            sm = cap // 2
            if costs and 5 * len(transition[1]) + 24 * n <= l2_capacity(device):
                # Byte costs, source IDs and three rank vectors fit together.
                ceiling = 3 * sm
            elif not costs:
                # Hide long gathers on very sparse layouts without making
                # every iteration reduce the maximum number of blocks.
                arcs = len(transition[1])
                if n < 1 << 20 and 12 * arcs + 21 * n <= l2_capacity(device) * 5 // 4:
                    ceiling = sm * (2 if arcs < 2 * n else 3)
                else:
                    ceiling = sm * min(6, max(4, n // (2048 * sm)))
        sweep = _kernel(
            True,
            graph._weight is None,
            normalized,
            accelerated=accelerated,
            separate=separate,
            projected=bool(projection),
            grouped=inverse is not None,
            byte_weights=bool(costs),
        )
        blocks = cooperative_grid(sweep, _shape(n, len(view[4]), ceiling), cap)
        if projection:
            from ._rank_delta import use_shifts
            from ._rank_projection import resident

            fast = None
            shifted = False
            if not costs and graph.rank_precision == "auto" and n >= 1 << 20:
                shifted = use_shifts((device,), n, tol * n)
                if shifted or tol * n >= 1.0e-7:
                    fast = _kernel(
                        True,
                        True,
                        True,
                        separate=True,
                        projected=True,
                        compact_gather=True,
                        shifted=shifted,
                        grouped=inverse is not None,
                    )
                    blocks = cooperative_grid(fast, blocks, cap)
            return resident(
                graph,
                device,
                view,
                sweep,
                blocks,
                initial,
                alpha,
                tol * n,
                limit,
                projection,
                fast,
                shifted,
                inverse,
                costs,
            )
        result = cp.empty(n, dtype=cp.float64)
        x = cp.empty_like(result) if normalized else result
        work = cp.empty_like(result)
        stats = cp.empty((2 * blocks + 1, 2), dtype=cp.float64)
        older = cp.empty_like(result) if accelerated else np.uint64(0)
        _rank_prepare.seed(
            result,
            view[2] if normalized else None,
            x if normalized else None,
            prior=older if accelerated else None,
        )
        sweep(
            (blocks,),
            (128,),
            (
                *view,
                result,
                x,
                work,
                np.int32(n),
                np.float64(alpha),
                np.float64(initial),
                np.int32(limit),
                np.float64(tol * n * (1.0 - alpha if accelerated else 1.0)),
                stats,
                np.int32(0),
                np.int32(n),
                older,
                np.float64(0),
                *costs,
            ),
        )
        if graph.preload_weights:
            # The resident grid is running on the caller's stream. Its only
            # remaining host dependency is the result download below.
            from ._frontier import preload_weights

            preload_weights(graph, device)
        if accelerated:
            from ._rank_output import download

            error, steps = stats[-1].get()
            graph.rank_stats = dict(rank_sweeps=int(steps), rank_float_steps=0)
            return download(
                graph, [(device, 0, older)], alpha, error, tol * n, previous=True
            )

        # The ordinary cooperative sweep has normalized the final vector.
        # Fetch its two counters and the result with a single stream wait.
        graph.rank_normalized = True
        if getattr(graph, "device_output", False):
            _, steps = stats[-1].get()
            value = result
        else:
            counters = pinned_array((2,), np.float64)
            value, blocking = host_result((n,), np.float64)
            stream = cp.cuda.get_current_stream()
            try:
                stats[-1].get(out=counters, stream=stream, blocking=False)
                result.get(out=value, stream=stream, blocking=blocking)
            finally:
                stream.synchronize()
            steps = counters[1]
        graph.rank_stats = dict(rank_sweeps=int(steps), rank_float_steps=0)
        return value


def _partitions(graph, devices):
    """Limit severe gather imbalance using destination quantiles.

    Keep row cuts for moderately skewed inputs and for locality-sensitive
    partitions. Estimate a destination CDF from at most 65,536 arcs. A cut
    change never modifies the graph, the source order or the recurrence.
    """
    width, n = len(devices), graph.n
    if width == 1 or n < 1 << 18 or not graph.compact:
        return tuple(split_rows(n, devices))

    def cuts():
        _, cols, _ = graph.csr()
        uniform = np.arange(width + 1, dtype=np.int64) * n // width
        if len(cols) <= 4 * n:
            return tuple(map(int, uniform))
        sample = np.linspace(0, len(cols) - 1, min(65536, len(cols)), dtype=np.int32)
        dest = np.sort(cols[sample])
        work = np.diff(np.searchsorted(dest, uniform))
        imbalance = work.max() * width / len(dest)
        if imbalance < 1.2:
            return tuple(map(int, uniform))
        # A short shift may absorb a dense strip with little additional
        # vector traffic. For a large shift the halo can overwhelm the
        # gain, so require a more severe imbalance.
        points = [int(dest[i * len(dest) // width]) for i in range(1, width)]
        shift = max(abs(x - uniform[i]) for i, x in enumerate(points, 1))
        if imbalance < 1.6 and shift * width > 0.10 * n:
            return tuple(map(int, uniform))
        # Repeated endpoints in a hub can give several identical quantiles.
        # Leave one nonempty vertex range per participating device.
        parts = [0]
        for i, point in enumerate(points, 1):
            parts.append(max(parts[-1] + 1, min(n - width + i, point)))
        return (*parts, n)

    bounds = graph.host_cache(("rank.cuts", width), cuts, dependency=None)
    return tuple((d, bounds[i], bounds[i + 1]) for i, d in enumerate(devices))


def _stage_indices(graph, devices, transition, tol, projection, *, routes=True):
    """Construct only data dependencies, before allocating any iterates."""
    import cupy as cp

    from ._rank_exchange import prepare_routes

    gpu_weights = transition[3] is None
    partitions = _partitions(graph, devices)
    cuts = {
        d: _source_cut(graph, d, transition, projection, tol) for d, _, _ in partitions
    }
    copies = None
    if gpu_weights:
        from ._transpose import forward_copies

        missing = tuple(
            d
            for d, lo, hi in partitions
            if graph.storage.missing(
                graph.key, graph._weight, (d,), ("rank.byte", lo, hi)
            )
        )
        if len(missing) > 1:
            copies = forward_copies(graph, missing, *graph.csr()[:2])
    elif transition[0] is None and graph.directed and len(transition[1]) >= (8 << 20):
        from ._transpose import forward_copies
        from ._transpose import reciprocal

        # Only a missing, nonsymmetric incoming layout needs a full copy.
        # Reciprocal graphs can upload disjoint row shards instead.
        pending_ids = tuple(
            d
            for d, lo, hi in partitions
            if graph.storage.missing(
                graph.key, None, (d,), ("rank.index", lo, hi, True)
            )
            # An existing grouping is invertible, even if the next
            # request needs ordinary IDs. Do not upload all edges again.
            and graph.storage.missing(graph.key, None, (d,), ("rank.grouped", lo, hi))
        )
        if len(pending_ids) > 1 and not reciprocal(graph, pending_ids[0]):
            copies = forward_copies(graph, pending_ids, *graph.csr()[:2])
    route_masks = prepare_routes(graph, partitions, copies) if routes else {}
    # A row schedule reads back the number of hub tiles. Submit every
    # transpose before that read so the other cards can scatter concurrently.
    indices = {}
    for d, lo, hi in partitions:
        with cp.cuda.Device(d):
            indices[d] = _index(graph, d, transition, lo, hi, copies, cuts[d])
    return partitions, route_masks, indices


def staged(
    graph, devices, transition, alpha, tol, limit, accelerated=False, projection=0
):
    """Exchange only remote slices. Keep both local iterates on each device."""
    import cupy as cp

    n = graph.n
    from . import _rank_delta
    from . import _rank_replay as replay
    from ._rank_exchange import channels
    from ._rank_exchange import publish

    pending = []
    windows = None
    if projection:
        from ._rank_projection import Distributed

        windows = Distributed(n, projection, tol * n)
    gpu_weights = transition[3] is None
    byte_weights = gpu_weights and _rank_costs.compact(
        n, len(transition[1]), devices[0] if len(devices) == 1 else None
    )
    normalized = byte_weights or (graph._weight is None and len(transition[1]) >= n * 6)
    if projection and not normalized:
        # A folded layout has no raw history. Fall back before building
        # windows or transferring any shard.
        return None
    costs = {}
    separate = _separate(n, normalized)
    beta, ratio = 0.0, alpha
    older = {}
    layouts, reordered = {}, {}
    partitions, route_masks, indices = _stage_indices(
        graph, devices, transition, tol, projection, routes=limit > 1
    )
    mass = _rank_costs.initial_mass(graph, transition, indices[partitions[0][0]])
    for d, lo, hi in partitions:
        with cp.cuda.Device(d):
            view, inverse, costs[d] = _view(
                graph, d, transition, lo, hi, indices.pop(d)
            )
            blocks = _shape(hi - lo, len(view[4]), 1536 if normalized else 512)
            stats = cp.empty((blocks, 2), dtype=cp.float64)
            host = pinned_array((1, 2), np.float64)
            raw = None
            if normalized:
                raw = (
                    windows.init(d, hi - lo, n)
                    if windows
                    else cp.empty(hi - lo, dtype=cp.float64)
                )
            previous = cp.empty(hi - lo, dtype=cp.float64) if accelerated else None
            x = _rank_prepare.shard(
                n, hi - lo, raw, previous, view[2] if normalized else None
            )
            if raw is None:
                raw = np.uint64(0)
            older[d] = previous if accelerated else np.uint64(0)
            y = cp.empty_like(x)
            if inverse is not None:
                # Full-vector permutations also read unused halo slots.
                # Those slots must be initialized on both parities.
                y.fill(0.0)
                layouts[d] = inverse
                reordered[d] = cp.empty_like(x)
            args = (*view, raw)
            tail = (np.int32(1), np.float64(0), stats, np.int32(lo), np.int32(hi))
            pending.append(
                (
                    d,
                    lo,
                    hi,
                    blocks,
                    args,
                    tail,
                    stats,
                    host,
                    (x, y),
                    cp.cuda.get_current_stream(),
                )
            )
    # Sparse weighted walks can finish a row pass in less time than
    # repeated cross-stream submissions. On bounded graphs keep the
    # non-peer copies on the captured streams. Larger messages still use
    # asynchronous transfers. Direct peer reads are unaffected.
    short_rows = gpu_weights and not byte_weights and len(transition[1]) < 1 << 23
    capture = (
        not accelerated
        and not windows
        and hasattr(cp.cuda.Stream, "begin_capture")
        and replay.eligible(n, len(pending), alpha, tol, limit, sparse=short_rows)
    )
    if limit == 1:
        # Each shard already has the full initial gather vector.
        outgoing = incoming = {d: () for d in devices}
    else:
        outgoing, incoming = channels(
            graph,
            [
                (d, lo, hi, args[1], vectors)
                for d, lo, hi, _, args, _, _, _, vectors, _ in pending
            ],
            layouts,
            route_masks,
            capture=short_rows and capture,
        )
    del route_masks

    def program(replay):
        kernel = _kernel(
            False,
            graph._weight is None,
            normalized,
            accelerated=accelerated,
            separate=separate,
            replay=replay,
            grouped=bool(layouts),
            byte_weights=byte_weights,
        )
        finish = (
            _kernel(
                False,
                True,
                True,
                accelerated=accelerated,
                finish=True,
                replay=replay,
                projected=bool(windows),
            )
            if separate
            else None
        )
        return kernel, finish

    tiles = _kernel(
        False,
        graph._weight is None,
        normalized,
        True,
        grouped=bool(layouts),
        byte_weights=byte_weights,
    )

    # Captured sweeps reuse the same exports on every launch.
    send = True
    boundary = False

    def submit(part, stream, parity, mass, beta, receive):
        d, lo, hi, blocks, args, tail, stats, host, vectors, _ = part
        x, y = vectors[parity], vectors[1 - parity]
        if receive:
            for path in incoming[d]:
                path.load(x, parity, stream)
        final, extra = finish, ()
        if shifted and offset == 0:
            # Freeze the normalized pivot *after* any halo import.
            cp.copyto(anchors[d], x)
        if use_small:
            source = small[d]
            if shifted:
                cp.subtract(x, anchors[d], out=source)
                final = shifted_finish
                extra = (windows.windows[d].history[1], np.float64(pivot_mass))
            elif d in layouts:
                _rank_locality.gather(x, layouts[d], source)
            else:
                cp.copyto(source, x, casting="unsafe")
            gather, tile = compact_kernels
        else:
            source, gather, tile = x, kernel, tiles
            if d in layouts:
                source = _rank_locality.gather(x, layouts[d], reordered[d])
        if args[8]:
            tile(
                (min(2048, (int(args[8]) + 3) // 4),),
                (128,),
                (*args[:3], args[4], *args[6:9], source, args[9], *costs[d]),
                stream=stream,
            )
        gather(
            (blocks,),
            (128,),
            (
                *args,
                source,
                y,
                np.int32(n),
                np.float64(alpha),
                mass,
                *tail,
                older[d],
                np.float64(beta),
                *costs[d],
            ),
            stream=stream,
        )
        if separate:
            before, after = windows.pair(d, step) if windows else (args[-1], older[d])
            final(
                (blocks,),
                (128,),
                (
                    args[2],
                    args[3],
                    before,
                    x,
                    y,
                    np.int32(n),
                    np.float64(alpha),
                    mass,
                    stats,
                    np.int32(lo),
                    np.int32(hi),
                    after,
                    np.float64(beta),
                    *extra,
                ),
                stream=stream,
            )
        if boundary:
            # Skip sending an iterate which is about to be replaced. The
            # shared coefficients are ready only after all shards finish.
            windows.observe(d)
        elif send:
            for path in outgoing[d]:
                path.export(1 - parity, stream, capture=capture)

    transfers = [path for paths in outgoing.values() for path in paths if path.transfer]
    delta = ()
    small = anchors = shifted_finish = None
    shifted = use_small = False
    offset = -1
    pivot_mass = 0.0
    compact_kernels = None
    preliminary = 0
    certify = windows or accelerated
    result = None
    if certify:
        from ._rank_output import download

        if graph.rank_precision == "auto":
            delta = _rank_delta.install(outgoing, pending)
            if windows and delta and separate and not gpu_weights:
                shift = _rank_delta.use_shifts(devices, n, tol * n)
                scratch = None
                if shift or tol * n >= 1.0e-7:
                    scratch = _rank_delta.compact_inputs(
                        pending, incoming, n, shifted=shift
                    )
                if scratch is not None:
                    small, anchors = scratch
                    del scratch
                    shifted = shift
                    if shifted:
                        shifted_finish = _kernel(
                            False, True, True, finish=True, projected=True, shifted=True
                        )
                    compact_kernels = tuple(
                        _kernel(
                            False,
                            True,
                            True,
                            tile,
                            separate=True,
                            compact_gather=True,
                            grouped=bool(layouts),
                        )
                        for tile in (False, True)
                    )
    # The final speculative exchange may still be pending at convergence.
    # Drain every copy stream before releasing the arrays on any exit.
    from contextlib import ExitStack

    with ExitStack() as cleanup:
        for path in transfers:
            transfer = path.transfer
            cleanup.callback(transfer.close)
            # Fence the allocating stream after all codec allocations and
            # halo fills, before the first sweep overlaps these copies.
            with cp.cuda.Device(transfer.dest):
                transfer.copy.wait_event(cp.cuda.get_current_stream().record())
        step = None
        if capture and not transfers:
            kernel, finish = program(True)
            total = _kernel(False, True, False, total=True)
            programs = (
                kernel,
                finish,
                total,
                tiles if any(part[4][8] for part in pending) else None,
            )
            step = replay.execute(
                pending,
                incoming,
                outgoing,
                submit,
                programs,
                total,
                mass,
                tol * n,
                limit,
            )
        if step is None:
            # Eager exports count immediately, including after failed capture.
            capture = False
            from ._rank_exchange import _mapped
            from ._rank_exchange import _send
            from ._rank_output import _drain

            # Only two doubles cross to the CPU. A mapped destination is
            # specific to one card. Keep each pinned slot alive even when
            # a later card fails to launch before the usual synchronization.
            total = _kernel(False, True, False, total=True)
            slots = {}
            for d, _, _, blocks, _, _, stats, host, _, stream in pending:
                cleanup.callback(_drain, d, stream)
                with cp.cuda.Device(d):
                    alias = _mapped(host, alignment=16)
                    slots[d] = (
                        stats,
                        np.int32(blocks),
                        stats if alias is None else alias,
                    )
            kernel, finish = program(False)
            threshold = tol * n * (1.0 - alpha if accelerated else 1.0)
            error = float("inf")
            advance = None
            if graph.preload_weights:
                from ._rank_overlap import overlap

                advance = cleanup.enter_context(overlap(graph, pending[0][0]))
            for step in range(limit):
                # The last speculative FP64 copy is typically the most
                # expensive message. Near convergence, check the residual
                # first, then only send the vector if another step needs it.
                if shifted:
                    offset = windows.offset(step)
                    if offset == 0:
                        pivot_mass = mass
                use_small = small is not None and (not shifted or offset > 0)
                more = step + 1 < limit
                boundary = more and windows and windows.boundary(step)
                defer = bool(
                    certify
                    and step
                    and error < 1.6 * threshold
                    and not boundary
                    and small is None
                    and not any(path.delta.packed[step & 1] for path in delta)
                )
                send = more and not boundary and not defer
                for part in pending:
                    d, _, _, _, _, _, stats, host, _, stream = part
                    with cp.cuda.Device(d):
                        submit(part, stream, step & 1, np.float64(mass), beta, step > 0)
                        total((1,), (128,), slots[d], stream=stream)
                        if slots[d][2] is stats:
                            _send(stats[0], host[0], stream)
                if send:
                    for path in transfers:
                        path.transfer.submit((step + 1) & 1, path.delta)
                if advance is not None:
                    advance()
                error = mass = 0.0
                for d, _, _, _, _, _, _, host, _, stream in pending:
                    with cp.cuda.Device(d):
                        stream.synchronize()
                    residual, leak = host[0]
                    error += residual
                    mass += leak
                precise = not delta or _rank_delta.precision(
                    delta,
                    step,
                    error,
                    (2 * threshold if accelerated else threshold),
                    limit,
                )
                if use_small:
                    preliminary += 1
                    precise = False
                if shifted:
                    if error < 1.5 * threshold or step + 3 >= limit:
                        small = anchors = None
                        shifted = False
                elif use_small and (
                    error < max(2 * threshold, 6.0e-7)
                    or preliminary >= min(64, limit // 2)
                ):
                    small = None
                if precise and error < threshold:
                    if not certify:
                        break
                    result = download(
                        graph,
                        [
                            (
                                d,
                                lo,
                                older[d] if accelerated else windows.pair(d, step)[1],
                            )
                            for d, lo, *_ in pending
                        ],
                        alpha,
                        error,
                        tol * n,
                        previous=accelerated,
                    )
                    if result is not None:
                        if windows:
                            windows.restart.finish(
                                graph, len(pending), alpha, tol * n, limit, projection
                            )
                        break
                if not more:
                    continue
                if windows:
                    if not np.isfinite(error):
                        break
                    mass = windows.mix(pending, step, mass)
                if boundary or defer:
                    # A declined mix copied local history only. Host slots
                    # still need publishing, but peer reads are already safe.
                    publish(
                        pending,
                        outgoing,
                        incoming,
                        (step + 1) & 1,
                        restart=boundary and windows.restart.enabled,
                    )
                if accelerated:
                    following = alpha / (2.0 - alpha * ratio)
                    beta, ratio = ratio * following, following
    graph.rank_stats = _rank_delta.summary(outgoing, step + 1)
    if certify:
        graph.rank_stats["rank_float_steps"] = preliminary
        return result
    if n >= 1 << 18 or getattr(graph, "device_output", False):
        from ._rank_output import download

        answers = [
            (d, lo, args[-1] if normalized else vectors[(step + 1) & 1][lo:hi])
            for d, lo, hi, _, args, _, _, _, vectors, _ in pending
        ]
        return download(graph, answers)
    result, blocking = host_result((n,), np.float64)
    try:
        for d, lo, hi, _, args, _, _, _, vectors, stream in pending:
            with cp.cuda.Device(d):
                answer = args[-1] if normalized else vectors[(step + 1) & 1][lo:hi]
                answer.get(out=result[lo:hi], stream=stream, blocking=blocking)
    finally:
        drain((d, stream) for d, *_, stream in pending)
    return result
