"""Prepare reusable GPU inputs without executing a graph query."""

import os

from dataclasses import dataclass
from time import perf_counter
from typing import Tuple


@dataclass(frozen=True)
class PreloadReport:
    """Requested layouts and the portion still held by the active cache.

    The device list is per step, in sequence order. Retained bytes refer
    to distinct physical allocations touched by this preparation. They
    include cache hits and exclude any scratch or caller-owned arrays.
    """

    operations: Tuple[str, ...]
    devices: Tuple[Tuple[int, ...], ...]
    elapsed_ms: float
    retained_bytes: int
    views: int


def _paths(g, devices, weight):
    import cupy as cp

    from . import _buckets
    from . import _frontier

    rows, cols, costs = g.csr(weight)
    dtype, bounds = _frontier._format(g, weight)
    if dtype is None:
        raise ValueError("Path preload requires finite nonnegative weights")
    delta = _buckets.width(g, weight, rows, costs)
    packed = (
        not delta
        and bounds is not None
        and bounds[1] - bounds[0] <= 15
        and g.storage.per_device_limit is not None
    )
    storage = "u1" if bounds is not None else dtype
    bias = bounds[0] if packed else 0
    copies, key, upload, patch = _frontier._stage_arrays(
        g, devices, rows, cols, costs, weight, storage, packed, bias
    )
    for d in devices:
        with cp.cuda.Device(d):
            _frontier.forward(g, d, topology=(rows, cols), copies=copies)
            if weight is not None:
                g.device_cache(d, key, upload, dependency=weight, patch=patch)


def _ranks(g, devices, weight, kw):
    import cupy as cp

    from easygraph.analysis import _iteration_policy

    from . import _resident_rank as rank
    from ._cooperative_cuda import split_rows
    from ._cooperative_metrics import _transition

    alpha = kw.get("alpha", 0.85)
    limit, tol, lazy = _iteration_policy(g.n, alpha, kw.get("max_iter"), kw.get("tol"))
    if lazy:
        raise ValueError("Preload supports ordinary PageRank transitions")
    transition = _transition(g, weight, False)
    active = tuple(d for d, _, _ in split_rows(g.n, devices))
    # The first resident incoming view fixes the coordinate system of its
    # sources. Staging plain IDs here would disable hot-source grouping for
    # every later multiply, including after the first query has completed.
    projection = 0
    if (
        active
        and g.directed
        and g.n >= 1 << 20
        and g.rank_precision == "auto"
        and transition[3] is not None
        and not rank._accelerate(g, active[0], transition, alpha, tol, limit)
    ):
        from ._cooperative_rank import _projection_steps

        projection = _projection_steps(g, active, transition, alpha, tol, limit)
    if len(active) == 1:
        d = active[0]
        with cp.cuda.Device(d):
            cut = rank._source_cut(g, d, transition, projection, tol)
            data = rank._index(g, d, transition, 0, g.n, cut=cut)
            rank._view(g, d, transition, 0, g.n, data)
        return
    if transition[0] is None:
        from ._transpose import prepare_forward

        prepare_forward(g, active)
    parts, _, data = rank._stage_indices(
        g, active, transition, tol, projection, routes=False
    )
    for d, lo, hi in parts:
        with cp.cuda.Device(d):
            rank._view(g, d, transition, lo, hi, data.pop(d))


def _columns(g, devices, op, kw):
    if op == "pr":
        _ranks(g, devices, g._weight, kw)
    elif op == "wcc":
        from ._components import prepare

        prepare(g, devices)
    else:
        _paths(g, devices, g._weight)


def _stage(engine, active, state, jobs, arrays, seen):
    from ._compact_workflow import select
    from ._prepared_graph import RequestGraph

    original = state.original
    compiled = select(engine, active, original, jobs, arrays)
    if compiled is not None:
        with active.cache.request(record=False) as held:
            compiled._obtain_layout()
            seen.update(held)
        return tuple(compiled.devices for _ in jobs)

    with engine._guard:
        if not active.probe():
            raise RuntimeError("No compatible CUDA device for preloading")
    import cupy as cp

    forward = any(job[2] != "pr" for job in jobs)
    assignments = []
    for _, _, op, _, kw in jobs:
        with engine._guard:
            devices, _ = active.choose(state, op, kw)
            if not devices or not active.compatible(devices):
                raise RuntimeError("No compatible GPU placement for " + op)
        devices = tuple(devices)
        weight = kw.get("weight")
        if state.compact:
            weight = engine._compact_column(original, op, weight)
        request = RequestGraph(state, weight)
        request.array_output = arrays
        if op == "pr":
            request.rank_precision = engine._rank_precision.get()
        request.reuse_forward = forward
        with active.cache.request(record=False) as held:
            _columns(request, devices, op, kw)
            for d in devices:
                with cp.cuda.Device(d):
                    cp.cuda.get_current_stream().synchronize()
            seen.update(held)
        assignments.append(devices)
    return tuple(assignments)


def preload(G, sequence="w1", *, source=None, weight="weight", output=None):
    """Prepare inputs in the current GPU scope without running the algorithms.

    Use inside eg.gpu.use() or after eg.gpu.enable(). Keep the same graph
    object and scope for subsequent queries. The four W1 operations and
    Dijkstra are supported, individually or as a read-only sequence.
    The default source for input planning is the first node. A normal path
    query must still specify its own source.

    GPU cache budgets still apply. Placement can change between requests.
    No results are computed or kept, and no graph storage is pinned.
    A compact WCC may first read only endpoint pairs. If the query cannot
    prove connectivity with them, it then prepares the remaining rows.

    Example

        with eg.gpu.use(devices=(0,)):
            report = eg.gpu.preload(G, "pr")
            scores = eg.pagerank(G)
    """
    from . import _cooperative as engine
    from ._operations import array_mode
    from ._pipeline import _compile
    from ._pipeline import _expand

    start = perf_counter()
    if (
        not hasattr(G, "_mutation_generation")
        or getattr(G, "cflag", False)
        or G.is_multigraph()
    ):
        raise TypeError("Preload expects a simple EasyGraph or CSR graph")
    if not len(G):
        raise ValueError("Preload expects a nonempty graph")
    if output is None:
        output = "array" if getattr(G, "_compact_csr", False) else "python"
    arrays = array_mode(output)
    if arrays == "cupy":
        raise ValueError("Use array or python output for preload")
    name, steps, _ = _expand((G,), sequence, 1)
    if name == "q3":
        raise ValueError("Preload accepts read-only sequences")
    if source is None:
        source = next(iter(G))
    jobs = _compile((G,), steps, name, weight, (source,), output)
    operations = tuple(j[2] for j in jobs)
    if set(operations) - {"bfs", "sssp", "dijkstra", "wcc", "pr"}:
        raise ValueError("Preload expects BFS, SSSP, Dijkstra, WCC or PageRank")
    if any(
        j[4].get("n_workers") is not None
        or not isinstance(j[4].get("weight"), (str, type(None)))
        for j in jobs
    ):
        raise ValueError("Preload needs named weights without CPU workers")
    active = engine.current()
    if active is None:
        raise RuntimeError("Open an eg.gpu.use() scope or call eg.gpu.enable() first")
    if (
        active.pid != os.getpid()
        or engine.cuda_devices_hidden()
        or engine.is_gpu_suspended()
    ):
        raise RuntimeError("No active GPU scope in this process")
    state = active.state(G)
    seen = set()
    with state.lock:
        state.refresh()
        generation = state.generation
        token = engine._array_output.set(arrays)
        try:
            devices = _stage(engine, active, state, jobs, arrays, seen)
        finally:
            engine._array_output.reset(token)
        if G._mutation_generation != generation or state.generation != generation:
            raise RuntimeError("Graph changed during GPU preload")
        live = {}
        with active.cache.lock:
            retained = {key for key in seen if key in active.cache.entries}
            for key in retained:
                live.update(active.cache.entries[key][1])
    size = sum(live.values())
    end = perf_counter()
    return PreloadReport(operations, devices, (end - start) * 1e3, size, len(retained))
