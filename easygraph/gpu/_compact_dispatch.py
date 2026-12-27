"""Keep CUDA compilation and borrowed-input adapters off unrelated paths."""

import os
import sys


def is_upload(graph):
    """Only a direct CSR request can use borrowed columns."""
    if not getattr(type(graph), "_compact_csr", False):
        return False
    from ._compact import CSRGraph

    if type(graph) is CSRGraph:
        return False
    from ._upload import _Upload

    return type(graph) is _Upload


def large_snapshot(graph):
    """Select device validation for a large one-shot request."""
    return len(graph) >= 1 << 19 or len(graph._col) >= 1 << 23


def short_sequence(active, graph, jobs, cycles):
    """One new scope, with at most eight operations on the same CSR."""
    return (
        active is not None
        and active.count in (None, 1)
        and len(active.requested or ()) <= 1
        and len(jobs) > 1
        and cycles * len(jobs) <= 8
        and large_snapshot(graph)
        and all(
            job is not None and job[2] in ("bfs", "sssp", "dijkstra", "pr", "wcc")
            for job in jobs
        )
    )


def single_request(active, outer, graph, jobs, cycles, consumer, changes, paired):
    """One call that can release the entire device layout when it returns."""
    return (
        active is not outer
        and getattr(graph, "_compact_csr", False)
        and (
            cycles == len(jobs) == 1
            or (
                consumer is None
                and changes is None
                and not paired
                and short_sequence(active, graph, jobs, cycles)
            )
        )
    )


def _retain_large(graph, jobs):
    """Use the single-device path only where both startup and reuse benefit."""
    n, arcs = len(graph), len(graph._col)
    if not jobs or any(job is None for job in jobs):
        return False
    ops = {job[2] for job in jobs}
    # Below 16 MiB a path result cannot use the private transfer slot.
    # The general solver is preferable on sparse weighted frontiers and
    # on directed PageRank with a projected iteration.
    if ops == {"pr"}:
        return n >= 1 << 21 and arcs < 8 * n and not graph.is_directed()
    return (
        (n >= 1 << 22 or ("bfs" not in ops and n >= 1 << 21))
        and arcs <= 128 * n
        and (ops == {"bfs"} or (arcs >= 4 * n and ops <= {"bfs", "dijkstra", "sssp"}))
    )


def snapshot_storage(active, graph, single_use, jobs):
    """Return (device snapshot, transient), or None for the general engine."""
    pair = len(active.requested or ()) == 2 or active.count == 2
    if not pair and len(graph) <= 1 << 18 and len(graph._col) <= 1 << 21:
        return False, False
    if not 0 < len(graph._col) <= 2**31 - 257:
        return None
    transient = pair or large_snapshot(graph)
    if pair and not single_use:
        # Only keep complete path replicas for explicitly selected cards.
        # Borrowed inputs and automatic placements retain their own lifetimes.
        if (
            not active.requested
            or is_upload(graph)
            or not jobs
            or any(
                job is None or job[2] not in ("bfs", "sssp", "dijkstra") for job in jobs
            )
        ):
            return None
        return True, False
    if transient and not single_use:
        if not _retain_large(graph, jobs):
            return None
        transient = False
    return True, transient


def eligible(engine, active, *, allow_pair=False):
    """Enforce the same allocator, process and placement rules on both inputs."""
    return (
        active is not None
        and active.pool is None
        and (active.count in (None, 1) or (allow_pair and active.count == 2))
        and len(active.requested or ()) <= (2 if allow_pair else 1)
        and active.budget is None
        and active.cache.per_device_limit is None
        and active.cache.policy == "demand"
        and "cupy" not in sys.modules
        and not engine.cuda_devices_hidden()
        and not engine.is_gpu_suspended()
        and active.pid == os.getpid()
    )


def select(engine, active, graph, jobs, dense=True, *, single_use=False, paired=()):
    pair = active is not None and len(active.requested or ()) == 2
    if not eligible(engine, active, allow_pair=single_use or pair):
        return None
    if not (0 < len(graph) <= 1 << 27):
        return None
    from ._prepared_graph import _native

    native = _native()
    build = getattr(native, "_CompactWorkflow", None)
    if build is None:
        return None
    from ._compact_workflow import _select

    return _select(
        engine,
        active,
        graph,
        jobs,
        dense,
        native,
        build,
        single_use=single_use,
        paired=paired,
    )
