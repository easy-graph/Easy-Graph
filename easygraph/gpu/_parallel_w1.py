"""Schedule independent W1 readers of the same compact host snapshot."""

from time import perf_counter


_MIN_VERTICES = 1 << 24


def _sparse_paths(profile):
    # The extra device must repay a second layout. Use a size floor
    # and a sample of shortest paths to screen for slow traversals.
    # Uniform-degree undirected graphs already start near stationary
    # rank, so there may be little work to overlap.
    # This rule is specific to the automatic repeated W1 path.
    return (
        not profile.directed
        and profile.nodes >= _MIN_VERTICES
        and 1.5 <= profile.mean_degree <= 4.0
        and 0.0 < profile.degree_cv <= 1.0
        and profile.max_degree <= 256
        # A square lattice has about 2*d*d vertices in a radius d.
        # One of two searches has half the edge inspection budget.
        and profile.diameter_lower_bound >= 12
        and 4 * profile.mean_degree * profile.diameter_lower_bound**2
        >= profile.sampled_arcs
    )


def _pair(inventory, need, *, offline=False):
    if not inventory.cupy:
        return None
    candidates = [
        d
        for d in inventory.devices
        if d.supported
        and d.free_bytes is not None
        and d.free_bytes >= need
        and d.name
        and d.capability
        and d.sm_count
        and (d.idle is True or (d.context_active and d.compute_processes == 1))
    ]
    # Compare two independent queues only on matched PCIe endpoints.
    # A peer route may favor a partitioned rank solve instead.
    paths = {
        frozenset((link.source, link.target))
        for link in inventory.links
        if link.peer is False and not link.nvlinks and not link.switch_ports
    }
    pairs = []
    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            if (
                a.name == b.name
                and a.capability == b.capability
                and a.sm_count == b.sm_count
                and a.id != b.id
                and (offline or (a.uuid and b.uuid and a.uuid != b.uuid))
                and frozenset((a.id, b.id)) in paths
            ):
                pairs.append((-min(a.free_bytes, b.free_bytes), a.id, b.id))
    return min(pairs)[1:] if pairs else None


def _default_context(devices):
    # CuPy stream selections and using_allocator() overrides are thread
    # local. Leave those requests on the caller. A dry run must not import
    # CuPy or create any CUDA context just to examine a stream selection.
    import sys

    cp = sys.modules.get("cupy")
    if cp is None:
        return True
    try:
        return cp.cuda.get_allocator() == cp.get_default_memory_pool().malloc and all(
            cp.cuda.get_current_stream(device_id=d).ptr == 0 for d in devices
        )
    except (AttributeError, TypeError, OSError, RuntimeError):
        return False


def _account(left, right):
    # These are independent caches on disjoint devices. Each counter can
    # be added once. Dictionary entries retain their original ordinal.
    merged = {}
    for key in sorted(left.keys() | right.keys()):
        value = left.get(key, 0)
        if key in ("per_device_limit", "retention"):
            merged[key] = left.get(key, right.get(key))
        elif key == "allocation_summary":
            from ._allocation_report import MemoryReport
            from ._allocation_report import _from_cache

            # Each branch is measured just before its own scope closes.
            # Keep the original logical IDs, even in a reversed placement.
            a, b = _from_cache(left), _from_cache(right)
            devices = tuple(sorted(a.devices + b.devices, key=lambda r: r.device))
            if all(d.allocations is not None for d in devices):
                merged[key] = MemoryReport("cooperative", True, devices).to_dict()
        elif key in ("automatic_limits", "device_bytes"):
            merged[key] = {**left.get(key, {}), **right.get(key, {})}
        else:
            merged[key] = value + right.get(key, 0)
    return merged


def _run(room, graph, jobs, cycles, source, weight, precision, start):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from dataclasses import replace

    import cupy as cp

    from . import _cooperative as engine
    from ._pipeline import Run
    from ._pipeline import run

    version = graph._mutation_generation
    rank = room.steps[0].devices
    paths = room.steps[1].devices

    def submit(devices, work):
        with cp.cuda.Device(devices[0]):
            return run(
                graph,
                [(job[2], job[4]) for job in work],
                source=source,
                weight=weight,
                devices=devices,
                cycles=cycles,
                rank_precision=precision,
                output="array",
                keep="all",
                retention="demand",
            )

    context = copy_context()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eggpu-rank") as worker:
        pending = worker.submit(context.run, submit, rank, jobs[:1])
        paths_result = submit(paths, jobs[1:])
        rank_result = pending.result()
    if version != graph._mutation_generation:
        raise RuntimeError("Graph changed during W1 execution")
    ordered = []
    for cycle in range(cycles):
        steps = (
            rank_result.steps[cycle],
            *paths_result.steps[3 * cycle : 3 * cycle + 3],
        )
        for item, predicted in zip(steps, room.steps):
            if item.devices == predicted.devices and item.backend == "cooperative":
                item = replace(item, placement="automatic", reason=predicted.reason)
            ordered.append(item)
    cache = _account(rank_result.cache, paths_result.cache)
    cache.update(independent_queues=(rank[0], paths[0]))
    # The caller's last logical request was SSSP. The worker's context and
    # any device it selected have already been restored at this point.
    last = engine.last_execution()
    if last and last.get("backend") == "cooperative":
        engine._last.set(
            dict(
                last,
                placement="automatic",
                reason=ordered[-1].reason,
                plan_basis="workflow",
            )
        )
    return Run(tuple(ordered), (perf_counter() - start) * 1000, cache)


def try_w1(
    engine,
    graph,
    jobs,
    cycles,
    source,
    weight,
    precision,
    dry_run,
    start,
    *,
    offline=None,
):
    from ._compact import CSRGraph

    if (
        type(graph) is not CSRGraph
        or graph.is_directed()
        or len(graph) < _MIN_VERTICES
        or len(graph._col) > 4 * len(graph)
        or (offline is not None and not dry_run)
        or (
            offline is None
            and (
                engine.is_gpu_suspended()
                or engine.cuda_devices_hidden()
                or engine._reservation.get() is not None
                or engine._routes.get() is not None
            )
        )
    ):
        return None
    from ._planner import _memory
    from ._planner import _weighted
    from ._planner import graph_profile

    profile = graph_profile(graph)
    if not _sparse_paths(profile):
        return None
    sizes = [
        _memory(profile, op, 1, _weighted(profile, op, options))
        for _, _, op, _, options in jobs
    ]
    # Do not compete for a second card where free memory is marginal.
    inventory = engine.mygpu() if offline is None else offline
    devices = _pair(
        inventory, max(1 << 30, 2 * max(sizes)), offline=offline is not None
    )
    if not devices or (offline is None and not _default_context(devices)):
        return None
    from ._tuning import _lookup

    # A measured placement is specific to the graph, operation, source,
    # output form and GPUs. Let the regular planner apply any exact match.
    if offline is None and any(
        _lookup(graph, op, kw, True, inventory) for _, _, op, _, kw in jobs
    ):
        return None
    from ._preview import PlannedStep
    from ._preview import WorkflowPlan
    from ._preview import _array_size

    steps = tuple(
        PlannedStep(
            op,
            0,
            (devices[int(i != 0)],),
            sizes[i],
            "Independent PageRank and traversal queues for long sparse paths",
            _array_size(op, len(graph), options),
        )
        for i, (_, _, op, _, options) in enumerate(jobs)
    )
    if weight is None or not graph._nonunit:
        from dataclasses import replace

        steps = (
            *steps[:-1],
            replace(
                steps[-1],
                memory_per_device=steps[-2].memory_per_device,
                reason="Can share the preceding BFS traversal on unit costs",
            ),
        )
    plan = WorkflowPlan(
        steps,
        cycles,
        None,
        cycles * sum(s.array_bytes for s in steps),
        (),
        offline=offline is not None,
    )
    with engine.rank_policy(precision):
        if dry_run:
            return plan
        return _run(plan, graph, jobs, cycles, source, weight, precision, start)
