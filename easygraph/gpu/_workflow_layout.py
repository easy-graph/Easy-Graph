"""Plan the known W2/W3 graph visits without reordering any requests."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace
from itertools import product
from math import fsum
from time import perf_counter

from . import _cooperative as engine
from ._planner import _rank
from ._planner import graph_profile
from ._tuning import _lookup


_PREFETCH_BYTES = 32 << 20
_MIN_PACK = 8 << 20


def _elapsed(ids, order):
    """Relative time on each device, honoring the host's submission order."""
    ready = {}
    now = 0.0
    for item in order:
        if item is None:
            now = max(ready.values(), default=now)
            continue
        slot, scores = item
        device = ids[slot]
        now = max(now, ready.get(device, 0.0))
        ready[device] = now + scores[device]
    return max(ready.values(), default=0.0)


def _fit(sizes, choices, limit, free, scratch, order=(), budgets=None):
    """Find a complete assignment on at most three graphs and eight cards.

    Candidate scores already exclude busy, slow or undersized devices.
    Prefer fewer cards within ten percent of the best modeled completion.
    """
    feasible = []
    for ids in product(*(list(row)[:8] for row in choices)):
        loads = Counter()
        for device, amount in zip(ids, sizes):
            loads[device] += amount
        peak = max(loads.values())
        # Each card runs at most one path at a time, even with overlap.
        # Leave room for the largest extra workspace on that GPU.
        if budgets and any(loads[d] > budgets[d] for d in loads):
            continue
        if peak <= limit and all(
            loads[d] + temporary <= free[d] for d, temporary in zip(ids, scratch)
        ):
            cost = fsum(row[d] for row, d in zip(choices, ids))
            feasible.append((len(loads), _elapsed(ids, order), cost, peak, ids))
    if not feasible:
        return ()
    cutoff = min(f[1] for f in feasible) * 1.10
    return min(f for f in feasible if f[1] <= cutoff)[-1]


def _sizes(graphs, jobs, changes):
    def aligned(size):
        return ((size + 511) // 512) * 512

    weighted = {
        j[0] for j in jobs if j and j[2] == "sssp" and j[4].get("weight") is not None
    }
    result = []
    for i, g in enumerate(graphs):
        n, m = len(g), len(g._col)
        cost = 0
        if i in weighted:
            cost = g._future_weight_bytes(changes if not i else None) * m
            if (
                (i or not changes or not any(len(v) for _, v in changes))
                and g._range
                and g._range[1] - g._range[0] <= 15
                and (n < 65536 or m > 5 * n or (g._summary and g._summary[0] > 256))
            ):
                # Outside the two-window route the byte column can be packed.
                cost = (m + 1) // 2
        result.append(aligned(4 * (n + 1)) + aligned(4 * m) + aligned(cost))
    return result


def compression(config, graphs, jobs, changes):
    """Fit recurrent traversal views inside an otherwise insufficient budget.

    Leave already feasible workflows and multi-card AUTO placement alone.
    Prioritize large savings and layouts that need fewer reconstructions.
    """
    limit = config.cache.per_device_limit
    if (
        config.budget == 0
        or limit == 0
        or (limit is None and config.budget is None)
        or len(set(map(id, graphs))) != len(graphs)
        or any(not getattr(g, "_compact_csr", False) for g in graphs)
        or all(len(g._col) < _MIN_PACK for g in graphs)
    ):
        return ()
    with engine._guard:
        devices = config.probe()
        if not devices or (
            len(devices) > 1 and config.requested is None and not config.count
        ):
            return ()
    if config.budget is not None:
        budget = config.budget // (config.count or len(devices))
        limit = min(limit, budget) if limit is not None else budget
    needed = sum(_sizes(graphs, jobs, changes)) - limit
    if needed <= 0:
        return ()
    from ._packed_csr import saved_bytes

    reads = Counter(job[0] for job in jobs if job)
    options = []
    for slot, g in enumerate(graphs):
        if len(g._col) < _MIN_PACK:
            continue
        savings = saved_bytes(g._col)
        if savings >= g._col.nbytes // 8:
            options.append((savings / reads[slot], savings, slot))
    pack = []
    for _, savings, slot in sorted(options, reverse=True):
        pack.append(id(graphs[slot]))
        needed -= savings
        if needed <= -limit // 32:
            break
    return tuple(pack)


def can_overlap(graphs, dense):
    return (
        dense
        and len(set(map(id, graphs))) == len(graphs)
        and all(getattr(g, "_compact_csr", False) and len(g) >= 1 << 16 for g in graphs)
    )


def _updated_profile(profile, graph, changes):
    """Cover every CSR update round using only the resolved writes."""
    from ._compact import _nonunit_count

    width = graph._future_weight_bytes(changes)
    # The first write to an implicit column materializes ones before patching.
    unit = (
        width > 0
        and not graph._nonunit
        and not any(_nonunit_count(values) for _, values in changes)
    )
    return replace(profile, weight_bytes=width, unit_weights=unit)


def _assignment(config, graphs, jobs, changes, dense, inventory=None, *, fuse=True):
    limit = config.cache.per_device_limit
    model = (
        fuse
        and can_overlap(graphs, dense)
        and all(g._col.nbytes >= _PREFETCH_BYTES for g in graphs)
    )
    if (
        (not limit and not model)
        or config.count
        or config.requested is not None
        or config.cache.entries
        or len(set(map(id, graphs))) != len(graphs)
        or any(not getattr(g, "_compact_csr", False) for g in graphs)
    ):
        return ()
    sizes = _sizes(graphs, jobs, changes)
    automatic = limit is None and config.budget is None
    if limit is None:
        limit = sum(sizes)
    if max(sizes) > limit or (config.budget is not None and sum(sizes) > config.budget):
        return ()
    if inventory is None:
        visible = config.probe()
        if len(visible) < 2 or sum(sizes) > limit * len(visible):
            return ()
        if config.inventory_due():
            config.record_inventory(engine.mygpu())
        inv = config.inventory
    else:
        # A dry run uses one passive snapshot. Do not start CUDA contexts,
        # update the live dispatcher's inventory or check kernels.
        inv = inventory
        visible = tuple(d.id for d in inv.devices if d.id not in config.rejected)
    allowed = tuple(
        d.id
        for d in inv.devices
        if d.id in visible
        and (d.idle is True or (d.context_active and d.compute_processes == 1))
    )
    if len(allowed) < 2:
        return ()
    free = {
        d.id: d.free_bytes if d.free_bytes is not None else d.total_bytes
        for d in inv.devices
    }
    budgets = (
        {d: free[d] // 4 for d in allowed if free.get(d) is not None}
        if automatic
        else None
    )
    if automatic and len(budgets) != len(allowed):
        return ()
    choices = [None] * len(graphs)
    times = {}
    scratch = [0] * len(graphs)
    profiles = [graph_profile(g) for g in graphs]
    if changes:
        profiles[0] = _updated_profile(profiles[0], graphs[0], changes)
    seen = set()
    for job in jobs:
        if not job or (job[0], job[2]) in seen:
            continue
        slot, g, op, _, params = job
        seen.add((slot, op))
        if getattr(inv, "telemetry", None) != "snapshot" and _lookup(
            g, op, params, dense, inv
        ):
            return ()
        plan = _rank(profiles[slot], op, params, inv, allowed=allowed, dense=dense)
        if not plan.candidates or plan.count != 1:
            return ()
        best = plan.candidates[0]
        minimum = best.score
        scratch[slot] = max(scratch[slot], best.memory_per_device - sizes[slot])
        near = {
            c.devices[0]: c.score / max(1.0e-12, minimum)
            for c in plan.candidates
            if len(c.devices) == 1 and c.score <= 1.10 * minimum
        }
        if model:
            times[slot, op] = {
                c.devices[0]: c.score
                for c in plan.candidates
                if len(c.devices) == 1 and c.devices[0] in near
            }
        prev = choices[slot]
        choices[slot] = (
            near
            if prev is None
            else {d: s + near[d] for d, s in prev.items() if d in near}
        )
    order = ()
    if model:
        order = tuple(None if j is None else (j[0], times[j[0], j[2]]) for j in jobs)
    return _fit(sizes, choices, limit, free, scratch, order, budgets)


def _prefetch(config, graphs, ids):
    """Upload only immutable topology. W2's mutable weights stay on demand."""
    import cupy as cp

    from ._cooperative_cuda import stage_columns
    from ._transpose import forward

    slots = [i for i, g in enumerate(graphs) if g._col.nbytes >= _PREFETCH_BYTES]
    if not slots or perf_counter() - config.updated > 3:
        return ()
    # Copy rows and columns over the selected cards' streams in one pass.
    # No background thread calls the driver while a cooperative kernel launches.
    try:
        views = stage_columns(
            tuple(
                (values, (ids[i],))
                for i in slots
                for values in (graphs[i]._row, graphs[i]._col)
            ),
            "i4",
        )
    except (MemoryError, cp.cuda.memory.OutOfMemoryError):
        return ()
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status != 2:
            raise
        return ()
    for j, i in enumerate(slots):
        device = ids[i]
        state = config.state(graphs[i])
        data = (views[2 * j][device], views[2 * j + 1][device])
        with state.lock, cp.cuda.Device(device):
            forward(engine.RequestGraph(state, None), device, copies={device: data})
    return tuple(i for i in slots if i)


@dataclass(frozen=True)
class _Schedule:
    ids: tuple
    ready: tuple
    preparation_ms: float


@contextmanager
def layout(config, graphs, jobs, changes, dense, fresh, *, fuse=True):
    """Prefer feasible complete placements. Explicit selections always win."""
    with engine._guard:
        ids = _assignment(config, graphs, jobs, changes, dense, fuse=fuse)
        if ids and config.budget is None and config.cache.per_device_limit is not None:
            config.cache.capacity = config.cache.per_device_limit * len(config.devices)
            config.sized = True
        # Never prepare views speculatively on a shared dispatcher.
        eligible = (
            fresh
            and len(set(ids)) > 1
            and any(g._col.nbytes >= _PREFETCH_BYTES for g in graphs[1:])
            and config.compatible(tuple(dict.fromkeys(ids)))
        )
    if not ids:
        yield None
        return
    started = perf_counter()
    ready = _prefetch(config, graphs, ids) if eligible else ()
    elapsed = (perf_counter() - started) * 1000 if eligible else 0.0
    token = engine._routes.set(dict(zip(map(id, graphs), ids)))
    try:
        yield _Schedule(ids, ready, elapsed)
    finally:
        engine._routes.reset(token)
