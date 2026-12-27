"""Share a full traversal across adjacent unit-cost path requests."""

import os
import sys

from time import perf_counter

import numpy as np


def opportunities(jobs, *, dynamic=False):
    """Match graph, source and options. Recheck costs at execution time."""
    from ._compact import CSRGraph
    from ._compact_dispatch import is_upload

    pairs = {}
    for j in range(len(jobs) - 1):
        left, right = jobs[j : j + 2]
        if left is None or right is None or left[2] != "bfs":
            continue
        op = right[2]
        if (
            op not in ("sssp", "dijkstra", "bellman_ford")
            or left[0] != right[0]
            or left[1] is not right[1]
        ):
            continue
        a, b = left[4], right[4]
        key = "source" if op == "dijkstra" else "sources"
        if set(a) != {"source"} or set(b) != {key, "weight"}:
            continue
        sources = (b[key],) if key == "source" else b[key]
        if len(sources) != 1:
            continue
        x, y = sources[0], a["source"]
        if not (
            (type(x) is int or isinstance(x, np.integer))
            and (type(y) is int or isinstance(y, np.integer))
            and int(x) == int(y)
        ):
            continue
        weight = b["weight"]
        if weight is not None and (type(weight) is not str or weight != "weight"):
            continue
        graph = left[1]
        if type(graph) is not CSRGraph:
            if not is_upload(graph):
                continue
            # Borrowed byte columns have no unit-cost certificate. An
            # explicit unweighted request must still validate the input.
            if weight is not None and graph._weight is not None:
                continue
            pairs[j] = op, sources[0], False
        elif weight is None or dynamic or not graph._nonunit:
            pairs[j] = op, sources[0], weight is not None
    return pairs


def plan(jobs, dynamic):
    pairs = opportunities(jobs, dynamic=dynamic)
    if pairs and not dynamic:
        layouts, offsets = layout_jobs(jobs, pairs)
        return pairs, layouts, offsets
    return pairs, jobs, None


def layout_jobs(jobs, pairs):
    """Map logical positions to actual queries for planning and compilation."""
    layouts, offsets = [], []
    for pos, job in enumerate(jobs):
        offsets.append(len(layouts))
        if pos - 1 not in pairs:
            layouts.append(job)
    return layouts, offsets


def _costs(hops):
    convert = getattr(sys.modules.get("cpp_easygraph"), "_graph_unit_path_costs", None)
    if convert is not None:
        values = convert(hops)
        if values is not None:
            return values
    return np.where(hops < 0, np.inf, hops)


def _convert(value, spec, dense):
    op, source, _ = spec
    if dense:
        if dense == "cupy":
            from ._device_output import unit_costs

            costs = unit_costs(value)
        else:
            costs = _costs(value)
        return costs if op == "dijkstra" else costs[None, :]
    costs = {v: float(hops) for v, hops in value.items()}
    return costs if op == "dijkstra" else {source: costs}


def collect(graph, spec, generation, value, dense, info, *, deferred, exposed):
    """Copy before a callback can modify hops. Delay conversion otherwise."""
    if graph._mutation_generation != generation or (spec[2] and graph._nonunit):
        return None
    if not deferred:
        if dense:
            if value.shape != (len(graph),) or value.dtype != np.int32:
                return None
            if dense != "cupy" and type(value) is not np.ndarray:
                return None
        elif type(value) is not dict:
            return None
        if exposed:
            value = _convert(value, spec, dense)
            spec = None
    previous = {
        k: info[k]
        for k in ("devices", "placement", "solver", "retained_bytes")
        if k in info
    }
    previous["backend"] = info.get("backend", "default")
    return generation, value, spec, dense, previous, os.getpid(), deferred


def deliver(graph, op, prepared, start):
    from . import _cooperative as engine

    generation, value, spec, dense, info, pid, deferred = prepared
    if (
        graph._mutation_generation != generation
        or pid != os.getpid()
        or (info["backend"] == "cooperative" and engine.cuda_devices_hidden())
    ):
        return None
    if deferred:
        costs = value.follow()
    elif spec is not None:
        costs = _convert(value, spec, dense)
    else:
        costs = value
    info.setdefault("devices", ())
    info.update(
        operation=op,
        generation=generation,
        shared_with="bfs",
        reason="Unit costs, using the preceding BFS distances",
        elapsed_ms=(perf_counter() - start) * 1000,
    )
    engine._last.set(info)
    return costs
