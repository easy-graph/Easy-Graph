"""Opt-in, process-local, versioned calibration of actual GPU placements."""

import os

from collections import OrderedDict
from collections.abc import Collection
from collections.abc import Iterator
from inspect import signature
from operator import index
from threading import RLock
from time import perf_counter
from weakref import WeakKeyDictionary

from ._inventory import mygpu
from ._operations import array_mode
from ._operations import ego_names
from ._operations import function
from ._operations import operation
from ._operations import workflow_graph
from ._tuning_view import selection


_lock = RLock()
_profiles = WeakKeyDictionary()


def _reset():
    global _lock, _profiles
    _lock = RLock()
    _profiles = WeakKeyDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset)


def _has_profiles():
    with _lock:
        return bool(_profiles)


def _fingerprint(inventory):
    return (
        inventory.driver,
        tuple((d.id, d.uuid, d.name) for d in inventory.devices),
        tuple(
            (
                link.source,
                link.target,
                link.peer,
                link.path,
                link.nvlinks,
                link.switch_ports,
            )
            for link in inventory.links
        ),
    )


def _key(graph, op, params, dense, *, lcc_scalar=None):
    # Only explicit, reusable inputs can be calibrated. Include actual source
    # IDs: the size of the reachable subgraph often dominates path latency.
    try:
        if op == "lcc" and lcc_scalar is None:
            from ._planner import _sizing_params

            rows = _sizing_params(graph, op, params)
            lcc_scalar = rows is not params
            params = rows
        bound = signature(function(op, graph)).bind(graph, **params)
        bound.apply_defaults()
        values = []
        for name, value in bound.arguments.items():
            if name == "G":
                continue
            if name in ("sources", "nodes") and value is not None:
                value = selection(graph, value)
                if op == "lcc":
                    name = "lcc_node" if lcc_scalar else "lcc_nodes"
            elif op == "ego_metrics" and name == "metrics":
                # A passive recommendation must not consume a one-shot input.
                if isinstance(value, Iterator) or (
                    value is not None and not isinstance(value, Collection)
                ):
                    return None
                value = ego_names(value)
            values.append((name, value))
        if op == "pr":
            from ._cooperative import _rank_precision

            values.append(("rank_precision", _rank_precision.get()))
        key = op, dense, tuple(values)
        hash(key)
        return key
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        return None


def _lookup(graph, op, params, dense, inventory, *, lcc_scalar=None):
    """Pass lcc_scalar when nodes are already frozen as a tuple of labels."""
    # The caller has selected the execution view. A missing column can
    # cost one on either view, but their result conversion paths differ.
    with _lock:
        data = _profiles.get(graph)
        if not data or data[0] != graph._mutation_generation:
            return {}
        # Filter before binding or visiting any labels, including for files.
        prefix = op, dense
        matches = [k for k in data[2] if k[:2] == prefix]
    if not matches or data[1] != _fingerprint(inventory):
        return {}
    key = _key(graph, op, params, dense, lcc_scalar=lcc_scalar)
    if key is None:
        return {}
    # Keep hashing outside the shared lock. Local observations take priority.
    imported = None
    if any(isinstance(k[2], str) for k in matches):
        from ._tuning_file import request_key

        try:
            imported = op, dense, request_key(key)
        except (TypeError, ValueError, RecursionError, OverflowError):
            pass  # A local label need not be serializable.
    with _lock:
        if _profiles.get(graph) is not data or data[0] != graph._mutation_generation:
            return {}
        return data[2].get(key) or data[2].get(imported, {})


def _remember(graph, key, inventory, generation, records):
    with _lock:
        if generation != graph._mutation_generation:
            raise RuntimeError("Graph changed during GPU calibration")
        hardware = _fingerprint(inventory)
        previous = _profiles.get(graph)
        if not previous or previous[:2] != (generation, hardware):
            previous = (generation, hardware, OrderedDict())
            _profiles[graph] = previous
        entries = previous[2]
        entries[key] = dict(records)
        entries.move_to_end(key)
        if len(entries) > 32:
            entries.popitem(last=False)
    # Refresh an existing placement even when its telemetry is still fresh.
    from ._cooperative import current

    config = current()
    if config is not None:
        # Invalidate any pre-calibration snapshot of free memory and load.
        config.updated = float("-inf")
        state = config.graphs.get(graph)
        if state is not None:
            with state.lock:
                state.placement.records.clear()


def _available(inventory, selected=None):
    # A retained primary context can make our own process look busy.
    return tuple(
        d.id
        for d in inventory.devices
        if d.supported
        and (selected is None or d.id in selected)
        and (d.idle is True or (d.context_active and d.compute_processes == 1))
    )


def _refresh(inventory):
    updated = mygpu()
    if _fingerprint(updated) != _fingerprint(inventory):
        raise RuntimeError("Visible hardware changed during GPU calibration")
    return updated


def load_tuning(G, path, *, max_age=None):
    """Restore timings for an identical graph and local GPU configuration.

    Return the number of measured placements. No solver runs. The original
    operation, parameters, source nodes and output type must match before
    the planner will consider the timings. Admission still uses live state.
    An optional max_age is in seconds. Invalid or stale files raise ValueError.
    """
    from . import _tuning_file

    original = G
    G = workflow_graph(G)
    generation = G._mutation_generation
    data = _tuning_file.read(path, max_age)
    op = data.get("operation")
    if not isinstance(op, str) or operation(op) != op:
        raise ValueError("Invalid operation in GPU tuning file")
    dense = array_mode(data.get("output"))
    if op == "pr" and data.get("rank_precision") not in ("auto", "fp64"):
        raise ValueError("Missing or invalid PageRank precision. Calibrate again.")
    inventory = mygpu()
    timings = _tuning_file.records(data, inventory)
    if data.get("graph") != _tuning_file.graph_key(G):
        if original is G or data.get("graph") != _tuning_file.graph_key(original):
            raise ValueError("GPU tuning file does not match this graph and edge order")
        G = original
        generation = G._mutation_generation
    _remember(G, (op, dense, data["request"]), inventory, generation, timings)
    return len(timings)


def tune(
    G,
    name="pagerank",
    *,
    counts=None,
    search="width",
    repeats=3,
    warmup=2,
    cache_bytes=None,
    output=None,
    save=None,
    **params,
):
    """Calibrate eligible GPU placements for one operation.

    search="width" tries one recommended set per GPU count. search="all"
    times all feasible sets considered by the planner. For up to eight GPUs
    this includes every subset of the requested sizes. Larger hosts use
    bounded neighborhoods. Limit counts to bound the work on a shared node.

    This explicitly reruns one read-only operation, including result delivery.
    Results are never cached. Times apply to the current graph generation,
    source IDs, parameters, output mode, PageRank precision and visible hardware.
    Choose a small source set for expensive all-pairs or ego operations.
    Passing save writes a local JSON timing file for load_tuning(). It adds
    one graph scan outside the measured interval. No results are written.
    """
    from ._cooperative import current
    from ._cooperative import use
    from ._pipeline import _compile
    from ._pipeline import run
    from ._planner import _count
    from ._planner import _device_memory
    from ._planner import _placement_set
    from ._planner import _rank
    from ._planner import _sizing_params
    from ._planner import graph_profile

    op = operation(name)
    if search not in ("width", "all"):
        raise ValueError("Expected search='width' or 'all'")
    repeats, warmup = index(repeats), index(warmup)
    if repeats < 1 or warmup < 1:
        raise ValueError("warmup and repeats must be positive")
    if output is None:
        output = "array" if getattr(G, "_compact_csr", False) else "python"
    dense = array_mode(output)
    # Bulk graphs default to Python results but run on their shared CSR view.
    G = workflow_graph(G, params.get("weight"))
    job = _compile((G,), [(0, (op, params))], None, "weight", (None,), output)[0]
    # Run the original request so a single-node call still returns a scalar.
    request = job[-1]
    sizing = _sizing_params(G, op, request)
    key = _key(G, op, sizing, dense, lcc_scalar=sizing is not request)
    if key is None:
        raise ValueError("GPU calibration requires reusable, hashable parameters")
    generation = G._mutation_generation
    p = graph_profile(G)
    inventory = mygpu()
    scope = current()
    selected = _placement_set(scope, inventory)
    allowed = _available(inventory, selected)
    if not allowed:
        raise RuntimeError("No confirmed available GPUs for calibration")
    if scope is not None:
        if counts is None and scope.count is not None:
            counts = (scope.count,)
        if cache_bytes is None:
            cache_bytes = scope.budget
    widths = (
        range(1, len(allowed) + 1)
        if counts is None
        else tuple(dict.fromkeys(_count(w) for w in counts))
    )
    if not widths or None in widths:
        raise ValueError("counts must be a nonempty sequence of positive GPU counts")
    if save is not None:
        from . import _tuning_file

        _tuning_file.hardware_key(inventory)
        _tuning_file.request_key(key)
        identity = _tuning_file.graph_key(G)
    candidates = []
    for width in widths:
        try:
            plan = _rank(
                p, op, sizing, inventory, count=width, allowed=allowed, dense=dense
            )
        except RuntimeError:
            if counts is not None:
                raise
            continue
        if search == "width":
            candidates.append(
                next(c for c in plan.candidates if c.devices == plan.devices)
            )
        else:
            candidates.extend(plan.candidates)

    from statistics import median

    measured = {}
    for candidate in candidates:
        device_ids = candidate.devices

        def still_available(device_ids=device_ids, peak=candidate.memory_per_device):
            nonlocal inventory
            inventory = _refresh(inventory)
            if len(_available(inventory, device_ids)) != len(device_ids):
                return False
            cards = {d.id: d for d in inventory.devices}
            required = _device_memory(p, op, sizing, dense, device_ids, cards, peak)
            return all(
                cards[i].free_bytes is not None and cards[i].free_bytes >= need
                for i, need in zip(device_ids, required)
            )

        # Do not keep submitting work to a card that picked up another job.
        # Sampling is outside the timed interval. These are snapshots, not locks.
        if not still_available():
            continue
        with use(
            devices=device_ids,
            cache_bytes=cache_bytes,
            retention=scope.cache.policy if scope is not None else "demand",
            per_device_limit=(
                scope.cache.per_device_limit if scope is not None else None
            ),
        ):
            times = []
            last_check = perf_counter()
            for i in range(warmup + repeats):
                if perf_counter() - last_check >= 0.5:
                    if not still_available():
                        break
                    last_check = perf_counter()
                start = perf_counter()
                result = run(
                    G,
                    [(op, request)],
                    output=output,
                    keep="none",
                    weight=request.get("weight", "weight"),
                )
                elapsed = (perf_counter() - start) * 1000
                if result.steps[0].backend != "cooperative":
                    raise RuntimeError("Cannot calibrate a CPU fallback")
                if i >= warmup:
                    times.append(elapsed)
                if generation != G._mutation_generation:
                    raise RuntimeError("Graph changed during GPU calibration")
            else:
                measured[device_ids] = median(times)
    inventory = _refresh(inventory)
    usable = _available(inventory, allowed)
    measured = {ids: ms for ids, ms in measured.items() if set(ids).issubset(usable)}
    if not measured:
        raise RuntimeError("No feasible devices for this graph")
    _remember(G, key, inventory, generation, measured)
    if save is not None:
        _tuning_file.save(save, identity, key, inventory, measured, repeats, warmup)
    return _rank(
        p, op, sizing, inventory, measured=measured, allowed=usable, dense=dense
    )
