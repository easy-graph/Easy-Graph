"""Run the usual graph sequences through one versioned native session."""

import os

from bisect import bisect_right
from dataclasses import replace
from functools import lru_cache
from itertools import repeat
from operator import index
from time import perf_counter

import numpy as np

from . import _cooperative as engine
from . import _lazy_exports
from . import _width_policy
from ._components import component_groups
from ._frozen_run import FrozenGraph
from ._pipeline import Run
from ._pipeline import StepResult
from ._planner import _count
from ._planner import _eligible
from ._planner import _ids
from ._planner import _memory
from ._planner import _NoPlacement
from ._planner import _rank
from ._planner import _work
from ._planner import graph_profile
from ._prepared_graph import _native
from ._prepared_graph import result_mapping
from ._preview import PlannedStep
from ._preview import WorkflowPlan
from ._preview import _array_size


__getattr__, __dir__ = _lazy_exports(globals(), {"Session": ".session"})


def _prepare_projections(*args, **kwargs):
    from ._memory import _prepare_projections as prepare

    return prepare(*args, **kwargs)


def _profile(graph):
    return graph.profile() if isinstance(graph, FrozenGraph) else graph_profile(graph)


def _requests(jobs, weight, *, read_only=False):
    """Keep the native contracts strict. Never discard a filter or an option."""
    work = []
    # A committed update can turn an absent or unit column into a weighted
    # one. Only simplify immutable workflows that cannot make such a commit.
    for job in jobs:
        if job is None:
            work.append(None)
            continue
        slot, graph, op, _, kw = job
        if op not in ("bfs", "sssp", "pr", "wcc"):
            raise ValueError("backend='native' accepts BFS, SSSP, PageRank and WCC")
        if not len(graph) or graph.is_multigraph() or getattr(graph, "cflag", False):
            raise ValueError("Use a nonempty simple Graph, DiGraph or CSRGraph")
        if kw.get("target") is not None or kw.get("n_workers") is not None:
            raise ValueError("Use full native results without target or n_workers")
        if op == "sssp" and len(kw["sources"]) != 1:
            raise ValueError("Each native SSSP step takes exactly one source")
        weighted = op in ("sssp", "pr") and kw.get("weight") is not None
        if weighted and (not isinstance(weight, str) or kw["weight"] != weight):
            raise ValueError("Use one weight attribute for the native sequence")
        if weighted and isinstance(graph, FrozenGraph):
            if weight not in ("weight", graph.snapshot._column):
                raise ValueError("Use the prepared weight column")
            if not graph.weighted:
                kw = dict(kw, weight=None)
                weighted = False
        if weighted and getattr(graph, "_compact_csr", False) and weight != "weight":
            raise ValueError("CSRGraph stores one column named 'weight'")
        if (
            weighted
            and read_only
            and getattr(graph, "_compact_csr", False)
            and graph._nonunit == 0
        ):
            # A unit SSSP is BFS, including unreachable vertices. PageRank
            # with unit arc weights has the ordinary transition matrix.
            kw = dict(kw, weight=None)
            weighted = False
        params = {}
        if op == "pr":
            from easygraph.analysis import _iteration_policy

            from ._native_options import _rank_parameters

            alpha = kw.get("alpha", 0.85)
            limit, tol, _ = _iteration_policy(
                len(graph), alpha, kw.get("max_iter"), kw.get("tol"), runtime=False
            )
            params = _rank_parameters(
                {"alpha": alpha, "max_iter": limit, "tolerance_l1": tol * len(graph)}
            )
        method = op
        if op == "pr" and weighted:
            method = "weighted_pr"
        elif op == "sssp" and not weighted:
            method = "bfs"  # Unit edges have the exact hop distance.
        work.append((slot, op, kw, method, params))
    return work


def _upcoming(work, position, cycles_left, routes):
    """Stop at the next update. Its target version has not been created yet."""
    from ._controller import HISTORY_WINDOW

    period = len(work)
    end = min(period * cycles_left, position + 1 + HISTORY_WINDOW)
    for offset in range(position + 1, end):
        item = work[offset % period]
        if item is None:
            break
        i, _, _, method, _ = item
        yield routes[i][method], method


def _profiles(graphs, work, transfer_cache_bytes=0, *, live=False):
    """Use the same per-graph widths to rank candidates and quote memory."""
    compact = _compact_sequence(work, graphs, None, transfer_cache_bytes, planning=True)
    if compact and live:
        # Older extensions cannot certify a byte column when freezing it.
        native_graph = getattr(_native(), "_EGMGPUMultiPartitionGraph", None)
        compact = hasattr(native_graph, "certified_max_u8")
    weighted = {r[0] for r in work if r is not None and r[3] in ("sssp", "weighted_pr")}
    profiles = {}
    for i in dict.fromkeys(r[0] for r in work if r is not None):
        p = _profile(graphs[i])
        if i in weighted:
            # Dynamic sessions materialize FP64, even for implicit unit costs.
            p = replace(p, weight_bytes=1 if compact else 8, unit_weights=False)
        profiles[i] = p
    return profiles


def _placement(
    graphs,
    work,
    devices,
    count,
    *,
    profiles=None,
    offline=None,
    max_slowdown=_width_policy.DEFAULT,
    transfer_cache_bytes=0,
    partition="vertices",
    layouts=None,
):
    """Select a common device group for the entire resident workflow."""
    config = engine.current() if offline is None else None
    if devices is None and count is None and config is not None:
        devices, count = config.requested, config.count
    if devices is not None and count is not None:
        raise ValueError("Specify either devices or count")
    fixed = _ids(devices)
    width = _count(count)
    if isinstance(graphs[0], FrozenGraph):
        bound = graphs[0].snapshot.devices
        if (fixed and fixed != bound) or (width and width != len(bound)):
            raise ValueError("Requested devices differ from the prepared layout")
        fixed = bound
    pool = offline
    if pool is None:
        scope = engine._reservation.get()
        if scope is not None:
            pool = scope[0]
    if (
        fixed
        and pool is not None
        and not set(fixed).issubset(d.id for d in pool.devices)
    ):
        raise ValueError("Requested device is absent from the GPU snapshot")
    rows = [r for r in work if r is not None]
    ceiling = min(len(graphs[r[0]]) for r in rows)
    if (len(fixed) if fixed else width or 1) > ceiling:
        raise ValueError("Use at least one vertex per native partition")
    if layouts is None:
        layouts = {}
    if not fixed or profiles is not None:
        # Price automatic previews and execution against the same extension.
        # Fixed layouts (including frozen inputs) and snapshots are self-contained.
        if profiles is None:
            profiles = {}
        if not profiles:
            profiles.update(
                _profiles(
                    graphs, work, transfer_cache_bytes, live=pool is None and not fixed
                )
            )
        for i, op, _, _, _ in rows:
            if op == "wcc" and i not in layouts:
                from ._native_wcc import Layout

                # An offline preview targets the 1.7 native build. Probing a
                # local CPU-only extension would price a legacy weak projection.
                layouts[i] = Layout(
                    graphs[i], partition, replicas=True if offline is not None else None
                )
    if fixed:
        return fixed, "Explicit native device group"
    inventory = pool if pool is not None else engine.mygpu()
    steps, components = [], {}
    eligible = _eligible(inventory)
    for i, op, kw, method, _ in rows:
        p = profiles[i]
        if op == "wcc":
            if i in components:
                steps.append(components[i])
                continue
            prices = layouts[i].prices(p, eligible, width, ceiling)
        else:
            try:
                plan = _rank(
                    p,
                    op,
                    kw,
                    inventory,
                    count=width,
                    dense=True,
                    common_limit=None if width else ceiling,
                    max_slowdown=max_slowdown,
                    eligible=eligible,
                )
            except _NoPlacement:
                raise _NoPlacement(_NO_GROUP) from None
            prices = [(tuple(sorted(c.devices)), c.score) for c in plan.candidates]
        if not prices:
            raise _NoPlacement(_NO_GROUP)
        # Scores have different units across operations. Weight each relative
        # slowdown by the estimated number of graph visits for one request.
        effort = max(_work(p, op, 1, method in ("sssp", "weighted_pr")), 0.001)
        best = max(min(score for _, score in prices), 1e-12)
        ratios = tuple((ids, max(score, 1e-12) / best) for ids, score in prices)
        steps.append((effort, ratios))
        if op == "wcc":
            components[i] = steps[-1]
    # Retain only bounded, immutable arithmetic. Long sequences and wide
    # systems still use the same intersection, without retaining the inputs.
    choose = (
        _common if len(steps) <= 8 and inventory.count <= 8 else _common.__wrapped__
    )
    selected = choose(tuple(steps), max_slowdown)
    return selected, "Common native placement from graph and link estimates"


_NO_GROUP = (
    "No common compatible GPU group. Check eg.gpu.info() or select allocated devices"
)


@lru_cache(maxsize=16)
def _common(steps, max_slowdown=_width_policy.DEFAULT):
    """A native plan requires the same physical group for every step."""
    totals = None
    for effort, plans in steps:
        # Normalize historical sets before intersection and tie-breaking.
        # An explicit device tuple already has a meaningful order.
        costs = {}
        for ids, ratio in plans:
            if isinstance(ids, frozenset):
                ids = tuple(sorted(ids))
            if totals is not None and ids not in totals:
                continue
            score = effort * ratio + (0 if totals is None else totals[ids])
            if ids not in costs or score < costs[ids]:
                costs[ids] = score
        totals = costs
        if not totals:
            raise _NoPlacement(_NO_GROUP)
    best = min(totals.values())
    _, _, selected = min(
        (len(ids), score, ids)
        for ids, score in totals.items()
        if score <= (1 + max_slowdown) * best
    )
    return selected


def _preview(
    graphs,
    work,
    devices,
    cycles,
    changes,
    dense,
    keep,
    reason,
    limit,
    profiles,
    offline,
    layouts,
    shared=(),
):
    steps = []
    for position, request in enumerate(work):
        if request is None:
            continue
        i, op, kw, method, _ = request
        graph = graphs[i]
        if position in shared:
            steps.append(
                replace(
                    steps[-1],
                    operation=op,
                    array_bytes=_array_size(op, len(graph), kw) if dense else None,
                    reason="Can share the preceding BFS traversal on unit costs",
                )
            )
            continue
        if op == "wcc":
            estimate = layouts[i].memory(profiles[i], len(devices))
        else:
            estimate = _memory(
                profiles[i], op, len(devices), method in ("sssp", "weighted_pr")
            )
        steps.append(
            PlannedStep(
                op,
                i,
                devices,
                estimate,
                reason,
                _array_size(op, len(graph), kw) if dense else None,
            )
        )
    retained = (
        None
        if not dense
        else (
            sum(step.array_bytes for step in steps) * cycles
            if keep == "all"
            else steps[-1].array_bytes
            if keep == "last"
            else 0
        )
    )
    compact = getattr(graphs[0], "_compact_csr", False)
    changes = tuple(len(v[0]) if compact else len(v) for v in changes or ())
    if offline is not None:
        from ._offline import check_steps

        check_steps(offline, steps)
    return WorkflowPlan(
        tuple(steps), cycles, limit, retained, changes, offline=offline is not None
    )


def _prepare(graphs, work, devices, weight, partition="vertices"):
    inputs, pool, routes = {}, {}, {}
    for i in sorted({r[0] for r in work if r is not None}):
        graph = graphs[i]
        methods = {r[3] for r in work if r is not None and r[0] == i}
        key = f"graph-{i}"
        weighted = bool(methods.intersection(("sssp", "weighted_pr")))
        weak_id = None
        if (
            "wcc" in methods
            and graph.is_directed()
            and len(devices) > 1
            and not getattr(_native(), "_eggpu_weak_replicas", False)
        ):
            weak_id = key + "-weak"
        if isinstance(graph, FrozenGraph):
            if weak_id is not None:
                raise RuntimeError(
                    "Rebuild the CUDA extension for directed WCC on prepared inputs"
                )
            base = graph.snapshot
            if not weighted and base._native.weighted:
                base = base.topology(graph_id=key)
            symmetric = None
        else:
            base, symmetric = _prepare_projections(
                graph,
                devices=devices,
                graph_id=key,
                weight=weight if weighted else None,
                projection="stored" if weighted else "topology",
                weak_id=weak_id,
                unit_costs=weighted,
                partition=partition,
            )
        pool[i] = inputs[key] = base
        top = key
        if weighted and methods.intersection(("bfs", "pr", "wcc")):
            top = key + "-edges"
            inputs[top] = base.topology(graph_id=top)
        weak = weak_id or top
        if symmetric is not None:
            inputs[weak] = symmetric
        routes[i] = {
            "bfs": top,
            "pr": top,
            "wcc": weak,
            "sssp": key,
            "weighted_pr": key,
        }
    return inputs, pool, routes


def _compact_sequence(work, pool, changes, transfer_cache_bytes, *, planning=False):
    """Choose one verified immutable encoding for the whole workload."""
    if changes is not None or transfer_cache_bytes or None in work:
        return False
    # Explicit mutable routes, single-owner requests and other certificate
    # policies must keep the supplied execution contract.
    if (
        os.environ.get("EGGPU_DYNAMIC_WEIGHT_ROUTE", "persistent_full")
        != "persistent_full"
        or os.environ.get("EGGPU_SSSP_WEIGHT_CERTIFICATION", "full") != "full"
        or os.environ.get("EGGPU_SINGLE_OWNER_SSSP", "0") != "0"
    ):
        return False
    if any(row[3] == "weighted_pr" for row in work if row is not None):
        return False
    graphs = {row[0] for row in work if row is not None and row[3] == "sssp"}
    for i in graphs:
        graph = pool[i]
        if planning and not isinstance(graph, FrozenGraph):
            # An owned byte column supplies a bound for planning only.
            # Execution always requires the frozen native certificate below.
            if not getattr(graph, "_compact_csr", False) or graph._weight_bytes != 1:
                return False
            if graph._range is None:
                return False
            n, high = len(graph), int(graph._range[1])
        else:
            native = graph.snapshot._native if planning else graph._native
            if not native.weighted:
                return False
            n, high = native.vertex_count, getattr(native, "certified_max_u8", -1)
        if not 0 <= high <= 255 or (n - 1) * int(high) >= 2**32 - 1:
            return False
    return bool(graphs)


def _commit_batches(graph, prepared, changes):
    # A compact CSR has one global, ordered range of arcs. The extension
    # translates these directly to per-partition offsets at commit time.
    if getattr(graph, "_compact_csr", False):
        packed = getattr(_native(), "_CSRWeightBatch", None)
        if packed is not None:
            return [packed(positions, values) for positions, values in changes]
    return [_patch(graph, prepared, batch) for batch in changes]


def _patch(graph, prepared, batch):
    """Apply the last assignment to a repeated edge, as in update_weights."""
    if isinstance(graph, FrozenGraph):
        return batch
    if getattr(graph, "_compact_csr", False):
        positions, values = batch
        if not len(positions):
            return []
        # Native CSR ranges retain global arc order, including local remapping
        # of destinations. _changes has already mirrored and deduplicated them.
        native = prepared._native
        count = native.partition_count
        if count == 1:
            return list(zip(repeat(0), positions.tolist(), values.tolist()))
        limits = [0]
        for rank in range(count):
            limits.append(limits[-1] + native.partition(rank).adjacency_count)
        if len(positions) < 24:
            pairs = []
            for pos, value in zip(positions.tolist(), values.tolist()):
                rank = bisect_right(limits, pos) - 1
                pairs.append((rank, pos - limits[rank], value))
            return pairs
        starts = np.asarray(limits, dtype=np.int64)
        slots = np.searchsorted(starts[1:], positions, side="right")
        local = positions - starts[slots]
        return list(zip(slots.tolist(), local.tolist(), values.tolist()))
    edits = {}
    directed = graph.is_directed()
    try:
        for u, v, x in batch:
            i, j = prepared.index(u), prepared.index(v)
            if not directed and j < i:
                i, j = j, i
            edits[i, j] = (u, v, x)
        return prepared.updates(edits.values())
    except KeyError:
        raise ValueError("Unknown edge in prepared graph") from None


def _public(answer, base, op, kw, dense):
    x = answer.values
    if op == "wcc":
        ids = x.astype(np.int32, copy=False) if len(x) <= 2**31 else x
        if dense:
            if ids.dtype != np.int32:
                raise OverflowError("WCC vertex IDs exceed int32 array capacity")
            return ids
        return component_groups(base.nodes, ids)
    if dense:
        if op == "bfs":
            convert = getattr(_native(), "_graph_bfs_distances", None)
            if convert is not None:
                distances = convert(x)
                if distances is not None:
                    return distances
            return np.where(np.isfinite(x), x, -1).astype(np.int32)
        return x[None, :] if op == "sssp" else x
    values = result_mapping(
        base.nodes, x, paths=op in ("sssp", "bfs"), integral=op == "bfs"
    )
    return {kw["sources"][0]: values} if op == "sssp" else values


def _shared_paths(work):
    """Only elide adjacent, identical native BFS requests on the same slot."""
    shared = set()
    for pos in range(1, len(work)):
        a, b = work[pos - 1], work[pos]
        if (
            a is None
            or b is None
            or a[0] != b[0]
            or a[1] != "bfs"
            or b[1] != "sssp"
            or b[3] != "bfs"
        ):
            continue
        # Do not call arbitrary node comparison methods during planning.
        x, y = a[2]["source"], b[2]["sources"][0]
        if (
            x is y
            or (type(x) is type(y) and type(x) in (int, str, bytes) and x == y)
            or (
                isinstance(x, np.integer)
                and isinstance(y, np.integer)
                and int(x) == int(y)
            )
        ):
            shared.add(pos)
    return shared


def _path_result(answer, base, kw, dense, previous, generation, keep):
    """BFS exposes integers. Its owned FP64 row is still private to this run."""
    begin = perf_counter()
    value = _public(answer, base, "sssp", kw, dense)
    ms = (perf_counter() - begin) * 1000
    fields = {
        "backend": "native",
        "devices": previous.devices,
        "generation": generation,
        "reason": "Unit costs, using the preceding BFS distances",
        "placement": "partitioned",
        "solver": "bfs",
        "shared_with": "bfs",
        "retained_bytes": previous.retained_bytes,
        "new_input_bytes": 0,
        "reused_input_bytes": 0,
        "elapsed_ms": ms,
    }
    engine._last.set(
        dict(
            operation="sssp",
            graph_index=previous.graph_index,
            cycle=previous.cycle,
            **fields,
        )
    )
    return StepResult(
        "sssp", previous.cycle, previous.graph_index, value if keep else None, **fields
    )


def native_run(
    graphs,
    jobs,
    cycles,
    changes,
    weight,
    *,
    devices,
    count,
    cache_bytes,
    beta,
    retention,
    output,
    keep,
    dry_run,
    rank_precision,
    start,
    partition="vertices",
    transfer_cache_bytes=0,
    rank_start="uniform",
    offline=None,
    consumer=None,
    fuse=True,
    max_slowdown=_width_policy.DEFAULT,
):
    from ._native_options import POLICIES

    if offline is not None and not dry_run:
        raise ValueError("snapshot requires dry_run=True")

    if output == "cupy":
        raise ValueError("Native workflows return host arrays or Python results")
    if rank_precision not in (None, "auto", "fp64"):
        raise ValueError("Invalid rank_precision")
    planned = retention == "planned"
    if planned:
        retention = "closure"
    if retention is not None and retention not in POLICIES:
        raise ValueError("Use a native retention policy such as 'closure' or 'planned'")
    if beta is not None and cache_bytes is not None:
        raise ValueError("Specify beta or cache_bytes, not both")
    if cache_bytes is not None and (
        isinstance(cache_bytes, (bool, np.bool_)) or index(cache_bytes) < 0
    ):
        raise ValueError("cache_bytes must be a nonnegative integer")
    if beta is not None:
        from ._budgets import _fraction

        _fraction(beta)
    if (
        changes is not None
        and len(graphs) > 1
        and (
            graphs[0] is graphs[1]
            or (
                isinstance(graphs[0], FrozenGraph)
                and graphs[0].snapshot._native is graphs[1].snapshot._native
            )
        )
    ):
        raise ValueError("Native W2 needs distinct graphs for G and H")
    work = _requests(jobs, weight, read_only=changes is None)
    shared = _shared_paths(work) if fuse and len(work) > 1 else ()
    # Keep logical positions in results. Only actual queries
    # belong in the placement objective and the retention lookahead.
    physical, offsets = work, None
    if shared:
        physical = []
        offsets = []
        for j, request in enumerate(work):
            offsets.append(len(physical))
            if j not in shared:
                physical.append(request)
    layouts = {}
    profiles = {} if dry_run else None
    group, reason = _placement(
        graphs,
        physical,
        devices,
        count,
        profiles=profiles,
        offline=offline,
        max_slowdown=max_slowdown,
        transfer_cache_bytes=transfer_cache_bytes,
        partition=partition,
        layouts=layouts,
    )
    dense = output == "array"
    outer = engine.current() if offline is None else None
    limit = None
    if outer is not None:
        if beta is None and cache_bytes is None:
            cache_bytes = outer.budget
            limit = outer.cache.per_device_limit
        if retention is None and outer.cache.policy in (
            "lru",
            "closure",
            "closure_refault",
        ):
            retention = outer.cache.policy
    if cache_bytes is not None:
        total_share = index(cache_bytes) // len(group)
        limit = total_share if limit is None else min(total_share, limit)
    if dry_run:
        return _preview(
            graphs,
            work,
            group,
            cycles,
            changes,
            dense,
            keep,
            reason + (" (work-balanced ranges)" if partition == "work" else ""),
            limit,
            profiles,
            offline,
            layouts,
            shared,
        )
    del layouts
    engine._last.set(None)
    if rank_start == "previous" and getattr(_native(), "_eggpu_pagerank_start", 0) != 1:
        raise NotImplementedError("Rebuild the CUDA extension for PageRank nstart")
    if rank_start == "resident" and not hasattr(_native(), "_ResidentRank"):
        raise NotImplementedError(
            "Rebuild the CUDA extension for resident PageRank starts"
        )
    options = {"output_mode": "owned", "policy": retention or "closure"}
    if changes is not None:
        from ._native import _owned_output_enabled

        # A conflict even on the final query would leave earlier edits committed.
        cpp = _native()
        for method in dict.fromkeys(r[3] for r in physical if r is not None):
            _owned_output_enabled(options["output_mode"], cpp, method)
        if hasattr(getattr(cpp, "_EGMGPUPartitionCSR", None), "weight_digest_scheme"):
            options["commit_digest"] = "overlay"
    previous_rank = previous_path = None
    inputs, pool, routes = _prepare(graphs, physical, group, weight, partition)
    # Resolve all labels against the exact snapshots before the first commit,
    # including sources used only after the update or on a second graph.
    for request in work:
        if request is not None and request[1] in ("bfs", "sssp"):
            i, op, kw, _, params = request
            label = kw["source"] if op == "bfs" else kw["sources"][0]
            try:
                params["source"] = pool[i].index(label)
            except (KeyError, TypeError):
                raise ValueError(f"Source node {label!r} is not in graph {i}") from None
    patches = _commit_batches(graphs[0], pool[0], changes) if changes else ()
    if transfer_cache_bytes:
        options["transfer_cache_bytes"] = transfer_cache_bytes
    if beta is not None:
        options.update(beta=beta, budget_inputs=pool)
    if limit is not None:
        options["budgets"] = {d: limit for d in group}
    history = []
    if planned or changes is not None:
        from ._sequence import planned_query

        announced = longest = 0
    evictions = released = hits = misses = 0
    new_input = reused_input = 0
    adopted = peak_retained = 0
    uploads = {"patch_h2d_bytes": 0, "weight_full_h2d_bytes": 0, "cow_d2d_bytes": 0}
    identities = {
        "weight_bytes_hashed": 0,
        "weight_overlay_identity_bytes": 0,
        "weight_overlay_identity_columns": 0,
    }
    transfers = {
        "lease_reuses": 0,
        "patch_positions": 0,
    }
    compact = _compact_sequence(work, pool, changes, transfer_cache_bytes)
    from ._transfers import _digest_traffic
    from ._transfers import _exchange
    from ._transfers import _transfer_stats
    from .session import Session

    session = Session.native_static if compact else Session.native
    with session(inputs, devices=group, **options) as s:
        if compact:
            s._backend._begin_workflow()
        if rank_start == "resident":
            s._backend._rank_ticket = _native()._ResidentRank()
        for cycle in range(cycles):
            retired = None
            for j, request in enumerate(work):
                if request is None:
                    name = f"version-{cycle+1}"
                    retired = routes[0]["sssp"]
                    receipt = s.commit_weights(
                        retired, name, patches[cycle], storage="native_memory"
                    )
                    for key in identities:
                        identities[key] += receipt.get(key, 0)
                    del receipt
                    routes[0]["sssp"] = routes[0]["weighted_pr"] = name
                    if isinstance(graphs[0], FrozenGraph):
                        graphs[0]._mutation_generation += int(bool(changes[cycle]))
                    elif getattr(graphs[0], "_compact_csr", False):
                        graphs[0]._apply_changes(*changes[cycle])
                    else:
                        for u, v, x in changes[cycle]:
                            graphs[0][u][v][weight] = x
                    continue
                i, op, kw, method, params = request
                if j in shared:
                    final = cycle == cycles - 1 and j == len(work) - 1
                    retained = keep == "all" or (keep == "last" and final)
                    history.append(
                        _path_result(
                            previous_path,
                            pool[i],
                            kw,
                            dense,
                            history[-1],
                            getattr(graphs[i], "_mutation_generation", 0),
                            retained or consumer is not None,
                        )
                    )
                    previous_path = None
                    if consumer is not None:
                        consumer.publish(history, final)
                    continue
                args = dict(params)
                if (
                    op == "wcc"
                    and pool[i]._native.directed
                    and routes[i][method] == routes[i]["bfs"]
                ):
                    args["projection"] = "weak"
                begin = perf_counter()
                if method == "weighted_pr" and previous_rank is not None:
                    args["nstart"] = previous_rank
                if planned or (changes is not None and i == 0):
                    future = (
                        _upcoming(
                            physical,
                            offsets[j] if offsets else j,
                            cycles - cycle,
                            routes,
                        )
                        if planned
                        else None
                    )
                    if changes is not None and i == 0:
                        answer = planned_query(
                            s,
                            routes[i][method],
                            method,
                            args,
                            future,
                            version=("graph-0", routes[0]["sssp"]),
                        )
                    else:
                        answer = planned_query(
                            s, routes[i][method], method, args, future
                        )
                else:
                    answer = s.query(routes[i][method], method, args)
                if method == "weighted_pr" and rank_start == "previous":
                    previous_rank = answer.values if cycle + 1 < cycles else None
                    args.pop("nstart", None)
                value = _public(answer, pool[i], op, kw, dense)
                ms = (perf_counter() - begin) * 1000
                metrics = answer.backend_metrics
                payload = _exchange(method, group, metrics)
                management = metrics["resource_management"]
                if planned:
                    depth = management["history_stats"]["declared_lookahead"]
                    announced += int(depth > 0)
                    longest = max(longest, depth)
                for row in metrics.get("per_device", ()):
                    if "device_view_cache_hit" in row:
                        if row["device_view_cache_hit"]:
                            hits += 1
                        else:
                            misses += 1
                patch = metrics.get("native_dynamic_patch")
                if compact:
                    payload["weight_full_h2d_bytes"] = metrics[
                        "static_weight_h2d_bytes"
                    ]
                if patch:
                    for row in patch["per_device_delta"].values():
                        for key in transfers:
                            transfers[key] += int(row.get(key, 0))
                    payload.update(_transfer_stats(patch))
                payload.update(_digest_traffic(metrics))
                for key in ("initial_rank_resident_bytes", "initial_rank_h2d_bytes"):
                    if metrics.get(key) is not None:
                        payload[key] = int(metrics[key])
                for key, amount in payload.items():
                    if key == "transfer_cache_bytes":
                        uploads["peak_transfer_cache_bytes"] = max(
                            uploads.get("peak_transfer_cache_bytes", 0), amount
                        )
                    else:
                        uploads[key] = uploads.get(key, 0) + amount
                if metrics.get("private_output_adopted"):
                    payload["adopted_bytes"] = int(answer.values.nbytes)
                    adopted += payload["adopted_bytes"]
                new_input += management["new_input_bytes"]
                reused_input += management["reused_input_bytes"]
                state = management["after_retention"]
                peak_retained = max(peak_retained, state["managed_resident_bytes"])
                evictions += len(management["actions"])
                released += sum(
                    v["receipt"]["released_bytes"] for v in management["actions"]
                )
                final = cycle == cycles - 1 and j == len(work) - 1
                retained = keep == "all" or (keep == "last" and final)
                history.append(
                    StepResult(
                        op,
                        cycle,
                        i,
                        value if retained or consumer is not None else None,
                        ms,
                        "native",
                        group,
                        getattr(graphs[i], "_mutation_generation", 0),
                        reason=reason,
                        placement="partitioned",
                        solver=method,
                        retained_bytes=state["managed_resident_bytes"],
                        new_input_bytes=management["new_input_bytes"],
                        reused_input_bytes=management["reused_input_bytes"],
                        **payload,
                    )
                )
                engine._last.set(
                    {
                        "backend": "native",
                        "operation": op,
                        "graph_index": i,
                        "cycle": cycle,
                        "generation": history[-1].generation,
                        "solver": method,
                        "devices": group,
                        "elapsed_ms": ms,
                        "retained_bytes": state["managed_resident_bytes"],
                        "new_input_bytes": management["new_input_bytes"],
                        "reused_input_bytes": management["reused_input_bytes"],
                        **payload,
                        "placement": "partitioned",
                        "reason": reason,
                    }
                )
                if j + 1 in shared:
                    previous_path = answer
                del value, answer, metrics, patch
                if consumer is not None:
                    consumer.publish(history, final)
            if retired is not None:
                s.drop_snapshot(retired)
        registers = s.inventory()
        stats = dict(
            bytes=registers["managed_resident_bytes"],
            device_bytes={
                int(r["device_id"]): r["managed_resident_bytes"]
                for r in registers["per_device"]
            },
            budgets=management.get("budgets"),
            per_device_limit=limit,
            policy=options["policy"],
            sssp_encoding=("u8_exact_u32_exact" if compact else "f64")
            if any(q is not None and q[3] == "sssp" for q in work)
            else None,
            released_bytes=released,
            adopted_bytes=adopted,
            peak_retained_bytes=peak_retained,
            new_input_bytes=new_input,
            reused_input_bytes=reused_input,
            evictions=evictions,
            workflow_devices=group,
            hits=hits,
            misses=misses,
            **transfers,
            **uploads,
            **identities,
        )
        # Older backends may supply totals only. Never poll again after close.
        if (registers["per_device"] or not stats["bytes"]) and all(
            "allocations" in r and "owners" in r for r in registers["per_device"]
        ):
            from ._allocation_report import _native as _native_memory

            stats["allocation_summary"] = _native_memory(
                registers, completed=True
            ).to_dict()
        if shared:
            stats["shared_traversals"] = cycles * len(shared)
        if isinstance(graphs[0], FrozenGraph):
            stats["prepared_inputs"] = len(pool)
        if planned:
            stats.update(
                policy="planned",
                planned_queries=announced,
                max_declared_lookahead=longest,
            )
    return Run(tuple(history), (perf_counter() - start) * 1000, stats)
