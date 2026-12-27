"""First-use CUDA dispatch for a bounded single-graph workflow.

A compiled layout can serve one card or two explicit replicas of a CSR
graph. One-shot calls release their layouts. A session may retain the
pair for path queries. Explicit budgets and an active CuPy allocator
use the regular dispatcher.
"""

import os
import sys

from contextlib import nullcontext
from time import perf_counter
from time import sleep

import numpy as np

from ._compact_dispatch import large_snapshot
from ._compact_dispatch import select
from ._compact_dispatch import snapshot_storage


__all__ = ["direct", "select"]


def _arguments(graph, jobs, index=None, *, single_use=False, metrics=False):
    allowed = {
        "pr": {"weight", "alpha", "max_iter", "tol"},
        "sssp": {"sources", "target", "weight"},
        "dijkstra": {"source", "target", "weight"},
        "bfs": {"source", "target"},
        "wcc": set(),
        "kcore": set(),
    }
    if metrics:
        from ._compact_metrics import ARGUMENTS
        from ._compact_metrics import options_for

        allowed.update(ARGUMENTS)
        if len(graph) <= 32768:
            allowed["bellman_ford"] = allowed["sssp"]
    unit = index is None and getattr(graph, "_nonunit", None) == 0
    parameters = []
    for job in jobs:
        if job is None:
            return None
        _, _, op, _, kw = job
        if (
            op not in allowed
            or not kw.keys() <= allowed[op]
            or kw.get("target") is not None
        ):
            return None
        if metrics and op in ARGUMENTS:
            options = options_for(graph, op, kw, index)
            if options is None:
                return None
        elif op == "kcore":
            options = {"directed": graph.is_directed()}
        elif op == "pr":
            from easygraph.analysis import _iteration_policy

            if kw.get("weight") is not None and not (unit and kw["weight"] == "weight"):
                return None
            alpha = kw.get("alpha", 0.85)
            limit, tol, lazy = _iteration_policy(
                len(graph), alpha, kw.get("max_iter"), kw.get("tol")
            )
            if lazy or alpha >= 1 or limit > 20000 or not np.isfinite(tol * len(graph)):
                return None
            options = {"alpha": alpha, "threshold": tol * len(graph), "limit": limit}
        elif op in ("sssp", "dijkstra", "bellman_ford"):
            sources = kw["sources"] if op != "dijkstra" else (kw["source"],)
            if len(sources) != 1 or kw["weight"] not in ("weight", None):
                return None
            weighted = kw["weight"] is not None
            if index is None:
                weighted = (
                    weighted and graph._weight is not None and bool(len(graph._col))
                )
                # A retained byte layout can accept future sparse patches.
                # A transient request needs only the unit-cost traversal.
                if (
                    weighted
                    and unit
                    and (single_use or graph._weight.dtype != np.uint8)
                ):
                    weighted = False
                if weighted and graph._weight.dtype != np.uint8:
                    return None
            options = {
                "source": int(sources[0]) if index is None else index[sources[0]],
                "weighted": weighted,
            }
        elif op == "bfs":
            options = {
                "source": int(kw["source"]) if index is None else index[kw["source"]]
            }
        else:
            options = {}
        parameters.append((op, options))
    return parameters


def _columns(state, parameters):
    """Keep mutable graphs local to this session and preserve node order."""
    from ._prepared_graph import _UnsupportedWeight

    weighted = any(kw.get("weighted") for op, kw in parameters)
    # The prepared graph clears both entries on a topology change and
    # only the weight-dependent one after an edge attribute edit. Do not
    # rescan the Python adjacency or recertify an unchanged cost vector.
    key = ("weight" if weighted else None, "compiled.columns")
    saved = state._host.get(key)
    if saved is not None:
        if weighted and saved[2] is None:
            _empty_costs(parameters)
        return saved
    if (
        state.cached_adjacency() is None
        and sum(map(len, state.original.adj.values())) > 1 << 21
    ):
        return None
    try:
        row, col, cost = state.csr(key[0])
    except _UnsupportedWeight:
        return None
    if len(col) > 1 << 21:
        return None
    if weighted:
        # The compiled layout retains its costs between requests. A custom
        # mapping can change a lookup without notifying the graph.
        if state._live_attrs:
            return None
        if len(cost):
            if not np.isfinite(cost).all() or cost.min() < 0 or cost.max() > 255:
                return None
            byte = cost.astype(np.uint8)
            if not np.array_equal(cost, byte):
                return None
            cost = byte
        else:
            # The empty graph cannot read a weight. Its distances are
            # identical to the unweighted path from the same source.
            _empty_costs(parameters)
            cost = None
    result = (
        np.ascontiguousarray(row, dtype=np.int32),
        np.ascontiguousarray(col, dtype=np.int32),
        cost if weighted else None,
    )
    state._host[key] = result
    return result


def _empty_costs(parameters):
    for op, kw in parameters:
        if op in ("sssp", "dijkstra", "bellman_ford"):
            kw["weighted"] = False


def direct(engine, config, graph, operation, params):
    """Use the same selection and output checks for standalone public calls."""
    op = {"pagerank": "pr", "weak_wcc": "wcc"}.get(operation, operation)
    if op in ("bfs", "dijkstra"):
        if params.get("source") not in graph:
            return None
    elif op in ("sssp", "bellman_ford"):
        sources = params.get("sources")
        if (
            type(sources) not in (list, tuple)
            or len(sources) != 1
            or sources[0] not in graph
        ):
            return None
        params = dict(params, sources=tuple(sources))
    return select(engine, config, graph, [(0, graph, op, None, params)], dense=False)


def _explicit_free(active, native, *, retained_pair=False):
    """Probe an explicit selection only when it includes the current ordinal."""
    if active.pool is not None or not active.requested or len(active.requested) > 2:
        return None
    if active.inventory is not None and not retained_pair:
        return None
    symbol = (
        "_compact_pair_bytes" if len(active.requested) == 2 else "_compact_free_bytes"
    )
    read = getattr(native, symbol, None)
    if read is None:
        return None
    from importlib.util import find_spec

    # A positive package lookup is reusable for the same short window as
    # the inventory. Never retain an import failure or a free-memory reading.
    path = (find_spec, tuple(sys.path), tuple(sys.meta_path))
    now = perf_counter()
    if now >= active._cupy_until or path != active._cupy_path:
        active._cupy_path = None
        try:
            if find_spec("cupy") is None:
                return None
        except (ImportError, ValueError):
            return None
        active._cupy_path = path
        active._cupy_until = now + 3.0
    if retained_pair and active.sized:
        free = read(*active.requested, parallel=False)
    else:
        free = read(*active.requested)
    return free or None


def _trailing_load(inventory, config):
    """Could utilization alone be blocking a large automatic request?"""
    if getattr(inventory, "telemetry", None) != "NVML":
        return False
    from ._inventory import _idle

    needed = config.count or 1
    ready = recent = 0
    for card in inventory.devices:
        if not card.supported or card.id in config.rejected:
            continue
        if card.idle is not False or (
            card.context_active and (card.compute_processes or 0) <= 1
        ):
            # The normal planner can already assess this card.
            ready += 1
            if ready >= needed:
                return False
        elif (
            card.compute_processes == 0
            and card.utilization is not None
            and card.memory_utilization is not None
            and _idle(card.total_bytes, card.reserved_bytes, card.free_bytes, 0, 0, 0)
            is True
        ):
            recent += 1
    return ready < needed <= ready + recent


def _costly_placement(job):
    graph = job[1]
    if not getattr(graph, "_compact_csr", False):
        return False
    if large_snapshot(graph):
        return True
    # Constraint scans neighbors of neighbors. A small number of hubs
    # can make a full request expensive even for a modest edge count.
    # Use only the degree summary already collected with the input.
    summary = getattr(graph, "_summary", None)
    return (
        summary is not None
        and summary[1] >= 1 << 26
        and job[2] in ("ego_metrics", "constraint", "hierarchy")
        and job[4].get("nodes") is None
    )


def _placement_sample(engine, active, jobs):
    """Refresh a stale activity sample without granting access on stale data."""
    inventory = engine.mygpu()
    if (
        active.requested
        or not jobs
        or jobs[0] is None
        or not _costly_placement(jobs[0])
    ):
        return inventory, 0
    # A completed CUDA process can leave a nonzero NVML utilization
    # sample. Re-read before committing an expensive request to the CPU.
    # The planner only receives real readings, with its usual thresholds.
    checks = 0
    for delay in (0.12, 0.20, 0.32):
        if not _trailing_load(inventory, active):
            break
        sleep(delay)
        sample = engine.mygpu()
        checks += 1
        # Loss of telemetry cannot turn a busy device into a candidate.
        if (
            getattr(sample, "telemetry", None) != "NVML"
            or [(d.id, d.uuid) for d in inventory.devices]
            != [(d.id, d.uuid) for d in sample.devices]
            or any(
                new.idle is None and old.idle is False
                for old, new in zip(inventory.devices, sample.devices)
            )
        ):
            break
        inventory = sample
    return inventory, checks


def _compact_choice(
    engine, active, native, jobs, recommend, *, probe=True, retained_pair=False
):
    """Validate a fixed ordinal or consult the normal placement inventory."""
    requested = active.requested
    if requested and probe:
        free = _explicit_free(active, native, retained_pair=retained_pair)
        if free is not None:
            return requested, ["Explicit CUDA device IDs"] * len(jobs), free

    if requested and len(requested) > 1:
        return None
    inventory = active.inventory
    fresh = active.inventory_due()
    checks = 0
    if fresh:
        inventory, checks = _placement_sample(engine, active, jobs)
        active.record_inventory(inventory)
    if not any(d.supported for d in inventory.devices):
        return None

    if requested:
        devices = requested
        reasons = ["Explicit CUDA device IDs"] * len(jobs)
    else:
        if active.count == 2 and len(inventory.devices) < 2:
            return None
        from ._planner import _NoPlacement

        try:
            devices, reasons = recommend()
        except _NoPlacement:
            if active.count != 2:
                raise
            # Let the general engine handle insufficient visible devices,
            # busy cards and its existing count and memory diagnostics.
            return None
        if not devices:
            return None
        if checks:
            reasons = [
                f"{reason}. Rechecked activity with NVML ({checks})"
                for reason in reasons
            ]
        if len(devices) == 2:
            # Two independent replicas need two current idle observations.
            # A cached inventory is fine for scoring but cannot grant a pair.
            if (
                not fresh
                or len(set(devices)) != 2
                or active.rejected.intersection(devices)
            ):
                return None
            cards = {d.id: d for d in inventory.devices if d.id in devices}
            if len(cards) != 2 or any(
                not d.supported or d.idle is not True or d.free_bytes is None
                for d in cards.values()
            ):
                return None
            return devices, reasons, min(d.free_bytes for d in cards.values())
    card = next((d for d in inventory.devices if d.id == devices[0]), None)
    if card is None or not card.supported or card.free_bytes is None:
        return None
    return devices, reasons, card.free_bytes


def _recommend(graph, jobs, active, dense, state, generation, *, allow_pair=False):
    from ._planner import _profile
    from ._planner import _rank
    from ._tuning import _lookup

    # Only the graph description is reusable. Rank against the current
    # inventory, layout and calibration on every new request.
    with state.lock:
        if state.generation != generation or graph._mutation_generation != generation:
            raise RuntimeError("Graph changed during GPU placement")
        if state.profile is None:
            state.profile = _profile(graph, prepared=state)
        profile = state.profile
    inventory = active.inventory
    chosen = ()
    reasons = []
    for _, _, op, _, kw in jobs:
        plan = _rank(
            profile,
            op,
            kw,
            inventory,
            count=active.count,
            dense=dense,
            layout_calls=active.layout_calls.get((id(graph), op), 0),
            measured=_lookup(graph, op, kw, dense, inventory),
        )
        if not 1 <= plan.count <= (2 if allow_pair else 1) or (
            chosen and plan.devices != chosen
        ):
            return (), ()
        chosen = plan.devices
        reasons.append(plan.reason)
    return chosen, reasons


def _select(engine, active, graph, jobs, dense, native, build, *, single_use, paired):
    compact = getattr(graph, "_compact_csr", False)
    pair = len(active.requested or ()) == 2
    if (pair or active.count == 2) and not compact:
        return None
    snapshot = short = False
    if compact:
        storage = snapshot_storage(active, graph, single_use, jobs)
        if storage is None:
            return None
        snapshot, short = storage
        if snapshot:
            build = getattr(native, "_compact_snapshot", None)
            if build is None:
                return None
    else:
        if len(graph) > 1 << 18:
            return None
        from easygraph.classes.directed_graph import DiGraph
        from easygraph.classes.graph import Graph

        if type(graph) not in (Graph, DiGraph):
            return None
    state = active.state(graph)
    with state.lock:
        state.refresh()
        generation = state.generation
        parameters = _arguments(
            graph,
            jobs,
            None if compact else state.index,
            single_use=single_use,
            metrics=(
                not snapshot
                and hasattr(build, "_forest")
                and any(
                    job is not None
                    and job[2] not in ("pr", "bfs", "wcc", "kcore", "sssp", "dijkstra")
                    for job in jobs
                )
            ),
        )
    if not parameters:
        return None
    if any(op == "kcore" for op, _ in parameters) and not hasattr(
        getattr(native, "_CompactWorkflow", None), "_core"
    ):
        return None
    if pair:
        from ._upload import _pair_factory

        build = _pair_factory(native, len(graph), parameters)
        if build is None or (not short and not hasattr(build, "_device_allocations")):
            return None
    choice = _compact_choice(
        engine,
        active,
        native,
        jobs,
        lambda: _recommend(
            graph,
            jobs,
            active,
            dense,
            state,
            generation,
            # A multi-step graph.run may borrow one device for the
            # request. A plan needing two or different cards falls back
            # to the normal per-operation engine.
            allow_pair=single_use and snapshot and len(jobs) == 1,
        ),
        probe=pair or short or not snapshot,
        retained_pair=pair and not short,
    )
    if choice is None:
        return None
    chosen, reasons, free = choice
    if free < 256 << 20:
        return None
    if snapshot:
        from ._upload import _fits_snapshot

        weight = (
            graph._weight if any(k.get("weighted") for _, k in parameters) else None
        )
        if not _fits_snapshot(graph, weight, parameters, free):
            return None
        if not pair and len(chosen) == 2:
            from ._upload import _planned_pair

            build = _planned_pair(native, graph, weight, parameters, chosen)
            if build is None:
                return None
            pair = short = True
        if not short:
            active.size_compact_cache(
                active.requested
                or tuple(d.id for d in active.inventory.devices if d.supported),
                pool_ready=False,
            )
    usable = getattr(native, "_compact_cooperative", None)
    if not pair and (usable is None or not usable(chosen[0])):
        return None
    topology = getattr(native, "_CompactTopology", None)
    columns = None
    if not compact:
        with state.lock:
            columns = _columns(state, parameters)
        if columns is None:
            return None
    with state.lock:
        if state.generation != generation or graph._mutation_generation != generation:
            raise RuntimeError("Graph changed during GPU preparation")
        if any(op == "lcc" or "slots" in kw for op, kw in parameters):
            from ._prepared_graph import RequestGraph
            from ._triangles import simple_rows

            threshold = 512 if any(op == "lcc" for op, _ in parameters) else len(graph)
            if simple_rows(RequestGraph(state, None), 1, threshold) is None:
                return None
    return _Execution(
        generation,
        engine,
        active,
        graph,
        build,
        topology,
        chosen,
        parameters,
        reasons,
        columns,
        dense,
        jobs,
        snapshot=snapshot,
        transient=short,
        paired=paired,
    )


class _Execution:
    def __init__(
        self,
        generation,
        engine,
        config,
        graph,
        build,
        topology,
        devices,
        parameters,
        reasons,
        columns,
        dense,
        jobs,
        upload=False,
        snapshot=False,
        transient=False,
        paired=(),
    ):
        self.paired = paired
        self.companion = None
        self.snapshot = upload or snapshot
        self.upload = upload
        self.single_use = transient or upload
        self.transient = None
        self.topology = topology
        self.engine, self.config, self.source = engine, config, graph
        self.build, self.devices, self.parameters = build, devices, parameters
        self.reasons = reasons
        self.columns, self.dense, self.jobs = columns, dense, jobs
        self.state = config.state(graph)
        self.generation = generation
        self.weighted = any(kw.get("weighted") for _, kw in parameters)
        self.transfer_costs = self.weighted or (upload and not graph.is_directed())
        self.reverse = any(
            op in ("pr", "scc")
            or (op == "kcore" and kw["directed"])
            or (op == "closeness" and graph.is_directed() and i - 1 not in paired)
            for i, (op, kw) in enumerate(parameters)
        )

    def _sample_connected(self):
        """Try real edges only on an owned, already validated one-shot CSR."""
        if (
            not self.single_use
            or self.upload
            or len(self.parameters) != 1
            or len(self.devices) != 1
            or not self.snapshot
        ):
            return False, 0
        from ._compact import CSRGraph

        graph = self.source
        if type(graph) is not CSRGraph or len(graph._col) < 32 * len(graph):
            return False, 0
        from ._prepared_graph import _native

        native = _native()
        certify = getattr(native, "_compact_connected", None)
        first = getattr(native, "_graph_first_neighbors", None)
        if certify is None or first is None:
            return False, 0
        from ._components import _sample_plan

        if not _sample_plan(graph._row, graph._col)[2]:
            return False, 0
        pairs = first(graph._row, graph._col)
        if pairs is None:
            return False, 0
        return certify(self.devices[0], pairs), int(pairs.nbytes)

    def _prepare(self):
        if self.snapshot:
            options = {}
            if len(self.devices) == 2 and hasattr(self.build, "_linked"):
                paths = hasattr(self.build, "_device_allocations") and any(
                    op in ("bfs", "sssp", "dijkstra") for op, _ in self.parameters
                )
                options["exchange"] = (
                    self.reverse
                    or paths
                    or (
                        len(self.source) >= 65536
                        and len(self.source._col) <= 128 * len(self.source)
                        and any(op == "wcc" for op, _ in self.parameters)
                    )
                )
            return self.build(
                *self.devices,
                self.source._row,
                self.source._col,
                self.source._weight if self.transfer_costs else None,
                self.reverse,
                self.source.is_directed(),
                **options,
            )
        if self.columns is not None:
            return self.build(self.devices[0], *self.columns, self.reverse)
        if self.topology is not None:
            # A topology is host-only. Keep CPU inputs across fresh runs,
            # while releasing GPU scratch when this session ends. Every
            # new upload reads the current weight column.
            saved = getattr(self.source, "_compiled_topology", None)
            if saved is None or (self.reverse and not saved.incoming):
                saved = self.topology(self.source._row, self.source._col, self.reverse)
                self.source._compiled_topology = saved
            return self.build(
                self.devices[0],
                saved,
                self.source._weight if self.weighted else None,
            )
        return self.build(
            self.devices[0],
            self.source._row,
            self.source._col,
            self.source._weight if self.weighted else None,
            self.reverse,
        )

    def _refresh_costs(self, layout, changes):
        # The weights belong to an owned compact graph. Raw input buffers
        # are never retained and never appear in the patch queue.
        w = self.source._weight
        if not changes:
            layout._update_costs(None, w)
            return len(w), w.nbytes
        merged = changes[0] if len(changes) == 1 else np.concatenate(changes)
        positions = np.unique(merged)
        values = w[positions]
        layout._update_costs(positions, values)
        return len(positions), positions.nbytes + values.nbytes

    def _public(self, step, op, value):
        from ._prepared_graph import result_list
        from ._prepared_graph import result_mapping

        labels = self.state.labels
        if op in ("kcore", "bc", "closeness"):
            return result_list(value)
        if op == "lcc":
            from ._prepared_graph import RequestGraph
            from ._triangles import _coefficients

            return _coefficients(RequestGraph(self.state, None), value)
        if op in ("wcc", "scc"):
            from ._components import component_groups

            groups = component_groups(labels, value)
            return iter(groups) if op == "scc" else groups
        if op == "mst":
            return value
        if op == "ego_metrics":
            fields = self.parameters[step][1]["fields"]
            return {k: result_mapping(labels, row) for k, row in zip(fields, value)}
        if "slots" in self.parameters[step][1]:
            return result_mapping(labels, value)
        if op == "pr":
            return result_mapping(labels, value)
        if op == "bfs":
            value = np.where(value < 0, np.inf, value)
        if not self.state.compact and op in ("bfs", "dijkstra", "sssp"):
            from ._path_output import _ordered_path_mapping

            params = self.jobs[step][4]
            source = params["sources"][0] if op == "sssp" else params["source"]
            weight = (
                params.get("weight")
                if self.parameters[step][1].get("weighted")
                else None
            )
            row = _ordered_path_mapping(
                self.state, source, value, weight, integral=op == "bfs"
            )
        else:
            row = result_mapping(
                labels, value, paths=True, integral=op == "bfs", index=self.state.index
            )
        if op in ("sssp", "bellman_ford"):
            return {self.jobs[step][4]["sources"][0]: row}
        return row

    def _obtain_layout(self):
        """Use inside the state lock and a live cache request."""
        config = self.config
        if self.transient is not None:
            return self.transient, True
        if self.single_use:
            self.transient = self._prepare()
            return self.transient, False
        device = self.devices[0] if len(self.devices) == 1 else tuple(self.devices)
        layout = config.cache.borrow_compiled(
            self.state.key,
            device,
            reverse=self.reverse,
            weighted=self.weighted,
            patch=self._refresh_costs,
        )
        existing = layout is not None
        if not existing:
            layout = config.cache.get(
                self.state.key,
                "weight" if self.weighted else None,
                device,
                ("compiled.csr", self.reverse),
                self._prepare,
            )
            # Reuse the live request layout even when it exceeds
            # the post-request retention limit.
            if self.snapshot and config.cache.missing(
                self.state.key,
                "weight" if self.weighted else None,
                (device,),
                ("compiled.csr", self.reverse),
            ):
                self.transient = layout
        return layout, existing

    def execute(self, step, start):
        """Return None only when the general dispatcher must retry the operation."""
        op, kw = self.parameters[step]
        config = self.config
        if self.engine.cuda_devices_hidden() or config.pid != os.getpid():
            raise RuntimeError("Visible CUDA devices changed during a workflow")
        if self.source._mutation_generation != self.generation:
            raise RuntimeError("Graph changed during GPU execution")
        placement = (
            "explicit"
            if config.requested
            else "fixed_count"
            if config.count
            else "automatic"
        )
        with self.state.lock, config.cache.request(None):
            if self.state.generation != self.generation:
                raise RuntimeError("Graph changed during GPU execution")
            certified, sample_bytes = (
                self._sample_connected() if op == "wcc" else (False, 0)
            )
            shared = (
                op == "closeness"
                and self.companion is not None
                and self.companion[0] == step
            )
            existing = False
            if not certified and not shared:
                # Release the host column as soon as the upload finishes.
                guard = getattr(self.source, "_cost_guard", None)
                with guard if self.weighted and guard is not None else nullcontext():
                    if self.source._mutation_generation != self.generation:
                        raise RuntimeError("Graph changed during GPU execution")
                    layout, existing = self._obtain_layout()
            preliminary = 0
            staged = peer = compressed = None
            if certified:
                value = np.zeros(len(self.source), dtype=np.int32)
            elif shared:
                value = self.companion[1]
                self.companion = None
            elif op in ("bc", "closeness"):
                from ._compact_metrics import centrality

                value = centrality(self, layout, step, op, kw)
            elif op == "scc":
                value = layout._strong()
            elif op == "mst":
                from ._compact_metrics import forest

                value = forest(layout, self.state, self.dense, **kw)
            elif "slots" in kw:
                value = layout._ego(kw["slots"], len(kw["fields"]))
                if value is not None and op != "ego_metrics":
                    value = value[0]
            elif op == "lcc":
                value = layout._clustering()
            elif (
                op in ("bfs", "sssp", "dijkstra")
                and len(self.devices) == 2
                and hasattr(layout, "_device_allocations")
            ):
                value, sweeps, staged, peer, *_ = layout.query(
                    "sssp" if op == "dijkstra" else op, transport=True, **kw
                )
            elif op in ("wcc", "pr") and getattr(layout, "_linked", False):
                feedback = op == "pr" and self.engine._rank_precision.get() == "auto"
                value, sweeps, staged, peer, delta, sent, saved = layout.query(
                    op, feedback=feedback, transport=True, **kw
                )
                if feedback:
                    compressed = delta
            elif op == "wcc" and hasattr(layout, "_component_exchange"):
                value, sweeps, staged = layout._component_exchange()
            elif op == "kcore":
                value, sweeps = layout._core(**kw), 0
            elif (
                op == "pr"
                and hasattr(layout, "_rank_feedback")
                and self.engine._rank_precision.get() == "auto"
            ):
                value, sweeps, staged, compressed, sent, saved = layout._rank_feedback(
                    **kw
                )
            elif op == "pr" and hasattr(layout, "_rank_exchange"):
                value, sweeps, staged = layout._rank_exchange(**kw)
            elif op == "pr" and self.snapshot and hasattr(layout, "_rank_steps"):
                value, sweeps, preliminary = layout._rank_steps(
                    mixed=self.engine._rank_precision.get() == "auto", **kw
                )
            else:
                value, sweeps = layout.query(
                    "sssp" if op in ("dijkstra", "bellman_ford") else op, **kw
                )
            if value is None:
                return None
            if not self.dense:
                value = self._public(step, op, value)
            elif op == "kcore":
                value = value.astype(np.int64, copy=False)
            elif op in ("sssp", "bellman_ford"):
                value = value[None, :]
        if self.source._mutation_generation != self.generation:
            raise RuntimeError("Graph changed during GPU execution")
        info = {
            "backend": "cooperative",
            "operation": op,
            "devices": self.devices,
            "placement": placement,
            "reason": self.reasons[step],
            "solver": (
                "paired_device_csr"
                if len(self.devices) == 2
                else "verified_device_csr"
                if self.snapshot
                else "compiled_csr"
            ),
            "elapsed_ms": (perf_counter() - start) * 1000,
            "generation": self.generation,
            "retained_bytes": config.cache.bytes,
        }
        # Count logical CSR input per device. Derived indices, patch
        # transfers and the bytes of a reused result are separate.
        if shared:
            logical = 0
        elif self.columns is not None:
            logical = sum(x.nbytes for x in self.columns if x is not None)
        else:
            logical = self.source._row.nbytes + self.source._col.nbytes
            if self.transfer_costs and self.source._weight is not None:
                logical += self.source._weight.nbytes
            logical = int(logical) * len(self.devices)
        if certified:
            logical = sample_bytes
            info["solver"] = "sampled_spanning_tree"
            info["reason"] += ". Sampled edges connect every vertex"
            # Two endpoints, one parent per row and a single flag.
            info["sample_workspace_bytes"] = sample_bytes + 4 * (len(self.source) + 1)
        elif sample_bytes:
            # Count both uploads. The sample is freed before allocating
            # the full layout, so they do not add up to a peak.
            logical += sample_bytes
            info["reason"] += ". Incomplete sample, checked all edges"
        info.update(
            new_input_bytes=0 if existing else logical,
            reused_input_bytes=logical if existing else 0,
        )
        if shared:
            info.update(
                shared_with="bc",
                reason="Computed during the preceding betweenness traversal",
            )
        if staged is not None:
            info["staged_payload_bytes"] = staged
        if peer is not None:
            info["peer_payload_bytes"] = peer
        if op == "pr":
            info.update(rank_sweeps=sweeps, rank_float_steps=preliminary)
            if compressed is not None:
                # The codec reports bytes sent by the owners. The overall
                # transfer count above also includes receiver-side uploads.
                info.update(
                    rank_delta_steps=compressed,
                    rank_staged_bytes=sent,
                    rank_saved_bytes=saved,
                )
        self.engine._last.set(info)
        return value
