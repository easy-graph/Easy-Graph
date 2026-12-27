"""A read-only estimate for one cycle of a validated graph sequence."""

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from typing import Optional
from typing import Tuple

from . import _cooperative as engine
from ._operations import EGO_NAMES
from ._operations import array_mode
from ._pipeline import _PATHS
from ._planner import _device_memory
from ._planner import _eligible
from ._planner import _NoPlacement
from ._planner import _ordinary_reason
from ._planner import _planning_inventory
from ._planner import _profile
from ._planner import _rank
from ._planner import _sizing_params
from ._planner import _supported
from ._planner import graph_profile
from ._tuning import _lookup
from ._workflow_layout import _assignment
from ._workflow_layout import _updated_profile


@dataclass(frozen=True)
class _PathSize:
    """Only the CSR metadata needed for a fixed path workspace."""

    nodes: int
    arcs: int
    weight_bytes: int
    unit_weights: bool


@dataclass(frozen=True)
class PlannedStep:
    operation: str
    graph_index: int
    devices: Tuple[int, ...]
    memory_per_device: int
    reason: str
    array_bytes: Optional[int] = None


@dataclass(frozen=True)
class WorkflowPlan:
    """One predicted cycle. Memory is the largest estimate on any one GPU.

    The retained output byte count covers array payloads over all cycles,
    excluding Python container overhead and short-lived working storage.
    Forests use an upper bound of n-1 edges until connectivity is known.
    A missing count means the result is a Python object of unknown size.
    """

    steps: Tuple[PlannedStep, ...]
    cycles: int
    per_device_limit: Optional[int]
    retained_array_bytes: Optional[int]
    updates_per_cycle: Tuple[int, ...]
    device_results: bool = False
    offline: bool = False

    def __repr__(self):
        source = "Offline snapshot" if self.offline else "Live inventory"
        return (
            f"WorkflowPlan({source} estimate, {len(self.steps)} steps × "
            f"{self.cycles} cycles, devices={self.devices}, "
            f"retained_array_bytes={self.retained_array_bytes})"
        )

    @property
    def devices(self):
        return tuple(dict.fromkeys(d for s in self.steps for d in s.devices))

    def to_dict(self):
        row = dict(asdict(self), devices=self.devices)
        if not self.offline:
            del row["offline"]
        return row


def _array_size(op, n, params):
    if (op == "ego_metrics" or op in EGO_NAMES) and params.get("nodes") is not None:
        n = len(params["nodes"])
    if op == "ego_metrics":
        return n * 8 * len(params["metrics"])
    if op in ("sssp", "bellman_ford"):
        return n * 8 * len(params["sources"])
    if op == "mst":
        return 16 * max(n - 1, 0)
    if op == "closeness" and params.get("sources") is not None:
        return 8 * len(params["sources"])
    return n * (4 if op in ("bfs", "wcc", "scc") else 8)


def _device_peaks(steps, peaks, cycles, keep, inventory, offline):
    """Include earlier results on their owners at each step of the last cycle."""
    free = {
        d.id: d.free_bytes if d.free_bytes is not None else d.total_bytes
        for d in inventory.devices
    }
    retained = dict.fromkeys(free, 0)
    if keep == "all" and cycles > 1:
        for step in steps:
            retained[step.devices[0]] += (cycles - 1) * step.array_bytes
    for i, step in enumerate(steps):
        owner = step.devices[0]
        required = peaks.get(i) or (step.memory_per_device,) * len(step.devices)
        if keep == "all":
            required = tuple(n + retained[d] for d, n in zip(step.devices, required))
            peaks[i] = required
            retained[owner] += step.array_bytes
        peak = max(required)
        if peak != step.memory_per_device:
            steps[i] = replace(step, memory_per_device=peak)
        if offline:
            continue
        for device, need in zip(step.devices, required):
            if free[device] < need:
                raise _NoPlacement(
                    f"Insufficient free memory on GPU {device} for {step.operation} "
                    f"with output='cupy' ({need} bytes required)"
                )


def _owned_steps(config, graph, layouts, steps, inv, single_use):
    """Price only layouts the owned-graph compiler can actually request."""
    from ._compact_dispatch import eligible
    from ._compact_dispatch import snapshot_storage

    if not steps or not steps[0].devices or not 0 < len(graph) <= 1 << 27:
        return steps
    if not eligible(engine, config, allow_pair=single_use):
        return steps
    storage = snapshot_storage(config, graph, single_use, layouts)
    if not storage or not storage[0]:
        return steps
    pair = len(steps[0].devices) == 2
    if pair and not (
        len(config.requested or ()) == 2 or (single_use and len(layouts) == 1)
    ):
        return steps
    from ._prepared_graph import _native

    native = _native()
    required = ("_CompactWorkflow", "_compact_snapshot", "_compact_cooperative")
    if any(getattr(native, name, None) is None for name in required):
        return steps
    from ._compact_workflow import _arguments

    plan = _arguments(graph, layouts, single_use=single_use)
    if not plan or (
        any(op == "kcore" for op, _ in plan)
        and not hasattr(native._CompactWorkflow, "_core")
    ):
        return steps
    return _snapshot_steps(
        (graph, native, plan),
        steps,
        inv,
        bool(config.requested),
        owned=True,
        transient=storage[1] or pair,
    )


def _snapshot_steps(snapshot, steps, inv, explicit, *, owned=False, transient=True):
    """Do not quote a sharded working estimate for a replicated snapshot."""
    from ._upload import _pair_factory
    from ._upload import _snapshot_floor

    if not steps or not steps[0].devices:
        return steps
    devices = steps[0].devices
    if len(devices) > 2 or any(step.devices != devices for step in steps):
        return steps
    graph, native, plan = snapshot
    cards = {d.id: d for d in inv.devices if d.id in devices}
    if len(cards) != len(devices):
        return steps
    if len(devices) == 2 and (
        _pair_factory(native, len(graph), plan) is None
        or not hasattr(native, "_compact_pair_bytes")
        or (not explicit and not all(d.idle is True for d in cards.values()))
    ):
        return steps
    # Only borrowed undirected rows need costs to verify reverse arcs.
    verify_reverse = not owned and not graph.is_directed()
    cost = (
        graph._weight
        if verify_reverse or any(k.get("weighted") for _, k in plan)
        else None
    )
    need = _snapshot_floor(graph, cost, plan)
    if need is None or any((d.free_bytes or 0) < need for d in cards.values()):
        return steps
    # The driver rechecks the current free memory before allocating.
    # Include the margin in the display only when it raises the estimate.
    kind = "private" if transient else "retained"
    detail = f", allow {need / (1 << 20):,.1f} MiB free per GPU for a {kind} snapshot"
    return [
        replace(step, memory_per_device=need, reason=step.reason + detail)
        if step.memory_per_device < need
        else step
        for step in steps
    ]


def preview(
    config,
    graphs,
    jobs,
    changes,
    cycles,
    output,
    keep,
    calls,
    *,
    preload_weights=False,
    snapshot=None,
    owned_single_use=None,
    preset=None,
    paired=(),
    paths=(),
    layouts=None,
    fuse=True,
):
    """Inspect one hardware snapshot without altering graph or dispatcher state."""
    inv = _planning_inventory(config, engine.mygpu)
    offline = getattr(inv, "telemetry", None) == "snapshot"
    dense = array_mode(output)
    pinned = config.requested
    if (
        output == "cupy"
        and not offline
        and not inv.devices
        and engine.cuda_devices_hidden()
    ):
        raise _NoPlacement(
            "output='cupy' requires a visible GPU under CUDA_VISIBLE_DEVICES"
        )
    # A live CuPy runtime can work without independent driver telemetry.
    unconfirmed = output == "cupy" and not offline and not inv.devices and inv.cupy
    available = {
        d.id: d
        for d in inv.devices
        if _supported(inv, d) and d.id not in config.rejected
    }
    if pinned and not unconfirmed and not set(pinned).issubset(available):
        if offline:
            raise ValueError(
                "Explicit IDs must be compatible idle GPUs in the snapshot"
            )
        raise ValueError("Explicit GPU IDs must be compatible visible CUDA devices")
    layout = (
        _assignment(config, graphs, layouts or jobs, changes, dense, inv, fuse=fuse)
        if preset in ("w2", "w3")
        else ()
    )
    eligible = None
    profiles = {}
    peaks = {}
    device_results = output == "cupy" and not unconfirmed
    # Only the centrality workspace depends on sampled distances.
    sizing_only = (
        pinned
        and config.estimate is None
        and not any(job and job[2] in ("bc", "closeness") for job in jobs)
    )
    transient_csr = False
    if snapshot is not None:
        request, native, _ = snapshot
        predicted = request._profile(native) if not pinned else None
        if predicted is not None:
            profiles[id(graphs[0])] = predicted
            transient_csr = (
                len(calls) == 1 and sum(calls.values()) == len(layouts or jobs) * cycles
            )
        elif not pinned:
            snapshot = None
    updated = False
    steps = []
    for position, job in enumerate(jobs):
        if job is None:
            updated = True
            continue
        slot, graph, op, _, params = job
        size = _array_size(op, len(graph), params) if dense else None
        reason = _ordinary_reason(graph, op, params)
        if reason or graph.is_multigraph():
            reason = reason or "Multigraph input uses the ordinary backend"
            if (
                (pinned or config.count is not None)
                and getattr(graph, "cflag", False)
                and not hasattr(graph, "_gpu_csr")
            ):
                raise _NoPlacement(
                    "Rebuild the GraphC/DiGraphC extension to support GPU devices or"
                    " count."
                )
            if output == "cupy":
                raise _NoPlacement(
                    f"output='cupy' needs a CUDA placement for {op} ({reason})"
                )
            steps.append(PlannedStep(op, slot, (), 0, reason, size))
            continue
        if unconfirmed:
            reason = (
                "Cannot confirm a CUDA placement for output='cupy' without telemetry"
            )
            steps.append(PlannedStep(op, slot, (), 0, reason, size))
            continue
        if (
            position - 1 in paths
            and steps[-1].devices
            and (not paths[position - 1][2] or (changes is None and not graph._nonunit))
        ):
            steps.append(
                replace(
                    steps[-1],
                    operation=op,
                    array_bytes=size,
                    reason="Can share the preceding BFS traversal on unit costs",
                )
            )
            continue
        if position - 1 in paired and steps[-1].devices:
            steps.append(
                PlannedStep(
                    op,
                    slot,
                    steps[-1].devices,
                    steps[-1].memory_per_device,
                    "Can share the previous betweenness traversal",
                    size,
                )
            )
            continue
        key = id(graph)
        if key in profiles:
            profile = profiles[key]
        elif sizing_only and op in _PATHS and getattr(graph, "_compact_csr", False):
            profile = _PathSize(
                len(graph),
                len(graph._col),
                graph._weight_bytes,
                graph._weight is not None and not graph._nonunit,
            )
        else:
            profile = profiles[key] = (
                _profile(graph, sizing_only=True)
                if sizing_only
                else graph_profile(graph)
            )
        editing = updated and graph is graphs[0]
        if editing and getattr(graph, "_compact_csr", False):
            profile = _updated_profile(profile, graph, changes)
        sizing = _sizing_params(graph, op, params)
        memory = None
        if pinned:
            devices = pinned
            reason = "Explicit CUDA device IDs, bypassing load-based selection"
        else:
            if eligible is None:
                eligible = _eligible(inv, available, config.verified)
            plan = _rank(
                profile,
                op,
                sizing,
                inv,
                count=config.count,
                eligible=eligible,
                dense=dense,
                layout_calls=calls.get((key, op), 0),
                preload_weights=preload_weights,
                transient_csr=transient_csr,
                measured={}
                if editing or offline
                else _lookup(graph, op, params if op == "lcc" else sizing, dense, inv),
            )
            devices, reason = plan.devices, plan.reason
            if layout and any(c.devices == (layout[slot],) for c in plan.candidates):
                devices = (layout[slot],)
                reason = (
                    "The workflow's graph layouts fit the planned per-device budgets"
                )
            memory = 0
            for option in plan.candidates:
                if option.devices == devices:
                    memory = option.memory_per_device
                    break
            if device_results and not devices:
                raise _NoPlacement(
                    f"output='cupy' needs a CUDA placement for {op} ({reason})"
                )
        if pinned or (len(devices) > 1 and (device_results or op == "closeness")):
            required = _device_memory(
                profile, op, sizing, dense, devices, available, memory
            )
            memory = max(required)
            if min(required) < memory:
                peaks[len(steps)] = required
        if config.estimate is not None and devices:
            config.estimate.add(
                profile,
                op,
                sizing,
                devices,
                () if pinned or layout else plan.candidates,
            )
        steps.append(PlannedStep(op, slot, devices, memory, reason, size))
    if snapshot is not None:
        steps = _snapshot_steps(snapshot, steps, inv, bool(pinned))
    elif owned_single_use is not None:
        steps = _owned_steps(config, graphs[0], layouts, steps, inv, owned_single_use)
    retained = 0 if keep == "none" else None
    if dense and keep != "none":
        retained = (
            steps[-1].array_bytes
            if keep == "last"
            else cycles * sum(s.array_bytes for s in steps)
        )
    updates = ()
    if changes:
        compact = getattr(graphs[0], "_compact_csr", False)
        updates = tuple(len(batch[0]) if compact else len(batch) for batch in changes)
    if device_results:
        _device_peaks(steps, peaks, cycles, keep, inv, offline)
    if offline:
        from ._offline import check_steps

        check_steps(inv, steps, peaks)
    return WorkflowPlan(
        tuple(steps),
        cycles,
        config.cache.per_device_limit,
        retained,
        updates,
        device_results=device_results,
        offline=offline,
    )
