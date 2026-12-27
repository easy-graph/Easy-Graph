"""Synchronous graph sequences. Each step sees the current graph generation."""

import sys

from collections.abc import Iterable
from contextlib import ExitStack
from contextlib import nullcontext
from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache
from inspect import signature
from operator import index
from time import perf_counter
from typing import Any
from typing import Optional
from typing import Tuple

import numpy as np

from . import _width_policy
from ._compact_dispatch import is_upload
from ._operations import _reusable_layout
from ._operations import array_mode
from ._operations import ego_names
from ._operations import function
from ._operations import operation
from ._operations import validate_output
from ._operations import workflow_graph


@dataclass(frozen=True)
class StepResult:
    operation: str
    cycle: int
    graph_index: int
    value: Any = field(repr=False)
    elapsed_ms: float
    backend: str
    devices: Tuple[int, ...]
    generation: int
    reason: Optional[str] = None
    placement: Optional[str] = None
    solver: Optional[str] = None
    retained_bytes: Optional[int] = None
    shared_with: Optional[str] = None
    rank_sweeps: Optional[int] = None
    rank_staged_bytes: Optional[int] = None
    rank_saved_bytes: Optional[int] = None
    rank_delta_steps: Optional[int] = None
    rank_float_steps: Optional[int] = None
    output_path: Optional[str] = None
    new_input_bytes: Optional[int] = None
    reused_input_bytes: Optional[int] = None
    staged_payload_bytes: Optional[int] = None
    peer_payload_bytes: Optional[int] = None
    collective_delivery_bytes: Optional[int] = None
    wcc_copy_saved_bytes: Optional[int] = None
    rank_prefetched_bytes: Optional[int] = None
    patch_h2d_bytes: Optional[int] = None
    weight_full_h2d_bytes: Optional[int] = None
    cow_d2d_bytes: Optional[int] = None
    transfer_saved_h2d_bytes: Optional[int] = None
    transfer_packed_h2d_bytes: Optional[int] = None
    transfer_pair_bytes: Optional[int] = None
    transfer_paired_values: Optional[int] = None
    transfer_cache_hits: Optional[int] = None
    transfer_packed_uploads: Optional[int] = None
    transfer_encoded_host_bytes: Optional[int] = None
    transfer_cache_bytes: Optional[int] = None
    initial_rank_h2d_bytes: Optional[int] = None
    initial_rank_resident_bytes: Optional[int] = None
    rank_sum_weight_full_h2d_bytes: Optional[int] = None
    rank_sum_patch_h2d_bytes: Optional[int] = None
    rank_sum_cow_d2d_bytes: Optional[int] = None
    digest_h2d_bytes: Optional[int] = None
    digest_d2h_bytes: Optional[int] = None
    digest_reused_bytes: Optional[int] = None
    adopted_bytes: Optional[int] = None


@dataclass(frozen=True, repr=False)
class Run:
    """Ordered results. Repeated operators never overwrite each other."""

    steps: Tuple[StepResult, ...]
    elapsed_ms: float
    cache: dict

    def __repr__(self):
        # A notebook should never try to format a billion-element return.
        kept = sum(s.value is not None for s in self.steps)
        devices = sorted({d for step in self.steps for d in step.devices})
        calls = sum(
            bool(s.devices)
            and s.backend in ("cooperative", "native")
            and s.shared_with is None
            for s in self.steps
        )
        from ._allocation_report import _size

        cached = _size(self.cache.get("bytes", 0))
        return (
            f"Run({len(self.steps)} steps in {self.elapsed_ms:.2f} ms, "
            f"{calls} GPU calls on {devices}, {kept} results, "
            f"{cached} cached at completion)"
        )

    def last(self, name, *, graph_index=None):
        """Return the last matching value, optionally on just one graph."""
        op = operation(name)
        for step in reversed(self.steps):
            if step.operation == op and (
                graph_index is None or graph_index == step.graph_index
            ):
                return step.value
        raise KeyError(name)


_PATHS = {"bfs", "sssp", "bellman_ford", "dijkstra"}


# Immutable operator names only. Source IDs, graph objects, keyword dictionaries
# and live device choices are bound again on each call.
_PRESETS = {
    "w1": ((0, "pr"), (0, "wcc"), (0, "bfs"), (0, "sssp")),
    "q3": ((0, None), (0, "bfs"), (0, "sssp"), (0, "wcc"), (0, "pr")),
    "w2": ((0, "bfs"), (0, None), (0, "sssp"), (1, "bfs"), (0, "sssp")),
    "w3": tuple((g, op) for g in (0, 1, 2, 0, 1, 2) for op in ("bfs", "sssp")),
}


def _expand(graphs, sequence, cycles):
    if callable(sequence):
        sequence = operation(sequence)
    name = sequence.lower() if isinstance(sequence, str) else None
    if name in _PRESETS:
        steps = _PRESETS[name]
    elif name is None and len(graphs) > 1:
        name = "indexed"
        steps = []
        for item in sequence:
            if not isinstance(item, (tuple, list)) or len(item) not in (2, 3):
                raise ValueError(
                    "Use (graph_index, operation[, options]) for multiple graphs"
                )
            slot, op = item[:2]
            if (
                isinstance(slot, (bool, np.bool_))
                or not isinstance(slot, (int, np.integer))
                or not 0 <= slot < len(graphs)
            ):
                raise ValueError("graph_index must identify an input graph")
            if not isinstance(op, str) and not callable(op):
                raise TypeError(
                    "Expected an operator name or function after graph_index"
                )
            steps.append((int(slot), op if len(item) == 2 else (op, item[2])))
    else:
        steps = [(0, x) for x in ([sequence] if name is not None else sequence)]
    required = {"w2": 2, "w3": 3, "indexed": len(graphs)}.get(name, 1)
    if len(graphs) != required:
        raise ValueError(f"Expected {required} graph(s) for this sequence")
    if cycles is None:
        cycles = 2 if name in ("w1", "w2", "w3") else 1
    if index(cycles) < 1 or not steps:
        raise ValueError("Supply at least one step and one cycle")
    return name, steps, index(cycles)


def _csr_batch(batch):
    """Reject booleans before position lookup or last-write deduplication."""
    from ._weight_updates import _OwnedBatch
    from ._weight_updates import packed_batch

    if type(batch) is _OwnedBatch or packed_batch(batch):
        return batch

    boolean = (bool, np.bool_)

    def checked(row):
        u, v, w = row
        if isinstance(u, boolean) or isinstance(v, boolean) or isinstance(w, boolean):
            raise ValueError("Boolean values are not valid endpoints or weights")
        return u, v, w

    # Keep ordinary sequences intact for the native bulk reader. An iterator
    # may supply either the batch or an individual row, so consume it only once.
    if type(batch) in (list, tuple):
        # Do not load an extension or allocate lookup buffers just to reject
        # a bad row. The bulk reader still checks bounds and edge existence.
        if len(batch) >= 64:
            plain = getattr(
                sys.modules.get("cpp_easygraph"), "_graph_plain_edits", None
            )
            if plain is not None and plain(batch):
                return batch
        for row in batch:
            if type(row) not in (list, tuple):
                break
            checked(row)
        else:
            return batch
    return map(checked, batch)


def _validate_updates(name, graphs, updates, cycles, weight, *, native=False):
    if name not in ("w2", "q3"):
        if updates is not None:
            raise ValueError("updates may only be supplied with W2 or Q3")
        return None
    label = name.upper()
    if updates is None or not isinstance(weight, str):
        raise ValueError(f"{label} requires explicit weight updates per cycle")
    if getattr(graphs[0], "_eggpu_frozen", False):
        changes = [graphs[0].patch(batch) for batch in updates]
        if len(changes) != cycles:
            raise ValueError(f"{label} requires one batch of updates per cycle")
        return changes
    if getattr(graphs[0], "_compact_csr", False):
        if weight != "weight":
            raise ValueError("Compact inputs store one column named 'weight'")
        from ._weight_updates import resolve_batches

        changes = resolve_batches(graphs[0], map(_csr_batch, updates))
        if len(changes) != cycles:
            raise ValueError(f"{label} requires one batch of updates per cycle")
        return changes
    changes = [tuple(tuple(change) for change in batch) for batch in updates]
    if len(changes) != cycles:
        raise ValueError(f"{label} requires one batch of updates per cycle")
    if native:
        from ._native_options import _update_weight

    for batch in changes:
        for u, v, value in batch:
            if not graphs[0].has_edge(u, v):
                raise ValueError(f"Unknown edge in {label}: {(u, v)!r}")
            if not isinstance(value, (int, float, np.integer, np.float32, np.float64)):
                raise ValueError("Expected finite nonnegative weights")
            if native:
                _update_weight(value, len(graphs[0]))
            elif value < 0 or not np.isfinite(float(value)):
                raise ValueError("Expected finite nonnegative weights")
    return changes


@lru_cache(maxsize=128)
def _validate_arguments(fn, names):
    # A sequence only supplies the graph positionally. Its keyword names
    # determine all Python argument-binding errors. Cache no caller objects.
    signature(fn).bind(None, **dict.fromkeys(names))


def _rank_options(graph, preset, weight):
    tol = 1e-6 / max(1, len(graph))
    if preset == "q3":
        return dict(weight=weight, alpha=0.85, tol=tol, max_iter=1000)
    return dict(alpha=0.85, tol=tol, max_iter=200)


def _compact_jobs(graphs, steps, preset, weight, sources, output):
    """Bind a built-in CSR workflow without re-parsing every operator name."""
    from ._compact import _ENTRIES
    from ._compact import CSRGraph

    # Check exactly the inputs on which compact preset validation depends.
    # Custom requests, borrowed uploads and user classes keep full validation.
    if weight is not None and (type(weight) is not str or weight != "weight"):
        return None
    for i, graph in enumerate(graphs):
        if (
            type(graph) is not CSRGraph
            or type(sources[i]) is not int
            or sources[i] not in graph
        ):
            return None
    array_mode(output)
    compiled = []
    for slot, op in steps:
        if op is None:
            compiled.append(None)
            continue
        graph = graphs[slot]
        if op == "pr":
            params = _rank_options(graph, preset, weight)
        elif op == "bfs":
            params = {"source": sources[slot]}
        elif op == "sssp":
            params = {"weight": weight, "sources": (sources[slot],)}
        elif op == "wcc":
            params = {}
        else:
            return None
        fn = _ENTRIES.get(op)
        if fn is None:
            return None
        _validate_arguments(fn, tuple(params))
        compiled.append((slot, graph, op, fn, params))
    return compiled


def _compile(graphs, steps, preset, weight, sources, output, *, native=False):
    if steps is _PRESETS.get(preset) and getattr(graphs[0], "_compact_csr", False):
        jobs = _compact_jobs(graphs, steps, preset, weight, sources, output)
        if jobs is not None:
            return jobs
    compiled = []
    for slot, item in steps:
        if item is None and preset in ("w2", "q3"):
            compiled.append(None)
            continue
        G = graphs[slot]
        if isinstance(item, str) or callable(item):
            name, kw = item, {}
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            name, options = item
            kw = dict(options)
        else:
            raise ValueError("Use an operation or (operation, options) for one graph")
        op = operation(name)
        if op == "ego_metrics":
            kw["metrics"] = ego_names(kw.get("metrics"))
        if preset == "q3" and op == "pr":
            kw.update(_rank_options(G, preset, weight))
        validate_output(G, op, kw, output, weight)
        if preset == "w1" and op == "pr":
            kw.update(_rank_options(G, preset, weight))
        if op in _PATHS:
            if op != "bfs":
                kw.setdefault("weight", weight)
            if op in ("bfs", "dijkstra"):
                kw.setdefault("source", sources[slot])
                selected = (kw["source"],)
            else:
                selected = kw.get("sources", (sources[slot],))
            # Check before deduplication: False and 0 are the same dict key,
            # but only the integer is a valid native CSR position.
            numeric = native and getattr(G, "_compact_csr", False)
            unique = {} if op not in ("bfs", "dijkstra") else None
            for label in selected:
                if (numeric and isinstance(label, (bool, np.bool_))) or label not in G:
                    raise ValueError(
                        f"Source node {label!r} for {op} is not in graph {slot}. "
                        "Check the values and types of your sources."
                    )
                if unique is not None:
                    unique[label] = None
            if unique is not None:
                kw["sources"] = tuple(unique)
        for key in ("nodes", "sources"):
            labels = kw.get(key)
            if labels is None or op in _PATHS:
                continue
            if op == "lcc" and key == "nodes":
                # A string or tuple can be one label. Preserve scalar returns.
                if labels in G:
                    continue
                if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
                    raise ValueError(f"Node {labels!r} for {op} is not in graph {slot}")
            if not isinstance(labels, (tuple, list)) or op in ("bc", "closeness"):
                kw[key] = list(labels) if op == "lcc" else tuple(labels)
            for label in kw[key]:
                if label not in G:
                    raise ValueError(f"Node {label!r} for {op} is not in graph {slot}")
        fn = function(op, G)
        _validate_arguments(fn, tuple(kw))
        compiled.append((slot, G, op, fn, kw))
    return compiled


def _dense_cpu(G, op, output, kw):
    if isinstance(output, np.ndarray):
        return output
    if op == "ego_metrics":
        columns = len(G) if kw.get("nodes") is None else len(kw["nodes"])
        result = np.empty((len(kw["metrics"]), columns), dtype=np.float64)
        for i, key in enumerate(kw["metrics"]):
            result[i] = _dense_cpu(G, key, output[key], kw)
        return result
    if op in ("wcc", "scc"):
        positions = {x: i for i, x in enumerate(G)}
        labels = np.empty(len(G), dtype=np.int32)
        for group in output:
            ids = [positions[x] for x in group]
            labels[ids] = min(ids)
        return labels
    if op == "mst":
        index = {v: i for i, v in enumerate(G)}
        return np.asarray(
            [(index[u], index[v]) for u, v, _ in output.edges], dtype=np.int64
        ).reshape(-1, 2)
    if op in ("kcore", "bc", "closeness") or op == "pr" and not hasattr(output, "get"):
        return np.asarray(output, dtype=np.int64 if op == "kcore" else np.float64)
    if op in ("lcc", "constraint", "effective_size", "efficiency", "hierarchy"):
        nodes = G if kw.get("nodes") is None else kw["nodes"]
        return np.fromiter(
            (output[v] for v in nodes), dtype=np.float64, count=len(nodes)
        )
    if op in ("sssp", "bellman_ford"):
        return np.asarray(
            [[output[s].get(v, np.inf) for v in G] for s in kw["sources"]],
            dtype=np.float64,
        ).reshape((len(kw["sources"]), len(G)))
    default = -1 if op == "bfs" else np.inf
    return np.fromiter(
        (output.get(v, default) for v in G),
        dtype=np.int32 if op == "bfs" else np.float64,
        count=len(G),
    )


def _budget(graphs, beta, weight, changes=None):
    """Budget for replicated outgoing CSR inputs. Round arrays like CuPy."""
    fraction = float(beta)
    if not 0 <= fraction <= 1:
        raise ValueError("beta must be a fraction in [0, 1]")

    def aligned(size):
        return ((size + 511) // 512) * 512

    sizes = []
    seen = set()
    for graph in graphs:
        if id(graph) in seen:
            continue
        seen.add(id(graph))
        if getattr(graph, "_compact_csr", False):
            m = len(graph._col)
            width = graph._future_weight_bytes(changes if graph is graphs[0] else None)
        else:
            count = None
            if getattr(graph, "cflag", False):
                from ._planner import _native_graph

                count = getattr(_native_graph(graph), "_graph_native_arc_count", None)
            m = count(graph) if count else sum(len(row) for row in graph.adj.values())
            width = 8
        sizes.append(
            aligned(4 * (len(graph) + 1))
            + aligned(4 * m)
            + (aligned(width * m) if weight is not None else 0)
        )
    baseline = max(sizes)
    return baseline + int(fraction * (sum(sizes) - baseline))


def _layout_calls(jobs, cycles):
    """Known per-operation layout reuse inside an otherwise new session."""
    calls = {}
    for job in jobs:
        if job is not None and _reusable_layout(job[1], job[2], job[4]):
            key = id(job[1]), job[2]
            calls[key] = calls.get(key, 0) + cycles
    return calls


def _recurring_layout_bytes(graphs, jobs, calls):
    """Target the two reusable CSR directions in a fresh, repeated walk.

    Include a compact path cost column only if a path consumes it. Allow
    space for the two row pointers, out-degree factors, sink mask, hub
    schedule and tile owners. No allocation or graph traversal here.
    """
    if len(graphs) != 1:
        return 0
    graph = graphs[0]
    if calls.get((id(graph), "pr"), 0) < 2:
        if (
            calls.get((id(graph), "bfs"), 0) < 16
            or len(graph) < 1 << 19
            or not graph.is_directed()
            or len(graph._col) < 8 * len(graph)
        ):
            return 0
        # A long BFS sequence may also keep both orientations. This only
        # raises the retention ceiling. The device admission check still
        # requires a suitable graph and room for the frontier workspace.
        return 8 * (len(graph._col) + len(graph) + 1) + 4096
    if not any(j and j[2] in ("bfs", "sssp", "dijkstra", "wcc") for j in jobs):
        return 0
    weighted = graph._weight is not None and any(
        j and j[2] in ("sssp", "dijkstra") and j[4].get("weight") == "weight"
        for j in jobs
    )
    n, m = len(graph), len(graph._col)
    costs = graph._weight.nbytes if weighted else 0
    return 8 * m + costs + 32 * (n + 1) + 4 * ((m + 511) // 512) + 8192


def _can_preload_weights(graphs, jobs):
    """An unweighted rank followed by a path reading the same byte column."""
    if len(graphs) != 1 or not getattr(graphs[0], "_compact_csr", False):
        return False
    weights = graphs[0]._weight
    if weights is None or weights.dtype != np.uint8:
        return False
    rank = False
    for job in jobs:
        if job is None:
            continue
        op, params = job[2], job[4]
        if op == "pr" and params.get("weight") is None:
            rank = True
        if op in ("sssp", "dijkstra") and params.get("weight") == "weight":
            return rank
    return False


def _fresh_preload(active, outer, graphs, jobs):
    return (
        active is not None
        and active is not outer
        and active.budget is None
        and active.cache.per_device_limit is None
        and _can_preload_weights(graphs, jobs)
    )


def _scope(devices, count, cache_bytes, per_device_limit=None, retention=None):
    from . import _cooperative as engine

    outer = engine.current()
    if outer is not None:
        if devices is None and count is None:
            if cache_bytes is None and per_device_limit is None and retention is None:
                return nullcontext()
            # A cache override must not silently widen a pinned selection.
            devices, count = outer.requested, outer.count
        if cache_bytes is None:
            cache_bytes = outer.budget
        if per_device_limit is None:
            per_device_limit = outer.cache.per_device_limit
        if retention is None:
            retention = outer.cache.policy
    return engine.use(
        devices,
        count=count,
        cache_bytes=cache_bytes,
        per_device_limit=per_device_limit,
        retention="demand" if retention is None else retention,
    )


def _snapshot_networkx(graphs, nx):
    """A NetworkX mutation has no EasyGraph generation. Scope copies to this run."""
    graph_type = getattr(nx, "Graph", None)
    if not isinstance(graph_type, type) or not any(
        isinstance(g, graph_type) for g in graphs
    ):
        return graphs
    from easygraph.convert import _convert_networkx

    copies = {}
    result = []
    for graph in graphs:
        if isinstance(graph, graph_type):
            if graph.is_multigraph():
                raise TypeError("GPU workflows require a simple Graph or DiGraph")
            key = id(graph)
            if key not in copies:
                copies[key] = _convert_networkx(graph, nx, to_nx=False, metadata=False)
            graph = copies[key]
        result.append(graph)
    return tuple(result)


class _StepConsumer:
    """Deliver completed steps in order, before discarding transient values."""

    def __init__(self, callback, keep):
        from contextvars import copy_context

        if not callable(callback):
            raise TypeError("on_step must be callable")
        self._call = callback
        self._context = copy_context()
        self._keep = keep
        self._next = 0

    def publish(self, history, final=False, pending=None):
        from dataclasses import replace

        while self._next < len(history):
            i = self._next
            step = history[i]
            if pending is not None and isinstance(step.value, pending):
                break
            self._next += 1
            retain = self._keep == "all" or (
                self._keep == "last" and final and self._next == len(history)
            )
            if not retain:
                history[i] = replace(step, value=None)
            # Keep the caller's context, outside the workflow's transient
            # device window and result layout.
            self._context.run(self._call, step)


def run(
    G,
    sequence="w1",
    *,
    source=None,
    graph_sources=None,
    weight="weight",
    devices=None,
    count=None,
    cycles=None,
    updates=None,
    output="python",
    keep="all",
    cache_bytes=None,
    beta=None,
    retention=None,
    dry_run=False,
    fuse=True,
    rank_precision=None,
    backend="auto",
    partition="vertices",
    transfer_cache_bytes=0,
    rank_start="uniform",
    snapshot=None,
    on_step=None,
    max_slowdown=_width_policy.DEFAULT,
):
    """Execute a named workload, a public EasyGraph function or a sequence.

    For example, run(G, [eg.pagerank, eg.bfs], source=0). Use a name or
    the actual function exported by EasyGraph in each step, optionally
    paired with a dict of arguments. Both forms use the same workflow
    options and return types. Arbitrary callbacks are not accepted.

    Automatic width favors fewer GPUs within max_slowdown of the best
    available cost (default 0.05). Use 0 to favor the lowest cost or 0.10
    to accept 10% extra. This is a preference on estimates or observed
    medians. Actual times may differ. Fixed counts and IDs take
    precedence. Native workflows compare one group for the whole sequence.

    backend="native" runs W1, W2, W3, Q3 or a sequence of core native requests
    in one versioned session with physical memory accounting. Use a native
    CUDA build and compatible devices. Automatic dispatch remains the default.
    For native execution, partition="work" targets equal counts of vertices
    plus arcs. The default partitions consecutive vertices equally.
    For repeated native weight uploads, transfer_cache_bytes optionally
    bounds a separate host cache per worker. It is off by default.
    Enabling it selects the dynamic FP64 solver.

    W1 accepts one graph. W2 takes (G, H) and one explicit batch of (u,v,value)
    changes per cycle. W3 takes (G,H,K). These presets default to two cycles.
    Q3 applies each batch to G before BFS, SSSP, WCC and weighted PageRank.
    Its cycle count defaults to len(updates). W2 and Q3 change the supplied
    live graph. With an input from eg.gpu.prepare, each run gets a private
    version of the frozen graph and leaves the snapshot intact. All inputs
    in that case must be prepared with the same device order and partition.
    Such runs use the native backend even when backend="auto".
    Other sequences default to one cycle. With backend="native" and Q3, set
    rank_start="previous" to keep one vector in host memory as the next
    initial guess, even with keep="none". With rank_start="resident", reuse
    the last converged vector only when every GPU still has its matching
    workspace. Otherwise start uniformly. The solver always checks
    convergence on the new weights.
    Set graph_sources for different source labels on different graphs.
    With multiple input graphs, a custom sequence uses zero-based
    (graph_index, name) or (graph_index, name, options) tuples. For example,
    run((G, H), [(1, "pr"), (0, "bfs", {"source": "a"}), (1, "wcc")]).
    Custom sequences do not apply weight updates. A compatible CPU or CUDA
    betweenness step followed by closeness on the same ordered sources
    can compute both in one traversal. Its full time is charged to the
    betweenness step. On a CSRGraph, adjacent full BFS and single-source
    paths with the same source can share a traversal when costs are all
    one or ignored. StepResult.shared_with identifies the producer.
    Automatic W2 and W3 may overlap independent single-GPU
    paths and their array transfers across GPUs. Overlapping step durations
    measure dispatch to collection and are not additive. Set fuse=False for
    independent, synchronous requests. Set rank_precision="fp64" to
    keep every PageRank step and exchange in double precision, or "auto"
    to allow reduced precision before the final full-precision check.
    The default inherits the enclosing scope (otherwise "auto").

    A NetworkX Graph or DiGraph is read once per run. A private copy keeps
    node order and edge attributes. W2 and Q3 update that copy only. To keep
    the same input across runs, convert once with eg.from_networkx(graph).

    Array output follows tuple(G) order. BFS uses -1 for unreachable vertices,
    weighted paths use infinity, and WCC/SCC store the smallest component index.
    SSSP and Bellman-Ford have one row per distinct source. Closeness follows
    the requested source order. ego_metrics returns one row per distinct
    metric in request order, defaulting to effective_size, efficiency,
    constraint and hierarchy. For structural-hole scores, nodes selects
    columns in first-occurrence order, including an empty selection.
    MST returns pairs of vertex indices, one row
    per forest edge, without creating another mutable graph on the GPU path.
    output='cupy' uses the same dense layouts, requires CUDA execution and
    returns CuPy arrays on a participating device. Check value.device.id
    and step.output_path ('device' or 'upload') before downstream use.
    keep='last' or 'none' limits retained outputs without skipping calls
    or their result delivery.
    beta sets a per-device retention budget between one largest input and
    all inputs. Standalone W2 and W3 default to 0.25. A surrounding use()
    scope or explicit cache_bytes takes precedence over that default.
    On budgeted native workflows, retention='planned' uses the next 32
    queries at most, stopping before an update. The native default uses
    only completed requests to rank evictions.
    Inspect retained graph buffers at completion with eg.gpu.memory_report(run).
    Set dry_run=True for a WorkflowPlan showing one cycle, its estimated
    device placements and retained array payloads without running operators
    or applying W2 or Q3 changes.
    on_step receives each completed StepResult in sequence order, including
    its value even with keep="none". Callbacks run synchronously, contribute
    to total elapsed time and are never called during a dry run. Treat the
    inputs and results as read-only. A callback exception stops delivery and
    propagates. Completed weight updates stay in place.

    For an offline dry run, pass snapshot= with an Inventory from eg.gpu.info(),
    a mapping or a JSON file. Only idle devices in the snapshot qualify.
    Local tuning does not apply.
    """
    from . import _cooperative as engine

    start = perf_counter()
    max_slowdown = _width_policy.validate(max_slowdown)
    consumer = None if on_step is None else _StepConsumer(on_step, keep)
    graphs = tuple(G) if isinstance(G, (list, tuple)) else (G,)
    if updates is not None and graphs and getattr(graphs[0], "_eggpu_bulk_csr", False):
        raise TypeError("Bulk CSR is immutable. Run updates on a mutable graph.")
    if any(getattr(g, "_eggpu_bulk_csr", False) for g in graphs):
        graphs = tuple(workflow_graph(g, weight) for g in graphs)
    nx = sys.modules.get("networkx")
    if nx is not None:
        graphs = _snapshot_networkx(graphs, nx)
    if any(getattr(g, "_eggpu_prepared", False) is True for g in graphs):
        from ._frozen_run import bind

        graphs, partition = bind(graphs, partition)
        if backend == "auto":
            backend = "native"
    offline = None
    if snapshot is not None:
        if dry_run is not True:
            raise ValueError("snapshot requires dry_run=True")
        from ._offline import read_snapshot

        offline = read_snapshot(snapshot)
    if not isinstance(rank_start, str) or rank_start not in (
        "uniform",
        "previous",
        "resident",
    ):
        raise ValueError("Expected rank_start='uniform', 'previous' or 'resident'")
    if isinstance(sequence, str) and sequence.lower() == "q3":
        if cycles is None and updates is not None:
            updates = tuple(updates)
            cycles = len(updates)
    preset, steps, cycles = _expand(graphs, sequence, cycles)
    if rank_start != "uniform" and (preset != "q3" or backend != "native"):
        raise ValueError(f"rank_start={rank_start!r} requires Q3 with backend='native'")
    if keep not in ("all", "last", "none"):
        raise ValueError("Expected keep=all/last/none")
    dense = array_mode(output)
    device_results = output == "cupy"
    sources = (source,) * len(graphs) if graph_sources is None else tuple(graph_sources)
    if len(sources) != len(graphs):
        raise ValueError("Expected one graph source per graph")
    if not isinstance(partition, str) or partition not in ("vertices", "work"):
        raise ValueError("Expected partition='vertices' or 'work'")
    if partition == "work" and backend != "native":
        raise ValueError("partition='work' requires backend='native'")
    if type(transfer_cache_bytes) is not int or not 0 <= transfer_cache_bytes < 2**63:
        raise ValueError(
            "transfer_cache_bytes must be a nonnegative integer below 2**63"
        )
    if transfer_cache_bytes and backend != "native":
        raise ValueError("transfer_cache_bytes requires backend='native'")
    if backend not in ("auto", "native"):
        raise ValueError("Expected backend='auto' or 'native'")
    native = backend == "native"
    changes = _validate_updates(preset, graphs, updates, cycles, weight, native=native)
    jobs = _compile(graphs, steps, preset, weight, sources, output, native=native)
    history = []
    if not isinstance(fuse, bool):
        raise TypeError("fuse must be True or False")
    paired = ()
    if (
        fuse
        and len(jobs) > 1
        and preset not in _PRESETS
        and any(j is not None and j[2] == "bc" for j in jobs)
    ):
        from . import _centrality_pair as pairing

        paired = pairing.opportunities(jobs)
    if (
        beta is None
        and preset in ("w2", "w3")
        and cache_bytes is None
        and (offline is not None or engine.current() is None)
    ):
        beta = 0.25
    if not isinstance(dry_run, bool):
        raise TypeError("dry_run must be True or False")
    if backend == "native":
        from ._native_run import native_run

        return native_run(
            graphs,
            jobs,
            cycles,
            changes,
            weight,
            devices=devices,
            count=count,
            cache_bytes=cache_bytes,
            beta=beta,
            retention=retention,
            output=output,
            keep=keep,
            dry_run=dry_run,
            rank_precision=rank_precision,
            partition=partition,
            transfer_cache_bytes=transfer_cache_bytes,
            rank_start=rank_start,
            max_slowdown=max_slowdown,
            start=start,
            offline=offline,
            consumer=consumer,
            fuse=fuse,
        )
    limit = _budget(graphs, beta, weight, changes) if beta is not None else None
    outer = engine.current() if offline is None else None
    if (
        preset == "w1"
        and fuse
        and cycles >= 2
        and consumer is None
        and max_slowdown == _width_policy.DEFAULT
        and output == "array"
        and keep == "all"
        and outer is None
        and devices is None
        and count is None
        and cache_bytes is None
        and limit is None
        and retention in (None, "demand")
        and getattr(graphs[0], "_compact_csr", False)
        and not graphs[0].is_directed()
    ):
        from ._parallel_w1 import try_w1

        result = try_w1(
            engine,
            graphs[0],
            jobs,
            cycles,
            sources[0],
            weight,
            rank_precision,
            dry_run,
            start,
            offline=offline,
        )
        if result is not None:
            return result
    if preset == "indexed" and retention is None and outer is None:
        retention = "planned"
    if offline is None:
        placement = _scope(devices, count, cache_bytes, limit, retention)
    else:
        from ._offline import preview_scope

        placement = preview_scope(
            offline, devices, count, cache_bytes, limit, retention
        )
    paths = {}
    path_plan = None
    layouts, offsets = jobs, None
    if (
        fuse
        and len(jobs) > 1
        and not (
            preset == "w1"
            and consumer is None
            and weight is not None
            and getattr(graphs[0], "_compact_csr", False)
            and getattr(graphs[0], "_nonunit", 0)
        )
        and any(
            job is not None
            and job[2] == "bfs"
            and getattr(job[1], "_compact_csr", False)
            for job in jobs[:-1]
        )
    ):
        from . import _unit_paths

        path_plan = _unit_paths.plan
        paths, layouts, offsets = path_plan(
            jobs, changes is not None or consumer is not None
        )
    if dry_run:
        from ._preview import preview

        # Validate borrowed columns normally. Keep their original shape for
        # the same first-use check as execution, without uploading anything.
        request = G if is_upload(G) else None
        if request is not None:
            G = request.host()
            graphs = (G,)
            layouts = jobs = [(i, G, op, fn, kw) for i, _, op, fn, kw in jobs]
            if offsets:
                layouts, _ = _unit_paths.layout_jobs(jobs, paths)

        previous = engine._last.set(None)
        try:
            with placement, engine.rank_policy(rank_precision), _width_policy.use(
                max_slowdown
            ):
                active = engine.current()
                compiler = (
                    request._compiler(engine, active, layouts)
                    if request is not None
                    else None
                )
                if request is not None and compiler is None and path_plan is not None:
                    paths, layouts, _ = path_plan(jobs, consumer is not None)
                snapshot = (request, *compiler[:2]) if compiler else None
                single_use = None
                if (
                    request is None
                    and offline is None
                    and not device_results
                    and len(graphs) == 1
                    and getattr(graphs[0], "_compact_csr", False)
                ):
                    from ._compact_dispatch import single_request

                    single_use = single_request(
                        active,
                        outer,
                        graphs[0],
                        layouts,
                        cycles,
                        consumer,
                        changes,
                        paired,
                    )
                calls = (
                    _layout_calls(layouts, cycles)
                    if active is not outer or snapshot
                    else {}
                )
                return preview(
                    active,
                    graphs,
                    jobs,
                    changes,
                    cycles,
                    output,
                    keep,
                    calls,
                    snapshot=snapshot,
                    owned_single_use=single_use,
                    preload_weights=_fresh_preload(active, outer, graphs, layouts),
                    preset=preset,
                    paired=paired,
                    paths=paths,
                    layouts=layouts,
                    fuse=fuse,
                )
        finally:
            engine._last.reset(previous)
    with placement, ExitStack() as stack:
        if max_slowdown != _width_policy.current.get():
            stack.enter_context(_width_policy.use(max_slowdown))
        if rank_precision is not None:
            stack.enter_context(engine.rank_policy(rank_precision))
        active = engine.current()
        compiled = None
        if is_upload(G):
            compiled = G.execution(engine, active, layouts, dense, cycles)
            if compiled is None:
                G = G.host(active, jobs)
                graphs = (G,)
                layouts = jobs = [(i, G, op, fn, kw) for i, _, op, fn, kw in jobs]
                if path_plan is not None:
                    paths, layouts, offsets = path_plan(jobs, consumer is not None)
        if device_results:
            if active is None or not active.probe():
                raise RuntimeError(
                    "output='cupy' requires a visible CUDA device. Use output='array'"
                    " to permit CPU execution."
                )
        elif (
            changes is not None
            and active is not None
            and (active.requested is not None or active.count is not None)
            and not engine.is_gpu_suspended()
        ):
            # Q3 writes before its first dispatch. Honor enclosing use() pins too.
            active.probe()
        if compiled is None and active is not None and active is not outer:
            active.layout_calls = _layout_calls(layouts, cycles)
            # No speculative transfer on caller-managed sessions or budgets.
            active.preload_weights = _fresh_preload(active, outer, graphs, layouts)
            if active.budget is None and active.cache.per_device_limit is None:
                active.recurring_bytes = _recurring_layout_bytes(
                    graphs, layouts, active.layout_calls
                )
        hints = None
        if active is not None and active.cache.policy == "planned":
            # Keep positions aligned without counting another physical read.
            hinted = (
                jobs
                if layouts is jobs
                else [None if k - 1 in paths else job for k, job in enumerate(jobs)]
            )
            hints = stack.enter_context(active.cache.plan(hinted, cycles))
        schedule = None
        pack = ()
        if preset in ("w2", "w3") and active is not None:
            from ._workflow_layout import can_overlap
            from ._workflow_layout import compression
            from ._workflow_layout import layout

            schedule = stack.enter_context(
                layout(
                    active,
                    graphs,
                    layouts,
                    changes,
                    dense,
                    active is not outer,
                    fuse=fuse,
                )
            )
            if schedule is None:
                pack = compression(active, graphs, layouts, changes)
        window = pending_type = None
        if (
            fuse
            and preset in ("w2", "w3")
            and active is not None
            and active.requested is None
            and active.count is None
            and can_overlap(graphs, dense)
        ):
            from ._path_window import PathWindow
            from ._path_window import PendingPath

            pending_type = PendingPath
            window = PathWindow(history)
            stack.callback(engine._path_window.reset, engine._path_window.set(window))
            stack.callback(window.drain)
        forward = {
            id(job[1]): id(job[1]) in pack
            for job in jobs
            if job is not None and job[2] in ("bfs", "sssp", "dijkstra", "wcc")
        }
        if compiled is None and not device_results and len(graphs) == 1:
            from ._compact_dispatch import select
            from ._compact_dispatch import single_request

            if single_request(
                active, outer, graphs[0], layouts, cycles, consumer, changes, paired
            ):
                compiled = select(
                    engine, active, graphs[0], layouts, dense, single_use=True
                )
            else:
                if offsets and paired:
                    compiled_pairs = {offsets[j] for j in paired}
                else:
                    compiled_pairs = paired
                compiled = select(
                    engine, active, graphs[0], layouts, dense, paired=compiled_pairs
                )
        reuse = engine._reuse_forward.set(forward)
        token = engine._array_output.set(dense)
        retained_arrays = engine._retain_arrays.set(
            dense is True and keep == "all" and cycles * len(jobs) > 1
        )
        next_path = None
        bundle = None
        shared = 0
        transient_bytes = new_input = None
        reused_input = 0
        try:
            for cycle in range(cycles):
                for j, job in enumerate(jobs):
                    if job is None:
                        if window is not None:
                            window.drain()
                            if consumer is not None:
                                consumer.publish(history)
                        if getattr(graphs[0], "_compact_csr", False):
                            graphs[0]._apply_changes(*changes[cycle])
                            continue
                        for u, v, value in changes[cycle]:
                            graphs[0][u][v][weight] = value
                        continue
                    slot, graph, op, fn, kw = job
                    if hints is not None:
                        hints.position = cycle * len(jobs) + j
                    # Suspended dispatch and native calls otherwise inherit
                    # the execution metadata of the preceding operation.
                    engine._last.set(None)
                    t0 = perf_counter()
                    generation = graph._mutation_generation if j in paths else None
                    value = None
                    if next_path is not None:
                        value = _unit_paths.deliver(graph, op, next_path, t0)
                        next_path = None
                        if value is None:
                            # A callback can change costs between logical steps.
                            compiled = None
                    if value is None and compiled is not None:
                        value = compiled.execute(offsets[j] if offsets else j, t0)
                        if transient_bytes is None and compiled.transient is not None:
                            transient_bytes = compiled.transient._device_allocation[1]
                        if value is None:
                            compiled = None
                    if value is None:
                        if bundle is not None:
                            value = pairing.deliver(graph, fn, kw, bundle, t0)
                            bundle = None
                        elif j in paired:
                            value, bundle = pairing.collect(graph, fn, kw)
                        else:
                            if window is not None:
                                window.arm(graph, op)
                            value = fn(graph, **kw)
                    deferred = window is not None and isinstance(value, PendingPath)
                    if window is not None and not deferred:
                        window.drain()
                    info = engine.last_execution() or {}
                    path = None
                    if device_results:
                        if deferred:
                            path = value.output_path
                        else:
                            from ._device_output import present

                            value, path = present(graph, op, value, kw, info)
                    elif dense and not deferred:
                        value = _dense_cpu(graph, op, value, kw)
                    elif op in ("wcc", "scc"):
                        value = list(value)
                    if generation is not None:
                        next_path = _unit_paths.collect(
                            graph,
                            paths[j],
                            generation,
                            value,
                            dense,
                            info,
                            deferred=deferred,
                            exposed=consumer is not None,
                        )
                        if next_path is None and offsets:
                            compiled = None
                    elapsed_ms = (perf_counter() - t0) * 1000
                    if info.get("shared_with") in ("bc", "bfs"):
                        shared += 1
                    info.update(
                        graph_index=slot,
                        cycle=cycle,
                        generation=getattr(graph, "_mutation_generation", 0),
                    )
                    if (
                        "elapsed_ms" not in info
                        and info.get("backend") != "cooperative"
                    ):
                        info.update(operation=op, elapsed_ms=elapsed_ms)
                        info.setdefault("backend", "default")
                        info.setdefault("devices", ())
                    engine._last.set(info)
                    final = cycle + 1 == cycles and j + 1 == len(jobs)
                    retained = keep == "all" or (keep == "last" and final)
                    history.append(
                        StepResult(
                            op,
                            cycle,
                            slot,
                            value if retained or consumer is not None else None,
                            elapsed_ms,
                            info.get("backend", "default"),
                            info.get("devices", ()),
                            info["generation"],
                            reason=info.get("reason"),
                            placement=info.get("placement"),
                            solver=info.get("solver"),
                            retained_bytes=info.get("retained_bytes"),
                            new_input_bytes=info.get("new_input_bytes"),
                            reused_input_bytes=info.get("reused_input_bytes"),
                            shared_with=info.get("shared_with"),
                            staged_payload_bytes=info.get("staged_payload_bytes"),
                            peer_payload_bytes=info.get("peer_payload_bytes"),
                            rank_prefetched_bytes=info.get("rank_prefetched_bytes"),
                            rank_sweeps=info.get("rank_sweeps"),
                            rank_staged_bytes=info.get("rank_staged_bytes"),
                            rank_saved_bytes=info.get("rank_saved_bytes"),
                            rank_delta_steps=info.get("rank_delta_steps"),
                            rank_float_steps=info.get("rank_float_steps"),
                            output_path=path,
                        )
                    )
                    # A later step can fall back to a different engine.
                    # Keep the counters from the steps that reported them.
                    if "sample_workspace_bytes" in info:
                        transient_bytes = info["sample_workspace_bytes"]
                    added = info.get("new_input_bytes")
                    if added is not None:
                        new_input = (new_input or 0) + added
                        reused_input += info["reused_input_bytes"]
                    if deferred:
                        window.bind(value, info, None)
                    del value
                    if consumer is not None:
                        consumer.publish(history, final, pending_type)
            if window is not None:
                window.drain()
                if consumer is not None:
                    consumer.publish(history, final=True)
        finally:
            if compiled is not None:
                compiled.transient = None
            engine._retain_arrays.reset(retained_arrays)
            engine._array_output.reset(token)
            engine._reuse_forward.reset(reuse)
        stats = engine.cache_info(allocations=True)
        if transient_bytes is not None:
            stats["transient_csr_bytes"] = transient_bytes
        if new_input is not None:
            stats.update(new_input_bytes=new_input, reused_input_bytes=reused_input)
        if window is not None and window.count:
            stats.update(
                pipelined_steps=window.count + window.followers,
                peak_pending=window.peak,
            )
            if window.followers:
                stats["pipelined_traversals"] = window.count
        if shared:
            stats["shared_traversals"] = shared
        if schedule is not None:
            stats.update(
                workflow_devices=schedule.ids,
                prefetched_graphs=schedule.ready,
                preparation_ms=schedule.preparation_ms,
            )
    return Run(tuple(history), (perf_counter() - start) * 1000, stats)


def _broker_candidates(size, constraint, limit):
    """Partition by primary score, keeping ties for the stable secondary key."""
    primary = np.where(np.isfinite(size), -size, np.inf)
    if limit < len(primary):
        threshold = np.partition(primary, limit - 1)[limit - 1]
        ids = np.flatnonzero(primary <= threshold)
    else:
        ids = np.arange(len(primary))
    tie = constraint[ids]
    order = np.lexsort((np.where(np.isfinite(tie), tie, np.inf), primary[ids]))
    return ids[order[:limit]]


def brokers(G, *, k=32, devices=None, count=None, output="python", profile=False):
    """Rank an undirected network's brokerage candidates, then run BFS and WCC.

    Select by highest effective size, then lowest constraint and node order.
    The final ranking uses exact Wasserman–Faust closeness on the full graph.
    With output="array", return the two metrics, distances and component labels
    in graph iteration order. Ranked candidates and the winner keep their labels.
    Set profile=True for a "profile" entry with each operation's time, actual
    backend, logical devices and available byte counters. Selection, sorting
    and Python output assembly are outside the operator times.
    """
    if G.is_directed() or G.is_multigraph() or not len(G) or index(k) <= 0:
        raise ValueError("Expected a nonempty undirected simple graph and positive k")
    if output not in ("python", "array"):
        raise ValueError("Expected output='python' or 'array'")
    if getattr(G, "cflag", False):
        G = G.py()
    with _scope(devices, count, None):
        labels = G.nodes if getattr(G, "_compact_csr", False) else tuple(G)
        return _broker_stages(lambda: G, labels, index(k), output, profile)


def _broker_stages(graph, labels, limit, output, profile):
    """Use the same stage boundaries for shared-input and rebuild measurements."""
    from ._prepared_graph import result_mapping

    fields = ("effective_size", "constraint")
    metrics = run(graph(), [("ego_metrics", dict(metrics=fields))], output="array")
    size, constraint = metrics.last("ego_metrics")
    candidates = [labels[i] for i in _broker_candidates(size, constraint, limit)]
    closeness = run(graph(), [("closeness", dict(sources=candidates))], output="array")
    scores = closeness.last("closeness")
    ranked = sorted(zip(candidates, scores), key=lambda item: -item[1])
    winner = ranked[0][0]
    tail = run(graph(), ["bfs", "wcc"], source=winner, output=output)
    if output == "python":
        size = result_mapping(labels, size)
        constraint = result_mapping(labels, constraint)
    result = dict(
        effective_size=size,
        constraint=constraint,
        ranked=ranked,
        source=winner,
        distances=tail.last("bfs"),
        components=tail.last("wcc"),
    )
    if profile:
        # Materialize only scalar counters. A profile must not keep
        # intermediate answers or graph objects alive.
        result["profile"] = tuple(
            dict(
                operation=step.operation,
                elapsed_ms=step.elapsed_ms,
                backend=step.backend,
                solver=step.solver,
                devices=step.devices,
                new_input_bytes=step.new_input_bytes,
                reused_input_bytes=step.reused_input_bytes,
                retained_bytes=step.retained_bytes,
            )
            for stage in (metrics, closeness, tail)
            for step in stage.steps
        )
    return result
