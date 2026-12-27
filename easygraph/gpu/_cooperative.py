"""Optional single-process execution on one or more visible CUDA devices."""

import os
import sys

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib import import_module
from operator import index
from threading import RLock
from time import perf_counter
from weakref import WeakKeyDictionary
from weakref import finalize
from weakref import ref

import numpy as np

from easygraph._gpu_context import cuda_devices_hidden
from easygraph._gpu_context import is_gpu_suspended

from . import _lazy_exports
from ._cooperative_cuda import UnsupportedInput
from ._cooperative_cuda import device_properties
from ._cooperative_cuda import pool_slack
from ._operations import ROW_METRICS
from ._operations import workflow_graph
from ._prepared_graph import DeviceViews
from ._prepared_graph import PreparedGraph
from ._prepared_graph import RequestGraph
from ._prepared_graph import _bulk_path_params
from ._prepared_graph import _UnsupportedWeight


__getattr__, __dir__ = _lazy_exports(
    globals(),
    {
        "Device": "._inventory",
        "_core_estimate": "._inventory",
        "_count": "._ordinals",
        "_ids": "._ordinals",
        "_rates": "._planner",
    },
)

_UNHANDLED = object()
_CPU_FALLBACK = object()
_config = None
_local = ContextVar("easygraph_scoped_configuration", default=None)
_reservation = ContextVar("easygraph_gpu_reservation", default=None)
_guard = RLock()
_rank_precision = ContextVar("easygraph_rank_precision", default="auto")
_array_output = ContextVar("easygraph_gpu_array_output", default=False)
_retain_arrays = ContextVar("easygraph_gpu_retain_arrays", default=False)
_routes = ContextVar("easygraph_gpu_routes", default=None)
_path_window = ContextVar("easygraph_path_window", default=None)
_reuse_forward = ContextVar("easygraph_gpu_reuse_forward", default=None)
_last = ContextVar("easygraph_gpu_execution", default=None)

_GROUPS = {
    **dict.fromkeys(("lcc", "scc", "kcore", "mst"), "topology"),
    **dict.fromkeys(("bfs", "dijkstra", "sssp", "bellman_ford"), "paths"),
    **dict.fromkeys(
        (
            "pr",
            "wcc",
            "bc",
            "closeness",
            "effective_size",
            "efficiency",
            "constraint",
            "hierarchy",
            "ego_metrics",
        ),
        "metrics",
    ),
}


def mygpu():
    """Load device inspection only if a call needs a placement decision."""
    from ._discovery import _placement_inventory

    return _placement_inventory()


class Configuration:
    def __init__(self, devices, cache_bytes, count=None):
        self.count = count
        # An offline snapshot supplies the candidate pool for each step.
        self.inventory, self.estimate = _reservation.get() or (None, None)
        self.pool = None
        self.updated = 0.0
        self._cupy_path = None
        self._cupy_until = 0.0
        if self.inventory is not None:
            self.updated = perf_counter()
            self.pool = tuple(d.id for d in self.inventory.devices)
            if devices is not None and not set(devices).issubset(self.pool):
                raise ValueError("Device outside the GPU snapshot")
            if count is not None and count > len(self.pool):
                raise ValueError(
                    "Requested more devices than the GPU snapshot contains"
                )
        self.requested = devices
        self.budget = cache_bytes
        self.cache = DeviceViews((256 << 20) if cache_bytes is None else cache_bytes)
        self.pageable_outputs = None
        self.sized = cache_bytes is not None
        self.graphs = WeakKeyDictionary()
        self.layout_calls = {}
        self.preload_weights = False
        self.recurring_bytes = 0
        self.devices = None
        self.pid = os.getpid()
        self.verified = set()
        self.rejected = set()
        self.nominal = {}
        self.splits = {}

    def record_inventory(self, report):
        """Timestamp a completed reading with the same clock used for expiry."""
        self.inventory = report
        self.updated = perf_counter()

    def inventory_due(self):
        """Refresh an all-busy NVML reading promptly on the next request.

        Utilization describes a past window of 1/6 to 1 second. After a
        job exits, an automatic session should not route three seconds of
        new requests to the CPU. Never wait here or infer a device is idle.
        """
        report = self.inventory
        if report is None:
            return True
        age = perf_counter() - self.updated
        if age > 3.0:
            return True
        if age < 1 / 6 or self.requested is not None or self.pool is not None:
            return False
        return (
            getattr(report, "telemetry", None) == "NVML"
            and bool(report.devices)
            and all(d.idle is False and not d.context_active for d in report.devices)
        )

    def state(self, graph):
        # Refresh may invalidate views before the executor opens a request.
        if self.cache._inspector is not None:
            self.cache.check_reentry()
        with _guard:
            state = self.graphs.get(graph)
            if state is None:
                state = PreparedGraph(graph, self.cache)
                self.graphs[graph] = state
                finalize(state, _release_views, ref(self.cache), state.key)
            return state

    def probe(self):
        # CuPy may still report devices from an earlier, initialized context.
        # A newly masked call must not dispatch to them or retain a fictitious
        # device assignment in a telemetry record.
        if cuda_devices_hidden():
            if self.requested is not None or self.count is not None:
                raise RuntimeError(
                    "No GPUs are visible to CuPy under CUDA_VISIBLE_DEVICES"
                )
            return ()
        if self.devices is not None:
            return self.devices
        try:
            from ._discovery import load_backend

            cp = load_backend()
        except (ImportError, OSError):
            if self.requested is not None or self.count is not None:
                raise RuntimeError(
                    "Install a CuPy build compatible with your CUDA driver"
                )
            self.devices = ()
            return self.devices
        try:
            n = cp.cuda.runtime.getDeviceCount()
            visible = tuple(range(n)) if self.requested is None else self.requested
            if self.pool is not None and self.requested is None:
                visible = self.pool
            if any(i < 0 or i >= n for i in visible):
                raise ValueError("GPU device index is outside the visible CUDA devices")
            if self.count is not None and self.count > n:
                raise ValueError(f"Requested {self.count} GPUs, only {n} visible")
            compatible = visible
        except (cp.cuda.runtime.CUDARuntimeError, OSError, RuntimeError) as exc:
            if self.requested is not None or self.count is not None:
                raise RuntimeError("The selected CUDA backend is unavailable") from exc
            compatible = []
        self.devices = tuple(compatible)
        return self.devices

    def _retention_limit(self, card, *, pool_ready=True):
        if card is None or card.free_bytes is None:
            return self.cache.capacity
        free = card.free_bytes
        limit = free // 4
        if self.recurring_bytes > limit and (
            card.idle is True
            or (card.context_active and card.compute_processes in (0, 1))
        ):
            # NVML excludes even *unused* CuPy blocks. Count them only
            # toward retention, never toward feasibility. Always leave a
            # quarter of the actual free bytes outside this cache.
            spare, quota = (
                pool_slack(card.id) if card.context_active and pool_ready else (0, None)
            )
            limit = min(self.recurring_bytes, (free + spare) * 3 // 5, free * 3 // 4)
            if quota is not None:
                limit = min(limit, quota)
        return limit

    def size_compact_cache(self, devices, *, pool_ready=True):
        """Apply the same per-device retention rule to either CUDA executor."""
        if not self.sized:
            # Large compact graphs otherwise thrash a small fixed cache even
            # if plenty of VRAM is available. This cap admits views lazily.
            if self.inventory is None:
                self.record_inventory(mygpu())
            # A shared ceiling derived from the smallest GPU can evict
            # every second replica on an otherwise empty pair. Budget
            # each device independently and retain only on first access.
            visible = {d.id: d for d in self.inventory.devices if d.supported}
            limits = {
                card: self._retention_limit(visible.get(card), pool_ready=pool_ready)
                for card in devices
            }
            if limits:
                self.cache.automatic_limits = limits
                self.cache.capacity = sum(limits.values())
            self.sized = True

    def choose(self, state, op, params):
        if self.cache.per_device_limit is not None and self.budget is None:
            self.cache.capacity = self.cache.per_device_limit * len(self.devices)
            self.sized = True
        if state.compact:
            self.size_compact_cache(self.devices)
        if self.requested is not None:
            return self.devices, None
        # Fixed ordinals never use placement history. Only the automatic
        # path needs to clear the receipt before a telemetry fallback.
        state.placement.detail = None
        if self.inventory_due():
            self.record_inventory(mygpu())
        if not self.inventory.devices:
            # Preserve a working CuPy runtime when the driver library cannot
            # be resolved independently (e.g. bundled platform loaders).
            return self.devices[: self.count or 1], None
        return state.placement.choose(
            op,
            state,
            params,
            self.devices,
            inventory=self.inventory,
            count=self.count,
            active=self.verified,
            dense=_array_output.get(),
            layout_calls=self.layout_calls.get((id(state.original), op), 0),
            preload_weights=self.preload_weights,
            preferred=(_routes.get() or {}).get(id(state.original)),
        )

    def rates(self, devices, operation):
        """Use hardware already queried for compatibility, including explicit IDs."""
        key = devices, operation
        if key not in self.splits:
            from ._planner import _rates

            cards = {d.id: d for d in self.inventory.devices} if self.inventory else {}
            selected = [cards.get(d) or self.nominal.get(d) for d in devices]
            self.splits[key] = _rates(selected, operation) if all(selected) else None
        return self.splits[key]

    def compatible(self, devices):
        import cupy as cp

        compile_error = getattr(
            getattr(cp.cuda, "compiler", None), "CompileException", RuntimeError
        )
        for d in devices:
            if d in self.verified:
                continue
            try:
                props = device_properties(
                    self.pid, d, cp.cuda.runtime.getDeviceProperties
                )
                if props["major"] < 6:
                    raise RuntimeError(
                        "FP64 atomics require compute capability 6.0 or later"
                    )
                with cp.cuda.Device(d):
                    from ._bundled_paths import probe

                    probe(cp, d)
            except (
                cp.cuda.runtime.CUDARuntimeError,
                OSError,
                RuntimeError,
                compile_error,
            ) as exc:
                # A fixed count permits substituting another compatible card.
                # Explicit IDs never permit substitution.
                if self.requested is not None or (
                    self.count is not None and self.count >= len(self.devices)
                ):
                    raise RuntimeError(
                        "The selected CUDA backend cannot run kernels"
                    ) from exc
                self.rejected.add(d)
                self.devices = tuple(i for i in self.devices if i not in self.rejected)
                return False
            from ._inventory import Device
            from ._inventory import _core_estimate

            capability = props["major"], props.get("minor", 0)
            sms = props.get("multiProcessorCount", 0)
            self.nominal[d] = Device(
                d,
                "",
                "",
                "",
                capability,
                sms,
                props.get("totalGlobalMem", 0),
                cores=_core_estimate(capability, sms),
                clock_mhz=(props.get("clockRate") or 0) // 1000,
                memory_mhz=(props.get("memoryClockRate") or 0) // 1000,
                memory_bus_bits=props.get("memoryBusWidth"),
                fp32_per_fp64=props.get("singleToDoublePrecisionPerfRatio"),
            )
            self.verified.add(d)
        return True


def _after_fork():
    global _guard, _config
    _guard = RLock()
    if _config is not None:
        _config = Configuration(_config.requested, _config.budget, _config.count)
    _local.set(None)
    _reservation.set(None)
    _routes.set(None)
    _path_window.set(None)
    _last.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _configuration(devices, count, cache_bytes):
    if devices is not None and count is not None:
        raise ValueError("specify either devices or count")
    capacity = None if cache_bytes is None else index(cache_bytes)
    if capacity is not None and capacity < 0:
        raise ValueError("cache_bytes must be nonnegative")
    # Validating explicit IDs needs neither telemetry nor placement.
    if devices is not None or count is not None:
        from ._ordinals import _count
        from ._ordinals import _ids

        devices, count = _ids(devices), _count(count)
    return Configuration(devices, capacity, count)


def enable(devices=None, *, count=None, cache_bytes=None):
    """Enable dispatch globally. IDs force a placement, count fixes its width."""
    global _config
    with _guard:
        _config = _configuration(devices, count, cache_bytes)
    _last.set(None)


def current():
    return _local.get() or (None if _reservation.get() is not None else _config)


@contextmanager
def rank_policy(mode):
    if mode is None:
        yield
        return
    if mode not in ("auto", "fp64"):
        raise ValueError("Expected rank_precision='auto' or 'fp64'")
    token = _rank_precision.set(mode)
    try:
        yield
    finally:
        _rank_precision.reset(token)


@contextmanager
def use(
    devices=None,
    *,
    count=None,
    cache_bytes=None,
    per_device_limit=None,
    retention="demand",
    rank_precision=None,
):
    """Scope a dispatcher and its retained graph views to the calling context."""
    if retention not in (
        "demand",
        "adaptive",
        "lru",
        "planned",
        "closure",
        "closure_refault",
    ):
        raise ValueError(
            "Expected retention='demand', 'adaptive', 'lru', 'planned', "
            "'closure' or 'closure_refault'"
        )
    if per_device_limit is not None:
        per_device_limit = index(per_device_limit)
        if per_device_limit < 0:
            raise ValueError("per_device_limit must be nonnegative")
    config = _configuration(devices, count, cache_bytes)
    config.cache.per_device_limit = per_device_limit
    config.cache.policy = retention
    token = _local.set(config)
    _last.set(None)
    try:
        with rank_policy(rank_precision):
            yield
    finally:
        _local.reset(token)


def cache_info(*, allocations=False):
    """Return live allocation accounting for the active dispatcher."""
    config = current()
    cache = config.cache if config is not None else DeviceViews(0)
    return cache.stats(allocations=allocations)


def disable():
    """Return subsequent calls to EasyGraph's original dispatch policy."""
    global _config
    with _guard:
        _config = None
    _last.set(None)


def last_execution():
    """Return the latest dispatch decision for the calling context."""
    info = _last.get()
    return None if info is None else dict(info)


def _release_views(storage, graph_key):
    cache = storage()
    if cache is not None:
        cache.release(graph_key)


def _positions(state, labels):
    """Key a repeatable selection by its node order without retaining labels."""
    if type(labels) not in (tuple, list, range, np.ndarray, np.memmap):
        return object()
    if len(labels) <= 256:
        return tuple(state.index[node] for node in labels)
    if type(labels) is range:
        return labels

    # Keep 32 large selections from pinning a second copy of their inputs.
    # Hash ordered positions in bounded chunks. Include the cardinality and
    # preserve duplicates, which matter for multi-source requests.
    from hashlib import sha256

    digest = sha256()
    compact = (
        state.compact
        and type(labels) in (np.ndarray, np.memmap)
        and labels.ndim == 1
        and labels.dtype.kind in "iu"
    )
    for start in range(0, len(labels), 8192):
        part = labels[start : start + 8192]
        if compact:
            positions = np.ascontiguousarray(part, dtype=np.uint64)
        else:
            positions = np.fromiter(
                (state.index[node] for node in part), dtype=np.uint64, count=len(part)
            )
        digest.update(positions)
    return len(labels), digest.digest()


def _request_key(state, op, params):
    """Use graph-local identities and parameter equality, even on hash collisions."""

    def token(name, value):
        if value is None:
            return None
        try:
            if name in ("source", "target"):
                return state.index[value]
            if name in ("nodes", "sources"):
                return _positions(state, value)
        except (KeyError, TypeError, ValueError, OverflowError):
            # The executor owns input validation and its public exceptions.
            return object()
        if type(value) in (bool, int, float, str, bytes):
            return value
        if isinstance(value, np.generic) and value.dtype.kind in "biuf":
            return value.item()
        return object()

    return (
        state.key,
        state.generation,
        op,
        tuple((name, token(name, value)) for name, value in sorted(params.items())),
    )


@lru_cache(maxsize=None)
def _executor(group):
    return import_module("._cooperative_" + group, __package__)


def fallback(operation, execute):
    """Record a completed ordinary call once, including its public return."""
    from easygraph.utils.gpu_runtime import call_without_gpu

    info = _last.get() or {}
    start = perf_counter()
    op = {"pagerank": "pr", "weak_wcc": "wcc"}.get(operation, operation)
    value = call_without_gpu(execute)
    observed = dict(
        info,
        backend="default",
        operation=op,
        devices=(),
        elapsed_ms=(perf_counter() - start) * 1000,
    )
    _last.set(observed)
    return value


def _compact_column(graph, operation, weight):
    """A missing or proven unit column can use the unweighted layout."""
    if graph._weight is None or (
        weight == "weight"
        and operation in ("sssp", "dijkstra", "bellman_ford", "pr", "bc", "closeness")
        and not graph._nonunit
    ):
        return None
    return weight


def _busy_snapshot(config):
    """Reuse a definite negative placement before loading the CUDA backend.

    The compact dispatcher may already have inspected every visible device.
    A negative observation can save a runtime import. Never turn it into a
    permanent empty device list, or use it to admit work on a GPU.
    """
    inventory = config.inventory
    if (
        inventory is None
        or config.devices is not None
        or config.pool is not None
        or config.requested is not None
        or config.count is not None
        or config.verified
        or config.pid != os.getpid()
        or config.cache.policy != "demand"
        or "cupy" in sys.modules
        or getattr(inventory, "telemetry", None) != "NVML"
        or not inventory.devices
        or config.inventory_due()
        or cuda_devices_hidden()
    ):
        return None
    if all(d.idle is False and not d.context_active for d in inventory.devices):
        return inventory


def _decline(op, reason, result=_CPU_FALLBACK):
    """Reject device-only output before handing a call to a host backend."""
    if _array_output.get() == "cupy":
        from ._device_output import unavailable

        unavailable(op, reason)
    _last.set({"backend": "default", "reason": reason})
    return result


# The C++ graph API uses dense results for these ordinary Python calls.
_NATIVE_DENSE = frozenset(
    (
        "pr",
        "bc",
        "closeness",
        "kcore",
        "sssp",
        "effective_size",
        "efficiency",
        "constraint",
        "ego_metrics",
    )
)


def dispatch(operation, bind, args, kwargs):
    global _config
    config = current()
    if config is None or is_gpu_suspended():
        if _array_output.get() == "cupy":
            return _decline(operation, "GPU dispatch is inactive")
        return _UNHANDLED
    # A report callback already owns the cache lock. Reject it before
    # taking the placement lock, which another thread can hold in reverse.
    if config.cache._inspector is not None:
        config.cache.check_reentry()
    _last.set(None)
    started = perf_counter()
    graph, params = bind(args, kwargs)
    op = {"pagerank": "pr", "weak_wcc": "wcc"}.get(operation, operation)
    native = bool(getattr(graph, "cflag", False))
    explicit_native = native and (
        config.requested is not None or config.count is not None
    )
    if native and not hasattr(graph, "_gpu_csr"):
        if explicit_native:
            raise RuntimeError(
                "Rebuild the GraphC/DiGraphC extension to support GPU devices or count."
            )
        return _decline(op, "native extension lacks graph snapshots")
    if graph is None or getattr(graph, "_mutation_generation", None) is None:
        return _decline(op, "graph without mutation tracking", _UNHANDLED)
    if getattr(graph, "_eggpu_bulk_csr", False) and params.get("target") is None:
        graph = workflow_graph(graph, params.get("weight"))
    compact = getattr(graph, "_compact_csr", False)
    if compact:
        from ._operations import validate_output

        validate_output(
            graph, operation, params, "array" if _array_output.get() else "python"
        )
    if operation == "mst" and graph.is_directed():
        if explicit_native or _array_output.get() == "cupy":
            from easygraph.utils.exception import EasyGraphNotImplemented

            raise EasyGraphNotImplemented(
                "GPU spanning trees require an undirected graph"
            )
        return _decline(op, "directed spanning forest uses the host implementation")
    if not (native or compact) and op in {
        "mst",
        "bfs",
        "dijkstra",
        "sssp",
        "bellman_ford",
    }:
        from easygraph.classes.directed_graph import DiGraph
        from easygraph.classes.graph import Graph

        # One cached edge list cannot represent two different views. Paths
        # and Prim read adj, while Kruskal reads edges.
        cls = type(graph)
        if cls not in (Graph, DiGraph) and isinstance(graph, Graph):
            base = DiGraph if isinstance(graph, DiGraph) else Graph
            if cls.edges is not base.edges or cls.adj is not base.adj:
                return _decline(op, "custom edge view requires the host implementation")
    if (
        graph.is_multigraph()
        or (operation in ("scc", "weak_wcc") and not graph.is_directed())
        or (operation == "wcc" and graph.is_directed())
    ):
        # The public graph-type decorator owns this error in all output modes.
        return _UNHANDLED
    if params.get("n_workers") is not None or not isinstance(
        params.get("weight"), (str, type(None))
    ):
        if explicit_native:
            raise RuntimeError(
                "GraphC GPU calls require a named weight and no CPU workers"
            )
        return _decline(op, "worker count or custom weight", _UNHANDLED)
    if native and op == "efficiency" and not _array_output.get():
        # Source validation may have removed every label. No device is needed.
        nodes = params.get("nodes")
        if type(nodes) is list and not nodes:
            return np.empty(0, dtype=np.float64)
    if ("nodes" in params and isinstance(params["nodes"], Iterator)) or (
        "sources" in params and isinstance(params["sources"], Iterator)
    ):
        return _decline(op, "single-pass input")
    if (
        not native
        and _reuse_forward.get() is None
        and not _array_output.get()
        and "cupy" not in sys.modules
        and config.pid == os.getpid()
        and operation
        in (
            "pagerank",
            "wcc",
            "weak_wcc",
            "bfs",
            "dijkstra",
            "sssp",
            "kcore",
            "bc",
            "closeness",
            "lcc",
            "bellman_ford",
            "scc",
            "mst",
            "effective_size",
            "efficiency",
            "hierarchy",
            "constraint",
            "ego_metrics",
        )
    ):
        from ._compact_workflow import direct

        selected = direct(sys.modules[__name__], config, graph, operation, params)
        if selected is not None:
            value = selected.execute(0, started)
            if value is not None:
                return value
    with _guard:
        if config.pid != os.getpid():
            config = _config = Configuration(
                config.requested, config.budget, config.count
            )
        busy = (
            _busy_snapshot(config) if compact and config.inventory is not None else None
        )
        devices = config.probe() if busy is None else ()
        state = config.state(graph) if devices or busy is not None else None
        if state is not None and config.cache.policy == "planned":
            config.cache.bind(state.key, graph)
    if state is None:
        return _decline(op, "no compatible CUDA device")
    executor = _executor(_GROUPS[op]) if busy is None else None
    with state.lock:
        state.refresh()
        # A label callback may run a nested query and refresh this same state.
        generation = state.generation
        if getattr(state, "_bulk", None) is not None:
            params = _bulk_path_params(state._bulk, op, params)
        if native and op == "sssp" and params.get("sources") is None:
            params["sources"] = state.labels
        if busy is not None:
            from ._placement_reasons import unavailable

            return _decline(op, unavailable(busy, None, 0))
        with _guard:
            while config.devices:
                selected, samples = config.choose(state, op, params)
                if not selected:
                    reason = "no feasible placement"
                    break
                if config.compatible(selected):
                    break
                state.placement.records.clear()
            else:
                selected = ()
                reason = "no compatible CUDA device"
        if not selected:
            if explicit_native:
                raise RuntimeError(f"GraphC GPU placement failed: {reason}")
            return _decline(op, reason)
        if compact and params.get("weight") is not None:
            params["weight"] = _compact_column(graph, op, params["weight"])
        placement = (
            "explicit"
            if config.requested is not None
            else "fixed_count"
            if config.count
            else "automatic"
        )
        prepared = RequestGraph(state, params.get("weight"))
        if generation != prepared.generation:
            raise RuntimeError("Graph changed during GPU placement")
        prepared.requires_neighborhood = (
            config.requested is None and state.placement.requires_neighborhood
        )
        native_api = native and not _array_output.get()
        prepared.array_output = bool(_array_output.get()) or (
            native_api and op in _NATIVE_DENSE
        )
        prepared.device_output = _array_output.get() == "cupy"
        if op == "pr":
            prepared.rank_precision = _rank_precision.get()
        window = _path_window.get()
        if window is not None:
            window.before(graph, selected)
            if (
                window.claim(graph, op)
                and compact
                and prepared.array_output
                and op in ("bfs", "sssp")
                and len(selected) == 1
                and len(devices) > 1
                and samples is None
            ):
                prepared.window = window
        prepared.preload_weights = (
            op == "pr" and config.preload_weights and params.get("weight") is None
        )
        if (
            op == "bfs"
            and config.budget is None
            and config.cache.per_device_limit is None
        ):
            prepared.bfs_queries = config.layout_calls.get((id(graph), op), 0)
        if len(selected) > 1 and (
            op in ROW_METRICS
            or op == "kcore"
            or (prepared.array_output and op in ("sssp", "bellman_ford"))
        ):
            prepared.rates = config.rates(selected, op)
        forward = _reuse_forward.get()
        if forward is not None:
            prepared.reuse_forward = id(graph) in forward
            prepared.pack_columns = forward.get(id(graph), False)
        start = perf_counter()
        try:
            with config.cache.request(_request_key(state, op, params)):
                value = executor.run(op, prepared, selected, **params)
        except UnsupportedInput as exc:
            # MST only declines costs outside FP64. A user mapping can raise
            # UnsupportedInput too, including after the forest was selected.
            if op == "mst" and not isinstance(exc, _UnsupportedWeight):
                raise
            if explicit_native:
                raise RuntimeError(
                    f"GraphC GPU {op} cannot run this input: {exc}"
                ) from exc
            return _decline(op, str(exc))
        if native_api:
            if op == "pr":
                value = value.tolist() if state.n else []
            elif op == "kcore":
                value = np.asarray(value, dtype=np.intc)
            elif op == "ego_metrics":
                # Native scores retain repeated requests. Only hierarchy is keyed by label.
                from ._prepared_graph import result_mapping

                labels = params.get("nodes")
                value = dict(zip(params["metrics"], value))
                if "hierarchy" in value:
                    value["hierarchy"] = result_mapping(
                        state.labels if labels is None else labels, value["hierarchy"]
                    )
            elif operation in ("wcc", "scc"):
                value = list(value)
        if graph._mutation_generation != generation:
            raise RuntimeError("Graph changed during GPU execution")
        used = prepared.rank_stats.get("devices", selected)
        if used == selected:
            state.placement.observe(samples, selected, perf_counter() - start)
        _last.set(
            {
                "backend": "cooperative",
                "operation": op,
                "devices": selected,
                "placement": placement,
                "reason": (
                    "Explicit CUDA device IDs"
                    if config.requested is not None
                    else state.placement.reason
                    or "CUDA runtime without detailed telemetry"
                ),
                "elapsed_ms": (perf_counter() - started) * 1000,
                "generation": state.generation,
                "retained_bytes": config.cache.bytes,
                "solver": prepared.solver,
                **(state.placement.detail or {}),
                **(
                    {"rank_prefetched_bytes": prepared.rank_prefetched_bytes}
                    if prepared.rank_prefetched_bytes is not None
                    else {}
                ),
                **prepared.rank_stats,
            }
        )
        if window is not None:
            from ._path_window import PendingPath

            if isinstance(value, PendingPath):
                return value
            window.drain()
        return value
