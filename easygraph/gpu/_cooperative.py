"""Optional single-process execution on one or more visible CUDA devices."""

from collections.abc import Iterator
from contextvars import ContextVar
from importlib import import_module
from operator import index
import os
from threading import RLock
from time import perf_counter
from weakref import WeakKeyDictionary, finalize, ref

from ._cooperative_cuda import UnsupportedInput
from easygraph.utils.gpu_runtime import gpu_runtime_enabled, is_gpu_suspended

from ._prepared_graph import DeviceViews, PreparedGraph, RequestGraph

_UNHANDLED = object()
_CPU_FALLBACK = object()
_config = None
_guard = RLock()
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


class Configuration:
    def __init__(self, devices, cache_bytes):
        self.requested = devices
        self.cache = DeviceViews(cache_bytes)
        self.graphs = WeakKeyDictionary()
        self.devices = None
        self.pid = os.getpid()
        self.verified = set()
        self.rejected = set()

    def probe(self):
        if self.devices is not None:
            return self.devices
        try:
            import cupy as cp
        except (ImportError, OSError):
            if self.requested is not None:
                raise RuntimeError(
                    "Install a CuPy build compatible with your CUDA driver"
                )
            self.devices = ()
            return self.devices
        try:
            n = cp.cuda.runtime.getDeviceCount()
            visible = tuple(range(n)) if self.requested is None else self.requested
            if any(i < 0 or i >= n for i in visible):
                raise ValueError("GPU device index is outside the visible CUDA devices")
            compatible = visible
        except (cp.cuda.runtime.CUDARuntimeError, OSError, RuntimeError) as exc:
            if self.requested is not None:
                raise RuntimeError("The selected CUDA backend is unavailable") from exc
            compatible = []
        self.devices = tuple(compatible)
        return self.devices

    def compatible(self, devices):
        import cupy as cp

        compile_error = getattr(
            getattr(cp.cuda, "compiler", None), "CompileException", RuntimeError
        )
        for d in devices:
            if d in self.verified:
                continue
            try:
                if cp.cuda.runtime.getDeviceProperties(d)["major"] < 6:
                    raise RuntimeError(
                        "FP64 atomics require compute capability 6.0 or later"
                    )
                with cp.cuda.Device(d):
                    cp.arange(1, dtype=cp.int32).get()
            except (
                cp.cuda.runtime.CUDARuntimeError,
                OSError,
                RuntimeError,
                compile_error,
            ) as exc:
                if self.requested is not None:
                    raise RuntimeError(
                        "The selected CUDA backend cannot run kernels"
                    ) from exc
                self.rejected.add(d)
                self.devices = tuple(i for i in self.devices if i not in self.rejected)
                return False
            self.verified.add(d)
        return True


def _after_fork():
    global _guard, _config
    _guard = RLock()
    if _config is not None:
        _config = Configuration(_config.requested, _config.cache.capacity)
    _last.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def enable(devices=None, *, cache_bytes=256 << 20):
    """Enable lazy GPU dispatch. Explicit logical device IDs force that placement."""
    if devices is not None:
        devices = tuple(index(d) for d in devices)
        if not devices or len(devices) != len(set(devices)) or min(devices) < 0:
            raise ValueError(
                "devices must contain distinct nonnegative CUDA device indices"
            )
    capacity = index(cache_bytes)
    if capacity < 0:
        raise ValueError("cache_bytes must be nonnegative")
    global _config
    with _guard:
        _config = Configuration(devices, capacity)
    _last.set(None)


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
        cache.discard(graph_key)


def dispatch(operation, signature, args, kwargs):
    global _config
    config = _config
    if config is None or is_gpu_suspended():
        return _UNHANDLED
    _last.set(None)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    params = dict(bound.arguments)
    graph = params.pop("G", None)
    if getattr(graph, "cflag", False):
        # Native graphs keep their original API. When the legacy GPU switch is on,
        # a missing or unusable driver must still allow a CPU-native call.
        if config.requested is None and gpu_runtime_enabled():
            with _guard:
                visible = config.probe()
                if not visible or not config.compatible(visible[:1]):
                    _last.set(
                        {"backend": "default", "reason": "no compatible CUDA device"}
                    )
                    return _CPU_FALLBACK
        return _UNHANDLED
    if graph is None or getattr(graph, "_mutation_generation", None) is None:
        return _UNHANDLED
    if graph.is_multigraph():
        return _UNHANDLED
    if (operation in ("scc", "weak_wcc") and not graph.is_directed()) or (
        operation in ("mst", "wcc") and graph.is_directed()
    ):
        return _UNHANDLED
    if params.get("n_workers") is not None or not isinstance(
        params.get("weight"), (str, type(None))
    ):
        return _UNHANDLED
    if any(isinstance(params.get(key), Iterator) for key in ("nodes", "sources")):
        _last.set({"backend": "default", "reason": "single-pass input"})
        return _CPU_FALLBACK
    with _guard:
        if config.pid != os.getpid():
            config = _config = Configuration(config.requested, config.cache.capacity)
        devices = config.probe()
        if not devices:
            _last.set({"backend": "default", "reason": "no compatible CUDA device"})
            return _CPU_FALLBACK
        state = config.graphs.get(graph)
        if state is None:
            state = PreparedGraph(graph, config.cache)
            config.graphs[graph] = state
            finalize(graph, _release_views, ref(config.cache), state.key)
    op = {"pagerank": "pr", "weak_wcc": "wcc"}.get(operation, operation)
    executor = import_module("._cooperative_" + _GROUPS[op], __package__)
    with state.lock:
        state.refresh()
        with _guard:
            while config.devices:
                selected, samples = (
                    state.placement.choose(op, state, params, config.devices)
                    if config.requested is None
                    else (config.devices, None)
                )
                if config.compatible(selected):
                    break
                state.placement.records.clear()
            else:
                _last.set({"backend": "default", "reason": "no compatible CUDA device"})
                return _CPU_FALLBACK
        prepared = RequestGraph(state, params.get("weight"))
        start = perf_counter()
        try:
            value = executor.run(op, prepared, selected, **params)
        except UnsupportedInput as exc:
            _last.set({"backend": "default", "reason": str(exc)})
            return _CPU_FALLBACK
        if graph._mutation_generation != state.generation:
            raise RuntimeError("Graph changed during GPU execution")
        state.placement.observe(samples, len(selected), perf_counter() - start)
        _last.set(
            {
                "backend": "cooperative",
                "operation": op,
                "devices": selected,
                "placement": "automatic" if config.requested is None else "explicit",
                "generation": state.generation,
                "retained_bytes": config.cache.bytes,
            }
        )
        return value
