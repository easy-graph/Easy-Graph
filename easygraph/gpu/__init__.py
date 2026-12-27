"""Explicit GPU sessions; importing this package does not start CUDA.

``Session.native`` uses one implementation for one or many devices.
``Session.arena`` retains the bounded single-device mutable-graph executor.
``Session.create`` selects between these using an inspectable capability policy.
Both execute version-bound operator requests and return owning host outputs.
"""

from functools import lru_cache as _lru_cache
from importlib import import_module as _import_module

from ._discovery import mygpu


info = mygpu


# Device inspection needs neither the graph executor nor array libraries.
# Resolve the numerical entry points on first use and publish the
# actual objects so signatures, identity and pickling remain unchanged.
_LAZY = {
    name: module
    for module, names in (
        (
            ".session",
            ("Session", "OperatorRequest", "OperatorSpec", "StaleRequestError"),
        ),
        ("._inventory", ("Device", "Link", "Inventory")),
        ("._budgets", ("retention_budgets",)),
        ("._memory", ("prepare", "PreparedInput")),
        ("._allocation_report", ("DeviceMemory", "MemoryReport", "memory_report")),
        ("._link_probe", ("benchmark_links", "load_links")),
        ("._offline", ("read_snapshot",)),
        ("._profile_input", ("read_profile",)),
        ("._operations", ("operators",)),
        (".contracts", ("QueryContract", "GraphDescriptor", "GraphVersion")),
        ("._dispatch", ("SessionPlan", "plan_session")),
        ("._compact", ("CSRGraph", "from_csr")),
        ("._csr_archive", ("from_npz",)),
        ("._upload", ("run_csr",)),
        ("._preload", ("preload", "PreloadReport")),
        ("._coo", ("from_coo",)),
        ("._edgelist", ("from_edgelist",)),
        ("._pipeline", ("Run", "StepResult", "brokers", "run")),
        ("._preview", ("WorkflowPlan", "PlannedStep")),
        ("._planner", ("GraphProfile", "Recommendation", "graph_profile", "recommend")),
        ("._tuning", ("tune", "load_tuning")),
    )
    for name in names
}


def _lazy_exports(namespace, modules):
    """Expose original objects through both public and earlier module paths."""

    def resolve(name):
        module = modules.get(name)
        if module is None:
            raise AttributeError(
                f"module {namespace['__name__']!r} has no attribute {name!r}"
            )
        value = getattr(_import_module(module, __name__), name)
        namespace[name] = value
        return value

    def names():
        return sorted(set(namespace).union(modules))

    return resolve, names


__getattr__, __dir__ = _lazy_exports(globals(), _LAZY)


__all__ = [
    "Session",
    "OperatorRequest",
    "OperatorSpec",
    "StaleRequestError",
    "QueryContract",
    "GraphDescriptor",
    "GraphVersion",
    "SessionPlan",
    "plan_session",
    "retention_budgets",
    "prepare",
    "PreparedInput",
    "enable",
    "disable",
    "last_execution",
    "use",
    "cache_info",
    "memory_report",
    "MemoryReport",
    "DeviceMemory",
    "centralities",
    "ego_metrics",
    "Device",
    "Link",
    "Inventory",
    "info",
    "mygpu",
    "benchmark_links",
    "load_links",
    "operators",
    "read_snapshot",
    "read_profile",
    "GraphProfile",
    "Recommendation",
    "graph_profile",
    "recommend",
    "tune",
    "load_tuning",
    "Run",
    "StepResult",
    "WorkflowPlan",
    "PlannedStep",
    "brokers",
    "run",
    "CSRGraph",
    "from_csr",
    "from_npz",
    "run_csr",
    "preload",
    "PreloadReport",
    "from_coo",
    "from_edgelist",
]


def enable(devices=None, *, count=None, cache_bytes=None):
    """Enable automatic CUDA execution, or select explicit visible device IDs."""
    from ._cooperative import enable as configure

    configure(devices, count=count, cache_bytes=cache_bytes)


def disable():
    """Release retained cooperative views and restore the default dispatch."""
    from ._cooperative import disable as deactivate

    deactivate()


def last_execution():
    """Inspect the last dispatch decision for this calling context."""
    from ._cooperative import last_execution as inspect_last

    return inspect_last()


def centralities(
    G, sources=None, *, weight=None, normalized=True, endpoints=False, **options
):
    """Return a Run with betweenness and closeness for the same sources.

    Use result.last("bc") for all vertices and result.last("closeness")
    for the requested sources in order. CUDA and native CPU backends can
    share a traversal. Set fuse=False to run both algorithms independently.
    Options such as devices, count, output and dry_run go to gpu.run.
    """
    from ._pipeline import run

    ids = None if sources is None else tuple(sources)
    params = dict(sources=ids, weight=weight)
    if getattr(G, "_compact_csr", False):
        options.setdefault("output", "array")
    return run(
        G,
        [
            ("bc", dict(params, normalized=normalized, endpoints=endpoints)),
            ("closeness", params),
        ],
        **options,
    )


def ego_metrics(G, nodes=None, weight=None, *, metrics=None):
    """Return effective size, efficiency, constraint and hierarchy by node."""
    import easygraph as eg

    from ._cooperative import _CPU_FALLBACK
    from ._cooperative import _UNHANDLED
    from ._cooperative import dispatch
    from ._cooperative import fallback

    selected = tuple(nodes) if nodes is not None else None
    from ._operations import ego_names

    names = ego_names(metrics)
    if selected is not None and any(n not in G for n in selected):
        # Individual public metrics already preserve missing positions, including
        # the different native dense and label-keyed return conventions.
        return {
            name: getattr(eg, name)(G, nodes=selected, weight=weight) for name in names
        }
    result = dispatch(
        "ego_metrics", _ego_binder(), (G, selected, weight), {"metrics": names}
    )
    if result is _UNHANDLED or result is _CPU_FALLBACK:

        def separate():
            from easygraph.functions.structural_holes._rows import scores

            from ._cooperative import _array_output

            if getattr(G, "_compact_csr", False):
                return G._cpu(
                    "ego_metrics",
                    dict(nodes=selected, metrics=names, weight=weight),
                    _array_output.get(),
                )
            combined = scores(G, names, selected, weight, matrix=_array_output.get())
            if combined is not None:
                return combined
            return {
                name: getattr(eg, name)(G, nodes=selected, weight=weight)
                for name in names
            }

        return (
            fallback("ego_metrics", separate) if result is _CPU_FALLBACK else separate()
        )
    # Dense workflows receive a matrix directly in the requested row order.
    return result


@_lru_cache(maxsize=1)
def _ego_binder():
    from inspect import signature

    from easygraph._gpu_operators import call_binder

    return call_binder(signature(ego_metrics))


def use(
    devices=None,
    *,
    count=None,
    cache_bytes=None,
    per_device_limit=None,
    retention="demand",
    rank_precision=None,
):
    """Scope automatic or requested placement and a graph-view cache.

    cache_bytes limits total retained allocations. per_device_limit is a
    second ceiling on each GPU. Neither limit covers live scratch or outputs.
    Set retention="adaptive" to factor in transfer cost, or "lru" to evict
    the least recently used idle views. Set rank_precision="fp64" for
    double-precision PageRank computation and communication throughout.

    Pass devices to select visible IDs in order, or count to request a
    number of devices for each computation.
    """
    from ._cooperative import use as scope

    return scope(
        devices,
        count=count,
        cache_bytes=cache_bytes,
        per_device_limit=per_device_limit,
        retention=retention,
        rank_precision=rank_precision,
    )


def cache_info():
    """Inspect the active dispatcher's retained bytes, hits and evictions."""
    from ._cooperative import cache_info as inspect_cache

    return inspect_cache()
