"""Explicit GPU sessions; importing this package does not start CUDA.

``Session.native`` uses one implementation for one or many devices.
``Session.arena`` retains the bounded single-device mutable-graph executor.
``Session.create`` selects between these using an inspectable capability policy.
Both execute version-bound operator requests and return owning host outputs.
"""

from .session import Session, OperatorRequest, OperatorSpec, StaleRequestError
from .contracts import QueryContract, GraphDescriptor, GraphVersion
from ._dispatch import SessionPlan, plan_session

__all__ = ["Session", "OperatorRequest", "OperatorSpec", "StaleRequestError",
           "QueryContract", "GraphDescriptor", "GraphVersion", "SessionPlan", "plan_session"]


def enable(devices=None, *, cache_bytes=256 << 20):
    """Enable automatic CUDA execution, or select explicit visible device IDs."""
    from ._cooperative import enable as configure
    configure(devices, cache_bytes=cache_bytes)


def disable():
    """Release retained cooperative views and restore the default dispatch."""
    from ._cooperative import disable as deactivate
    deactivate()


def last_execution():
    """Inspect the last dispatch decision for this calling context."""
    from ._cooperative import last_execution as inspect_last
    return inspect_last()


__all__ += ["enable", "disable", "last_execution"]


def ego_metrics(G, nodes=None, weight=None):
    """Return effective size, efficiency, constraint and hierarchy by node."""
    from inspect import signature
    from ._cooperative import dispatch, _UNHANDLED, _CPU_FALLBACK
    from easygraph.utils.gpu_runtime import call_without_gpu
    import easygraph as eg

    selected = tuple(nodes) if nodes is not None else None
    result = dispatch("ego_metrics", signature(ego_metrics), (G, selected, weight), {})
    if result is _UNHANDLED or result is _CPU_FALLBACK:
        names = ("effective_size", "efficiency", "constraint", "hierarchy")
        def separate():
            return {name: getattr(eg, name)(G, nodes=selected, weight=weight) for name in names}
        return call_without_gpu(separate) if result is _CPU_FALLBACK else separate()
    return result


__all__.append("ego_metrics")
