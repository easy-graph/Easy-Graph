"""Stable synchronous entry points for ordinary and GPU graph calls."""

from __future__ import annotations

import inspect
import sys

from functools import wraps
from typing import Any
from typing import Dict
from typing import Mapping
from typing import MutableMapping

from easygraph._gpu_operators import DIRECT_PUBLIC_FUNCTIONS
from easygraph._gpu_operators import call_binder


def _wrap_public_function(operation: str, original: Any):
    if not callable(original):
        raise TypeError(
            "EasyGraph public attribute {} is not callable".format(operation)
        )
    if is_direct_public_function(original):
        return original

    # Validate sources once, before selecting a backend.
    public = original
    guard = getattr(original, "_eg_source_check", None)
    if guard is not None:
        original = original.__wrapped__
    bind = call_binder(inspect.signature(original))

    @wraps(original)
    def synchronous_public_entry(*args, **kwargs):
        graph = args[0] if args else kwargs.get("G")
        compact = getattr(graph, "_compact_csr", False) is True
        if (
            operation in ("weak_wcc", "scc")
            and (compact or getattr(graph, "_eggpu_bulk_csr", False))
            and not graph.is_directed()
        ):
            # The compact backend also accepts bulk snapshots. Run the
            # public direction check before either can map weak_wcc to wcc.
            return original(*args, **kwargs)
        if compact:
            from easygraph.gpu._compact import public_query

            return public_query(graph, operation, bind(args, kwargs)[1])

        # A concurrent enable() can publish the module before dispatch exists.
        # The dispatcher itself checks for suspended and unconfigured calls.
        cooperative = sys.modules.get("easygraph.gpu._cooperative")
        dispatch = getattr(cooperative, "dispatch", None)
        if dispatch is not None:
            result = dispatch(operation, bind, args, kwargs)
            if result is cooperative._CPU_FALLBACK:
                return cooperative.fallback(
                    operation, lambda: original(*args, **kwargs)
                )
            if result is not cooperative._UNHANDLED:
                return result
        return original(*args, **kwargs)

    if guard is not None:
        synchronous_public_entry = guard(synchronous_public_entry)
    # Pickle resolves the final wrapper by its public, importable name.
    synchronous_public_entry.__module__ = "easygraph"
    synchronous_public_entry.__qualname__ = public.__name__
    synchronous_public_entry._eg_direct_original = public
    return synchronous_public_entry


def install_direct_public_api(namespace: MutableMapping[str, Any]) -> Mapping[str, Any]:
    """Install the 16 registered wrappers and the directed WCC entry point."""
    if not isinstance(namespace, MutableMapping):
        raise TypeError("EasyGraph export namespace must be mutable")
    installed: Dict[str, Any] = {}
    for operation, attribute in DIRECT_PUBLIC_FUNCTIONS:
        if attribute not in namespace:
            raise RuntimeError(
                "EasyGraph did not export required function {!r}".format(attribute)
            )
        wrapped = _wrap_public_function(operation, namespace[attribute])
        namespace[attribute] = wrapped
        installed[operation] = wrapped
    if "weakly_connected_components" in namespace:
        namespace["weakly_connected_components"] = _wrap_public_function(
            "weak_wcc", namespace["weakly_connected_components"]
        )
    return installed


def direct_original(function: Any) -> Any:
    """Return the original callable behind a direct public wrapper."""
    return getattr(function, "_eg_direct_original", function)


def is_direct_public_function(function: Any) -> bool:
    """Whether *function* is one of the stable direct-entry wrappers."""
    return hasattr(function, "_eg_direct_original")


__all__ = [
    "DIRECT_PUBLIC_FUNCTIONS",
    "direct_original",
    "install_direct_public_api",
    "is_direct_public_function",
]
