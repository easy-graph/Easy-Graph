"""Prepare the historical wildcard exports without publishing raw algorithms."""

import sys

from importlib import import_module

from ._direct_dispatch import install_direct_public_api


_MODULES = (
    "classes",
    "convert",
    "datapipe",
    "datasets",
    "exception",
    "experiments",
    "functions",
    "ml_metrics",
    "model",
    "nn",
    "readwrite",
    "utils",
)


def _collect():
    root = sys.modules["easygraph"]
    modules = [import_module("easygraph." + name) for name in _MODULES]
    optional = import_module("easygraph._optional")
    namespace = {}
    namespace["_HAS_TORCH"] = optional.HAS_TORCH
    namespace["_require_torch"] = optional.require_torch
    namespace["_warn_missing_torch"] = optional.warn_missing_torch
    # The old dotted imports bind the package itself as the public name
    # ``easygraph`` in addition to attaching each submodule to that package.
    namespace["easygraph"] = root
    # Preserve the public imports historically re-exported via utils.HIF.
    for name in ("fastjsonschema", "requests"):
        try:
            getattr(root.utils, name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
    # Reuse lazy wrappers and their bound signatures.
    existing = vars(root)
    for module in modules:
        names = getattr(module, "__all__", None)
        if names is None:
            names = [name for name in tuple(vars(module)) if not name.startswith("_")]
        for name in names:
            if name not in root._SUBMODULES:
                namespace[name] = existing.get(name, getattr(module, name))
    install_direct_public_api(namespace)
    return namespace


exports = _collect()
