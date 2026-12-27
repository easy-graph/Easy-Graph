"""EasyGraph public API with on-demand optional application exports.

Importing a subpackage such as ``easygraph.gpu`` does not initialize unrelated
machine-learning, drawing and dataset modules. Graph construction and the
synchronous analytics entry points also work without these applications.
"""

from importlib import import_module as _import_module
from importlib.machinery import PathFinder as _PathFinder
from sys import modules as _modules
from threading import RLock as _RLock

from ._version import __version__ as __version__


# Preserve the root import warning without invoking optional import hooks.
if _modules.get("torch") is None and _PathFinder.find_spec("torch") is None:
    from ._torch_notice import warn_missing_torch as _warn_missing_torch

    _warn_missing_torch()

_legacy_lock = _RLock()
_legacy_loaded = False
_SUBMODULES = frozenset(
    (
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
        "egmgpu_control",
        "gpu",
    )
)


def _load_legacy_exports():
    global _legacy_loaded
    if _legacy_loaded:
        return
    # Let importlib serialize initialization. A recursive lookup sees no
    # exports yet and raises AttributeError just like any other missing name.
    exports = _import_module("._legacy_exports", __name__).exports
    with _legacy_lock:
        if not _legacy_loaded:
            # Keep submodule bindings and references handed out while the
            # full namespace was being prepared. Publish the rest together.
            namespace = globals()
            namespace.update({k: v for k, v in exports.items() if k not in namespace})
            _legacy_loaded = True


def mygpu(*, check=False):
    """List logical CUDA devices and compatibility via easygraph.gpu.info."""
    from .gpu import info

    return info(check=check)


def _direct_function(name, operation):
    from ._direct_dispatch import _wrap_public_function

    original = getattr(_import_module(".functions", __name__), name)
    wrapped = _wrap_public_function(operation, original)
    with _legacy_lock:
        return globals().setdefault(name, wrapped)


def __getattr__(name):
    if name in _SUBMODULES:
        return _import_module("." + name, __name__)
    if name.startswith("_") and name != "__all__":
        raise AttributeError("module 'easygraph' has no attribute {!r}".format(name))
    if name in {
        "Graph",
        "DiGraph",
        "MultiGraph",
        "MultiDiGraph",
        "GraphC",
        "DiGraphC",
        "EGGPUBulkGraph",
        "read_eggpu_csr",
    }:
        value = getattr(_import_module(".classes", __name__), name)
        globals()[name] = value
        return value
    if not _legacy_loaded and name != "__all__":
        from ._gpu_operators import DIRECT_PUBLIC_FUNCTIONS

        if name == "weakly_connected_components":
            return _direct_function(name, "weak_wcc")
        for operation, attr in DIRECT_PUBLIC_FUNCTIONS:
            if attr == name:
                return _direct_function(name, operation)
        # Resolve graph primitives before optional application exports.
        # Look up file formats before asking for the full algorithm namespace.
        for part in (
            ".exception",
            ".classes",
            ".convert",
            ".utils",
            ".readwrite",
            ".functions",
        ):
            module = _import_module(part, __name__)
            if part == ".readwrite":
                attr = getattr(module, name, None)
            elif part == ".functions":
                attr = module._primitive(name)
            else:
                attr = vars(module).get(name)
                if (
                    part == ".utils"
                    and attr is None
                    and name.startswith(("from_", "to_"))
                ):
                    matrix = _import_module(".utils.convert_to_matrix", __name__)
                    if name in matrix.__all__:
                        attr = getattr(matrix, name)
            if callable(attr) and (
                getattr(attr, "__module__", "") or ""
            ).startswith("easygraph."):
                globals()[name] = attr
                return attr
    _load_legacy_exports()
    if name == "__all__":
        # Recompute so a subsequently imported public submodule keeps the same
        # wildcard visibility as the original root without a static __all__.
        return [key for key in tuple(globals()) if not key.startswith("_")]
    if name in globals():
        return globals()[name]
    if not globals()["_HAS_TORCH"] and name in {
        "Hypergraph",
        "BaseHypergraph",
        "load_structure",
    }:
        globals()["_require_torch"](name)
    raise AttributeError("module 'easygraph' has no attribute {!r}".format(name))


def __dir__():
    _load_legacy_exports()
    return sorted(globals())
