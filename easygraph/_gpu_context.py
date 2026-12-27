"""Shared dispatch switch. Importing this module does not initialize Graph or torch."""

import os

from contextvars import ContextVar


_gpu_suspended = ContextVar("easygraph_gpu_suspended", default=False)
# CPU and CUDA implementations can share a centrality traversal.
_centrality_pair = ContextVar("easygraph_bc_closeness", default=None)


def is_gpu_suspended():
    return _gpu_suspended.get()


def call_without_gpu(fn):
    token = _gpu_suspended.set(True)
    try:
        try:
            import cpp_easygraph
        except ImportError:
            return fn()
        native_call = getattr(cpp_easygraph, "_call_without_gpu", None)
        return native_call(fn) if native_call is not None else fn()
    finally:
        _gpu_suspended.reset(token)


_TRUE_VALUES = {"1", "TRUE", "ON", "YES"}


def _env_true(name):
    return os.environ.get(name, "").strip().upper() in _TRUE_VALUES


def cuda_devices_hidden():
    """Honor an explicit CPU-only request even if CUDA already cached its IDs."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    return mask is not None and mask.strip() in ("", "-1")


def require_cuda_visibility():
    if cuda_devices_hidden():
        raise RuntimeError("No GPUs are visible under CUDA_VISIBLE_DEVICES")


def gpu_runtime_enabled():
    # This is the legacy opt-in flag. Actual device visibility is checked
    # at the execution boundary, independently of this thread-local switch.
    return not is_gpu_suspended() and _env_true("EASYGRAPH_ENABLE_GPU")


def gpu_strict_errors():
    return _env_true("EASYGRAPH_GPU_STRICT_ERRORS")
