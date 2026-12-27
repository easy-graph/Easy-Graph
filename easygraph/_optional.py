"""Shared handling for optional machine-learning dependencies."""

import sys
import warnings

from contextlib import contextmanager
from functools import lru_cache as _lru_cache


__all__ = [
    "HAS_TORCH",
    "PYTORCH_INSTALL_URL",
    "contextmanager",
    "optional_torch_modules",
    "require_torch",
    "warn_missing_torch",
]


PYTORCH_INSTALL_URL = "https://pytorch.org/get-started/locally/"


def _emit_notice(*, stacklevel=2):
    warnings.warn(
        "EasyGraph: PyTorch is not installed for Python"
        f" {sys.version_info.major}.{sys.version_info.minor}. Core graph algorithms and"
        " the C++ backend remain available. For PyTorch-based features, install a"
        f" compatible build using {PYTORCH_INSTALL_URL} and restart Python.",
        UserWarning,
        stacklevel=stacklevel,
    )


@_lru_cache(maxsize=1)
def _load_torch():
    """Keep dependency checks out of ordinary graph construction."""
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return None
    return torch


# A probe loaded directly by filename checks the environment immediately.
# Importing the package keeps Torch lazy until a feature asks for it.
if not __package__:
    _torch = _load_torch()
    HAS_TORCH = _torch is not None


def __getattr__(name):
    if name in {"HAS_TORCH", "_torch"}:
        module = _load_torch()
        globals().update(_torch=module, HAS_TORCH=module is not None)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"HAS_TORCH", "_torch"})


def require_torch(feature="This feature"):
    module = _load_torch()
    if module is None:
        raise ImportError(
            f"{feature} requires PyTorch. Install a build for your Python version and "
            f"platform using {PYTORCH_INSTALL_URL}, then restart Python."
        )
    return module


def warn_missing_torch():
    if _load_torch() is None:
        _emit_notice(stacklevel=3)


@contextmanager
def optional_torch_modules():
    """Allow absent optional packages, while preserving unrelated import errors."""
    try:
        yield
    except ModuleNotFoundError as error:
        if error.name not in {
            "torch",
            "torch_geometric",
            "torch_scatter",
            "torch_sparse",
            "sklearn",
        }:
            raise
