"""Shared handling for optional machine-learning dependencies."""

from contextlib import contextmanager

from ._torch_notice import PYTORCH_INSTALL_URL
from ._torch_notice import warn_missing_torch as _warn_missing_torch

try:
    import torch as _torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    _torch = None

HAS_TORCH = _torch is not None


def require_torch(feature="This feature"):
    if _torch is None:
        raise ImportError(
            "{} requires PyTorch. Install a build for your Python version and "
            "platform using {}, then restart Python.".format(
                feature, PYTORCH_INSTALL_URL
            )
        )
    return _torch


def warn_missing_torch():
    if not HAS_TORCH:
        _warn_missing_torch()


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
