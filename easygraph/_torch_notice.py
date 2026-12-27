"""Installation notice shared with the stand-alone dependency probe."""

from ._optional import PYTORCH_INSTALL_URL
from ._optional import _emit_notice as warn_missing_torch


__all__ = ["PYTORCH_INSTALL_URL", "warn_missing_torch"]
