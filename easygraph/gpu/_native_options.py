"""Parameter checks shared by native planning and execution."""

from math import isfinite

import numpy as np


POLICIES = (
    "lru",
    "scratch_first",
    "gdsf",
    "closure",
    "closure_refault",
    "closure_lru",
    "closure_search",
)


def _update_weight(value, order):
    """Check every assignment before FP64 conversion or deduplication."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or value < 0
    ):
        raise ValueError("Expected finite nonnegative weights")
    if isinstance(value, (int, np.integer)) and int(value) > (1 << 53) // max(1, order):
        raise ValueError("Expected finite weights within the exact FP64 integer range")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError("Expected finite nonnegative weights") from None
    if not isfinite(value):
        raise ValueError("Expected finite nonnegative weights")
    return value


def _rank_parameters(params, n=None):
    """Validate the public request and the backend call using the same limits."""
    import math
    import operator

    if set(params) - {"alpha", "tolerance_l1", "max_iter", "nstart"}:
        raise ValueError(
            "Native PageRank accepts alpha, tolerance_l1, max_iter and nstart"
        )
    checked = {}
    if "alpha" in params:
        value = params["alpha"]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
            raise TypeError("alpha must be a real number")
        value = float(value)
        if not math.isfinite(value) or not 0 < value < 1:
            raise ValueError("alpha must be finite and between zero and one")
        checked["alpha"] = value
    if "tolerance_l1" in params:
        value = params["tolerance_l1"]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
            raise TypeError("tolerance_l1 must be a real number")
        value = float(value)
        if not math.isfinite(value) or not 0 < value < 1:
            raise ValueError("tolerance_l1 must be finite and between zero and one")
        checked["tolerance_l1"] = value
    if "max_iter" in params:
        value = params["max_iter"]
        if isinstance(value, (bool, np.bool_)):
            raise TypeError("max_iter must be an integer")
        value = operator.index(value)
        if not 1 <= value <= 2147483647:
            raise ValueError("max_iter must be in [1, 2147483647]")
        checked["max_iter"] = value
    if "nstart" in params:
        from ._native import _freeze_start

        checked["nstart"] = _freeze_start(params["nstart"], n)
    return checked
