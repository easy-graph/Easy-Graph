"""Validate requested CUDA ordinals without importing placement or telemetry."""

from operator import index

import numpy as np


def _count(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("count must be a positive integer")
    count = index(value)
    if count < 1:
        raise ValueError("count must be a positive integer")
    return count


def _ids(devices):
    if devices is None:
        return None
    devices = tuple(devices)
    if any(isinstance(d, (bool, np.bool_)) for d in devices):
        raise ValueError("devices must be integer logical IDs")
    result = tuple(index(d) for d in devices)
    if not result or len(result) != len(set(result)) or min(result) < 0:
        raise ValueError(
            "devices must contain distinct nonnegative CUDA device indices"
        )
    return result
