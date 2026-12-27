"""Compare candidate device groups within each step of one workflow."""

from functools import lru_cache
from math import fsum

from ._planner import _cardinality
from ._planner import _weighted
from ._planner import _work


@lru_cache(maxsize=64)
def _relative(times):
    """Only immutable (cost, device IDs) pairs enter this cache."""
    ordered = sorted(times)
    best = max(ordered[0][0], 1.0e-12)
    return tuple(
        (frozenset(ids), max(t, 1.0e-12) / best) for t, ids in ordered
    )


class Estimate:
    """Weight each step's relative placement costs by graph entries visited."""

    def __init__(self):
        self.steps = []

    def add(self, profile, op, params, devices, candidates):
        count = _cardinality(profile, op, params)
        if op in ("closeness", "bc"):
            work = (profile.nodes + profile.arcs) * count / 1e6
        else:
            work = _work(profile, op, count, _weighted(profile, op, params))
        times = tuple(
            (c.measured_ms, c.devices) for c in candidates if c.measured_ms is not None
        )
        if not times:
            times = tuple((c.score, c.devices) for c in candidates)
        if not times:
            times = ((1, tuple(devices)),)
        # Up to 255 nonempty groups on an eight-card host.
        relate = _relative if len(times) <= 255 else _relative.__wrapped__
        self.steps.append((max(work, 0.001), relate(times)))

    @property
    def volume(self):
        return fsum(work for work, _ in self.steps)
