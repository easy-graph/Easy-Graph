"""Independent checks for the positive, integer-weighted ICDE inputs.

All distances are bounded by 16 * (n - 1), so doubles represent them
exactly. Each path check needs one byte per vertex for witnesses and bounded edge windows.
The rank checks always use the original outgoing rows. No device-side
adjacency, convergence flag or intermediate result is used.
"""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _component_labeler():
    if __package__:
        from .reference_answers import component_labels

        return component_labels

    # Benchmarks can also load this file by path from outside the checkout.
    # Resolve the adjacent reference without changing the caller's sys.path.
    from importlib import util
    from pathlib import Path

    path = Path(__file__).with_name("reference_answers.py")
    spec = util.spec_from_file_location("_icde_reference_answers", path)
    reference = util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return reference.component_labels


def validate_w16(weights, count):
    """Certify the original FP64 archive or its exact one-byte representation."""
    if (
        not isinstance(weights, np.ndarray)
        or weights.shape != (count,)
        or weights.dtype not in (np.uint8, np.dtype("<f8"))
    ):
        raise ValueError("Expected one uint8 or FP64 w16 weight per arc")
    chunk = 1 << 20
    for start in range(0, count, chunk):
        block = weights[start : start + chunk]
        if np.any(block < 1) or np.any(block > 16):
            raise ValueError("Expected finite integer w16 weights in [1, 16]")
        if block.dtype != np.uint8 and (
            not np.all(np.isfinite(block)) or np.any(block != np.floor(block))
        ):
            raise ValueError("Expected finite integer w16 weights in [1, 16]")


def _chunks(row, limit=1 << 20):
    """Yield exact source indices for consecutive bounded CSR windows."""
    row = np.asarray(row)
    cast = row.dtype.type
    total = int(row[-1])
    for first in range(0, total, limit):
        last = min(first + limit, total)
        # Python int probes can promote an entire int32 offset array on
        # every window. Both probes are in [0, total), so they fit exactly.
        a = int(row.searchsorted(cast(first), side="right")) - 1
        b = int(row.searchsorted(cast(last - 1), side="right"))
        boundaries = row[a : b + 1].copy()
        boundaries[0], boundaries[-1] = first, last
        yield slice(first, last), np.repeat(
            np.arange(a, b, dtype=np.int32), np.diff(boundaries)
        )


def _paths(row, col, weights, source, x):
    finite = np.isfinite(x)
    if (
        source < 0
        or source >= x.size
        or x[source] != 0
        or np.any(x < 0)
        or np.any(np.isnan(x))
        or np.count_nonzero(x == 0) != 1
        or np.any(finite & (x > (16 if weights is not None else 1) * (x.size - 1)))
        or np.any(x != np.floor(x))
    ):
        raise ValueError("Invalid source or distance")
    witnessed = np.zeros(x.size, dtype=bool)
    witnessed[source] = True
    for block, u in _chunks(row):
        costs = 1 if weights is None else weights[block]
        v = col[block]
        candidate = x[u] + costs
        current = x[v]
        if np.any(current > candidate):
            raise ValueError("An outgoing edge still improves a distance")
        # Positive exact costs imply a strictly descending chain of witnesses.
        # Infinity cannot witness another unreachable vertex.
        witnessed[v[(current == candidate) & finite[v]]] = True
    if not np.array_equal(finite, witnessed):
        raise ValueError("A finite distance has no predecessor")
    return int(finite.sum())


def _rank(row, col, weights, x):
    if not np.isfinite(x).all() or np.any(x < 0) or abs(x.sum() - 1.0) > 1e-8:
        raise ValueError("Invalid PageRank mass")
    outgoing = np.diff(row).astype(np.float64)
    active = outgoing > 0
    if weights is not None:
        outgoing[active] = np.add.reduceat(weights, row[:-1][active], dtype=np.float64)
    unit = np.divide(x, outgoing, out=np.zeros_like(x), where=active)
    incoming = np.zeros_like(x)
    for block, u in _chunks(row):
        amount = unit[u]
        if weights is not None:
            amount *= weights[block]
        np.add.at(incoming, col[block], amount)
    y = (0.15 + 0.85 * x[~active].sum()) / x.size + 0.85 * incoming
    residual = float(np.abs(y - x).sum())
    if not 0 <= residual <= 1.0e-6:
        raise ValueError(f"PageRank L1 residual {residual} exceeds 1e-6")
    return residual


def validate(op, values, row, col, weights, source):
    """Return a checked vertex count, component count or L1 residual."""
    x = np.asarray(values)
    n = len(row) - 1
    if x.shape != (n,) or x.dtype.kind not in "iuf":
        raise ValueError("Expected one real value per vertex")
    if op in ("sssp", "weighted_pr"):
        validate_w16(weights, len(col))
    if op == "wcc":
        from scipy.sparse import csr_matrix

        component_labels = _component_labeler()
        graph = csr_matrix((weights, col, row), shape=(n, n), copy=False)
        count, labels = component_labels(graph)
        if not np.array_equal(x, labels):
            raise ValueError(
                "Labels differ from the minimum vertex of each weak component"
            )
        return count
    x = x.astype(np.float64, copy=False)
    if op in ("sssp", "bfs"):
        return _paths(row, col, weights if op == "sssp" else None, source, x)
    if op in ("pr", "weighted_pr"):
        return _rank(row, col, weights if op == "weighted_pr" else None, x)
    raise ValueError(f"Unknown operation {op}")


class ReferenceAnswers:
    """Check returned vectors using independently generated CPU references."""

    def __init__(self, payload, manifest, source, rank=None):
        import hashlib

        if payload["manifest"] != manifest or payload["source"] != source:
            raise ValueError("Reference graph or source differs from the request")
        self.expected = payload["answers"]
        self.n = manifest["vertices"]
        self.rank = rank
        if rank is not None:
            ref = self.expected["pr"]
            if (
                not isinstance(rank, np.ndarray)
                or rank.dtype != np.dtype("<f8")
                or rank.shape != (self.n,)
                or not rank.flags.c_contiguous
                or hashlib.sha256(rank).hexdigest() != ref["sha"]
                or not np.isfinite(rank).all()
                or np.any(rank < 0)
                or abs(rank.sum() - 1) > 1.0e-8
                or ref["damping"] != 0.85
                or not 0 <= ref["check"] <= 1.0e-9
            ):
                raise ValueError("Invalid reference PageRank vector")

    def compare(self, op, values, residual=None):
        """Normalize host formats and check every vertex, outside the timer."""
        import hashlib

        x = np.asarray(values)
        if op == "sssp" and x.shape == (1, self.n):
            x = x[0]
        if x.shape != (self.n,) or x.dtype.kind not in "iuf":
            raise ValueError("Unexpected result dimensions or dtype")
        ref = self.expected[op]
        if op == "wcc":
            if not (np.all(x >= 0) and np.all(x < self.n)):
                raise ValueError("Invalid component IDs")
            normalized = np.ascontiguousarray(x, dtype="<i4")
            if not np.array_equal(normalized, x):
                raise ValueError("Component IDs must be exact integers")
        elif op == "bfs":
            normalized = np.array(x, dtype="<f8", order="C", copy=True)
            normalized[normalized == -1] = np.inf
        elif op in ("pr", "sssp"):
            normalized = np.ascontiguousarray(x, dtype="<f8")
        else:
            raise ValueError("Expected bfs, sssp, wcc or pr")
        signature = hashlib.sha256(normalized).hexdigest()
        details = {"op": op, "sha": signature}
        if op != "pr":
            if signature != ref["sha"]:
                raise ValueError(f"Different {op} result from the CPU reference")
            details["check"] = ref["check"]
        else:
            if residual is None or not 0 <= residual <= 1e-6:
                raise ValueError("A verified PageRank residual is required")
            details["check"] = float(residual)
            if self.rank is not None:
                # The PageRank map is an L1 contraction with factor 0.85.
                # Apply the a posteriori error inequality to both iterates.
                distance = float(np.abs(normalized - self.rank).sum())
                bound = (residual + ref["check"]) / (1.0 - 0.85)
                if not distance <= bound + 1.0e-11:
                    raise ValueError("PageRank disagrees with the CPU reference")
                details.update(cpu_l1=distance, cpu_l1_bound=float(bound))
        return details
