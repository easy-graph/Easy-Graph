"""Owned weight batches with integer endpoints and exact typed cost columns."""

from array import array
from collections.abc import Sequence

import numpy as np

from ._csr_input import validate_weights


_COST_ROWS = np.dtype([("source", "i4"), ("target", "i4"), ("weight", "f8")])


def _check_integer_costs(weights, values, n):
    """Check exact distances and reuse the wide integer maximum for packing."""
    maximum = 0
    if values.dtype.kind in "iu" and values.itemsize > 2 and values.size:
        maximum = int(values.max())
    elif (
        values.dtype.kind == "f"
        and isinstance(weights, Sequence)
        and not isinstance(weights, (memoryview, array))
    ):
        # Mixed sequences can round integers during promotion. Typed buffers
        # are homogeneous and some float formats cannot be iterated in Python.
        for value in weights:
            if isinstance(value, np.ndarray) and value.ndim == 0:
                value = value.item()
            if isinstance(value, (int, np.integer)):
                maximum = max(maximum, int(value))
    if maximum > (1 << 53) // max(1, n):
        raise ValueError("Integer distance can exceed exact FP64 range")
    return maximum


def packed_batch(a):
    return type(a) is np.ndarray and (
        (a.ndim == 2 and a.shape[1] == 3 and a.dtype.kind in "iu")
        or (
            a.ndim == 1
            and a.dtype.names == _COST_ROWS.names
            and a.dtype.newbyteorder("=") == _COST_ROWS
        )
    )


def pack(x, y, w, maximum):
    """Combine validated columns, retaining precision and repeated rows."""
    if w.dtype.kind in "iu":
        rows = np.empty(
            (len(x), 3), dtype=np.int64 if maximum > 2147483647 else np.int32
        )
        rows[:, 0], rows[:, 1], rows[:, 2] = x, y, w
    else:
        rows = np.empty(len(x), dtype=_COST_ROWS)
        rows["source"], rows["target"], rows["weight"] = x, y, w
    return rows


def from_columns(sources, targets, weights, n):
    for column in (sources, targets, weights):
        if isinstance(column, (list, tuple)) and any(
            isinstance(v, (bool, np.bool_)) for v in column
        ):
            raise ValueError("Boolean values are not valid endpoints or weights")
        if (
            type(column) is not np.ndarray
            and isinstance(column, np.ndarray)
            and np.ma.isMaskedArray(column)
        ):
            raise ValueError("Expected unmasked columns")
    x, y, w = map(np.asarray, (sources, targets, weights))
    if x.ndim != 1 or y.shape != x.shape or w.shape != x.shape:
        raise ValueError("Expected three equal-length one-dimensional columns")
    if not len(x):
        return np.empty((0, 3), dtype=np.int32)
    for a in (x, y):
        if a.dtype.kind not in "iu" or int(a.min()) < 0 or int(a.max()) >= n:
            raise ValueError("Expected integer vertex positions in the graph")
    validate_weights(w, len(w))
    if w.dtype.kind == "f" and w.dtype.itemsize > 8:
        raise ValueError("Weights must fit float64")
    maximum = _check_integer_costs(weights, w, n)
    return pack(x, y, w, maximum)


class _OwnedBatch:
    """One request's private rows, then their validated positions and values.

    Plans can be retried on a different device subset before the request runs.
    Positions depend on the fixed outgoing rows, never on a partition, a
    solver, the current weights or a previous answer.
    """

    __slots__ = ("_binding", "_changes", "pending")

    def __init__(self, rows):
        self.pending = rows
        self._binding = None
        self._changes = None

    def resolve(self, graph):
        if self.pending is not None:
            changes = graph._changes(self.pending)
            for column in changes:
                column.flags.writeable = False
            self._binding = graph._row, graph._col, graph._directed
            self._changes = changes
            self.pending = None
        row, col, directed = self._binding
        if (
            graph._row is not row
            or graph._col is not col
            or graph._directed != directed
        ):
            raise RuntimeError("CSR topology changed during admission")
        return self._changes


def owned_batches(graph, batches):
    """Called only for columns owned by the reader or copied at submission."""
    from ._compact import CSRGraph

    if type(graph) is not CSRGraph:
        return batches
    return tuple(_OwnedBatch(a) if packed_batch(a) else a for a in batches)


def resolve_batches(graph, batches):
    return [
        a.resolve(graph) if type(a) is _OwnedBatch else graph._changes(a)
        for a in batches
    ]
