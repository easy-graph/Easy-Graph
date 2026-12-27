"""Explicit canonical outgoing-CSR admission to the existing owned host store.

Columns are positions in the supplied sorted original-label node array. Rows
describe exactly the directed arcs stored by the caller. An undirected graph
must supply both orientations; neither admission nor updates synthesize them.
No caller arrays are adopted, and no private producer capability is minted.
"""
from bisect import bisect_left
from collections.abc import Mapping
from time import perf_counter

import numpy as np


_CHUNK = 1 << 20
_WEIGHT_ERROR = "CSR requires one finite nonnegative real weight per stored arc"


def _csr_array(column):
    if type(column) is np.ndarray:
        return column
    # A proxy can lose its mask on conversion, while __array__ can supply one.
    values = np.asanyarray(column)
    if np.ma.is_masked(column) or (
        values is not column
        and type(values) is not np.ndarray
        and np.ma.is_masked(values)
    ):
        raise ValueError("Missing CSR fields are not supported")
    return np.asarray(values)


def _csr_weights(column, m):
    """Check the arc count before expanding a range or copying a strided view."""
    if type(column) in (list, tuple, range) and len(column) != m:
        raise ValueError(_WEIGHT_ERROR)
    values = _csr_array(column)
    if values.shape != (m,):
        raise ValueError(_WEIGHT_ERROR)
    return values


def _ordered(values, compare):
    for start in range(1, len(values), _CHUNK):
        end = min(start + _CHUNK, len(values))
        if not compare(values[start - 1 : end - 1], values[start:end]).all():
            return False
    return True


def prepare_csr(graphs):
    """Validate canonical layout; OwnedCSRStore performs the actual owned copies.

    Reject noncanonical rows rather than invoking the legacy COO sorting fallback.
    The bounded sortedness check never allocates the m-by-2 endpoint table."""
    from ._arena.input_hotpath.csr_session import CSRInput

    if not isinstance(graphs, Mapping) or not graphs:
        raise ValueError("CSR input requires a nonempty graph mapping")
    prepared, profiles = {}, {}
    for name, item in graphs.items():
        started = perf_counter()
        if not isinstance(item, Mapping) or not {"nodes", "offsets", "indices"} <= set(
            item
        ):
            raise ValueError("CSR graph requires nodes, offsets and indices")
        if set(item) - {"nodes", "offsets", "indices", "weights"}:
            raise ValueError(
                "CSR input stores explicit directed arcs; allowed fields are nodes,"
                " offsets, indices, weights"
            )
        nodes, row, col = (_csr_array(item[k]) for k in ("nodes", "offsets", "indices"))
        weights = item.get("weights")
        if weights is not None:
            weights = _csr_weights(weights, col.size)
        if nodes.ndim != 1 or nodes.dtype.kind not in "iu":
            raise ValueError("CSR nodes must be a sorted unique integer-label array")
        if nodes.dtype.kind == "u" and nodes.size and int(nodes.max()) >= 1 << 63:
            raise ValueError("Node label exceeds signed int64")
        if len(nodes) >= 1 << 31 or not _ordered(nodes, np.less):
            raise ValueError(
                "CSR nodes must be sorted unique signed-int64 labels within int32"
                " capacity"
            )
        validate_layout(row, col, len(nodes), weights)
        prepared[name] = dict(nodes=nodes, edges=CSRInput(row, col), weights=weights)
        profiles[name] = dict(
            input_format="csr",
            caller_arrays_adopted=False,
            validation_seconds=perf_counter() - started,
            dense_endpoint_temporary_bytes=0,
            canonical_dense_endpoint_bytes_avoided=16 * len(col),
            ownership=(
                "existing OwnedCSRStore validates and copies"
                " nodes/offsets/indices/weights during registration"
            ),
            adjacency=(
                "explicit outgoing arcs; no symmetrization; updates use the existing"
                " directed-arc journal"
            ),
        )
    return prepared, profiles


def validate_layout(row, col, n, weights):
    """Shared bounded validation for the arena and cooperative compact inputs."""
    if (
        row.ndim != 1
        or col.ndim != 1
        or row.dtype.kind not in "iu"
        or col.dtype.kind not in "iu"
    ):
        raise ValueError(
            "CSR offsets and indices must be one-dimensional integer arrays"
        )
    m = len(col)
    if (
        n >= 1 << 31
        or m >= 1 << 31
        or len(row) != n + 1
        or int(row[0]) != 0
        or int(row[-1]) != m
        or not _ordered(row, np.less_equal)
    ):
        raise ValueError("Invalid CSR offset geometry")
    if m and (int(col.min()) < 0 or int(col.max()) >= n):
        raise ValueError("CSR indices must be node positions, not original labels")
    # Check adjacent columns in bounded chunks. Row boundaries are exempt;
    # repeated offsets (empty rows/isolates) remain part of the node domain.
    for first in range(1, m, _CHUNK):
        end = min(m, first + _CHUNK)
        invalid = col[first:end] <= col[first - 1 : end - 1]
        if not invalid.any():
            continue
        # A single edge boundary may span millions of empty rows. Bisect
        # without copying strided or non-native offsets, then bound row work.
        lo = bisect_left(row, first)
        hi = bisect_left(row, end, lo)
        for start in range(lo, hi, _CHUNK):
            boundaries = row[start : min(start + _CHUNK, hi)]
            if boundaries[0] == boundaries[-1]:
                invalid[int(boundaries[0]) - first] = False
            else:
                invalid[boundaries - first] = False
        if invalid.any():
            raise ValueError("CSR rows must have sorted unique destination positions")
    validate_weights(weights, m)


def validate_weights(weights, m):
    """Check a real column without expanding a compact unsigned array."""
    if weights is not None:
        values = np.asarray(weights)
        if values.ndim == 1 and len(values) == m and values.dtype.kind == "u":
            return
        if (
            values.ndim != 1
            or len(values) != m
            or values.dtype.kind not in "iuf"
            or any(
                not np.all(np.isfinite(part)) or np.any(part < 0)
                for part in (values[i : i + _CHUNK] for i in range(0, m, _CHUNK))
            )
        ):
            raise ValueError(_WEIGHT_ERROR)
