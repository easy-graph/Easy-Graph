"""Owned compact graphs from zero-based endpoint columns, without CUDA."""

from operator import index

import numpy as np

from ._compact import CSRGraph
from ._csr_input import validate_weights
from ._weight_updates import _check_integer_costs


_LIMIT = 1 << 31


def _endpoints(values):
    data = np.asarray(values)
    if data.ndim == 1 and not data.size and isinstance(values, (list, tuple)):
        data = np.empty(0, dtype=np.int32)
    if data.ndim != 1 or data.dtype.kind not in "iu":
        raise ValueError("COO endpoints must be one-dimensional integer arrays")
    if isinstance(values, (tuple, list)) and any(
        isinstance(i, (bool, np.bool_)) for i in values
    ):
        raise ValueError("COO endpoints must be vertex IDs, not booleans")
    if len(data) >= _LIMIT:
        raise ValueError("COO edge count must be below 2**31")
    size = int(data.max()) + 1 if len(data) else 0
    if size >= _LIMIT or (data.dtype.kind == "i" and len(data) and int(data.min()) < 0):
        raise ValueError("COO endpoint outside the supported zero-based range")
    return np.require(data, dtype=np.int32, requirements=("C", "A")), size


def _sorted(a, b, n, directed, last, weighted):
    # Each key is < 2**62. The tie-breaking input position is also the
    # correct one when a later row names the reverse of an undirected edge.
    positions = None
    if not directed:
        other = np.flatnonzero(a != b)
        if len(a) + len(other) >= _LIMIT:
            raise ValueError("COO arc count must be below 2**31")
        positions = np.concatenate(
            (np.arange(len(a), dtype=np.int32), other.astype(np.int32))
        )
        a, b = np.concatenate((a, b[other])), np.concatenate((b, a[other]))
    key = a.astype(np.int64)
    key <<= 31
    key |= b
    order = (
        np.argsort(key, kind="stable")
        if positions is None
        else np.lexsort((positions, key))
    )
    ordered = key[order]
    if len(order) > 1:
        same = ordered[1:] == ordered[:-1]
        if same.any():
            if not last:
                raise ValueError(
                    "Duplicate COO edge. Pass duplicates='last' to keep the last value"
                )
            order = order[np.r_[~same, True]]
    row = np.empty(n + 1, dtype=np.int32)
    row[0] = 0
    np.cumsum(np.bincount(a[order], minlength=n), out=row[1:])
    perm = None if not weighted else (order if positions is None else positions[order])
    return row, b[order], perm


def from_coo(
    sources,
    targets=None,
    weights=None,
    *,
    num_nodes=None,
    directed=True,
    duplicates="error",
):
    """Build a compact graph directly from integer edge endpoints.

    Pass two endpoint vectors, a (2, m) array such as a CPU edge_index, or
    a square SciPy COO matrix. IDs are positions starting at zero. Supply
    num_nodes to include trailing isolated vertices. A matrix contributes
    its shape and data unless overridden. Stored zeros remain real edges.

    Directed input is the default. For directed=False, list each edge once.
    The builder mirrors every non-loop. Repeated edges, including opposite
    orientations of an undirected edge, raise unless duplicates="last".
    In that case the final occurrence in input order supplies the cost.
    The result owns all its data and can be reused with CSRGraph.run.
    """
    if not isinstance(directed, (bool, np.bool_)):
        raise TypeError("directed must be a boolean")
    if not isinstance(duplicates, str) or duplicates not in ("error", "last"):
        raise ValueError("duplicates must be 'error' or 'last'")
    minimum = 0
    if targets is None:
        if getattr(sources, "format", None) == "coo":
            matrix = sources
            if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError("Expected a square COO matrix")
            minimum = int(matrix.shape[0])
            sources, targets = matrix.row, matrix.col
            if weights is None:
                weights = matrix.data
                if weights.dtype.kind == "b":
                    weights = weights.astype(np.uint8)
        elif isinstance(sources, (list, tuple)) and len(sources) == 2:
            sources, targets = sources
        else:
            pairs = np.asarray(sources)
            if pairs.ndim != 2 or pairs.shape[0] != 2:
                raise ValueError("Supply two endpoint columns or a (2, m) edge_index")
            sources, targets = pairs
    return _assemble_columns(
        sources,
        targets,
        weights,
        num_nodes,
        directed,
        duplicates,
        minimum,
        private=False,
    )


def _assemble_columns(
    sources, targets, weights, num_nodes, directed, duplicates, minimum, *, private
):
    """Build CSR from validated options. Only the numeric reader owns its input."""
    a, rows = _endpoints(sources)
    b, cols = _endpoints(targets)
    if len(a) != len(b):
        raise ValueError("COO endpoints must have equal lengths")
    minimum = max(minimum, rows, cols)
    if isinstance(num_nodes, (bool, np.bool_)):
        raise TypeError("num_nodes must be an integer")
    n = minimum if num_nodes is None else index(num_nodes)
    if n < minimum or n >= _LIMIT:
        raise ValueError(
            "num_nodes must cover every endpoint and the matrix shape and be below"
            " 2**31"
        )
    if weights is not None:
        raw = weights
        weights = np.asarray(weights)
        if duplicates == "last":
            # Invalid costs may not hide behind a later occurrence.
            validate_weights(weights, len(a))
        elif weights.ndim != 1 or len(weights) != len(a):
            raise ValueError("Expected one weight per COO edge")
        if duplicates == "last" or weights.dtype.kind == "f":
            _check_integer_costs(raw, weights, n)
        del raw
    ordered = None
    if len(a) >= 4096:
        from ._prepared_graph import _native

        native = _native()
        mirror = getattr(native, "_graph_mirror_coo", None)
        if not directed and mirror is not None:
            # Both orientations use a single input position, including for
            # "last". Freeze borrowed columns before the GIL is released:
            # the originals can change between the count and fill passes.
            x = a if private else a.copy()
            y = b if private else b.copy()
            w = weights if private or weights is None else weights.copy(order="C")
            pair = mirror(x, y, n, duplicates == "last", w)
            del x, y, w
            if pair is not None:
                row, col, cost, loops, summary = pair
                graph = CSRGraph.__new__(CSRGraph)
                graph._initialize(
                    row,
                    col,
                    cost,
                    False,
                    None,
                    private=True,
                    mirrored=(loops, summary),
                )
                return graph
        collect = getattr(native, "_graph_coo_rows", None)
        if collect is not None:
            ordered = collect(a, b, n, bool(directed), duplicates == "last", weights)
    if ordered is None:
        row, col, positions = _sorted(
            a, b, n, directed, duplicates == "last", weights is not None
        )
        if weights is not None:
            weights = weights[positions]
        # Advanced indexing has already copied both caller columns.
        private = True
    else:
        row, col, weights = ordered
    if private:
        # The native canonical case can return the original columns.
        # Only adopt them if they came from our own decoding buffers.
        return CSRGraph._from_owned(row, col, weights, directed=directed)
    return CSRGraph(row, col, weights, directed=directed)
