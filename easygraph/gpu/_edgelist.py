"""Create an owned compact graph without first materializing Python adjacency."""

import csv
import gzip
import io
import os

from contextlib import nullcontext
from itertools import chain
from itertools import islice
from numbers import Real
from operator import index

import numpy as np

from ._coo import _assemble_columns
from ._csr_input import validate_weights


_BATCH = 65536
_TEXT_BLOCK = 2 << 20
_LIMIT = 1 << 31


def _records(stream, delimiter, expected=None):
    def content():
        for line_number, line in enumerate(stream, 1):
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if not isinstance(line, str):
                raise TypeError("An edge-list file must contain text or bytes")
            if expected is None and line_number == 1 and line.startswith("\ufeff"):
                line = line[1:]
            line = line.partition("#")[0].strip(" \r\n")
            if line.strip():
                yield line

    lines = content()
    first = next(lines, None)
    if first is None:
        return
    if expected is None and delimiter is None and "," in first:
        delimiter = ","
    lines = chain((first,), lines)
    if delimiter is None:
        fields = (line.split() for line in lines)
    else:
        fields = csv.reader(
            lines, delimiter=delimiter, skipinitialspace=True, strict=True
        )
    try:
        for number, row in enumerate(fields, 1):
            # csv.reader can consume several lines for a quoted field. Never
            # interpret their concatenated digits as a single ID or cost.
            if delimiter is not None and fields.line_num != number:
                raise ValueError("Expected one numeric edge record per line")
            if expected is None:
                header = tuple(x.strip().lower() for x in row)
                expected = len(row)
                if header in (("source", "target"), ("source", "target", "weight")):
                    continue
            elif len(row) != expected:
                raise ValueError(
                    "All edge records must have the same number of columns"
                )
            yield row
    except csv.Error as exc:
        raise ValueError("Invalid delimited edge list") from exc


def _node(token, text):
    if isinstance(token, (bool, np.bool_)):
        raise TypeError("Boolean endpoint")
    if isinstance(token, np.ndarray) and np.ma.is_masked(token):
        raise ValueError("Missing endpoint")
    return int(token, 10) if text else index(token)


def _cost(token, text):
    if text:
        try:
            token = int(token, 10)
        except ValueError:
            token = float(token)
    if isinstance(token, (bool, np.bool_)) or not isinstance(token, Real):
        raise TypeError("Expected a real edge weight")
    if isinstance(token, (int, np.integer)):
        token = int(token)
        if token < 0 or token > (1 << 53):
            raise ValueError("Integer cost outside the exact FP64 range")
    return token


def _fallback(rows, width, text, offset):
    x = np.empty(len(rows), dtype=np.int64)
    y = np.empty_like(x)
    weights = [] if width == 3 else None
    maximum_int = 0
    for i, row in enumerate(rows):
        try:
            if isinstance(row, (str, bytes)) or len(row) != width:
                raise ValueError("Inconsistent columns")
            x[i] = _node(row[0], text)
            y[i] = _node(row[1], text)
            if weights is not None:
                value = _cost(row[2], text)
                if isinstance(value, int):
                    maximum_int = max(maximum_int, value)
                weights.append(value)
        except (TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
            raise ValueError(f"Invalid edge record {offset + i + 1}") from exc
    if weights is not None:
        weights = np.asarray(weights)
        validate_weights(weights, len(rows))
        if weights.dtype.kind in "iu" and maximum_int <= 255:
            weights = weights.astype(np.uint8, copy=False)
    return x, y, weights, maximum_int


def _snapshot_rows(items):
    """Read the fields before advancing an iterator that may reuse its buffer."""
    for number, row in enumerate(items, 1):
        try:
            width = len(row)
            if isinstance(row, (str, bytes)) or width not in (2, 3):
                raise ValueError("Expected pairs or weighted triples")
            u, v = row[0], row[1]
            # Even a tuple can contain writable zero-dimensional ID arrays.
            plain_ids = type(u) is int and type(v) is int
            if not plain_ids:
                u, v = _node(u, False), _node(v, False)
            if width == 3:
                weight = row[2]
                if type(weight) not in (int, float):
                    yield u, v, _cost(weight, False)
                    continue
            if plain_ids and type(row) is tuple:
                yield row
            else:
                yield (u, v) if width == 2 else (u, v, weight)
        except (TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
            raise ValueError(f"Invalid edge record {number}") from exc


def _columns(items, text):
    # The file reader creates fresh rows. Plain tables are already materialized.
    if not text and type(items) not in (list, tuple, np.ndarray):
        items = _snapshot_rows(items)
    items = iter(items)
    blocks = []
    position = 0
    width = None
    maximum_int = 0
    native = None
    while True:
        batch = tuple(islice(items, _BATCH))
        if not batch:
            break
        if position + len(batch) >= _LIMIT:
            raise ValueError("Edge count must be below 2**31")
        if width is None:
            try:
                width = len(batch[0])
            except TypeError as exc:
                raise ValueError("Expected pairs or weighted triples") from exc
            if width not in (2, 3):
                raise ValueError("Expected pairs or weighted triples")
            if len(batch) >= 4096:
                from ._prepared_graph import _native

                native = getattr(_native(), "_graph_table_columns", None)
        # Numeric input and file fields follow different type contracts.
        # The extension also checks every token's type before converting it.
        result = native(batch, width, text) if native is not None else None
        if result is None:
            u, v, w, high = _fallback(batch, width, text, position)
            maximum_int = max(maximum_int, high)
            result = u, v, w
        elif width == 3:
            maximum_int = max(maximum_int, int(result[2].max()))
        blocks.append(result)
        position += len(batch)
    return _combine(blocks, width, maximum_int)


def _combine(blocks, width, maximum_int):
    if not blocks:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, None, 0
    if len(blocks) == 1:
        return (*blocks[0], maximum_int)
    x = np.concatenate([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    w = np.concatenate([b[2] for b in blocks]) if width == 3 else None
    return x, y, w, maximum_int


def _path_columns(stream, delimiter):
    # Read the preamble once, then retain one block until the decoder accepts
    # all its rows. On an uncommon field the general reader continues from
    # this block, without seeking or decoding a previous record again.
    if delimiter not in (None, ","):
        return _columns(_records(stream, delimiter), True)
    prefix = ""
    for line in stream:
        clean = line.partition("#")[0].strip()
        if clean:
            prefix = line
            break
    else:
        return _combine([], None, 0)
    csv_mode = delimiter == "," or "," in clean
    sep = "," if csv_mode else None
    if '"' in clean:
        if not csv_mode:
            return _columns(_records(chain((prefix,), stream), sep), True)
        try:
            first = prefix.partition("#")[0].strip(" \r\n")
            fields = next(csv.reader([first], skipinitialspace=True, strict=True))
        except csv.Error:
            return _columns(_records(chain((prefix,), stream), sep), True)
    else:
        fields = clean.split(sep)
    title = tuple(x.strip().lower() for x in fields)
    width = len(title)
    if width not in (2, 3):
        return _columns(_records(chain((prefix,), stream), sep), True)
    if title in (("source", "target"), ("source", "target", "weight")):
        prefix = ""
    pieces = []
    high = count = 0
    decoder = extended = None
    while True:
        chunk = prefix + stream.read(_TEXT_BLOCK)
        prefix = ""
        if not chunk:
            break
        if not chunk.endswith("\n"):
            chunk += stream.readline()
        if decoder is None and len(chunk) >= 16384:
            from ._prepared_graph import _native

            native = _native()
            decoder = getattr(native, "_graph_table_block", None)
            extended = getattr(native, "_graph_numeric_block", None)
        block = decoder(chunk, width, csv_mode) if decoder is not None else None
        if block is None and extended is not None:
            numeric = extended(chunk, width, csv_mode)
            if numeric is not None:
                if not len(numeric[0]):
                    continue
                high = max(high, numeric[3])
                block = numeric[:3]
        elif block is not None and width == 3:
            high = max(high, int(block[2].max()))
        if block is None:
            data = _records(chain(io.StringIO(chunk), stream), sep, width)
            u, v, w, maximum = _columns(data, True)
            if len(u):
                if count + len(u) >= _LIMIT:
                    raise ValueError("Edge count must be below 2**31")
                pieces.append((u, v, w))
                high = max(high, maximum)
            break
        count += len(block[0])
        if count >= _LIMIT:
            raise ValueError("Edge count must be below 2**31")
        pieces.append(block)
    return _combine(pieces, width, high)


def _matrix(data):
    if data.ndim != 2 or data.shape[1] not in (2, 3):
        raise ValueError("Expected a matrix with one edge per row and 2 or 3 columns")
    if data.dtype.kind == "O":
        return _columns(data, False)
    if data.dtype.kind not in "iuf" or len(data) >= _LIMIT:
        raise ValueError("Expected integer endpoints and fewer than 2**31 rows")
    x, y = data[:, 0], data[:, 1]
    if data.dtype.kind == "f":
        # A fractional cost often promotes both integer columns to floats.
        # Accept those matrices only where every ID is represented exactly.
        bound = min(1 << (np.finfo(data.dtype).nmant + 1), 1 << 62)
        for column in (x, y):
            if (
                not np.all(np.isfinite(column))
                or np.any(np.abs(column) > bound)
                or not np.all(column == np.trunc(column))
            ):
                raise ValueError("Matrix endpoints must be exact integer IDs")
        x, y = x.astype(np.int64), y.astype(np.int64)
    weights = data[:, 2] if data.shape[1] == 3 else None
    high = 0
    if weights is not None:
        # A table with wide node IDs can still carry one-byte costs.
        # Check the same bytes we will narrow, including on strided views.
        if weights.dtype.kind in "iu" and weights.dtype != np.uint8:
            weights = weights.copy()
        validate_weights(weights, len(data))
        if weights.dtype.kind in "iu":
            high = int(weights.max(initial=0))
            if high <= 255:
                weights = weights.astype(np.uint8, copy=False)
    return x, y, weights, high


def _native_labels(x, y):
    from ._prepared_graph import _native

    encode = getattr(_native(), "_graph_relabel", None)
    return encode(x, y) if encode is not None else None


def _relabel(x, y):
    """Map sorted labels to positions, bounding scratch space by input size."""
    if len(x) >= 4096:
        # On larger tables, the native pass also checks for a dense range
        # on private bytes. Avoid reading each strided column two more times.
        large = len(x) >= 1 << 17
        if large:
            packed = _native_labels(x, y)
            if packed is not None:
                return packed
        low = min(int(x.min()), int(y.min()))
        size = max(int(x.max()), int(y.max())) - low + 1
        if size <= min(4 * len(x), 1 << 25):
            # Shift in the original dtype after widening narrow signed IDs.
            # Values near either int64 limit never need a float conversion.
            dtype = x.dtype
            if x.dtype.kind == "i" and x.dtype.itemsize < 4:
                x, y = x.astype(np.int32), y.astype(np.int32)
            if low:
                x, y = x - low, y - low
            present = np.zeros(size, dtype=np.bool_)
            present[x] = True
            present[y] = True
            offsets = np.flatnonzero(present)
            if x.dtype.kind == "u":
                offsets = offsets.astype(np.uint64, copy=False)
            labels = (offsets + low).astype(dtype, copy=False)
            if len(labels) == size:
                return x, y, labels
            positions = np.empty(size, dtype=np.int32)
            positions[offsets] = np.arange(len(labels), dtype=np.int32)
            return positions[x], positions[y], labels
        # Coordinate compression for sparse labels. Native signed and
        # unsigned keys are ranked without a float round trip.
        if not large:
            packed = _native_labels(x, y)
            if packed is not None:
                return packed
    labels, inverse = np.unique(np.concatenate((x, y)), return_inverse=True)
    return (*np.split(inverse, 2), labels)


def from_edgelist(
    edges,
    *,
    directed=True,
    num_nodes=None,
    duplicates="error",
    relabel=False,
    delimiter=None,
):
    """Read edge pairs or weighted triples into an owned CSRGraph.

    Accept an iterable of rows, an (m, 2) or (m, 3) NumPy array, a text or
    binary file object, or a path (including .gz). Files use whitespace or
    commas by default, optional source/target[/weight] column names and
    # comments. Use one record per line and the same width for all rows.
    No CUDA device is needed.

    IDs are zero-based positions. Gaps represent isolated vertices. Use
    num_nodes for trailing isolates or very large implicit gaps. If IDs
    are sparse or signed, pass relabel=True to receive (graph, labels), with original
    integer IDs in labels and positions ordered by increasing ID.
    Relabeling includes only endpoints present in the records.

    Use relabel="text" for string endpoints. It returns (graph, labels)
    with the original strings as a tuple in Unicode sort order. Leading
    zeros and case matter. On files, use one record per line and whole
    comment lines beginning with #. Quote IDs containing commas in CSV.

    The default is directed and rejects repeated edges. With directed=False
    every non-loop is mirrored. Use duplicates="last" to keep the final
    weight of each repeated edge, including opposite undirected orientations.
    """
    textual = isinstance(relabel, str) and relabel == "text"
    if not textual and not isinstance(relabel, (bool, np.bool_)):
        raise TypeError('relabel must be a boolean or "text"')
    if not isinstance(directed, (bool, np.bool_)):
        raise TypeError("directed must be a boolean")
    if not isinstance(duplicates, str) or duplicates not in ("error", "last"):
        raise ValueError("duplicates must be 'error' or 'last'")
    if relabel and num_nodes is not None:
        raise ValueError("Cannot infer labels for unlisted nodes when relabeling")
    if num_nodes is not None:
        if isinstance(num_nodes, (bool, np.bool_)):
            raise TypeError("num_nodes must be an integer")
        num_nodes = index(num_nodes)
        if not 0 <= num_nodes < _LIMIT:
            raise ValueError("num_nodes must be in [0, 2**31)")
    path = isinstance(edges, (str, bytes, os.PathLike))
    file_input = path or hasattr(edges, "read")
    if delimiter is not None and (
        not file_input
        or not isinstance(delimiter, str)
        or len(delimiter) != 1
        or delimiter in '#"\r\n\x00'
    ):
        raise ValueError("Set a single field delimiter only for files")
    if textual:
        from . import _text_labels
    if file_input:
        if path:
            name = os.fsdecode(edges)
            opener = gzip.open if name.lower().endswith(".gz") else open
            context = opener(name, "rt", encoding="utf-8-sig", newline=None)
        else:
            context = nullcontext(edges)
        with context as stream:
            if textual and path:
                x, y, w, maximum, labels = _text_labels.file_columns(stream, delimiter)
            elif textual:
                x, y, w, maximum, labels = _text_labels.columns(
                    _text_labels.records(stream, delimiter), table=True
                )
            elif path:
                x, y, w, maximum = _path_columns(stream, delimiter)
            else:
                x, y, w, maximum = _columns(_records(stream, delimiter), True)
    elif textual:
        x, y, w, maximum, labels = _text_labels.columns(edges)
    elif isinstance(edges, np.ndarray):
        if np.ma.isMaskedArray(edges) and np.ma.is_masked(edges):
            raise ValueError("Missing edge fields are not supported")
        x, y, w, maximum = _matrix(np.asarray(edges))
    else:
        x, y, w, maximum = _columns(edges, False)
    if relabel:
        if not textual:
            x, y, labels = _relabel(x, y)
        num_nodes = len(labels)
    n = int(max(x.max(), y.max())) + 1 if len(x) else 0
    if num_nodes is None and n > max(2 * len(x), 1 << 20):
        raise ValueError(
            "Sparse IDs would allocate many isolated vertices. Use relabel=True or"
            " provide num_nodes explicitly"
        )
    if maximum > (1 << 53) // max(1, n, num_nodes or 0):
        raise ValueError("Integer distance can exceed exact FP64 range")
    graph = _assemble_columns(
        x,
        y,
        w,
        num_nodes,
        directed,
        duplicates,
        0,
        private=textual or not isinstance(edges, np.ndarray),
    )
    return (graph, labels) if relabel else graph
