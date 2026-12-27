"""Map text endpoints to compact positions without a dense table of strings."""

import csv
import itertools

from array import array

import numpy as np

from ._csr_input import validate_weights


def records(stream, delimiter):
    """Keep spaces and embedded '#' characters in delimited labels."""

    def content():
        for i, line in enumerate(stream):
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if not isinstance(line, str):
                raise TypeError("Expected a text or binary edge stream")
            if not i and line.startswith("\ufeff"):
                line = line[1:]
            if line.strip() and not line.lstrip().startswith("#"):
                yield line

    lines = content()
    first = next(lines, None)
    if first is None:
        return
    if delimiter is None and "," in first:
        delimiter = ","
    lines = itertools.chain((first,), lines)
    if delimiter is None:
        rows = (line.split() for line in lines)
    else:
        rows = csv.reader(lines, delimiter=delimiter, strict=True)
    try:
        first = next(rows)
        header = tuple(v.strip().lower() for v in first)
        if header not in (("source", "target"), ("source", "target", "weight")):
            yield first
        for row in rows:
            if len(row) != len(first):
                raise ValueError(
                    "All edge records must have the same number of columns"
                )
            yield row
    except csv.Error as exc:
        raise ValueError("Invalid delimited edge list") from exc


def _label(value):
    if type(value) is not str:
        if not isinstance(value, str):
            raise TypeError("Expected string endpoints")
        value = str(value)
    if not value.strip() or "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError("Expected a nonempty single-line ID without NUL")
    return value


def _read(rows, positions, offset):
    from ._edgelist import _LIMIT
    from ._edgelist import _cost

    if isinstance(rows, np.ndarray) and (
        rows.ndim != 2
        or rows.shape[1] not in (2, 3)
        or (np.ma.isMaskedArray(rows) and np.ma.is_masked(rows))
    ):
        raise ValueError("Expected a complete array of pairs or triples")
    left, right, costs = array("i"), array("i"), array("d")
    width = None
    maximum = 0
    compact = True
    for number, row in enumerate(rows, offset + 1):
        if number >= _LIMIT:
            raise ValueError("Edge count must be below 2**31")
        try:
            if width is None:
                width = len(row)
            if (
                isinstance(row, (str, bytes))
                or width not in (2, 3)
                or len(row) != width
            ):
                raise ValueError("Expected pairs or triples of the same width")
            u, v = _label(row[0]), _label(row[1])
            left.append(positions.setdefault(u, len(positions)))
            right.append(positions.setdefault(v, len(positions)))
            if width == 3:
                value = _cost(row[2], isinstance(row[2], str))
                if isinstance(value, int):
                    maximum = max(value, maximum)
                else:
                    compact = False
                costs.append(value)
        except (TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
            raise ValueError(f"Invalid text edge record {number}") from exc
        if len(positions) >= _LIMIT:
            raise ValueError("Vertex count must be below 2**31")
    weights = None
    if width == 3:
        weights = np.asarray(costs)
        validate_weights(weights, len(left))
        if compact and maximum <= 255:
            weights = weights.astype(np.uint8)
    return np.asarray(left), np.asarray(right), weights, maximum


def _update_rank(positions, labels):
    """Map incoming labels directly to the existing sorted vertex space."""
    rank = np.empty(len(positions), dtype=np.int32)
    if len(positions) * 8 < len(labels):
        # Tiny change sets should not scan a large graph's label table.
        from bisect import bisect_left

        for name, dest in positions.items():
            i = bisect_left(labels, name)
            rank[dest] = i if i < len(labels) and labels[i] == name else -1
    else:
        # Invert just the incoming map. No second hash table or sort is needed.
        rank.fill(-1)
        for i, name in enumerate(labels):
            dest = positions.get(name)
            if dest is not None:
                rank[dest] = i
    if len(rank) and rank.min() < 0:
        missing = min(name for name, dest in positions.items() if rank[dest] < 0)
        raise ValueError(f"update vertex {missing!r} ID is absent from the graph")
    return rank


def _file_blocks(stream, delimiter, labels):
    from ._edgelist import _LIMIT
    from ._edgelist import _TEXT_BLOCK
    from ._prepared_graph import _native

    decoder = getattr(_native(), "_graph_text_block", None)
    if decoder is None:
        return None
    first = next(
        (s for s in stream if s.strip() and not s.lstrip().startswith("#")), None
    )
    if first is None or first.startswith("\ufeff"):
        return None
    if delimiter is None:
        if "," not in first:
            return None
        delimiter = ","
    if ord(delimiter) > 127:
        return None
    try:
        row = next(csv.reader([first], delimiter=delimiter, strict=True))
    except (StopIteration, csv.Error):
        return None
    width = len(row)
    if width not in (2, 3):
        return None
    if tuple(v.strip().lower() for v in row) in (
        ("source", "target"),
        ("source", "target", "weight"),
    ):
        first = ""
    positions = {}
    blocks = []
    total = 0
    while True:
        chunk = first + stream.read(_TEXT_BLOCK)
        first = ""
        if not chunk:
            break
        if not chunk.endswith("\n"):
            chunk += stream.readline()
        block = decoder(chunk, positions, width, ord(delimiter), csv.field_size_limit())
        if block is None:
            return None
        size = len(block[0])
        total += size
        if total >= _LIMIT:
            raise ValueError("Edge count must be below 2**31")
        if size:
            blocks.append(block)
    return _finish(blocks, positions, labels)


def file_columns(stream, delimiter, labels=None):
    """Only seek on our own file handles. Keep streaming iterators single pass."""
    import os

    if stream.seekable() and os.fstat(stream.fileno()).st_size >= 16384:
        table = _file_blocks(stream, delimiter, labels)
        if table is not None:
            return table
        # The original reader owns all dialect handling and error locations.
        stream.seek(0)
    return columns(records(stream, delimiter), table=True, labels=labels)


def columns(rows, *, table=False, labels=None):
    from ._edgelist import _LIMIT

    positions = {}
    if table:
        # Only batch records produced by our file reader. A caller-supplied
        # iterator can mutate and reuse its own row object on every yield.
        from ._prepared_graph import _native

        blocks = []
        offset = 0
        fast = None
        width = None
        while True:
            batch = tuple(itertools.islice(rows, 8192))
            if not batch:
                break
            if not offset:
                width = len(batch[0])
                if width in (2, 3) and len(batch) >= 1024:
                    fast = getattr(_native(), "_graph_text_columns", None)
            if offset + len(batch) >= _LIMIT:
                raise ValueError("Edge count must be below 2**31")
            block = fast(batch, positions, width) if fast is not None else None
            if block is None:
                block = _read(batch, positions, offset)
            blocks.append(block)
            offset += len(batch)
    else:
        blocks = [_read(rows, positions, 0)]
    del rows
    return _finish(blocks, positions, labels)


def _finish(blocks, positions, labels):
    # Keep only distinct labels when constructing the permutation.
    if labels is None:
        labels = tuple(sorted(positions))
        rank = np.empty(len(labels), dtype=np.int32)
        for i, name in enumerate(labels):
            rank[positions[name]] = i
    else:
        rank = _update_rank(positions, labels)
    positions.clear()
    count = sum(len(b[0]) for b in blocks)
    left = np.empty(count, dtype=np.int32)
    right = np.empty_like(left)
    start = maximum = 0
    for x, y, _, high in blocks:
        end = start + len(x)
        left[start:end] = rank[x]
        right[start:end] = rank[y]
        start = end
        maximum = max(maximum, high)
    costs = None
    if blocks and blocks[0][2] is not None:
        costs = (
            blocks[0][2] if len(blocks) == 1 else np.concatenate([b[2] for b in blocks])
        )
    return left, right, costs, maximum, labels


def write_names(archive, key, values):
    """Write a pickle-free Unicode ID column in bounded blocks."""
    import zipfile

    width = max(map(len, values))
    dtype = np.dtype(f"<U{width}")
    step = max(1, (2 << 20) // dtype.itemsize)
    entry = zipfile.ZipInfo(key + ".npy")
    entry.compress_type = zipfile.ZIP_DEFLATED
    with archive.open(entry, "w", force_zip64=True) as dest:
        np.lib.format.write_array_header_1_0(
            dest, {"descr": dtype.str, "fortran_order": False, "shape": (len(values),)}
        )
        for start in range(0, len(values), step):
            block = np.asarray(values[start : start + step], dtype=dtype)
            dest.write(memoryview(block).cast("B"))


def write_npz(stream, arrays):
    import zipfile

    from ._analysis_output import write_array

    with zipfile.ZipFile(stream, "w", allowZip64=True) as archive:
        for key, values in arrays.items():
            if (key == "ids" or key.startswith("ids_")) and isinstance(values[0], str):
                write_names(archive, key, values)
            else:
                write_array(archive, key, values)
