"""Create the partitioned CSR input used by native GPU sessions."""

import hashlib
import json
import operator

from contextlib import suppress
from pathlib import Path

import numpy as np

from ._csr_input import validate_weights
from ._manifest_signatures import sign
from ._memory import _id


def write_partitioned_graph(
    vertex_count,
    edges,
    directory,
    *,
    weights=None,
    devices=(0,),
    graph_id=None,
    directed=True,
    partition="vertices",
    weight_storage="float64",
):
    """Write outgoing CSR partitions and return their manifest path.

    Vertices are numbered from 0 to ``vertex_count - 1``. ``edges`` is an
    integer array of shape (m, 2); with ``directed=False``, supply both directions.
    Optional weights are finite nonnegative floats, one per arc. Duplicate
    arcs are rejected. Each GPU receives a consecutive, nonempty vertex range.
    Set partition="work" to balance the sum of local vertices and arcs.
    weight_storage="uint8" writes one byte per exact integer cost in
    [0, 255]. The native session reconstructs and hashes binary64 weights.
    The destination directory must not already exist.
    """
    if isinstance(vertex_count, (bool, np.bool_)):
        raise ValueError("vertex_count must be an integer")
    n = operator.index(vertex_count)
    if not 0 < n <= np.iinfo(np.int32).max:
        raise ValueError("vertex_count must fit a positive int32")
    selected = _devices(devices, n)
    if (
        np.ma.is_masked(edges)
        or np.ma.is_masked(weights)
        or (
            not isinstance(edges, (np.ndarray, memoryview))
            and hasattr(edges, "__getitem__")
            and any(
                np.ma.is_masked(row) for row in edges if isinstance(row, np.ndarray)
            )
        )
    ):
        raise ValueError("Missing edge endpoints or weights are not supported")
    arcs = np.asarray(edges)
    if arcs.shape in ((0,), (0, 2)):
        arcs = np.empty((0, 2), dtype=np.int32)
    if arcs.ndim != 2 or arcs.shape[1] != 2 or arcs.dtype.kind not in "iu":
        raise ValueError("edges must be an integer array with shape (m, 2)")
    if len(arcs) > np.iinfo(np.int32).max or (
        arcs.size and (int(arcs.min()) < 0 or int(arcs.max()) >= n)
    ):
        raise ValueError("Edge indices or adjacency count exceed the int32 domain")
    weighted = weights is not None
    values = np.asarray(weights) if weighted else None
    validate_weights(values, len(arcs))
    if (
        weighted
        and values.itemsize > 8
        and values.max(initial=0) > np.finfo(np.float64).max
    ):
        raise ValueError("Weights must fit float64")
    if not _ordered_unique(arcs):
        order = np.lexsort((arcs[:, 1], arcs[:, 0]))
        arcs = arcs[order]
        _ordered_unique(arcs)  # Sorting may bring duplicate arcs together.
        if weighted:
            values = values[order]
    arcs = np.ascontiguousarray(arcs, dtype=np.int32)
    if not directed:
        reverse_order = np.lexsort((arcs[:, 0], arcs[:, 1]))
        if not np.array_equal(arcs, arcs[reverse_order, ::-1]):
            raise ValueError("Undirected inputs must supply both arc directions")
        if weighted and not np.array_equal(values, values[reverse_order]):
            raise ValueError("Undirected arc pairs must have matching weights")
    offsets = np.r_[0, np.cumsum(np.bincount(arcs[:, 0], minlength=n))]
    return _write(
        offsets,
        arcs[:, 1],
        values,
        directory,
        selected,
        graph_id,
        directed,
        partition,
        weight_storage,
    )


_CHUNK = 1 << 20


def _ordered_unique(arcs):
    """Bound comparison temporaries even for already-ordered edge streams."""
    for start in range(1, len(arcs), _CHUNK):
        left = arcs[start - 1 : min(start + _CHUNK, len(arcs)) - 1]
        right = arcs[start : start + _CHUNK]
        same = left[:, 0] == right[:, 0]
        if np.any(same & (left[:, 1] == right[:, 1])):
            raise ValueError("Duplicate directed arcs")
        if np.any(left[:, 0] > right[:, 0]) or np.any(
            same & (left[:, 1] > right[:, 1])
        ):
            return False
    return True


def _devices(devices, n):
    selected = []
    for device in devices:
        if isinstance(device, (bool, np.bool_)):
            raise ValueError("Expected integer device IDs")
        selected.append(operator.index(device))
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(not 0 <= d < 1 << 31 for d in selected)
        or len(selected) > n
    ):
        raise ValueError(
            "devices must be distinct nonnegative int32 IDs, at most vertex_count"
        )
    return tuple(selected)


def write_partitioned_csr(
    graph,
    directory,
    *,
    devices=(0,),
    graph_id=None,
    projection="stored",
    partition="vertices",
    weight_storage="float64",
):
    """Stream an EasyGraph CSRGraph into a native session's partition files.

    Set partition="work" to balance vertices plus arcs in each range.
    Use weight_storage="uint8" for exact byte costs. The content digest
    and native weights are identical to those of the default float64 file.
    The stored directed graph can be weighted. The topology projection omits
    weights. The weak projection forms the symmetric unweighted graph needed
    by native WCC and requires additional memory for the reverse adjacency.
    """
    from ._compact import CSRGraph

    if not isinstance(graph, CSRGraph):
        raise TypeError("Use easygraph.gpu.from_csr to validate and own the graph")
    if projection not in ("stored", "topology", "weak"):
        raise ValueError("Expected projection='stored', 'topology' or 'weak'")
    selected = _devices(devices, len(graph))
    row, col = graph._row, graph._col
    values = snapshot = None
    if projection == "stored":
        with graph._cost_guard:
            snapshot = graph, graph._mutation_generation
            values = graph._weight
    if projection == "weak" and graph.is_directed():
        from ._prepared_graph import _native

        project = getattr(_native(), "_graph_weak_csr", None)
        if project is not None:
            row, col = project(row, col)
        else:
            from scipy.sparse import csr_matrix

            matrix = csr_matrix(
                (np.ones(len(col), dtype=np.uint8), col, row),
                shape=(len(graph), len(graph)),
            )
            weak = matrix.maximum(matrix.T).tocsr()
            weak.sort_indices()
            row, col = weak.indptr, weak.indices
    return _write(
        row,
        col,
        values,
        directory,
        selected,
        graph_id,
        graph.is_directed() and projection != "weak",
        partition,
        weight_storage,
        snapshot=snapshot,
    )


def _pieces(values):
    for start in range(0, len(values), _CHUNK):
        yield values[start : start + _CHUNK]


def _emit(path, dtype, pieces, *, packed=False):
    digest = hashlib.sha256()
    count = 0
    with path.open("xb") as f:
        for piece in pieces:
            data = np.ascontiguousarray(piece, dtype=dtype)
            digest.update(memoryview(data))
            count += len(data)
            f.write(
                memoryview(np.ascontiguousarray(piece, dtype="u1") if packed else data)
            )
    return dict(
        **({"storage_dtype": "uint8"} if packed else {}),
        path=path.name,
        dtype=str(np.dtype(dtype)),
        count=count,
        byte_size=count * np.dtype(dtype).itemsize,
        sha256=digest.hexdigest(),
    )


def _vertices(first, last, halo):
    for start in range(first, last, _CHUNK):
        yield np.arange(start, min(last, start + _CHUNK), dtype="<u8")
    yield from _pieces(halo)


def _owners(first, last, halo, rank, cuts):
    for start in range(first, last, _CHUNK):
        yield np.full(min(last - start, _CHUNK), rank, dtype="<i4")
    for part in _pieces(halo):
        yield np.searchsorted(cuts[1:], part, side="right")


def _halo(targets, first, last, n):
    """Build a sorted remote-vertex set without sorting the edge stream."""
    if last - first == n or not len(targets):
        return np.empty(0, dtype=np.int32), 0
    if len(targets) <= _CHUNK:
        outside = targets[(targets < first) | (targets >= last)]
        return np.unique(outside), len(outside)
    sparse = []
    seen = None
    count = 0
    for part in _pieces(targets):
        outside = (part < first) | (part >= last)
        count += int(np.count_nonzero(outside))
        if seen is None:
            # Budget for the int32 chunks, concatenation and unique scratch.
            # Switch once to the linear dense pass instead of merging per chunk.
            if 16 * count < n:
                sparse.append(part[outside])
                continue
            seen = np.zeros(n, dtype=np.bool_)
            for chunk in sparse:
                seen[chunk] = True
            sparse.clear()
        seen[part] = True
    if seen is None:
        return np.unique(np.concatenate(sparse)), count
    seen[first:last] = False
    return np.flatnonzero(seen).astype(np.int32), count


def _local(targets, first, last, halo, n, cross):
    if not len(halo):
        for part in _pieces(targets):
            yield part - first if first else part
    elif len(targets) <= _CHUNK or cross < n // 4:
        for part in _pieces(targets):
            outside = (part < first) | (part >= last)
            local = part - first
            local[outside] = last - first + np.searchsorted(halo, part[outside])
            yield local
    else:
        # Only owned IDs and the sorted halo can occur in this slice.
        # One per-vertex table makes a dense cross-partition cut linear.
        mapping = np.empty(n, dtype=np.int32)
        for start in range(first, last, _CHUNK):
            mapping[start : min(last, start + _CHUNK)] = np.arange(
                start - first, min(last, start + _CHUNK) - first, dtype=np.int32
            )
        for start in range(0, len(halo), _CHUNK):
            part = halo[start : start + _CHUNK]
            mapping[part] = np.arange(
                last - first + start, last - first + start + len(part), dtype=np.int32
            )
        for part in _pieces(targets):
            yield mapping[part]


def _partition_cuts(offsets, width, partition):
    """Return nonempty consecutive ranges without a second O(n) work array."""
    from bisect import bisect_left
    from bisect import bisect_right

    if not isinstance(partition, str) or partition not in ("vertices", "work"):
        raise ValueError("Expected partition='vertices' or 'work'")
    n = len(offsets) - 1
    if not 1 <= width <= n:
        raise ValueError("Each partition needs at least one vertex")
    if partition == "vertices":
        return [n * i // width for i in range(width + 1)]
    # Reserve room for every remaining rank, including its int32 arc limit.
    # The earliest start that fits a suffix can be found greedily backwards.
    limit = (1 << 31) - 1
    arcs = int(offsets[n])
    earliest = [0] * (width + 1)
    if arcs > limit:
        earliest[-1] = n
        for i in range(width - 1, -1, -1):
            end = earliest[i + 1]
            earliest[i] = bisect_left(offsets, int(offsets[end]) - limit, 0, end)
        if earliest[0] > 0:
            raise ValueError("Each partition must fit int32 offsets. Use more devices.")
    cuts = [0]
    for i in range(1, width):
        start = cuts[-1]
        lo = max(start + 1, earliest[i])
        hi = n - width + i
        if arcs > limit:
            hi = bisect_right(offsets, int(offsets[start]) + limit, start, hi + 1) - 1
        if lo > hi:
            raise ValueError("Each partition must fit int32 offsets. Use more devices.")
        # Pick the nearest feasible prefix to i/width of rows plus arcs.
        # Each search reads only O(log n) CSR offsets.
        target = (n + arcs) * i
        first = lo
        while lo < hi:
            mid = (lo + hi) // 2
            if (int(offsets[mid]) + mid) * width < target:
                lo = mid + 1
            else:
                hi = mid
        if lo > first and abs((int(offsets[lo - 1]) + lo - 1) * width - target) <= abs(
            (int(offsets[lo]) + lo) * width - target
        ):
            lo -= 1
        cuts.append(lo)
    return cuts + [n]


def _write(
    offsets,
    columns,
    values,
    directory,
    selected,
    graph_id,
    directed,
    partition,
    weight_storage,
    *,
    snapshot=None,
):
    graph_id = _id(graph_id)
    n = len(offsets) - 1
    weighted = values is not None
    if weight_storage not in ("float64", "uint8"):
        raise ValueError("Expected weight_storage='float64' or 'uint8'")
    packed = weight_storage == "uint8"
    if packed:
        if not weighted:
            raise ValueError("Byte storage requires a weighted partition")
        if values.dtype != np.uint8:
            # Validate before creating any files. A negative zero also
            # changes the byte identity of the logical float64 column.
            for block in _pieces(values):
                if (
                    np.signbit(block).any()
                    or (block > 255).any()
                    or not np.equal(block, np.floor(block)).all()
                ):
                    raise ValueError(
                        "uint8 storage requires exact costs in [0, 255] without -0.0"
                    )
    directory = Path(directory)
    cuts = np.asarray(
        _partition_cuts(offsets, len(selected), partition), dtype=np.int64
    )
    if np.any(np.diff(np.asarray(offsets[cuts], dtype=np.int64)) >= 1 << 31):
        raise ValueError(
            "Each native partition requires fewer than 2^31 arcs. Use more "
            "devices, or query WCC on the outgoing topology with projection='weak'."
        )
    directory.mkdir(parents=True, exist_ok=False)
    parts = []
    for rank, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        first, last = int(lo), int(hi)
        a, b = int(offsets[first]), int(offsets[last])
        targets = columns[a:b]
        halo, cross = _halo(targets, first, last, n)
        files = {}

        def emit(name, dtype, parts, *, rank=rank, files=files):
            path = directory / f"p{rank}.{name}.bin"
            files[name] = _emit(path, dtype, parts, packed=packed and name == "weights")

        emit(
            "offsets", "<i4", (part - a for part in _pieces(offsets[first : last + 1]))
        )
        emit("indices", "<i4", _local(targets, first, last, halo, n, cross))
        emit("local_to_global", "<u8", _vertices(first, last, halo))
        emit("owners", "<i4", _owners(first, last, halo, rank, cuts))
        if weighted:
            emit("weights", "<f8", _pieces(values[a:b]))
        parts.append(
            dict(
                partition_id=rank,
                device_id=selected[rank],
                owned_vertex_count=last - first,
                halo_vertex_count=len(halo),
                adjacency_count=b - a,
                cut_edge_count=cross,
                ownership=dict(encoding="range", vertex_begin=first, vertex_end=last),
                files=files,
            )
        )
    document = dict(
        format="egmgpu-partitioned-csr",
        version=1,
        graph=dict(
            id=graph_id,
            generation=1,
            vertex_count=n,
            adjacency_count=len(columns),
            edge_count=len(columns),
            directed=bool(directed),
            weighted=weighted,
        ),
        indexing=dict(
            endianness="little",
            global_vertex_dtype="uint64",
            index_dtype="int32",
            offset_dtype="int32",
        ),
        partitioning=dict(ownership_encoding="range"),
        view=dict(
            orientation="outgoing" if directed else "undirected",
            weight_key="weight" if weighted else None,
        ),
        partitions=parts,
    )
    topology, weight, signature = sign(document)
    document["graph"]["topology_sha256"] = topology
    if weighted:
        document["graph"]["weight_sha256"] = weight
    document["view"]["signature"] = signature
    payload = json.dumps(document, indent=2) + "\n"
    if snapshot is not None:
        # Edits may change the column in place. Keep disk I/O outside the
        # lock and publish only after the last read of the stored weights.
        graph, version = snapshot
        with graph._cost_guard:
            changed = graph._mutation_generation != version
        if changed:
            for part in parts:
                for spec in part["files"].values():
                    (directory / spec["path"]).unlink(missing_ok=True)
            with suppress(OSError):
                directory.rmdir()
            raise RuntimeError("Graph changed while writing CSR partitions")
    manifest = directory / "manifest.json"
    with manifest.open("x") as stream:
        stream.write(payload)
    return manifest
