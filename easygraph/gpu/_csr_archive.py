"""Interoperable CSR archives, including original numeric or UTF-8 vertex IDs."""

import zipfile
import zlib

from io import BytesIO
from pathlib import Path

import numpy as np

from ._compact import CSRGraph


_REQUIRED = {"format", "shape", "indptr", "indices", "data"}
_LIMIT = 1 << 31


def _column(archive, name, kinds, shape=None, *, unit=False):
    """Read into a private contiguous array. Check sizes before allocation."""
    member = name + ".npy"
    try:
        info = archive.getinfo(member)
    except KeyError:
        raise ValueError(f"Missing CSR field {name!r}") from None
    with archive.open(info) as src:
        version = np.lib.format.read_magic(src)
        if version == (1, 0):
            read = np.lib.format.read_array_header_1_0
        elif version == (2, 0):
            read = np.lib.format.read_array_header_2_0
        else:
            raise ValueError(f"Unsupported NPY version in {name!r}")
        # NumPy checks header limits after reading the declared payload.
        # Bound the read here as well, including on compressed members.
        width = 2 if version == (1, 0) else 4
        prefix = src.read(width)
        count = int.from_bytes(prefix, "little")
        if len(prefix) != width or not 0 < count <= min(
            10000, info.file_size - src.tell()
        ):
            raise ValueError(f"Invalid NPY header in CSR field {name!r}")
        dims, _, dtype = read(BytesIO(prefix + src.read(count)))
        size = info.file_size - src.tell()
        length = dims[0] if dims else 1
        if (
            (shape is not None and dims != shape)
            or (shape is None and len(dims) != 1)
            or type(length) is not int
            or length < 0
            or (name == "indices" and length >= _LIMIT)
            or dtype.kind not in kinds
            or dtype.hasobject
            or dtype.fields
            or dtype.subdtype
            or not 0 < dtype.itemsize <= (12 if name == "format" else 8)
            or size != dtype.itemsize * length
        ):
            raise ValueError(f"Invalid shape, type or length of CSR field {name!r}")
        # Unit graphs need the data member for SciPy interoperability.
        # Verify every stored byte and the ZIP checksum, without allocating
        # one extra byte per edge just to discard the column on return.
        if unit and dtype == np.uint8:
            remaining = size
            ones = b"\x01" * min(remaining, 1 << 18)
            while remaining:
                block = min(remaining, len(ones))
                if src.read(block) != ones[:block]:
                    raise ValueError("Unweighted CSR data must contain only ones")
                remaining -= block
            if src.read(1):
                raise ValueError(f"Unexpected trailing data in {name!r}")
            return None
        a = np.empty(dims, dtype=dtype)
        dest = memoryview(a.reshape(-1).view(np.uint8))
        for start in range(0, size, 1 << 21):
            part = dest[start : start + (1 << 21)]
            if src.readinto(part) != len(part):
                raise ValueError(f"Incomplete CSR field {name!r}")
        if src.read(1):
            raise ValueError(f"Unexpected trailing data in {name!r}")
    return a


def _integers(a, n):
    if a.shape != (n,) or a.dtype.kind not in "iu":
        raise ValueError("Expected one integer ID per vertex")
    if n and a.dtype.kind == "u" and int(a.max()) >= (1 << 63):
        raise ValueError("Expected signed 64-bit IDs")
    for start in range(1, n, 1 << 20):
        end = min(start + (1 << 20), n)
        if (a[start:end] <= a[start - 1 : end - 1]).any():
            raise ValueError("Vertex IDs must be unique and sorted")
    # Preserve the source width. Keep uint64 labels in the signed domain
    # so binary search against signed CSV updates never promotes to float.
    target = (
        np.dtype("i8")
        if a.dtype.kind == "u" and a.itemsize == 8
        else a.dtype.newbyteorder("=")
    )
    return a.astype(target, copy=False)


def _names(values, n):
    from ._text_labels import _label

    if len(values) != n:
        raise ValueError("Expected one text ID per vertex")
    previous = None
    for name in values:
        key = _label(name)
        if previous is not None and key <= previous:
            raise ValueError("Vertex IDs must be unique and sorted")
        previous = key
    return values


def _ids(ids, n):
    if ids is None or (isinstance(ids, range) and ids == range(n)):
        return 0, None
    if (
        type(ids) is not np.ndarray
        and isinstance(ids, np.ndarray)
        and np.ma.isMaskedArray(ids)
    ):
        raise ValueError("Expected unmasked vertex IDs")
    if len(ids) != n:
        raise ValueError("Expected one ID per vertex")
    if n and isinstance(ids[0], str):
        # Line breaks are invalid inside text IDs. A byte vector avoids a
        # fixed-width Unicode allocation proportional to the longest name.
        text = "\n".join(_names(ids, n))
        return 2, np.frombuffer(text.encode("utf8"), np.uint8)
    if not n:
        return 0, None
    if isinstance(ids, (tuple, list)) and any(
        isinstance(val, (bool, np.bool_)) for val in ids
    ):
        raise ValueError("Boolean values cannot identify vertices")
    return 1, _integers(np.asarray(ids), n)


def save(graph, path, ids):
    from ._analysis_output import _new
    from ._analysis_output import write_array

    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Use a new .npz file for the compact graph")
    with graph._cost_guard:
        version = graph._mutation_generation
        costs = graph._weight
    n = len(graph)
    kind, labels = _ids(ids, n)
    fields = {
        "format": np.asarray(b"csr"),
        "shape": np.asarray([n, n], dtype="<i8"),
        "eggpu": np.asarray(
            [1, graph.is_directed(), costs is not None, kind], dtype="u1"
        ),
        "indptr": graph._row,
        "indices": graph._col,
        "data": (
            costs
            if costs is not None
            else np.broadcast_to(np.uint8(1), graph._col.shape)
        ),
    }
    if labels is not None:
        fields["eggpu_ids"] = labels
    with _new(path, binary=True) as stream:
        with zipfile.ZipFile(stream, "w", allowZip64=True) as archive:
            for key, values in fields.items():
                write_array(archive, key, values)
        with graph._cost_guard:
            if graph._mutation_generation != version:
                raise RuntimeError("Graph changed while saving the CSR file")


def _load(archive, directed):
    fields = archive.namelist()
    if len(set(fields)) != len(fields):
        raise ValueError("Repeated field in CSR graph")
    if not all(name + ".npy" in fields for name in _REQUIRED):
        raise ValueError(
            "Expected a CSR graph NPZ with format, shape, indptr, indices and data"
        )
    if _column(archive, "format", "SU", ()).item() not in ("csr", b"csr"):
        raise ValueError("Expected CSR format. Convert the matrix with .tocsr() first")
    shape = _column(archive, "shape", "iu", (2,))
    n = int(shape[0])
    if n != int(shape[1]) or not 0 <= n < _LIMIT:
        raise ValueError("Expected a square CSR matrix below 2**31 vertices")
    kind = 0
    weighted = True
    if "eggpu.npy" in fields:
        version, stored, weighted, kind = map(int, _column(archive, "eggpu", "u", (4,)))
        if version != 1 or stored > 1 or weighted > 1 or kind > 2:
            raise ValueError("Unknown EGGPU graph metadata")
        if directed is not None and bool(stored) != directed:
            raise ValueError("Directedness differs from the stored graph")
        directed = bool(stored)
    if bool(kind) != ("eggpu_ids.npy" in fields):
        raise ValueError("Inconsistent vertex ID metadata")
    ids = range(n)
    if kind == 1:
        ids = _integers(_column(archive, "eggpu_ids", "iu", (n,)), n)
    elif kind == 2:
        raw = _column(archive, "eggpu_ids", "u")
        if raw.itemsize != 1:
            raise ValueError("Expected UTF-8 vertex names")
        names = raw.tobytes().decode("utf8")
        ids = _names(tuple(names.split("\n")) if n else (), n)
        if not n and names:
            raise ValueError("Unexpected vertex names in an empty graph")
        del names, raw
    ptr = _column(archive, "indptr", "iu", (n + 1,))
    col = _column(archive, "indices", "iu")
    costs = _column(archive, "data", "biuf", (len(col),), unit=not weighted)
    if costs is not None and costs.dtype.kind == "b":
        costs = costs.astype(np.uint8)
    if not weighted:
        if costs is not None and len(costs) and (costs.min() != 1 or costs.max() != 1):
            raise ValueError("Unweighted CSR data must contain only ones")
        costs = None
    return ptr, col, costs, ids, True if directed is None else directed


def from_npz(path, *, return_ids=False, directed=None, preload=None):
    """Read a canonical square SciPy CSR file or a CSRGraph.save_npz archive.

    In plain SciPy files, stored entries are directed edges, including
    explicit zero costs. Pass directed=False to verify an undirected input.
    EGGPU archives carry their own directedness. With return_ids=True the
    second result maps vertex positions to original IDs.
    """
    if directed is not None and not isinstance(directed, (bool, np.bool_)):
        raise TypeError("directed must be a boolean or None")
    if not isinstance(return_ids, (bool, np.bool_)):
        raise TypeError("return_ids must be a boolean")
    try:
        with zipfile.ZipFile(path, "r") as archive:
            ptr, col, costs, ids, flag = _load(archive, directed)
    except (
        zipfile.BadZipFile,
        EOFError,
        RuntimeError,
        zlib.error,
        OverflowError,
        UnicodeError,
    ) as exc:
        raise ValueError("Invalid CSR graph archive") from exc
    graph = CSRGraph._from_owned(ptr, col, costs, directed=flag, preload=preload)
    return (graph, ids) if return_ids else graph
