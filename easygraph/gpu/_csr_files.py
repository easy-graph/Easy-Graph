"""Read local CSR columns and overlap first-use Python imports with CUDA."""

import os
import stat
import sys

from contextlib import ExitStack
from contextlib import suppress

from easygraph._gpu_context import cuda_devices_hidden
from easygraph._gpu_context import is_gpu_suspended


def _open_file(path, flags):
    # A FIFO swapped in after stat must never wait indefinitely for a writer.
    return os.open(
        path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0)
    )


def _stamp(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular CSR column file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_block(fd, target, offset, first, end):
    while first < end:
        amount = os.preadv(
            fd, [target[first : min(end, first + (32 << 20))]], offset + first
        )
        if not amount:
            raise ValueError("Incomplete CSR column read")
        first += amount


def _split_read(size):
    if size < 32 << 20 or not hasattr(os, "preadv"):
        return False
    for name in ("EGGPU_HOST_PLAN_THREADS", "OMP_NUM_THREADS"):
        try:
            if int(os.environ.get(name, "2").split(",")[0]) == 1:
                return False
        except ValueError:
            continue
    return True


def _positioned(stream, dtype, length):
    import numpy as np

    size = length * dtype.itemsize
    # File positions are independent and each worker owns disjoint pages.
    from concurrent.futures import ThreadPoolExecutor

    data = np.empty(length, dtype=dtype)
    view = memoryview(data).cast("B")
    mid = ((size // 2) >> 16) << 16
    args = stream.fileno(), view, stream.tell()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="EGGPU read") as io:
        try:
            future = io.submit(_read_block, *args, mid, size)
        except RuntimeError:
            _read_block(*args, 0, size)
        else:
            _read_block(*args, 0, mid)
            future.result()
    return data


def _vector(stream, dtype, length):
    import numpy as np

    if _split_read(length * dtype.itemsize):
        import errno

        try:
            return _positioned(stream, dtype, length)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.ENOTSUP):
                raise
            # Positioned reads do not advance the stream. The pool has
            # joined, so it is safe to retry this unsupported operation.
    data = np.fromfile(stream, dtype=dtype, count=length)
    if len(data) != length:
        raise ValueError("Incomplete CSR column read")
    return data


def _read(column, dtype, count=None):
    import numpy as np

    stream, before = column
    size = before[2]
    if dtype is None:
        # Check shape and exact byte count before allocating. Never invoke
        # pickle, unpack an archive, or infer a type from a file suffix.
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        if version == (1, 0):
            read_header = fmt.read_array_header_1_0
        elif version in ((2, 0), (3, 0)):
            # Plain numeric descriptors are ASCII in both versions.
            read_header = fmt.read_array_header_2_0
        else:
            raise ValueError("Unsupported NPY version")
        # Bound the header before NumPy reads the declared number of
        # bytes. An invalid version-2 file can advertise up to 4 GiB.
        pos = stream.tell()
        width = 2 if version == (1, 0) else 4
        declared = int.from_bytes(stream.read(width), "little")
        if not 0 < declared <= min(10000, size - pos - width):
            raise ValueError("Invalid NPY header size")
        stream.seek(pos)
        shape, _, dtype = read_header(stream)
        if (
            len(shape) != 1
            or type(shape[0]) is not int
            or dtype.kind not in "iuf"
            or dtype.itemsize > 8
        ):
            raise ValueError("Expected a numeric one-dimensional NPY column")
        length = shape[0]
    else:
        dtype = np.dtype(dtype)
        length = size // dtype.itemsize
    if (
        length < 0
        or length > 2**31
        or size != stream.tell() + length * dtype.itemsize
    ):
        raise ValueError("Invalid CSR column length or file size")
    if count is not None and count != length:
        raise ValueError("CSR column lengths disagree")
    return _vector(stream, dtype, length)


def columns(offsets, indices, weights, file_format, *, on_raw=None):
    if file_format not in ("npy", "raw"):
        raise ValueError("file_format must be 'npy' or 'raw'")
    paths = (offsets, indices) if weights is None else (offsets, indices, weights)
    if not all(isinstance(p, (str, os.PathLike)) for p in paths):
        raise TypeError("Provide file paths for all CSR columns")
    raw = file_format == "raw"
    # Pin the file identities while we copy the columns. Reject observable
    # edits, including rewrites of an earlier column during a later read.
    with ExitStack() as stack:
        opened = []
        expected = [_stamp(os.stat(path)) for path in paths]
        for path, stamp in zip(paths, expected):
            stream = stack.enter_context(open(path, "rb", opener=_open_file))
            if _stamp(os.fstat(stream.fileno())) != stamp:
                raise ValueError("CSR input changed while opening the columns")
            opened.append((stream, stamp))

        if raw and on_raw is not None:
            on_raw(opened)
        row = _read(opened[0], "<i4" if raw else None)
        if not len(row) or row.dtype.kind not in "iu" or row[0] != 0:
            raise ValueError("CSR offsets must start at zero and contain integers")
        if not 0 <= int(row[-1]) < 1 << 31:
            raise ValueError("CSR indices exceed the signed 32-bit range")
        col = _read(opened[1], "<i4" if raw else None, int(row[-1]))
        if col.dtype.kind not in "iu":
            raise ValueError("CSR indices must contain integers")
        w = (
            None
            if weights is None
            else _read(opened[2], "u1" if raw else None, len(col))
        )
        if any(_stamp(os.fstat(f.fileno())) != stamp for f, stamp in opened):
            raise ValueError("CSR input changed while reading the columns")
        return row, col, w


def _explicit(options):
    ids = options.get("devices")
    if (
        type(ids) in (tuple, list)
        and 1 <= len(ids) <= 2
        and all(type(k) is int and 0 <= k < (1 << 31) for k in ids)
        and len(set(ids)) == len(ids)
        and options.get("count") is None
        and options.get("backend", "auto") == "auto"
        and options.get("output", "array") != "cupy"
        and all(
            options.get(k) is None
            for k in ("cache_bytes", "retention", "updates", "beta")
        )
    ):
        return tuple(ids)


def _raw_eligible(opened):
    """Check the pinned raw file lengths and end offsets before a CUDA probe."""
    row, col, *extra = (stamp[2] for _, stamp in opened)
    if (
        row % 4
        or col % 4
        or not 1 < row // 4 <= (1 << 27) + 1
        or not 0 < col // 4 <= (1 << 31) - 257
        or (extra and extra[0] != col // 4)
    ):
        return False
    stream = opened[0][0]
    first = stream.read(4)
    stream.seek(row - 4)
    last = stream.read(4)
    stream.seek(0)
    return first == bytes(4) and last == (col // 4).to_bytes(4, "little")


def _probe(ids):
    """Native probes require the caller's current ordinal in the explicit set."""
    from importlib.util import find_spec

    try:
        if find_spec("cupy") is None:
            return
        import cpp_easygraph as native
    except (ValueError, ImportError, OSError):
        return
    symbol = "_compact_free_bytes" if len(ids) == 1 else "_compact_pair_bytes"
    read = getattr(native, symbol, None)
    if read is not None:
        read(*ids)


def _warm_device(options, row, col, costs):
    ids = _explicit(options)
    if (
        ids
        and 1 < len(row) <= (1 << 27) + 1
        and 0 < len(col) <= (1 << 31) - 257
        and row.dtype.str == col.dtype.str == "<i4"
        and (costs is None or costs.dtype.str == "|u1")
    ):
        _probe(ids)


def _prepare_graph_runtime(options):
    """Overlap the first workflow imports on a validated, owned CSR.

    A CPU graph already loaded the native extension to copy and check
    columns. Never turn construction, previews or CPU dispatch into a
    device query. This preparation does not choose or reserve a device.
    """
    if (
        options.get("dry_run", False) is not False
        or options.get("backend", "auto") != "auto"
        or options.get("snapshot") is not None
        or options.get("output", "array") != "array"
        or any(
            options.get(k) is not None
            for k in ("cache_bytes", "retention", "updates", "beta")
        )
    ):
        return
    count = options.get("count")
    automatic = options.get("devices") is None and (
        count is None or (type(count) is int and 1 <= count <= 2)
    )
    _prepare_array_runtime(options, automatic=automatic, owned=True)


def _preload_placement():
    """Warm placement imports only. Leave all device probes on the caller."""
    from . import _inventory  # noqa: F401

    with suppress(ImportError, OSError):
        import pynvml  # noqa: F401
    with suppress(ImportError, OSError):
        from . import _link_probe  # noqa: F401
        from . import _planner
        from . import _tuning


def _prepare_array_runtime(options, *, automatic=False, owned=False):
    """Overlap Python imports with driver startup for a first eligible CSR.

    No contexts are created here with cudaSetDevice or cudaMemGetInfo.
    Driver calls stay on the caller. The ordinary dispatcher still checks
    device visibility, graph contents, free bytes and operation arguments.
    """
    if (
        options.get("dry_run")
        or cuda_devices_hidden()
        or is_gpu_suspended()
        or (not owned and "cpp_easygraph" in sys.modules)
        or "cupy" in sys.modules
        or __package__ + "._pipeline" in sys.modules
        or __package__ + "._cooperative" in sys.modules
        or (not automatic and not _explicit(options))
    ):
        return
    from . import _discovery

    if owned:
        from importlib.util import find_spec

        try:
            if find_spec("cupy") is None:
                return
        except (ValueError, ImportError, OSError):
            return

    lib = _discovery._driver()
    if lib is None:
        return
    failure = None

    def prepare():
        nonlocal failure
        try:
            from . import _compact  # noqa: F401
            from . import _compact_workflow
            from . import _cooperative
            from . import _pipeline

            if automatic:
                _preload_placement()
        except BaseException as exc:
            failure = exc

    worker = _discovery._start(prepare, "EGGPU imports")
    try:
        _discovery._init(lib)
    finally:
        if worker is not None:
            worker.join()
    if failure is not None:
        raise failure


def request(offsets, indices, weights, file_format, options):
    """Only the caller can start the driver, import the runtime or choose devices."""
    inputs = offsets, indices, weights, file_format
    if (
        options.get("dry_run")
        or cuda_devices_hidden()
        or is_gpu_suspended()
        or "cupy" in sys.modules
        or "cpp_easygraph" in sys.modules
        or __package__ + "._cooperative" in sys.modules
    ):
        return columns(*inputs)
    from . import _discovery

    lib = _discovery._driver()
    if lib is None:
        return columns(*inputs)
    # On the first invocation these CPU-only imports and file I/O can take
    # as long as cuInit. Wait for both, including when validation fails.
    from threading import Event

    ready = Event()
    values = failure = None
    ids = _explicit(options)
    early = ids and file_format == "raw"
    eligible = False

    def pinned(opened):
        nonlocal eligible
        eligible = _raw_eligible(opened)
        ready.set()

    def load():
        nonlocal values, failure
        try:
            try:
                values = columns(*inputs, on_raw=pinned) if early else columns(*inputs)
            finally:
                # An invalid file must wake the driver thread too.
                ready.set()
            from . import _cooperative  # noqa: F401
            from . import _pipeline
        except BaseException as exc:
            failure = exc

    worker = _discovery._start(load, "EGGPU file")
    try:
        if early:
            # The C++ call initializes CUDA itself. Keep the caller's thread,
            # skip the duplicate driver startup and never reuse a free-memory
            # reading. The regular dispatch still validates all column values.
            ready.wait()
            if eligible:
                _probe(ids)
        elif _discovery._init(lib) is not None and ids:
            ready.wait()
            if values is not None:
                _warm_device(options, *values)
    finally:
        if worker is not None:
            worker.join()
    if failure is not None:
        raise failure
    return values
