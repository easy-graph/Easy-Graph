"""Build the mutual directed projection next to the structural-hole kernels.

cuSPARSE transposes byte values without arithmetic. Check the actual incoming
order before merging: a transpose API by itself does not promise sorted rows.
The CPU builder remains the fallback for unsupported conversions, tight device
headroom, non-integral weights and runtimes without a compatible binding.
"""

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import UnsupportedInput


class _Decline(Exception):
    pass


# Keep conversion scratch outside both the retained views and the global
# CuPy allocator. The conversion and merge finish before this storage dies.
def _empty(cp, count, dtype):
    dtype = np.dtype(dtype)
    memory = cp.cuda.Memory(count * dtype.itemsize)
    return cp.ndarray((count,), dtype=dtype, memptr=cp.cuda.MemoryPointer(memory, 0))


def _copy(cp, values):
    result = _empty(cp, len(values), values.dtype)
    result.set(values, stream=cp.cuda.get_current_stream())
    return result


def _transpose(cp, cs, row, col, costs, room):
    handle = cp.cuda.device.get_cusparse_handle()
    n, m = row.size - 1, col.size
    rev = _empty(cp, n + 1, np.int32)
    src = _empty(cp, m, np.int32)
    if costs is None:
        source = target = 0
        kind, action = cp.cuda.runtime.CUDA_R_32F, cs.CUSPARSE_ACTION_SYMBOLIC
        incoming = None
    else:
        incoming = _empty(cp, m, np.uint8)
        source, target = costs.data.ptr, incoming.data.ptr
        # This is a byte permutation. The CUDA signed-byte tag preserves
        # the upper bit of values 128..255. The sum below is unsigned.
        kind, action = cp.cuda.runtime.CUDA_R_8I, cs.CUSPARSE_ACTION_NUMERIC
    params = (
        handle,
        n,
        n,
        m,
        source,
        row.data.ptr,
        col.data.ptr,
        target,
        rev.data.ptr,
        src.data.ptr,
        kind,
        action,
        cs.CUSPARSE_INDEX_BASE_ZERO,
        cs.CUSPARSE_CSR2CSC_ALG1,
    )
    size = cs.csr2cscEx2_bufferSize(*params)
    if size < 0 or size > room:
        raise _Decline
    work = _empty(cp, max(1, size), np.uint8)
    cs.csr2cscEx2(*params, work.data.ptr)
    cp.cuda.get_current_stream().synchronize()
    return rev, src, incoming


_SOURCE = r"""
#if WIDE
using Pos = long long;
#else
using Pos = int;
#endif
#if WEIGHTED
using Tie = unsigned short;
#else
using Tie = unsigned char;
#endif

// One row is owned by one thread. CSR rows are originally sorted.
// Validate the incoming order and compute the exact union length.
// In particular, positive opposite arcs have a single output position.
extern "C" __global__ void count_rows(
    int n, int m, const int *row, const int *col, const int *rev,
    const int *src, Pos *ptr, int *invalid) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int i = row[u], j = rev[u];
    const int a = row[u+1], b = rev[u+1];
    if (j < 0 || b < j || b > m || (!u && j) || (u == n-1 && b != m)) {
        atomicOr(invalid, 2);
        return;
    }
    int count = 0;
    while (i < a || j < b) {
        const int x = i < a ? col[i] : n, y = j < b ? src[j] : n;
        if ((j < b && (y < 0 || y >= n || (j > rev[u] && y <= src[j-1]))) ||
            (i < a && (x < 0 || x >= n))) {
            atomicOr(invalid, 2);
            return;
        }
        if (x == u || y == u) {
            atomicOr(invalid, 1);
            return;
        }
        ++count;
        i += x <= y;
        j += y <= x;
    }
    if (!u) ptr[0] = 0;
    ptr[u+1] = count;
}

extern "C" __global__ void fill_rows(
    int n, const int *row, const int *col, const int *rev, const int *src,
    const unsigned char *cost, const unsigned char *other, const Pos *ptr,
    int *neighbors, Tie *ties, double *strength, double *maximum) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int i = row[u], j = rev[u];
    const int a = row[u+1], b = rev[u+1];
    Pos p = ptr[u];
    unsigned long long sum = 0;
    unsigned high = 0;
    while (i < a || j < b) {
        int x = i < a ? col[i] : n, y = j < b ? src[j] : n;
#if WEIGHTED
        unsigned value = (x <= y ? unsigned(cost[i]) : 0) +
                         (y <= x ? unsigned(other[j]) : 0);
#else
        unsigned value = 1u + unsigned(x == y);
#endif
        neighbors[p] = min(x,y);
        ties[p++] = Tie(value);
        high = max(high,value);
        sum += value;
        i += x <= y;
        j += y <= x;
    }
    strength[u] = double(sum);
    maximum[u] = double(high);
}
"""


@lru_cache(maxsize=4)
def _kernels(weighted, wide):
    import cupy as cp

    opts = (f"-DWEIGHTED={int(weighted)}", f"-DWIDE={int(wide)}")
    return tuple(
        cp.RawKernel(_SOURCE, name, options=opts)
        for name in ("count_rows", "fill_rows")
    )


def _project(graph, d, weighted, force_wide=False):
    import cupy as cp

    try:
        from cupy_backends.cuda.libs import cusparse as cs
    except ImportError:
        raise _Decline from None
    required = (
        "csr2cscEx2",
        "csr2cscEx2_bufferSize",
        "CUSPARSE_CSR2CSC_ALG1",
        "CUSPARSE_ACTION_SYMBOLIC",
        "CUSPARSE_ACTION_NUMERIC",
        "CUSPARSE_INDEX_BASE_ZERO",
    )
    if not all(hasattr(cs, k) for k in required) or (
        weighted and not hasattr(cp.cuda.runtime, "CUDA_R_8I")
    ):
        raise _Decline
    from ._cooperative_cuda import dedicated_scratch

    if not dedicated_scratch(cp):
        raise _Decline
    g = graph.original
    n, m = graph.n, len(g._col)
    if m == 0 or max(n, m) >= 1 << 31:
        raise _Decline
    wide = force_wide or 2 * m >= (1 << 31)
    index = cp.int64 if wide else cp.int32
    free = cp.cuda.runtime.memGetInfo()[0]
    scratch = 2 * (4 * (n + 1) + (4 + int(weighted)) * m)
    room = free - scratch - max(256 << 20, free // 10)
    if room < 24 * (n + 1) + (12 if weighted else 10) * m:
        raise _Decline
    borrow = getattr(graph.storage, "borrow_forward", None)
    columns = borrow(graph.key, d, weight="weight") if weighted and borrow else None
    if columns is None:
        borrowed = graph.storage.borrow_topology(graph.key, d, "forward.i32")
        row, col = borrowed or (_copy(cp, g._row), _copy(cp, g._col))
        cost = _copy(cp, g._weight) if weighted else None
    else:
        row, col, cost = columns
    rev, src, other = _transpose(cp, cs, row, col, cost, room)
    count, fill = _kernels(weighted, wide)
    ptr = cp.empty(n + 1, dtype=index)
    invalid = cp.zeros(1, dtype=cp.int32)
    grid, block = ((n + 127) // 128,), (128,)
    count(grid, block, (np.int32(n), np.int32(m), row, col, rev, src, ptr, invalid))
    status = int(invalid[0])
    if status & 1:
        raise UnsupportedInput(
            "Self-loop structural-hole queries use the public reference"
        )
    if status:
        raise _Decline
    cp.cumsum(ptr, dtype=index, out=ptr)
    length = int(ptr[-1])
    if not m <= length <= 2 * m:
        raise RuntimeError("Invalid size of the mutual projection")
    col_out = cp.empty(length, dtype=cp.int32)
    ties = cp.empty(length, dtype=cp.uint16 if weighted else cp.uint8)
    strength = cp.empty(n, dtype=cp.float64)
    peak = cp.empty_like(strength)
    null = np.uint64(0)
    fill(
        grid,
        block,
        (
            np.int32(n),
            row,
            col,
            rev,
            src,
            cost if weighted else null,
            other if weighted else null,
            ptr,
            col_out,
            ties,
            strength,
            peak,
        ),
    )
    cp.cuda.get_current_stream().synchronize()
    # The native host fallback chooses the same offset width. One device
    # can have room for the conversion while another must use that fallback.
    if wide and not force_wide and length < 1 << 31:
        ptr = ptr.astype(cp.int32)
    return ptr, col_out, ties, strength, peak


def project(graph, device, weighted, force_wide=False):
    """Build on the selected worker. Only allocation or unsupported input can decline.
    """
    import cupy as cp

    with cp.cuda.Device(device):
        try:
            from cupy_backends.cuda.libs import cusparse
        except ImportError:
            return None
        try:
            return _project(graph, device, weighted, force_wide)
        except (_Decline, MemoryError, cp.cuda.memory.OutOfMemoryError):
            return None
        except cp.cuda.runtime.CUDARuntimeError as exc:
            if exc.status != 2:
                raise
            return None
        except cusparse.CuSparseError as exc:
            # Allocation failed, unsupported architecture or conversion type.
            if exc.status not in (2, 4, 8, 10):
                raise
            return None


def resident(graph, weight, devices, key):
    """Return only available device views. Host fallback uses the same key."""
    if not getattr(graph, "directed", False) or not getattr(graph, "compact", False):
        return {}
    g = graph.original
    if len(g._col) < (1 << 20) or not hasattr(graph, "storage"):
        return {}
    weighted = weight is not None and g._weight is not None
    if weighted:
        if weight != "weight" or g._weight.dtype != np.uint8:
            return {}
        if (not g._range or not g._range[0]) and g._weight.min() == 0:
            raise UnsupportedInput(
                "Zero-strength structural-hole queries use the public reference"
            )
    data = {}
    for d in devices:
        view = graph.device_cache(d, key, lambda d=d: project(graph, d, weighted))
        if view is not None:
            data[d] = view
    return data
