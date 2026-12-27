"""Fuse preparation of the PageRank vectors in CUDA wheels."""
import numpy as np

from . import _bundled_paths as bundle


_NULL = np.uint64(0)


def _lookup(symbol, size, *arrays):
    if not 0 < size < 1 << 31 or not bundle._BUNDLE.is_file():
        return None
    import cupy as cp

    device = cp.cuda.runtime.getDevice()
    for a, length, dtype in arrays:
        if a is None:
            continue
        if (
            a.dtype != dtype
            or a.ndim != 1
            or len(a) != length
            or not a.flags.c_contiguous
            or a.device.id != device
            or a.data.ptr % a.dtype.itemsize
        ):
            return None
    return bundle._load(device, symbol, False)


def coefficients(ptr, size):
    if ptr is None:
        return None
    kernel = _lookup("eg_rank_degrees", size, (ptr, size + 1, np.int32))
    if kernel is None:
        return None
    import cupy as cp

    factors = cp.empty(size, dtype=cp.float64)
    dangling = cp.empty(size, dtype=cp.uint8)
    kernel(((size + 255) // 256,), (256,), (ptr, factors, dangling, np.int32(size)))
    return factors, dangling


def seed(values, factors=None, scaled=None, *, prior=None, restart=None):
    """Initialize the uniform or restart vector and the matching gather."""
    import cupy as cp

    n = values.size
    if not n:
        return
    compact = scaled is not None and scaled.dtype == cp.float32
    if (factors is None) != (scaled is None):
        raise ValueError("Expected paired factors and gather output")
    kernel = _lookup(
        "eg_rank_seed",
        n,
        (values, n, np.float64),
        (prior, n, np.float64),
        (factors, n, np.float64),
        (scaled, n, np.float32 if compact else np.float64),
        (restart, n, np.float64),
    )
    unit = 1.0 / n
    if kernel is not None:
        args = (values, prior, factors, scaled, restart)
        kernel(
            ((n + 255) // 256,),
            (256,),
            (
                *(a if a is not None else _NULL for a in args),
                np.float64(unit),
                np.int32(compact),
                np.int32(n),
            ),
        )
        return
    if restart is None:
        values.fill(unit)
    else:
        cp.copyto(values, restart)
    if prior is not None:
        cp.copyto(prior, values)
    if factors is not None:
        cp.multiply(factors, unit if restart is None else values, out=scaled)


def normalize(values, norm):
    n = values.size
    kernel = _lookup("eg_rank_normalize", n, (values, n, np.float64))
    if kernel is not None:
        kernel(((n + 255) // 256,), (256,), (values, np.float64(norm), np.int32(n)))
        return
    import cupy as cp

    cp.divide(values, norm, out=values)


def shard(n, owned, values, prior, factors):
    """Fill a full gather vector and only the local entries of each history."""
    import cupy as cp

    x = cp.empty(n, dtype=cp.float64)
    unit = 1.0 / n
    kernel = None
    if 0 <= owned <= n:
        kernel = _lookup(
            "eg_rank_shard",
            n,
            (values, owned, np.float64),
            (prior, owned, np.float64),
            (factors, n, np.float64),
        )
    if kernel is not None:
        args = (values, prior, factors)
        kernel(
            ((n + 255) // 256,),
            (256,),
            (
                *(a if a is not None else _NULL for a in args),
                x,
                np.float64(unit),
                np.int32(owned),
                np.int32(n),
            ),
        )
        return x
    if values is not None:
        values.fill(unit)
    if prior is not None:
        prior.fill(unit)
    if factors is not None:
        cp.multiply(factors, unit, out=x)
    else:
        x.fill(unit)
    return x
