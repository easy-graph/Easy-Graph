"""A fixed-width prefix sum for private, contiguous GPU buffers."""


def inclusive(values):
    """Preserve the owner's stream, dtype and accelerator preference.

    CuPy 13 copies even a self-assignment through an elementwise kernel
    before an inclusive scan. Its CUB entry point accepts the owned buffer
    directly. If that optional interface is missing, use public cumsum.
    """
    import cupy as cp

    def fallback():
        return cp.cumsum(values, dtype=values.dtype, out=values)

    if not (
        values.ndim == 1
        and values.flags.c_contiguous
        and values.dtype in (cp.int32, cp.int64, cp.uint32)
        and 0 < values.size < (1 << 31)
        and not getattr(cp.cuda.runtime, "is_hip", False)
        and values.device.id == cp.cuda.runtime.getDevice()
        and not values.data.ptr % values.dtype.itemsize
    ):
        return fallback()
    try:
        from cupy._core import _accelerator
        from cupy.cuda import cub

        enabled = _accelerator.get_routine_accelerators()
        native = _accelerator.ACCELERATOR_CUB
        scan = cub.cub_scan
        add = cub.CUPY_CUB_CUMSUM
    except (ImportError, AttributeError):
        return fallback()
    if not enabled or enabled[0] != native:
        return fallback()
    # None denotes an unsupported scan. Never retry a device error.
    out = scan(values, add)
    return fallback() if out is None else out
