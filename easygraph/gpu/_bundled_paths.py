"""Load optional wheel kernels lazily on the selected CUDA device.

CuPy also owns the runtime compiler, the current stream and occupancy
queries. The binary and runtime specializations share the same CUDA source.
"""
from functools import lru_cache
from pathlib import Path


_BUNDLE = Path(__file__).with_name("_frontiers.fatbin")
# Missing image, unsupported architecture or PTX, missing JIT, missing
# file or unknown symbol. Never retry a failed launch or a device error.
_NO_IMAGE = frozenset((200, 209, 218, 221, 222, 223, 301, 500))


@lru_cache(maxsize=512)
def _load(device, symbol, cooperative):
    """Resolve the function only while the requested device is current."""
    import cupy as cp

    if getattr(cp.cuda.runtime, "is_hip", False) or not hasattr(cp, "RawModule"):
        return None
    try:
        module = cp.RawModule(path=str(_BUNDLE), enable_cooperative_groups=cooperative)
        kernel = module.get_function(symbol)
    except (OSError, TypeError):
        return None
    except cp.cuda.driver.CUDADriverError as exc:
        if exc.status not in _NO_IMAGE:
            raise
        return None
    if bool(getattr(kernel, "enable_cooperative_groups", False)) != cooperative:
        return None
    return kernel


class _SelectedKernel:
    """Resolve both the occupancy pointer and the launch on their owner."""

    def __init__(self, source, symbol):
        self.source = source
        self.symbol = symbol

    def _current(self):
        import cupy as cp

        target = _load(
            cp.cuda.runtime.getDevice(),
            self.symbol,
            bool(getattr(self.source, "enable_cooperative_groups", False)),
        )
        return self.source if target is None else target

    def compile(self, *args, **kwargs):
        # Captured graphs must resolve the function on each owner before
        # stream capture. RawModule.get_function has already done that.
        target = self._current()
        if target is self.source:
            return target.compile(*args, **kwargs)

    @property
    def kernel(self):
        return self._current().kernel

    def __call__(self, *args, **kwargs):
        return self._current()(*args, **kwargs)


def selected(source, family, *layout):
    if not _BUNDLE.is_file():
        return source
    key = "_".join(str(int(field)) for field in layout)
    return _SelectedKernel(source, f"eg_{family}_{key}")


def named(source, symbol):
    if not _BUNDLE.is_file():
        return source
    return _SelectedKernel(source, symbol)


def probe(cp, device):
    """Run a one-word device test before accepting the selected card."""
    candidate = _load(device, "eg_probe", False) if _BUNDLE.is_file() else None
    if candidate is None:
        cp.arange(1, dtype=cp.int32).get()
        return
    out = cp.empty(1, dtype=cp.int32)
    candidate((1,), (1,), (out,))
    if int(out.get()[0]) != 0x45177:
        raise RuntimeError("Unexpected result from CUDA device check")
