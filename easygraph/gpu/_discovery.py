"""Discover CUDA on demand and overlap only independent NVML queries.

Keep driver initialization on the calling thread. Starting cuInit on a
short-lived worker concurrently with the CUDA runtime import can crash
NVIDIA Compute Sanitizer during process teardown, after a successful run.
"""

import atexit
import os
import sys

from contextvars import ContextVar
from threading import RLock
from threading import Thread

from easygraph._gpu_context import cuda_devices_hidden


def _try(nv, name, *args):
    try:
        return getattr(nv, "nvml" + name)(*args)
    except (AttributeError, nv.NVMLError):
        return None


class _NVMLSession:
    """One balanced library reference per process, acquired on first use.

    Reloading the management library on each reading can repeat a full
    node topology scan. Never cache inventory, handles or utilization here.
    """

    def __init__(self):
        self.library = None
        self.lock = RLock()

    def acquire(self, nv):
        with self.lock:
            if self.library is nv:
                return
            self.close()
            try:
                nv.nvmlInit()
            except nv.NVMLError as exc:
                raise OSError(str(exc)) from exc
            self.library = nv

    def close(self):
        with self.lock:
            if self.library is not None:
                _try(self.library, "Shutdown")
                self.library = None


_nv_session = _NVMLSession()


def _after_fork():
    # Neither the parent's lock nor its reference belongs to this child.
    global _nv_session
    _nv_session = _NVMLSession()


def _shutdown():
    _nv_session.close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(_shutdown)


def _acquire(nv):
    _nv_session.acquire(nv)


def _warm_topology(nv):
    """Allow NVML's first topology query to overlap driver startup.

    Use the first physical pair only to populate NVML's internal cache on
    an unrestricted node. The actual PCI paths are still read by UUID.
    A visibility mask must never be extrapolated to physical indices.
    """
    try:
        count = _try(nv, "DeviceGetCount")
        if not count or count < 2:
            return
        a = _try(nv, "DeviceGetHandleByIndex", 0)
        b = _try(nv, "DeviceGetHandleByIndex", 1)
        if a is not None and b is not None:
            _try(nv, "DeviceGetTopologyCommonAncestor", a, b)
    except (ImportError, OSError):
        pass


def _start(fn, name, *args):
    worker = Thread(target=fn, args=args, name=name)
    try:
        worker.start()
    except RuntimeError:
        fn(*args)
        return None
    return worker


def _init(lib):
    try:
        if lib.cuInit(0) == 0:
            return lib
    except (AttributeError, OSError):
        pass
    return None


def _driver():
    import ctypes as ct

    try:
        if sys.platform == "win32":
            lib = ct.WinDLL("nvcuda.dll")
        else:
            lib = ct.CDLL("libcuda.so.1")
    except OSError:
        lib = None

    return lib


def _topology(lib):
    if (
        lib is not None
        and _nv_session.library is None
        and "CUDA_VISIBLE_DEVICES" not in os.environ
        and os.environ.get("NVIDIA_VISIBLE_DEVICES", "all") == "all"
    ):
        try:
            import pynvml as nv

            _acquire(nv)
        except (ImportError, OSError):
            pass
        else:
            return _start(_warm_topology, "EGGPU topology", nv)
    return None


def load_backend():
    """Allow CuPy to initialize CUDA on the caller's thread."""
    if "cupy" in sys.modules:
        import cupy

        return cupy

    from importlib.util import find_spec

    if find_spec("cupy") is None:
        raise ImportError("CuPy is unavailable")
    topology = _topology(_driver())
    try:
        import cupy

        return cupy
    finally:
        if topology is not None:
            topology.join()


def mygpu(*, check=False):
    """Read visible CUDA devices, load and topology without requiring CuPy.

    Compatibility is preliminary until check=True verifies an FP64 atomic
    kernel. The check skips busy GPUs and those with unknown load.
    """
    return _discover(check)


_placement_only = ContextVar("eggpu_placement_only", default=False)


def _placement_inventory(read=None):
    """Limit this read to placement data without affecting concurrent queries."""
    token = _placement_only.set(True)
    try:
        return (mygpu if read is None else read)()
    finally:
        _placement_only.reset(token)


def _preload_placement():
    """Overlap Python imports with driver startup on the calling thread."""
    from importlib import import_module

    import_module("._inventory", __package__)
    try:
        import_module("pynvml")
    except (ImportError, OSError):
        pass
    if "numpy" in sys.modules:
        # These are Python-only imports. Leave cuInit, the first NVML
        # calls and every load or availability check on the normal path.
        for name in ("._planner", "._link_probe", "._tuning"):
            try:
                import_module(name, __package__)
            except (ImportError, OSError):
                break


def _discover(check):
    lib = None if cuda_devices_hidden() else _driver()
    if _placement_only.get():
        worker = None
        if lib is not None and _nv_session.library is None:
            worker = _start(_preload_placement, "EGGPU placement")
    else:
        worker = _topology(lib)
    try:
        lib = _init(lib) if lib is not None else None
        from ._inventory import _report
    finally:
        if worker is not None:
            worker.join()
    return _report(lib, check)
