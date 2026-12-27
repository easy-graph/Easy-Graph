"""Check reverse edges on a private CSR copy for an explicit GPU preload."""

import os

from functools import lru_cache
from pathlib import Path

import numpy as np


_TYPES = {
    "u1": "unsigned char",
    "u2": "unsigned short",
    "u4": "unsigned int",
    "u8": "unsigned long long",
    "i1": "signed char",
    "i2": "short",
    "i4": "int",
    "i8": "long long",
    "f4": "float",
    "f8": "double",
}


@lru_cache(maxsize=20)
def _reverse(width, cost_type):
    import cupy as cp

    source = Path(__file__).with_name("_reverse_pairs.cuh").read_text(encoding="utf-8")
    body = """
extern "C" __global__ void verify(int n, const int* row, const int* col,
        const COST* weights, int* info) {
    check_reverse<WIDTH>(n, row, col, weights, info,
        reinterpret_cast<unsigned long long*>(info + 4));
}
"""
    return cp.RawKernel(
        source + body.replace("COST", cost_type).replace("WIDTH", str(width)), "verify"
    )


def _select(active, required):
    from . import _cooperative as engine

    with engine._guard:
        devices = active.probe()
        if not devices:
            return
        active.size_compact_cache(devices)
        if active.requested is None:
            if active.inventory_due():
                active.record_inventory(engine.mygpu())
            candidates = [
                d.id
                for d in active.inventory.devices
                if d.id in devices
                and d.supported
                and (d.idle or (d.context_active and d.compute_processes in (0, 1)))
                and (d.free_bytes or 0) >= 2 * required
            ]
        else:
            candidates = devices
        for d in candidates:
            if active.cache.fits((d,), required) and active.compatible((d,)):
                return d


def _check(graph, active, device, cost_type, required, keep_costs):
    import cupy as cp

    from ._cooperative_cuda import pool_slack
    from ._cooperative_cuda import upload_vector

    n = len(graph)
    width = 4 if len(graph._col) < 8 * n else 32
    with cp.cuda.Device(device):
        free, _ = cp.cuda.runtime.memGetInfo()
        _, limit = pool_slack(device)
        if required > free // 2 or (limit is not None and required > limit):
            return
        call = _reverse(width, cost_type)
        stream = cp.cuda.get_current_stream()
        try:
            row = upload_vector(graph._row)
            col = upload_vector(graph._col)
            w = upload_vector(graph._weight) if graph._weight is not None else None
            info = cp.zeros(6, dtype=cp.int32)
            blocks = min((width * n + 255) // 256, 8192)
            call(
                (blocks,),
                (256,),
                (np.int32(n), row, col, w if w is not None else np.uint64(0), info),
            )
            status = info.get()
        finally:
            stream.synchronize()
        if status[0] & 4 or status[2]:
            raise ValueError("Undirected CSR requires symmetric rows")
        if status[0] & 8:
            raise ValueError("Undirected CSR requires matching reverse weights")
        maximum, squares, first = graph._summary
        graph._loops = int(status[1])
        graph._summary = (
            max(maximum, int(status[3])),
            squares + int(status[4:].view(np.uint64)[0]),
            first,
        )
        # Publish only after all checks and transfers have completed.
        state = active.state(graph)
        with state.lock, active.cache.request(record=False):
            active.cache.get(state.key, None, device, "forward.i32", lambda: (row, col))
            if (
                keep_costs
                and w is not None
                and w.dtype == np.uint8
                and active.cache.per_device_limit is None
            ):
                active.cache.get(
                    state.key,
                    "weight",
                    device,
                    ("forward.weights", "u1", None),
                    lambda: w,
                )
    return True


def verify(graph, sequence):
    """Return False if a CPU check is preferable. Never skip a reverse check."""
    from . import _cooperative as engine

    active = engine.current()
    if (
        active is None
        or os.getpid() != active.pid
        or engine.cuda_devices_hidden()
        or engine.is_gpu_suspended()
    ):
        return False
    n = len(graph)
    m = len(graph._col)
    if graph._summary is None or not (
        0 < n <= 1 << 30 and 1 << 23 <= m < (1 << 31) - 32
    ):
        return False
    w = graph._weight
    cost_type = _TYPES.get("u1" if w is None else w.dtype.str[1:])
    if cost_type is None:
        return False
    required = (
        graph._row.nbytes
        + graph._col.nbytes
        + (w.nbytes if w is not None else 0)
        + (1 << 20)
    )
    device = _select(active, required)
    if device is None:
        return False
    import cupy as cp

    # An unweighted traversal still validates reverse weights. Retain
    # that column only when it is also part of a requested path layout.
    keep_costs = isinstance(sequence, str) and sequence.lower() in (
        "w1",
        "dijkstra",
        "sssp",
    )
    try:
        if not _check(graph, active, device, cost_type, required, keep_costs):
            return False
    except cp.cuda.memory.OutOfMemoryError:
        return False
    except cp.cuda.runtime.CUDARuntimeError as err:
        if err.status == 2:
            return False
        raise
    return True
