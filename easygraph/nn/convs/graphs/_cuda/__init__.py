"""CUDA aggregation plans for static full graphs."""

import warnings
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .calibration import calibrate
from .dispatch import csr, materialize, ptr
from .native import gpu_kernels, native
from .planning import select


class ByWidth:
    def __init__(self, functions, n, device):
        self.functions = functions
        self.n = n
        self.device = device

    def matmul(self, x):
        if (
            x.ndim != 2
            or x.shape[0] != self.n
            or x.dtype != torch.float32
            or x.device != self.device
            or x.numel() >= 2**31
            or x.shape[1] not in self.functions
        ):
            raise ValueError("Unexpected shape, device or dtype for CUDA GCN plan")
        with torch.cuda.device(self.device):
            return self.functions[x.shape[1]](x.contiguous())


def _reorder(host, a, q, threads):
    out = tuple(torch.empty_like(v) for v in a)
    inv = torch.empty_like(q)
    host.permute(threads, len(q), *map(ptr, (*a, q, inv, *out)))
    return out


def _factorable(a):
    # The compact representation reconstructs a_ij from the two degrees.
    # Reject general weights here, even if only some edges would use TC.
    row, col, weight = a
    deg = row.diff()
    inv = deg.float().pow(-0.5)
    for lo in range(0, len(deg), 32768):
        hi = min(len(deg), lo + 32768)
        sl = slice(int(row[lo]), int(row[hi]))
        if not torch.equal(
            torch.repeat_interleave(inv[lo:hi], deg[lo:hi]) * inv[col[sl]], weight[sl]
        ):
            return False
    return True


def _hybrid(a, at, order, bounds, calls, device, info, cache):
    host, _ = native()
    n = order.numel()
    b = bounds.contiguous().cpu().numpy()
    if (
        b.dtype != np.int64
        or b.ndim != 1
        or len(b) < 2
        or b[0] != 0
        or b[-1] != n
        or np.any(np.diff(b) <= 0)
        or order.dtype != torch.long
        or not torch.equal(order.sort().values, torch.arange(n))
    ):
        raise ValueError("Invalid METIS permutation or boundaries")
    if not all(torch.equal(x, y) for x, y in zip(a, at)) or host.validate(
        n, len(a[1]), ptr(a[0]), ptr(a[1])
    ):
        raise ValueError("Hybrid requires sorted symmetric adjacency")
    if not _factorable(a):
        raise ValueError("Using weighted CSR to preserve the graph's edge weights")
    tic = perf_counter()
    info["sm_count"] = torch.cuda.get_device_properties(device).multi_processor_count
    profile, info["calibration_cached"] = calibrate(device)
    info["calibration_seconds"] = perf_counter() - tic
    threads = min(16, torch.get_num_threads())
    # Graph already owns the pre-METIS matrix. Match using that CSR
    # directly, then apply the composed permutation exactly once.
    raw = tuple(v.cpu().contiguous() for v in cache["adj_t"].csr())
    owners = torch.empty_like(order)
    tic = perf_counter()
    host.logical(len(b) - 1, *map(ptr, (b, raw[0], raw[1], owners, order)))
    order = order[owners]
    info["matching_seconds"] = perf_counter() - tic
    tic = perf_counter()
    adj = _reorder(host, raw, order, threads)
    del raw
    info["permutation_seconds"] = perf_counter() - tic
    starts = np.concatenate(
        [np.arange(i, j, 16, dtype=np.int32) for i, j in zip(b, b[1:])]
    )
    rows = np.column_stack((starts, np.r_[starts[1:], np.int32(n)])).astype("i4")
    state = SimpleNamespace(
        n=n,
        ident=np.arange(n, dtype=np.int64),
        p=adj[0].numpy(),
        c=adj[1].numpy(),
        v=adj[2].numpy(),
        rows=rows,
        activewin=np.ones(len(rows), "i4"),
        hs=calls,
    )
    tic = perf_counter()
    free = torch.cuda.mem_get_info(device)[0]
    bits, choices = select(state, profile, info, free, min(threads, 8))
    info["planning_seconds"] = perf_counter() - tic
    tic = perf_counter()
    functions = materialize(state, bits, choices, adj, profile)
    torch.cuda.synchronize(device)
    info["pack_seconds"] = perf_counter() - tic
    info["choices"] = choices
    info["routes"] = {
        c["h"]: ("dual" if c["par"] else "single" if c["sp"] else "csr")
        for c in choices
    }
    op = ByWidth(functions, n, device)
    return op, op, order


def prepare(cache, device, calls, allow_tf32, info, strict=False):
    """Use the full layout planner only for encodable FP32 graphs."""
    with torch.cuda.device(device):
        lib = gpu_kernels(device)
        order = cache["gp_perm"].cpu().contiguous()

        def arrays(key):
            return tuple(t.cpu().contiguous() for t in cache[key].csr())

        a, at = arrays("adj_gp"), arrays("adj_gp_t")
        if (
            any(
                t.dtype != dtype or t.ndim != 1
                for t, dtype in zip(a, (torch.int64, torch.int64, torch.float32))
            )
            or len(a[0]) != len(order) + 1
            or len(a[1]) != len(a[2])
            or max(len(a[1]), max(calls) * len(order)) >= 2**31
            or max(calls) > 65535 * 64
        ):
            raise ValueError("CSR storage exceeds supported CUDA format")
        info["fused_activation"] = lib.fused
        result = None
        if (
            allow_tf32
            and torch.cuda.get_device_capability(device)[0] >= 8
            and len(calls) <= 5
        ):
            try:
                result = _hybrid(
                    a, at, order, cache["gp_partptr"], calls, device, info, cache
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                MemoryError,
                OverflowError,
            ) as exc:
                if strict:
                    raise
                info["fallback"] = str(exc)
                warnings.warn(
                    "Hybrid unavailable. Using weighted CUDA CSR. " + str(exc),
                    RuntimeWarning,
                )
        if result is None:
            info["routes"] = {w: "csr" for w in calls}
            result = csr(a), csr(at), order
        info["backend"] = (
            "cuda-hybrid"
            if any(v != "csr" for v in info["routes"].values())
            else "cuda-csr"
        )
        return (*result, lib if lib.fused else None)
