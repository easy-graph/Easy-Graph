"""Calibrate the device with synthetic CSR and fixed-size dense panels."""

import ctypes as C
import fcntl
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .native import arch, folder, gpu_kernels, native

TILES = ("16x8", "16x16", "16x32", "8x16")


def _measure(device):
    host, gpu = native()
    agg = gpu_kernels(device).aggregate
    n, panels = 65536, 8192
    edges = n * 32
    rng = torch.Generator(device=device).manual_seed(321)
    row = torch.arange(n + 1, device=device) * 32
    col = torch.randint(n, (edges,), device=device, generator=rng)
    values = torch.full((edges,), 1 / 32.0, dtype=torch.float32, device=device)
    order = torch.arange(n, device=device)
    cols = col.int()
    factors = torch.full((panels * 16 + 16,), 0.125, dtype=torch.float32, device=device)
    codes = torch.empty(8 + edges * 2 + len(factors), dtype=torch.int32, device=device)
    codes[0] = 8 + edges * 2
    codes[8 : 8 + 2 * edges : 2] = factors[:1].view(torch.int32)
    codes[9 : 8 + 2 * edges : 2] = torch.randint(
        1, 65536, (edges,), device=device, dtype=torch.int32, generator=rng
    )
    codes[8 + 2 * edges :] = factors.view(torch.int32)
    x = torch.rand(n * 64, device=device, dtype=torch.float32, generator=rng)
    y = torch.empty_like(x)
    host.pack_ns_per_edge.restype = C.c_double

    def address(a):
        return C.c_void_p(a.data_ptr() if torch.is_tensor(a) else a.ctypes.data)

    times = np.zeros((3, 9, 18), dtype=np.float64)
    packing = []
    bandwidth = []
    torch.cuda.synchronize(device)
    for t in times:
        rc = gpu.measure(
            C.cast(agg, C.c_void_p),
            *map(address, (row, col, values, order)),
            n,
            *map(address, (codes, cols, x, y)),
            panels,
            address(t),
        )
        if rc or not np.all(t > 0) or not torch.isfinite(y).all():
            raise RuntimeError("Invalid synthetic CUDA measurements")
        launch, csr = np.median(t, axis=0)[:2]
        if csr <= launch:
            raise RuntimeError("Invalid CSR time")
        bandwidth.append((4 * 64 * (n + edges) + 12 * edges) / (csr - launch))
        packing.append(host.pack_ns_per_edge())
        if packing[-1] <= 0:
            raise RuntimeError("Could not calibrate graph packing")
    beta = float(np.median(bandwidth))
    samples = times.reshape(-1, 18)
    costs = {}
    for i, (tag, width) in enumerate(zip(TILES, (8, 16, 32, 16))):
        panel = samples[:, 2 + 4 * i : 6 + 4 * i]
        slope = float(np.median(panel[:, 3] - panel[:, 1])) / (panels * 48)
        if slope <= 0:
            raise RuntimeError("Invalid Tensor Core time")
        costs[tag] = max(48.0, round((beta * slope - 16 * width) * 256) / 256)
    return dict(
        beta_B_ns=beta,
        launch_ns=float(np.median(samples[:, 0])),
        pack_ns_edge=float(np.median(packing)),
        lam=costs,
    )


def _valid(p):
    try:
        return all(
            math.isfinite(x) and x > 0
            for x in [
                p["beta_B_ns"],
                p["pack_ns_edge"],
                p["launch_ns"],
                *(p["lam"][k] for k in TILES),
            ]
        )
    except (ValueError, TypeError, KeyError):
        return False


def calibrate(device):
    """Return a hardware-only profile. Use a file lock across first-use processes."""
    import hashlib

    props = torch.cuda.get_device_properties(device)
    tag = (
        props.name,
        str(getattr(props, "uuid", device)),
        props.total_memory,
        props.multi_processor_count,
        torch.get_num_threads(),
        os.uname().nodename,
    )
    key = hashlib.sha256(repr(tag).encode() + Path(__file__).read_bytes()).hexdigest()[
        :20
    ]
    cache = folder(arch())
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    result = cache / (key + ".json")
    with (cache / (key + ".lock")).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if result.exists():
            try:
                p = json.loads(result.read_text())
            except ValueError:
                p = {}
            if _valid(p):
                return p, True
        with torch.cuda.stream(torch.cuda.default_stream(device)):
            p = _measure(device)
        if not _valid(p):
            raise RuntimeError("Invalid hardware profile")
        with tempfile.NamedTemporaryFile(dir=cache, mode="w", delete=False) as out:
            json.dump(p, out, allow_nan=False)
        os.replace(out.name, result)
        return p, False
